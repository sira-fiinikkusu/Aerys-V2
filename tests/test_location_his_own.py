"""Item 23 (Chris 12/14: "remove it, this wasnt my call, she is family"): where Chris himself is or has been may
become her memory, in his own turn. Still kept out: anyone else's turn, and a place that is visibly someone else's
(a household member's, a guest's). Every place here is invented ("12 Oak Street", 10.000, 20.000, Springfield);
the names are made up too. Each test can fail: it runs the real guard, writer and triage, not a stand-in."""
import json
from contextlib import contextmanager
from datetime import datetime

import pytest

from aerys_v2 import factory
from aerys_v2.config import Settings
from aerys_v2.services import location_guard as guard
from aerys_v2.services.location_guard import (LOCATION_REFUSAL, LOCATION_TURN, location_memory_blocked,
                                              mark_location_turn, place_observation_blocked, someone_elses_place)
from aerys_v2.tools.remember import build_remember_tool
from aerys_v2.workers import extraction as ex

from test_extraction import CHRIS, ROBIN, FakeConn, FakeLlm, lease_conn, row

OWNER = CHRIS
GUEST = ROBIN
HIS_DM = {"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "platform": "discord",
          "channel_id": "dm-1"}
GUEST_DM = dict(HIS_DM, user_id=GUEST, display_name="Sam")


@pytest.fixture(autouse=True)
def fresh_marker():
    token = LOCATION_TURN.set(set())
    yield
    LOCATION_TURN.reset(token)


# ── whose place: the reading, as a table ────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,someone_else", [
    ("Was at 12 Oak Street on Dec 3, 2026", False),
    ("Chris is currently in Springfield", False),
    ("Chris's current city is Springfield", False),
    ("I'm staying at the Springfield Hilton this week", False),
    ("Currently in Springfield for work", False),
    ("Today he is currently at 12 Oak Street", False),
    ("Dinner with Sam at 12 Oak Street", False),          # a name in another role: his place (can't see more)
    ("Met Sam, who is staying at 12 Oak Street", False),  # a MISS: the name isn't the subject of the place
    ("Sam now lives at 12 Oak Street", True),             # an adverb between the name and the verb
    ("Sam works at 12 Oak Street", True),
    ("Sam is staying at the Springfield Hilton", True),   # a Name as the subject
    ("Sam's house is at 12 Oak Street", True),
    ("Chris and Sam were at 10.000, 20.000", True),
    ("His wife is currently in Springfield", True),       # a relation of his
    ("A guest is staying at 12 Oak Street", True),
    ("She is currently at 12 Oak Street", True),          # a third person who isn't him
    ("They are currently in Springfield", True),
])
def test_whose_place(text, someone_else):
    assert someone_elses_place(text) is someone_else
    if location_memory_blocked(text):
        assert location_memory_blocked(text, his_own=True) is someone_else


def test_the_default_is_the_old_block():
    for text in ("Chris is currently in Springfield", "coordinates: 10.000, 20.000"):
        assert location_memory_blocked(text)
        assert not location_memory_blocked(text, his_own=True)
    mark_location_turn(["Springfield"])
    assert location_memory_blocked("Was in Springfield on Dec 14, 2026")
    assert not location_memory_blocked("Was in Springfield on Dec 14, 2026", his_own=True)
    assert not location_memory_blocked("Likes tea", his_own=False)


def test_pronouns_in_the_context_or_quote_never_refuse_his_own_place():
    """(a) Kael 12/14: an extracted fact's context often calls Aerys "her", and the prompt itself writes the speaker
    as "their"; only the fact itself (value_text) is read for pronouns. Relations and names are read everywhere."""
    fact = "Was at the Springfield Hilton on Dec 3, 2026"
    for context in ("came up while he asked her for directions", "mentioned while they planned the week"):
        assert not place_observation_blocked((fact, context, "I'm staying at the Springfield Hilton"),
                                             his_own=True, key_label="event.trip", fact=fact)
    assert place_observation_blocked(("She is staying at the Springfield Hilton",), his_own=True,
                                     key_label="event.trip", fact="She is staying at the Springfield Hilton")
    assert place_observation_blocked((fact, "Sam is staying at 12 Oak Street"), his_own=True,
                                     key_label="event.trip", fact=fact)
    conn = FakeConn()
    assert _triage(conn, his_own=True, context="came up while he asked her for directions") == "insert"


def test_place_observation_blocked_keeps_her_words_and_relationships_out():
    his = ("Was at 12 Oak Street on Dec 3, 2026",)
    assert place_observation_blocked(his)                                  # not his turn: blocked
    assert not place_observation_blocked(his, his_own=True, key_label="event.visit")
    assert place_observation_blocked(his, his_own=True, key_label="aerys.told.pharmacy")
    assert place_observation_blocked(his, his_own=True, key_label="relationship.sam.home")
    assert place_observation_blocked(("Sam lives at 12 Oak Street",), his_own=True, key_label="event.visit",
                                     fact="Sam lives at 12 Oak Street")
    assert not place_observation_blocked(("Likes tea",))


# ── the remember tool, through the REAL house writer and triage_memory ──────────────────────────

class _Conn(FakeConn):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def commit(self):
        self.calls.append(("COMMIT", None))

    def rollback(self):
        self.calls.append(("ROLLBACK", None))


@pytest.fixture
def house(monkeypatch):
    """The real remember_writer_for over a fake psycopg connection; returns (tool for an owner, conn)."""
    import psycopg

    import aerys_v2.services.context as context
    conn = _Conn()

    @contextmanager
    def connect(*a, **kw):
        yield conn
    monkeypatch.setattr(psycopg, "connect", connect)
    monkeypatch.setattr(context, "embedder_from_settings", lambda _: (lambda text: [0.1, 0.2, 0.3]))
    writer = factory.remember_writer_for(Settings(_env_file=None, anthropic_api_key="synthetic",
                                                  memories_database_url="postgresql://synthetic/synthetic",
                                                  embeddings_api_key="synthetic", owner_person_id=OWNER))
    from aerys_v2.tools.remember import CURRENT_TURN_TEXT
    token = CURRENT_TURN_TEXT.set("I was out most of the day")      # his words: he is the one talking
    yield build_remember_tool(writer, owner_person_id=OWNER), conn
    CURRENT_TURN_TEXT.reset(token)


def _inserted(conn):
    return [p for s, p in conn.calls if isinstance(s, str) and s.lstrip().upper().startswith("INSERT")]


@pytest.mark.parametrize("fact", ["Chris is currently in Springfield", "Was at 12 Oak Street on Dec 3, 2026",
                                  "Chris was at coordinates: 10.000, 20.000 on Dec 3, 2026"])
def test_his_own_place_is_kept_via_remember(house, fact):
    tool, conn = house
    out = tool.invoke({"fact": fact}, config={"configurable": {"identity": HIS_DM}})
    assert out == f"Kept: {fact}"
    (params,) = _inserted(conn)
    assert params["content"] == fact and params["person_id"] == OWNER
    assert params["privacy_level"] == "private"          # a place kept in his DM lands private


def test_a_place_his_phone_read_this_turn_is_kept_in_his_own_turn(house):
    tool, conn = house
    mark_location_turn(["Springfield", "Example Quarter"])
    fact = "Was in Springfield on Dec 14, 2026"
    assert tool.invoke({"fact": fact}, config={"configurable": {"identity": HIS_DM}}) == f"Kept: {fact}"
    assert _inserted(conn)


@pytest.mark.parametrize("identity", [GUEST_DM, dict(HIS_DM, voice=True, voice_owner_assumed=True), {}])
def test_a_place_in_anyone_elses_turn_is_still_refused(house, identity):
    tool, conn = house
    out = tool.invoke({"fact": "Chris is currently in Springfield"}, config={"configurable": {"identity": identity}})
    assert out == LOCATION_REFUSAL and conn.calls == []


@pytest.mark.parametrize("thread,said", [("kael:line", "Chris is in Springfield this week"),   # Kael's words
                                         ("person:owner", "")])                               # her wake-up/job turn
def test_his_id_without_his_words_is_not_his_turn(house, thread, said):
    """Kael's line and her own background turns run under his person id; neither is him talking."""
    from aerys_v2.tools.remember import CURRENT_TURN_TEXT
    tool, conn = house
    token = CURRENT_TURN_TEXT.set(said)
    try:
        out = tool.invoke({"fact": "Chris is currently in Springfield"},
                          config={"configurable": {"identity": HIS_DM, "thread_id": thread}})
    finally:
        CURRENT_TURN_TEXT.reset(token)
    assert out == LOCATION_REFUSAL and conn.calls == []
    token = CURRENT_TURN_TEXT.set("I'm in Springfield this week")
    try:                                                    # the same fact, him talking on his own thread
        assert tool.invoke({"fact": "Chris is currently in Springfield"}, config={"configurable": {
            "identity": HIS_DM, "thread_id": "person:owner"}}) == "Kept: Chris is currently in Springfield"
    finally:
        CURRENT_TURN_TEXT.reset(token)


@pytest.mark.parametrize("fact", ["Sam is staying at the Springfield Hilton right now",
                                  "His wife is currently in Springfield", "A guest is staying at 12 Oak Street"])
def test_someone_elses_place_is_refused_even_in_his_turn(house, fact):
    """A whereabouts shape is refused by the tool itself; a bare street address (no shape the tool reads) by
    triage_memory, whose refusal she reports as "did not pass memory checks". Either way nothing is written."""
    tool, conn = house
    out = tool.invoke({"fact": fact}, config={"configurable": {"identity": HIS_DM}})
    assert out.startswith("Nothing was kept") and _inserted(conn) == []


def test_a_record_without_his_own_keeps_the_old_block_at_the_writer(house, monkeypatch):
    """The flag is code-set by the tool; a writer call that doesn't carry it (any other caller) is refused."""
    import aerys_v2.services.context as context
    writer = factory.remember_writer_for(Settings(_env_file=None, anthropic_api_key="synthetic",
                                                  memories_database_url="postgresql://synthetic/synthetic",
                                                  embeddings_api_key="synthetic"))
    record = {"person_id": OWNER, "fact": "Chris is currently in Springfield", "key_label": "event.visit",
              "privacy_level": "private", "trust": "owner", "source_platform": "discord", "channel": None}
    assert writer(record) == LOCATION_REFUSAL
    assert writer({**record, "his_own": True}) in ("insert", "update", "replace")


def test_the_key_labeler_labels_his_place_instead_of_falling_back_to_a_hash():
    reply = json.dumps([{"key_label": "event.visit", "value_text": "Was at 12 Oak Street on Dec 3, 2026"}])
    assert ex.key_label_for("Was at 12 Oak Street on Dec 3, 2026", llm=FakeLlm([reply])) == "event.visit"


def test_the_card_precheck_lets_his_place_through_and_no_one_elses():
    from aerys_v2.tools.remember import refusal_for
    assert refusal_for("Chris is currently in Springfield") == LOCATION_REFUSAL
    assert refusal_for("Chris is currently in Springfield", his_own=True) is None
    assert refusal_for("Sam is currently in Springfield", his_own=True) == LOCATION_REFUSAL


# ── triage_memory and the extractor ─────────────────────────────────────────────────────────────

def _triage(conn, **kw):
    args = dict(person_id=OWNER, key_label="event.visit", value_text="Was at 12 Oak Street on Dec 3, 2026",
                content="event.visit: Was at 12 Oak Street on Dec 3, 2026", context=None, event_date="Dec 3",
                embedding="[0.1]", source_platform="discord", privacy_level="private",
                created_at="2026-12-03 12:00:00+00")
    args.update(kw)
    return ex.triage_memory(conn, **args)


def test_triage_lands_his_place_only_when_told_it_is_his():
    assert _triage(FakeConn()) == "skipped"
    conn = FakeConn()
    assert _triage(conn, his_own=True) == "insert" and _inserted(conn)
    assert _triage(FakeConn(), his_own=True, key_label="relationship.sam.home") == "skipped"
    assert _triage(FakeConn(), his_own=True, value_text="Sam lives at 12 Oak Street",
                   content="event.visit: Sam lives at 12 Oak Street") == "skipped"


def _obs(key, value, quote):
    return {"key_label": key, "value_text": value, "source_text": quote, "context": "", "event_date": "Dec 3",
            "privacy_level": "private", "replaces": ""}


def _extract(person, observations, *, owner=OWNER, said="I was at 12 Oak Street today", reply=None):
    prod = FakeConn([("FROM memories m", []), ("FROM n8n_chat_histories", [row(person, said, reply=reply)])])
    write = FakeConn([("RETURNING id", [("new",)])])
    summary = ex.run_live_extraction(prod, lease_conn(holder="brain"), write, FakeLlm([json.dumps(observations)]),
                                     lambda t: [0.5], owner_person_id=owner)
    return summary["sources"]["prod_chat"], _inserted(write)


HIS_VISIT = _obs("event.visit", "Was at 12 Oak Street on Dec 3, 2026", "I was at 12 Oak Street today")


def test_the_extractor_keeps_his_own_place():
    stats, inserted = _extract(OWNER, [HIS_VISIT])
    assert stats["inserted"] == 1 and stats["rejected"] == {}
    assert "12 Oak Street" in inserted[0]["content"] and inserted[0]["person_id"] == OWNER


@pytest.mark.parametrize("person,owner", [(GUEST, OWNER), (OWNER, None)])
def test_the_extractor_still_refuses_a_place_outside_his_turn(person, owner):
    """A guest's lines (or no owner configured: nobody's lines are his) keep the old block."""
    stats, inserted = _extract(person, [HIS_VISIT], owner=owner)
    assert stats["inserted"] == 0 and inserted == [] and stats["rejected"] == {"location": 1}


def test_a_group_holding_kaels_line_is_not_his():
    group = {"person_id": OWNER, "messages": [{"source_thread": "person:owner"}, {"source_thread": "kael:line"}]}
    assert not ex.his_group(group, OWNER)
    assert ex.his_group({**group, "messages": group["messages"][:1]}, OWNER)
    assert not ex.his_group({**group, "messages": group["messages"][:1]}, None)


def test_the_extractor_refuses_someone_elses_place_in_his_lines():
    said = "Sam is staying at 12 Oak Street this week"
    stats, inserted = _extract(OWNER, [_obs("event.visit", "Sam is staying at 12 Oak Street", said)], said=said)
    assert inserted == [] and stats["rejected"] == {"location": 1}


def test_the_extractor_refuses_an_address_from_her_lookup_answer():
    reply = "Aerys found a pharmacy at 12 Oak Street near you."
    stats, inserted = _extract(OWNER, [_obs("aerys.told.pharmacy", "Aerys told him a pharmacy is at 12 Oak Street",
                                            reply)], said="I need a pharmacy", reply=reply)
    assert inserted == [] and stats["rejected"] == {"location": 1}


def test_the_worker_passes_the_owner_to_the_extractor():
    import inspect
    from aerys_v2.workers import __main__ as worker
    source = inspect.getsource(worker._run_once)
    assert source.count("owner_person_id=settings.owner_person_id") == 2


# ── /aerys-tell, /aerys-correct and her video memory ────────────────────────────────────────────

def test_tell_keeps_his_place_and_refuses_anyone_elses():
    from test_discord_commands import FakeConn as SlashConn
    from aerys_v2.transports.discord_commands import correct, tell
    fact = "Chris is currently in Springfield"
    conn = SlashConn()
    assert tell(conn, OWNER, fact, lambda t: [0.1], "private") == LOCATION_REFUSAL and conn.calls == []
    conn = SlashConn()
    assert tell(conn, OWNER, fact, lambda t: [0.1], "private", owner=True) != LOCATION_REFUSAL and conn.writes()
    conn = SlashConn()
    assert tell(conn, OWNER, "Sam is currently in Springfield", lambda t: [0.1], "private",
                owner=True) == LOCATION_REFUSAL and conn.calls == []
    assert correct(SlashConn(), OWNER, "old fact", fact, lambda t: [0.1]) == LOCATION_REFUSAL


def test_video_keep_end_to_end_with_his_place(monkeypatch, caplog):
    """The real _keep worker: his video's note with his place is stored and its memory record carries his_own; a
    guest's identity on the same note is refused before anything is stored."""
    from aerys_v2 import video_memory
    from test_video_library import FakeDB
    from test_video_memory import CID, Judge, Narrator, Writer
    note = "Chris is currently at the Springfield Hilton.\nThe clip shows the hotel lobby at night."
    db = FakeDB()
    db.entries[(OWNER, CID)] = {"summary": "", "first_seen": datetime(2026, 12, 3), "duration": 20.0}
    from aerys_v2 import video_library
    monkeypatch.setattr(video_library, "entry_for", lambda lib, person_id, clip_id: db.entries.get((person_id, clip_id)))
    monkeypatch.setattr(video_library, "describe", lambda lib, person_id, clip_id, summary:
                        db.entries[(person_id, clip_id)].update(summary=summary))
    monkeypatch.setattr(video_library, "mark_memory_kept", lambda lib, person_id, clip_id: None)
    writer = Writer()
    try:
        video_memory.configure(library=db.connect, memory_writer=writer, judge=Judge(), narrator=Narrator(note),
                               owner=OWNER)
        look = {"clip_id": CID, "frames": ["f"], "timeline": "t"}
        video_memory._keep(look, dict(HIS_DM), next(video_memory._seq))
        assert db.entries[(OWNER, CID)]["summary"] == note
        (record,) = writer.records
        assert record["his_own"] is True and record["person_id"] == OWNER
        video_memory._keep(look, dict(GUEST_DM), next(video_memory._seq))
        assert len(writer.records) == 1 and "a place" in caplog.text
    finally:
        video_memory.configure(library=None, memory_writer=None)
        video_memory._applied.clear()


def test_video_note_with_his_place_is_kept_and_a_guests_is_not(caplog):
    from aerys_v2 import video_memory
    note = "Chris is currently at the Springfield Hilton.\nThe clip shows the hotel lobby at night."
    assert video_memory.refusal(note) == "a place"
    assert video_memory.refusal(note, his_own=True) is None
    assert video_memory.refusal("Sam is currently at the Springfield Hilton.\nA lobby.", his_own=True) == "a place"
    video_memory.configure(library=None, memory_writer=None, owner=OWNER)
    try:
        assert video_memory._his_own(HIS_DM)
        assert not video_memory._his_own(GUEST_DM)
        assert not video_memory._his_own(dict(HIS_DM, voice_owner_assumed=True))
    finally:
        video_memory.configure(library=None, memory_writer=None)
    assert not video_memory._his_own(HIS_DM)                # no owner configured: nobody's video is his
