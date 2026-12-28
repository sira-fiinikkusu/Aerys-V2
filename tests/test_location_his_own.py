"""Item 23 (Chris 12/14: "remove it, this wasnt my call, she is family"). The rule, whole: in Chris's OWN turn
(him, verified, present: tools.remember.is_his_own_turn, built on the door's own verdict hands_gate.asker) a place
may become her memory, and it lands private. In any other turn the old block stands, unchanged. If he tells her
where someone else is, that is his telling, to family, in his own turn: kept like anything else he tells her
(Kael's call, 12/14, for Chris to overrule).

Every place here is invented ("12 Oak Street", 10.000, 20.000, Springfield); so are the names. The remember,
extractor and video tests run the REAL house writer and the REAL triage_memory over a fake connection."""
import json
from contextlib import contextmanager
from datetime import datetime

import pytest

from aerys_v2 import factory
from aerys_v2.config import Settings
from aerys_v2.services.location_guard import (LOCATION_REFUSAL, LOCATION_TURN, has_place, location_memory_blocked,
                                              mark_location_turn, place_observation_blocked)
from aerys_v2.state import HOUSEHOLD_VOICE_ID
from aerys_v2.tools.remember import CURRENT_TURN_TEXT, build_remember_tool, is_his_own_turn
from aerys_v2.wakeups import return_identity, wake_identity
from aerys_v2.workers import extraction as ex

from test_extraction import CHRIS, ROBIN, FakeConn, FakeLlm, lease_conn, row

OWNER = CHRIS
GUEST = ROBIN
HIS_DM = {"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "platform": "discord",
          "channel_kind": "dm", "channel_id": "dm-1"}
SAID = "I was out most of the day"

#: The doors that ARE him (hands_gate.asker: OWNER_TEXT / OWNER_VOICE, or OWNER_ASK on his face).
HIS_TURNS = {
    "discord dm": (HIS_DM, "person:owner"),
    "discord guild": (dict(HIS_DM, privacy_context="public", channel_kind="guild", channel_id="guild-1"),
                      "person:owner"),
    "telegram dm": (dict(HIS_DM, platform="telegram"), "person:owner"),
    "desk": ({"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "surface": "desk"},
             "person:owner"),
    "lens": ({"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "surface": "lens"},
             "glasses:owner"),
    "named voice": ({"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "voice": True,
                     "speaker": {"id": "chris", "confidence": 0.8}}, "person:owner"),
}
#: The turns that carry his id (or not) but are NOT him talking: each must store nothing.
NOT_HIS_TURNS = {
    "untagged voice (/v1/chat/completions)": ({"user_id": OWNER, "display_name": "Chris (Voice)",
                                               "privacy_context": "private", "voice": True}, "person:owner", SAID),
    "scheduled or plain /ask (ASK_ONCE)": ({"user_id": OWNER, "display_name": "Chris (HTTP)",
                                            "privacy_context": "private"}, "http:default", "Write the morning note"),
    "kael thread": ({"user_id": OWNER, "display_name": "Kael", "privacy_context": "private"}, "kael:line", SAID),
    "KAEL thread": ({"user_id": OWNER, "display_name": "Kael", "privacy_context": "private"}, "KAEL:Line", SAID),
    "kael thread on his face": ({"user_id": OWNER, "privacy_context": "private", "surface": "lens"}, "Kael:x", SAID),
    "wake-up": (wake_identity(OWNER), "wake:morning", "Check the porch light"),
    "job return": (return_identity(OWNER), "job:run-1", "Your home body's report"),
    "assumed voice": ({"user_id": OWNER, "privacy_context": "private", "voice": True, "voice_owner_assumed": True,
                       "speaker": {"id": "chris", "confidence": 0.3}}, "person:owner", SAID),
    "unsure voice": ({"user_id": OWNER, "privacy_context": "private", "voice": True,
                      "speaker": {"id": "chris", "confidence": 0.3, "unsure": True}}, "person:owner", SAID),
    "his DM with none of his words": (HIS_DM, "person:owner", ""),
    "a guest nobody linked": (dict(HIS_DM, user_id="discord:42", display_name="Sam"), "person:guest", SAID),
    "a guest's voice": ({"user_id": "voice-guest", "privacy_context": "private", "voice": True,
                         "speaker": {"id": "unknown"}}, "guest:satellite", SAID),
    "a bare /ask with a friend's id": ({"user_id": GUEST, "privacy_context": "private"}, "http:default", SAID),
    "the household voice": ({"user_id": HOUSEHOLD_VOICE_ID, "privacy_context": "private", "voice": True},
                            "guest:satellite", SAID),
    "no identity": ({}, "", SAID),
}

#: Sentences the review used against the old pattern check, both ways. Every one holds a place shape.
PLACES = [
    "Chris is currently in Springfield",
    "Was at 12 Oak Street on Dec 3, 2026",
    "Chris was at coordinates: 10.000, 20.000 on Dec 3, 2026",
    "Was at McDonald's on 12 Oak Street",
    "Dinner was at 12 Oak Street",
    "Chris is at 12 Oak Street with his wife",
    "Sam is staying at the Springfield Hilton",
    "sam is staying at 12 Oak Street",
    "Address for Sam: 12 Oak Street",
    "Sam and Chris were at 10.000, 20.000",
    "His wife is currently in Springfield",
]


@pytest.fixture(autouse=True)
def fresh_marker():
    token = LOCATION_TURN.set(set())
    yield
    LOCATION_TURN.reset(token)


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
def real_writer(monkeypatch):
    """The real remember_writer_for (the house writer) over a fake psycopg connection: (writer, conn)."""
    import psycopg

    import aerys_v2.services.context as context
    conn = _Conn([("RETURNING id", [("new-row",)])])

    @contextmanager
    def connect(*a, **kw):
        yield conn
    monkeypatch.setattr(psycopg, "connect", connect)
    monkeypatch.setattr(context, "embedder_from_settings", lambda _: (lambda text: [0.1, 0.2, 0.3]))
    writer = factory.remember_writer_for(Settings(_env_file=None, anthropic_api_key="synthetic",
                                                  memories_database_url="postgresql://synthetic/synthetic",
                                                  embeddings_api_key="synthetic", owner_person_id=OWNER))
    return writer, conn


def _inserted(conn):
    return [p for s, p in conn.calls if isinstance(s, str) and s.lstrip().upper().startswith("INSERT")]


def _remember(writer, fact, identity, thread, said, owner=OWNER):
    tool = build_remember_tool(writer, owner_person_id=owner)
    token = CURRENT_TURN_TEXT.set(said)
    try:
        return tool.invoke({"fact": fact}, config={"configurable": {"identity": identity, "thread_id": thread}})
    finally:
        CURRENT_TURN_TEXT.reset(token)


# ── the rule, as a table ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", PLACES)
def test_every_place_is_kept_in_his_turn_and_refused_in_any_other(text):
    assert has_place((text,)), "every sentence in the table holds a place"
    assert place_observation_blocked((text,))                    # any other turn: refused
    assert not place_observation_blocked((text,), his_own=True)  # his turn: kept
    assert not location_memory_blocked(text, his_own=True)


@pytest.mark.parametrize("text", PLACES)
def test_every_place_lands_through_the_real_writer_in_his_turn_private(real_writer, text):
    writer, conn = real_writer
    assert _remember(writer, text, *HIS_TURNS["discord dm"], SAID) == f"Kept: {text}"
    (params,) = _inserted(conn)
    assert params["content"] == text and params["person_id"] == OWNER and params["privacy_level"] == "private"


@pytest.mark.parametrize("text", PLACES)
def test_a_friend_with_an_account_tells_her_a_place_and_it_is_theirs_and_private(real_writer, text):
    """Chris 12/28 08:58, on "a place a friend tells her from their own account": "okay yeah thats fine then too"."""
    writer, conn = real_writer
    guild = dict(HIS_DM, user_id=GUEST, privacy_context="public", channel_kind="guild")
    assert _remember(writer, text, guild, "person:guest", SAID) == f"Kept: {text}"
    (params,) = _inserted(conn)
    assert params["person_id"] == GUEST and params["privacy_level"] == "private"


@pytest.mark.parametrize("text", PLACES)
def test_every_place_is_refused_for_a_guest_without_an_id(real_writer, text):
    writer, conn = real_writer
    out = _remember(writer, text, dict(HIS_DM, user_id="discord:42"), "person:guest", SAID)
    assert "othing was kept" in out and _inserted(conn) == []


def test_the_old_default_is_untouched():
    """(b) a turn that is not his: the a2e68ce answers. The marker's place, a shape, and no place at all."""
    mark_location_turn(["Springfield"])
    assert location_memory_blocked("Was in Springfield on Dec 14, 2026")
    assert location_memory_blocked("coordinates: 10.000, 20.000")
    assert not location_memory_blocked("Likes tea")
    assert not location_memory_blocked("Trip to Tampa until Nov 20, 2026")


# ── (B) his own turn: the entry points ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("door", sorted(HIS_TURNS))
def test_his_own_doors_keep_his_place_private(real_writer, door):
    writer, conn = real_writer
    identity, thread = HIS_TURNS[door]
    assert is_his_own_turn(identity, OWNER, thread=thread, said=SAID)
    fact = "Chris is currently in Springfield"
    assert _remember(writer, fact, identity, thread, SAID) == f"Kept: {fact}"
    (params,) = _inserted(conn)
    assert params["privacy_level"] == "private"          # even from his guild channel: a place is never public


@pytest.mark.parametrize("door", sorted(NOT_HIS_TURNS))
def test_turns_that_are_not_him_store_nothing(real_writer, door):
    writer, conn = real_writer
    identity, thread, said = NOT_HIS_TURNS[door]
    assert not is_his_own_turn(identity, OWNER, thread=thread, said=said)
    out = _remember(writer, "Chris is currently in Springfield", identity, thread, said)
    assert out == LOCATION_REFUSAL, out
    assert _inserted(conn) == []


def test_no_owner_configured_stores_nothing(real_writer):
    writer, conn = real_writer
    out = _remember(writer, "Chris is currently in Springfield", *HIS_TURNS["discord dm"], SAID, owner=None)
    assert out == LOCATION_REFUSAL and _inserted(conn) == []


def test_a_sealed_room_keeps_what_he_tells_her_private(real_writer):
    """E(2): a sealed guild room is private by membership, as the extractor's seal_rows says; any fact."""
    writer, conn = real_writer
    sealed = dict(HIS_DM, privacy_context="public", channel_kind="guild", sealed_room="room-1")
    assert _remember(writer, "Likes strong tea", sealed, "person:owner", SAID) == "Kept: Likes strong tea"
    (params,) = _inserted(conn)
    assert params["privacy_level"] == "private"


def test_a_record_without_his_own_keeps_the_old_block_at_the_writer(real_writer):
    """The flag is set by code (the tool, the video worker); a record that doesn't carry it is refused."""
    writer, conn = real_writer
    record = {"person_id": OWNER, "fact": "Chris is currently in Springfield", "key_label": "event.visit",
              "privacy_level": "public", "trust": "owner", "source_platform": "discord", "channel": None}
    assert writer(record) == LOCATION_REFUSAL and _inserted(conn) == []
    assert writer({**record, "his_own": True}) in ("insert", "update", "replace")
    (params,) = _inserted(conn)
    assert params["privacy_level"] == "private"


def test_the_card_precheck_follows_the_same_rule():
    from aerys_v2.tools.remember import refusal_for
    assert refusal_for("Sam is currently in Springfield") == LOCATION_REFUSAL
    assert refusal_for("Sam is currently in Springfield", his_own=True) is None


def test_the_key_labeler_labels_a_place_instead_of_falling_back_to_a_hash():
    reply = json.dumps([{"key_label": "event.visit", "value_text": "Was at 12 Oak Street on Dec 3, 2026"}])
    assert ex.key_label_for("Was at 12 Oak Street on Dec 3, 2026", llm=FakeLlm([reply])) == "event.visit"


# ── triage_memory ───────────────────────────────────────────────────────────────────────────────

def _triage(conn, **kw):
    args = dict(person_id=OWNER, key_label="event.visit", value_text="Was at 12 Oak Street on Dec 3, 2026",
                content="event.visit: Was at 12 Oak Street on Dec 3, 2026", context=None, event_date="Dec 3",
                embedding="[0.1]", source_platform="discord", privacy_level="public",
                created_at="2026-12-03 12:00:00+00")
    args.update(kw)
    return ex.triage_memory(conn, **args)


def test_triage_lands_a_place_only_when_told_it_is_his_and_always_private():
    assert _triage(FakeConn()) == "skipped"
    conn = FakeConn()
    assert _triage(conn, his_own=True) == "insert"
    (params,) = _inserted(conn)
    assert params["privacy_level"] == "private"
    conn = FakeConn()
    assert _triage(conn, his_own=True, value_text="Likes tea", content="event.visit: Likes tea") == "insert"
    assert _inserted(conn)[0]["privacy_level"] == "public"      # no place: the room's level, as before


# ── (C) the extractor ───────────────────────────────────────────────────────────────────────────

def _obs(key, value, quote, privacy="private"):
    return {"key_label": key, "value_text": value, "source_text": quote, "context": "", "event_date": "Dec 3",
            "privacy_level": privacy, "replaces": ""}


def _extract(rows, replies, *, owner=OWNER, v2=True):
    """rows go through the v2_turns source (v2=True) or V1's n8n history (v2=False)."""
    route = ("FROM v2_turns", rows) if v2 else ("FROM n8n_chat_histories", rows)
    prod = FakeConn([("FROM memories m", [])] + ([] if v2 else [route]))
    staging = lease_conn(holder="brain", routes=[route] if v2 else [])
    write = FakeConn([("RETURNING id", [("new",)])])
    summary = ex.run_live_extraction(prod, staging, write, FakeLlm([json.dumps(r) for r in replies]),
                                     lambda t: [0.5], owner_person_id=owner)
    return summary["sources"]["v2_turns" if v2 else "prod_chat"], _inserted(write)


SAID_PLACE = "I was at 12 Oak Street today"
HIS_VISIT = _obs("event.visit", "Was at 12 Oak Street on Dec 3, 2026", SAID_PLACE)


@pytest.mark.parametrize("channel,privacy", [("discord_dm", "private"), ("guild", "public"),
                                             ("telegram_dm", "private"), ("desk", "private")])
def test_the_extractor_keeps_a_place_from_his_own_typing_private(channel, privacy):
    """The observation arrives at the room's level (a guild one says public): only the place makes it private."""
    obs = _obs("event.visit", "Was at 12 Oak Street on Dec 3, 2026", SAID_PLACE, privacy=privacy)
    stats, inserted = _extract([row(OWNER, SAID_PLACE, platform=channel, privacy=privacy, thread="person:owner")],
                               [[obs]])
    assert stats["inserted"] == 1 and stats["rejected"] == {}
    assert "12 Oak Street" in inserted[0]["content"] and inserted[0]["privacy_level"] == "private"


def test_a_guild_fact_without_a_place_shape_keeps_the_rooms_level():
    """Kael's call (b): what he says in a public room without an address, coordinates or a right-now shape is kept
    at that room's level, like anything else he says there."""
    said = "I liked the conference in Springfield"
    obs = _obs("event.conference", "Liked the conference in Springfield", said, privacy="public")
    stats, inserted = _extract([row(OWNER, said, platform="guild", privacy="public", thread="person:owner")],
                               [[obs]])
    assert stats["inserted"] == 1 and inserted[0]["privacy_level"] == "public"


@pytest.mark.parametrize("value,said,level", [
    ("Was at 12 Oak Street on Dec 3, 2026", SAID_PLACE, "private"),
    ("Liked the conference in Springfield", "I liked the conference in Springfield", "public"),
])
def test_shadow_extraction_stages_his_place_private(value, said, level):
    """run_extraction (shadow, v2_memories_staging) forces a place from his own turn private, as triage does."""
    staging = lease_conn(holder="brain", routes=[("FROM v2_turns", [
        row(OWNER, said, platform="guild", privacy="public", thread="person:owner")])])
    prod = FakeConn([("FROM memories m", [])])
    ex.run_extraction(prod, staging, FakeLlm([json.dumps([_obs("event.visit", value, said, privacy="public")])]),
                      lambda t: [0.5], owner_person_id=OWNER)
    (params,) = [p for s, p in staging.calls if "v2_memories_staging" in s]
    assert params["privacy_level"] == level


def test_the_extractor_keeps_where_he_says_someone_else_is():
    said = "Sam is staying at 12 Oak Street this week"
    stats, inserted = _extract([row(OWNER, said, platform="discord_dm", thread="person:owner")],
                               [[_obs("event.visit", "Sam is staying at 12 Oak Street", said)]])
    assert stats["inserted"] == 1 and inserted[0]["privacy_level"] == "private"


@pytest.mark.parametrize("person,channel,thread,owner", [
    (OWNER, "http", "http:default", OWNER),         # a scheduled or plain /ask
    (OWNER, "person", "person:owner", OWNER),       # an /ask on his person thread (the panel, a scheduled turn)
    (GUEST, "http", "http:default", OWNER),
    (OWNER, "discord_dm", "person:owner", None),    # no owner configured: nobody's rows are his
])
def test_the_extractor_refuses_a_place_from_rows_that_are_not_his_typing(person, channel, thread, owner):
    stats, inserted = _extract([row(person, SAID_PLACE, platform=channel, thread=thread)], [[HIS_VISIT]],
                               owner=owner)
    assert inserted == [] and stats["rejected"] == {"location": 1}


@pytest.mark.parametrize("channel,thread", [("kael", "kael:line"), ("discord_dm", "KAEL:line")])
def test_kaels_line_is_not_a_source_at_all(channel, thread):
    """12/24: Kael's words under Chris's id. They aren't even shown as his, so there is no place to refuse."""
    stats, inserted = _extract([row(OWNER, SAID_PLACE, platform=channel, thread=thread)], [[HIS_VISIT]], owner=OWNER)
    assert inserted == [] and stats["inserted"] == 0


def test_v1_history_rows_are_never_his_for_places():
    stats, inserted = _extract([row(OWNER, SAID_PLACE)], [[HIS_VISIT]], v2=False)
    assert inserted == [] and stats["rejected"] == {"location": 1}


@pytest.mark.parametrize("person,channel,thread", [
    (OWNER, "portable", "portable:stick"),          # 12/28: a stick the door trusted (V2_TURNS_SQL leaves the others out)
    (OWNER, "glasses", "person:owner"),             # his glasses, marked his_glasses by the brain
    (GUEST, "discord_dm", "person:guest"), (GUEST, "guild", "person:guest"),
])
def test_the_extractor_keeps_a_place_from_his_stick_his_glasses_and_a_friends_account(person, channel, thread):
    stats, inserted = _extract([row(person, SAID_PLACE, platform=channel, thread=thread)], [[HIS_VISIT]])
    assert inserted[0]["person_id"] == person and inserted[0]["privacy_level"] == "private"


def test_a_place_he_says_aloud_is_kept_and_a_member_speaks_for_herself(monkeypatch):
    """12/24: "remove it ... she is family" (item 23). His named voice, and the household's own turns."""
    from aerys_v2.services import household as hh

    stats, inserted = _extract([row(OWNER, SAID_PLACE, platform="voice", thread="person:owner")], [[HIS_VISIT]], owner=OWNER)
    assert "12 Oak Street" in inserted[0]["content"] and inserted[0]["privacy_level"] == "private"
    monkeypatch.setattr(hh, "_CURRENT", hh.Household(enabled=True, owner_id=OWNER, roster=(OWNER, GUEST)))
    stats, inserted = _extract([row(GUEST, SAID_PLACE, platform="discord_dm", thread="person:guest")], [[HIS_VISIT]], owner=OWNER)
    assert "12 Oak Street" in inserted[0]["content"] and inserted[0]["privacy_level"] == "private"
    from aerys_v2.tools.remember import is_his_own_turn

    typed = {"user_id": GUEST, "platform": "discord", "channel_kind": "dm"}
    assert is_his_own_turn(typed, OWNER) and not is_his_own_turn({**typed, "unattended": True}, OWNER)
    assert not is_his_own_turn({**typed, "platform": "http", "voice": True, "speaker": {"id": "unknown"}}, OWNER, thread="voice:x")
    monkeypatch.setattr(hh, "_CURRENT", hh.Household())
    assert is_his_own_turn(typed, OWNER)            # 12/28: a friend's own account counts, member or not


def test_his_typing_and_a_plain_ask_in_one_pass_are_extracted_apart():
    """His other rows never cost his typed rows their place: the two are separate groups."""
    voice_said = "I am at 10 Elm Road now"
    rows = [row(OWNER, SAID_PLACE, id="1", platform="discord_dm", thread="person:owner"),
            row(OWNER, voice_said, id="2", platform="http", thread="http:default")]
    stats, inserted = _extract(rows, [[HIS_VISIT], [_obs("event.visit", "Was at 10 Elm Road", voice_said)]])
    assert stats["groups"] == 2 and stats["inserted"] == 1 and stats["rejected"] == {"location": 1}
    assert "12 Oak Street" in inserted[0]["content"]


def test_a_friends_own_rows_are_read_apart_from_a_plain_ask_under_their_id():
    rows = [dict(zip(ex.SOURCE_COLUMNS, row(GUEST, f"line {i}", id=str(i), platform=p, thread="person:guest")))
            for i, p in enumerate(("discord_dm", "voice", "http"))]
    assert [len(g["messages"]) for g in ex.group_by_person(rows, owner_person_id=OWNER)] == [2, 1]
    assert len(ex.group_by_person(rows)) == 1


def test_the_extractor_keeps_an_address_she_found_private_and_never_where_he_is():
    """12/28 (Chris, "loosen"): a shop she found for him, a month later. Where he is stays out."""
    reply = "There's a pharmacy at 12 Oak Street."
    stats, inserted = _extract(
        [row(OWNER, "I need a pharmacy", platform="discord_dm", thread="person:owner", reply=reply)],
        [[_obs("aerys.told.pharmacy", "Aerys told him a pharmacy is at 12 Oak Street", reply)]])
    assert inserted[0]["privacy_level"] == "private" and "12 Oak Street" in inserted[0]["content"]
    reply = "You're currently at 12 Oak Street."
    stats, inserted = _extract(
        [row(OWNER, "I need a pharmacy", platform="discord_dm", thread="person:owner", reply=reply)],
        [[_obs("aerys.told.where", "Aerys told him he is currently at the Oak Hotel", reply)]])
    assert inserted == [] and stats["rejected"] == {"location": 1}


@pytest.mark.parametrize("owner,warned", [(None, True), (OWNER, False)])
def test_the_worker_says_once_when_no_owner_is_configured(monkeypatch, caplog, owner, warned):
    import argparse

    from aerys_v2.workers import __main__ as worker
    monkeypatch.setattr(worker, "run_boot_assertions", lambda s: None)
    monkeypatch.setattr(worker, "_run_once", lambda s, live=False: {"sources": {}})
    settings = Settings(_env_file=None, anthropic_api_key="synthetic", embeddings_api_key="synthetic",
                        memories_database_url="postgresql://synthetic/a", database_url="postgresql://synthetic/b",
                        owner_person_id=owner)
    caplog.set_level("WARNING")
    assert worker._extraction_main(settings, argparse.Namespace(once=True, live=False)) == 0
    assert ("no owner configured" in caplog.text) is warned


def test_kaels_line_is_kept_whatever_it_looks_like():
    """12/24: "in your Google Drive" and "currently in Stage" looked like places, and the talk was dropped without a word.
    The row is private, and both speakers are family (item 23: "remove it, this wasnt my call, she is family")."""
    from unittest.mock import MagicMock

    from aerys_v2.services.a2a_memory import a2a_memory_writer_for
    cfg = Settings(_env_file=None, anthropic_api_key="synthetic", embeddings_api_key="synthetic",
                   memories_database_url="postgresql://synthetic/a", owner_person_id=OWNER)
    for text in ("I put 2 files in your Google Drive", "It's currently in Stage, not live yet", "The build finished and it went well"):
        connect = MagicMock()
        a2a_memory_writer_for(cfg, embed=lambda t: [0.1], connect=connect, synchronous=True)(
            "kael:line", text, "Noted, I will remember that for later today.")
        connect.assert_called_once()


def test_the_worker_passes_the_owner_to_the_extractor(monkeypatch):
    """Runs _run_once with the connections and models faked, and reads what the extraction pass was given."""
    import psycopg

    from aerys_v2.workers import __main__ as worker
    seen = {}

    @contextmanager
    def connect(*a, **kw):
        yield FakeConn()
    monkeypatch.setattr(psycopg, "connect", connect)
    monkeypatch.setattr(worker, "extraction_llm", lambda s: None)
    monkeypatch.setattr(worker, "openrouter_embedder", lambda key: None)
    monkeypatch.setattr(worker, "stated_check", lambda s: None)
    for name in ("run_live_extraction", "run_extraction"):
        monkeypatch.setattr(worker, name, lambda *a, _n=name, **kw: seen.setdefault(_n, kw) and {"sources": {}})
    settings = Settings(_env_file=None, anthropic_api_key="synthetic", embeddings_api_key="synthetic",
                        memories_database_url="postgresql://synthetic/a", database_url="postgresql://synthetic/b",
                        owner_person_id=OWNER)
    for live in (True, False):
        try:
            worker._run_once(settings, live=live)
        except Exception:  # noqa: BLE001 -- what runs after the pass is not what this test reads
            pass
    assert seen["run_live_extraction"]["owner_person_id"] == OWNER
    assert seen["run_extraction"]["owner_person_id"] == OWNER


# ── (E, F) /aerys-tell and /aerys-correct ──────────────────────────────────────────────────────

def test_tell_keeps_a_place_private_whoever_types_it():
    from test_discord_commands import FakeConn as SlashConn
    from aerys_v2.transports.discord_commands import tell
    conn = SlashConn()
    assert tell(conn, OWNER, "Was at 12 Oak Street today", lambda t: [0.1], "public", owner=True) != LOCATION_REFUSAL
    assert conn.writes()[0][1]["privacy_level"] == "private"
    conn = SlashConn()
    assert tell(conn, GUEST, "Sam lives at 12 Oak Street", lambda t: [0.1], "public") != LOCATION_REFUSAL
    assert conn.writes()[0][1]["privacy_level"] == "private"     # 12/28: a friend's own account, their own telling
    conn = SlashConn()
    assert tell(conn, GUEST, "Likes tea", lambda t: [0.1], "public") != LOCATION_REFUSAL
    assert conn.writes()[0][1]["privacy_level"] == "public"


def test_correct_onto_a_public_row_lands_private_when_it_holds_a_place():
    from test_discord_commands import CREATED, FakeConn as SlashConn
    from aerys_v2.transports.discord_commands import correct
    old = ("mem-1", "likes tea", "basic.note", "chat", "public", CREATED)

    def replaced(conn):
        (params,) = [p for s, p in conn.writes() if p and "old_id" in p]
        return params
    conn = SlashConn([("ILIKE", [old])])
    assert "12 Oak Street" in correct(conn, OWNER, "tea", "Was at 12 Oak Street today", lambda t: [0.1], owner=True)
    assert replaced(conn)["privacy_level"] == "private"
    conn = SlashConn([("ILIKE", [old])])
    assert "12 Oak Street" in correct(conn, GUEST, "tea", "Sam lives at 12 Oak Street", lambda t: [0.1])
    assert replaced(conn)["privacy_level"] == "private"
    conn = SlashConn([("ILIKE", [old])])
    correct(conn, OWNER, "tea", "likes green tea", lambda t: [0.1], owner=True)
    assert replaced(conn)["privacy_level"] == "public"      # no place: the old row's level, as before


# ── (D) her memory of a video he sent, through the REAL writer and triage ───────────────────────

@pytest.fixture
def video(monkeypatch, real_writer):
    from aerys_v2 import video_library, video_memory
    from test_video_library import FakeDB
    from test_video_memory import CID, Judge, Narrator
    writer, conn = real_writer
    db = FakeDB()
    note = "Chris is currently at the Springfield Hilton.\nThe clip shows the hotel lobby at night."
    for who in (OWNER, GUEST):
        db.entries[(who, CID)] = {"summary": "", "first_seen": datetime(2026, 12, 3), "duration": 20.0}
    monkeypatch.setattr(video_library, "entry_for",
                        lambda lib, person_id, clip_id: db.entries.get((person_id, clip_id)))
    monkeypatch.setattr(video_library, "describe", lambda lib, person_id, clip_id, summary:
                        db.entries[(person_id, clip_id)].update(summary=summary))
    monkeypatch.setattr(video_library, "mark_memory_kept", lambda lib, person_id, clip_id: None)
    video_memory.configure(library=db.connect, memory_writer=writer, judge=Judge(), narrator=Narrator(note),
                           owner=OWNER)

    def watch(identity, thread, said, note=None):
        if note is not None:
            video_memory._state["narrator"] = Narrator(note)
        video_memory.after_watch(clip_id=CID, frames=["f"], timeline="t", identity=identity, thread=thread,
                                 said=said, wait=True)
        return db.entries[(str(identity.get("user_id")), CID)]["summary"]
    yield watch, conn
    video_memory.configure(library=None, memory_writer=None)
    video_memory._applied.clear()


def test_his_video_place_lands_through_the_real_writer_private(video):
    watch, conn = video
    assert watch(HIS_DM, "person:owner", "look at this").startswith("Chris is currently at")
    (params,) = _inserted(conn)
    assert "Springfield Hilton" in params["content"] and params["privacy_level"] == "private"
    assert params["key_label"].startswith("aerys.watched.video_")


PLAIN = "A house at night with lights on the hedge.\nThe clip shows blue lights on the hedge."
GUILD = dict(HIS_DM, privacy_context="public", channel_kind="guild", channel_id="guild-1")


@pytest.mark.parametrize("identity,note,level", [
    (GUILD, None, "private"),                                   # his guild channel, a place: forced private
    (GUILD, PLAIN, "public"),                                   # his guild channel, no place: the room's level
    (dict(GUILD, sealed_room="room-1"), PLAIN, "private"),      # a sealed room: private by membership
])
def test_his_video_memory_level_follows_the_room_and_the_place(video, identity, note, level):
    watch, conn = video
    assert watch(identity, "person:owner", "look at this", note=note)
    (params,) = _inserted(conn)
    assert params["privacy_level"] == level


@pytest.mark.parametrize("identity,thread,said", [
    (dict(HIS_DM, user_id=GUEST, display_name="Sam"), "person:guest", "look at this"),   # a guest's video
    (HIS_DM, "kael:line", "look at this"),                                                # Kael's line
    (HIS_DM, "person:owner", ""),                                                         # none of his words
    (wake_identity(OWNER), "wake:x", "watch this"),
])
def test_a_video_place_from_a_turn_that_is_not_his_is_never_stored(video, caplog, identity, thread, said):
    watch, conn = video
    assert watch(identity, thread, said) == ""
    assert _inserted(conn) == [] and "a place" in caplog.text


def test_video_refusal_follows_the_rule():
    from aerys_v2 import video_memory
    note = "Sam is currently at the Springfield Hilton.\nThe clip shows the hotel lobby."
    assert video_memory.refusal(note) == "a place"
    assert video_memory.refusal(note, his_own=True) is None
