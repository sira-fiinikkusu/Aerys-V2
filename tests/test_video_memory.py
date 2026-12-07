"""#305 (owner 12/07 09:42): what she watched comes back on its own. After a turn with a whole watch kept in her library,
her reply becomes the entry's summary (recall finds the video by what she SAW, not only by what was said in it) and one
memory of hers is written through the remember writer, so per-turn recall can bring it up unprompted."""
import datetime as dt

import httpx
import pytest

from aerys_v2 import video_memory
from aerys_v2.services.location_guard import LOCATION_REFUSAL
from aerys_v2.tools import video as video_mod
from aerys_v2.tools.remember import FACT_LIMIT

from test_video_library import CID, FakeDB, FakeForge, LOOK, _receipt, _tools

PHONE_LINK = "https://cdn.discordapp.com/attachments/1/3/VID_20261206_183012.mp4?ex=6b17&is=6b16&hm=8e9d"
SILENT = {**LOOK, "speech": [], "audio": True, "nearly_silent": True}
REPLY = ("Oh, these look so good! The whole roofline is lit in warm white, and the blue and white Christmas lights on "
         "the hedge make it feel cozy.")
OWNER = {"user_id": "owner-id", "display_name": "Chris", "privacy_context": "private", "platform": "discord",
         "channel_id": "dm-1"}


class Writer:
    def __init__(self, answer="inserted"):
        self.records, self.answer = [], answer

    def __call__(self, record):
        self.records.append(record)
        return self.answer


@pytest.fixture
def silent_watch(monkeypatch):
    monkeypatch.setattr(video_mod, "_caller", lambda: "owner-id")
    db = FakeDB()

    def handler(request):
        if request.url.path.endswith("/look"):
            return httpx.Response(200, json=SILENT)
        return FakeForge.handler(FakeForge(), request)
    watch = video_mod.build_watch_video_tool(base_url="http://forge:8397", token="k", library=db.connect,
                                             client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = watch.invoke({"url": PHONE_LINK})
    return db, _receipt("watch_video", out, {"url": PHONE_LINK})


def _arm(db, writer):
    video_memory.configure(library=db.connect, memory_writer=writer)


@pytest.fixture(autouse=True)
def _disarm():
    yield
    video_memory.configure(library=None, memory_writer=None)


def test_a_silent_phone_clip_is_found_by_her_own_words(silent_watch, monkeypatch):
    db, kept = silent_watch
    _, _, recall = _tools(db, FakeForge())
    monkeypatch.setattr(video_mod, "_caller", lambda: "owner-id")
    assert recall.invoke({"words": "christmas lights"}) == "No video in your library matches those words."
    _arm(db, Writer())
    video_memory.after_turn([kept], REPLY, OWNER, wait=True)
    assert db.entries[("owner-id", CID)]["summary"] == REPLY
    out = recall.invoke({"words": "christmas lights"})
    assert out[0]["text"].startswith("1 video(s) match") and REPLY in out[1]["text"]


def test_one_memory_of_hers_with_the_turns_privacy(silent_watch):
    db, kept = silent_watch
    w = Writer()
    _arm(db, w)
    video_memory.after_turn([kept], REPLY, OWNER, wait=True)
    (r,) = w.records
    assert r["key_label"] == f"aerys.watched.video_{CID}" and r["trust"] == "assistant" and r["origin"] == "video_library"
    assert r["privacy_level"] == "private" and r["person_id"] == "owner-id" and r["owner_asked"] is False
    assert r["fact"].startswith("Aerys watched a 11-second video Chris sent her on Dec 6, 2026") and REPLY in r["fact"]
    assert len(r["fact"]) <= FACT_LIMIT
    again = "Looking again, those are the neighbour's lights across the street, not yours."
    video_memory.after_turn([kept], again, OWNER, wait=True)
    assert len(w.records) == 2 and w.records[1]["key_label"] == r["key_label"] and w.records[1]["supersede_key"] is True
    assert again in w.records[1]["fact"], "a later look corrects her memory"
    assert db.entries[("owner-id", CID)]["summary"] == again, "and her library entry"


def test_a_public_room_keeps_it_public(silent_watch):
    db, kept = silent_watch
    w = Writer()
    _arm(db, w)
    video_memory.after_turn([kept], REPLY, {**OWNER, "privacy_context": "public"}, wait=True)
    assert w.records[0]["privacy_level"] == "public"


def test_only_a_kept_whole_watch_counts(silent_watch):
    db, kept = silent_watch
    w = Writer()
    _arm(db, w)
    zoom = {**kept, "done": frozenset({"read"})}
    other = {"name": "analyze_image", "args": {"url": PHONE_LINK}, "done": frozenset({"read", "record"})}
    assert video_memory.after_turn([zoom, other], REPLY, OWNER, wait=True) is None
    assert w.records == [] and db.entries[("owner-id", CID)]["summary"] == ""
    assert video_memory.after_turn([kept], "   ", OWNER, wait=True) is None


def test_unarmed_does_nothing(silent_watch):
    db, kept = silent_watch
    assert video_memory.after_turn([kept], REPLY, OWNER, wait=True) is None
    assert db.entries[("owner-id", CID)]["summary"] == ""


def test_a_refused_memory_is_reported_and_tried_again_next_time(silent_watch, caplog):
    db, kept = silent_watch
    _arm(db, Writer(LOCATION_REFUSAL))
    video_memory.after_turn([kept], REPLY, OWNER, wait=True)
    assert "location guard" in caplog.text and db.entries[("owner-id", CID)].get("memory_kept_at") is None
    w = Writer()
    _arm(db, w)
    video_memory.after_turn([kept], REPLY, OWNER, wait=True)
    assert len(w.records) == 1 and db.entries[("owner-id", CID)]["memory_kept_at"] == "now"


def test_no_memory_writer_keeps_the_summary_and_says_so(silent_watch, caplog):
    db, kept = silent_watch
    _arm(db, None)
    video_memory.after_turn([kept], REPLY, OWNER, wait=True)
    assert db.entries[("owner-id", CID)]["summary"] == REPLY and "not in memory" in caplog.text


def test_another_persons_watch_of_the_link_is_not_theirs(silent_watch, caplog):
    db, kept = silent_watch
    w = Writer()
    _arm(db, w)
    video_memory.after_turn([kept], REPLY, {**OWNER, "user_id": "friend-id"}, wait=True)
    assert w.records == [] and db.entries[("owner-id", CID)]["summary"] == "" and "no library entry" in caplog.text


def test_her_words_are_never_cut_mid_sentence():
    when = dt.datetime(2026, 12, 6, 23)
    s1 = "The roofline is lit in warm white from end to end."
    long = " ".join([s1] + [f"Sentence number {i} goes on about the hedge and the blue lights for a while." for i in range(12)])
    fact = video_memory.memory_fact(name="Chris", when=when, duration=11.0, reply=long)
    assert len(fact) <= FACT_LIMIT and s1 in fact and fact.count(".") >= 2
    quoted = fact.split(': "', 1)[1].split(' ..."', 1)[0]
    assert long.startswith(quoted) and quoted.endswith("."), "only whole sentences, from the start"
    assert "her full description is in her video library" in fact
    assert video_memory.memory_fact(name="Chris", when=when, duration=11.0, reply="x" * 600) is None
    short = video_memory.memory_fact(name="Chris", when=when, duration=300.0, reply="Nice.")
    assert "5-minute video" in short and short.endswith("(recall_video brings it back, with any stills she kept).")


def test_her_memory_is_labelled_as_her_own_words_in_recall():
    from aerys_v2.services import memory
    row = {"key_label": f"aerys.watched.video_{CID}", "content": "Aerys watched a video",
           "category": ["trust:assistant", "video_library"]}
    assert memory.source_mark(row)[0] == "hers"


def test_a_real_one_loop_turn_hands_its_kept_watch_and_final_reply_over(silent_watch, monkeypatch):
    """Through the one loop itself (the D79 harness): the watch's receipt, with its record half, and her final reply."""
    from langchain_core.messages import AIMessage, ToolMessage
    from test_d79_text_one_loop import Action, run
    _, kept = silent_watch
    seen = []
    monkeypatch.setattr(video_memory, "after_turn", lambda receipts, reply, identity, **kw: seen.append(
        (receipts, reply, identity)))
    call = AIMessage(content="", tool_calls=[{"id": "w1", "name": "watch_video", "args": {"url": PHONE_LINK}}])
    result = ToolMessage(content=kept["result"], tool_call_id="w1", name="watch_video")
    out = run("look at my lights " + PHONE_LINK, action=Action([call, result, AIMessage(content=REPLY)]))
    assert out == REPLY
    (receipts, reply, identity), = seen
    assert reply == REPLY and identity.get("user_id")
    assert [r for r in receipts if r["name"] == "watch_video"][0]["done"] == {"read", "record"}


def test_a_blank_reply_hands_nothing_over(monkeypatch):
    from test_d79_text_one_loop import Action, run
    seen = []
    monkeypatch.setattr(video_memory, "after_turn", lambda *a, **kw: seen.append(a))
    run("hi", action=Action(""))
    assert seen == []


class _Conn:
    def __init__(self, live):
        self.sql, self.live, self.committed, self.rolled = [], live, False, False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params):
        self.sql.append((" ".join(sql.split())[:40], dict(params)))
        rows = [(i,) for i in self.live] if sql.lstrip().startswith("SELECT id, content, event_date") else []

        class R:
            def fetchall(self_inner):
                return rows
        return R()

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled = True


@pytest.fixture
def real_writer(monkeypatch):
    import psycopg

    from aerys_v2 import factory
    from aerys_v2.config import Settings
    from aerys_v2.services import context
    from aerys_v2.workers import extraction
    conns, answers = [], ["inserted"]
    monkeypatch.setattr(context, "embedder_from_settings", lambda s: (lambda text: [0.0] * 1536))
    monkeypatch.setattr(psycopg, "connect", lambda *a, **kw: conns.append(_Conn(["old-1", "old-2"])) or conns[-1])
    monkeypatch.setattr(extraction, "triage_memory", lambda conn, **kw: answers[0])
    w = factory.remember_writer_for(Settings(_env_file=None, anthropic_api_key="x", embeddings_api_key="e",
                                             memories_database_url="postgresql://x@nas/aerys"))
    return w, conns, answers


def _rec(**kw):
    base = {"person_id": "owner-id", "fact": "Aerys watched a video.", "key_label": f"aerys.watched.video_{CID}",
            "privacy_level": "private", "trust": "assistant", "read": [], "origin": "video_library",
            "owner_asked": False, "supersede_key": True, "source_platform": "discord", "channel": "dm-1"}
    return {**base, **kw}


def test_the_writer_retires_this_videos_old_words_in_the_same_write(real_writer):
    w, conns, _ = real_writer
    assert w(_rec()) == "inserted"
    retired = [p["old_id"] for s, p in conns[-1].sql if s.startswith("UPDATE memories SET deleted_at")]
    assert retired == ["old-1", "old-2"] and conns[-1].committed


def test_a_write_that_isnt_kept_rolls_the_retire_back(real_writer):
    w, conns, answers = real_writer
    answers[0] = "skipped"
    assert w(_rec()) == "skipped"
    assert conns[-1].rolled and not conns[-1].committed


@pytest.mark.parametrize("rec", [
    _rec(origin="remember"),                                  # her remember tool can never supersede
    _rec(key_label="aerys.told.lights"),                      # nor any key outside the per-video ones
    _rec(supersede_key=False),
])
def test_nothing_else_can_supersede(real_writer, rec):
    w, conns, _ = real_writer
    w(rec)
    assert not any(s.startswith("UPDATE memories SET deleted_at") for s, _ in conns[-1].sql)
