"""#305 (owner 12/07 09:42 + 09:59; Codex vmem r1): what she watched comes back on its own, through a judge.

After a turn with a whole watch kept in her library: her reply is refused outright if it holds a secret, a place (the
turn's own location context, carried into the worker) or an "I can't" claim; otherwise Jev, shown the frames and the
timeline, judges whether it describes the video and is accurate (and, on a later look, more accurate and at least as
detailed than her earlier words). Only a clear yes writes the library summary and her one memory of the video."""
import base64
import datetime as dt

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from aerys_v2 import video_judge, video_memory
from aerys_v2.services.location_guard import LOCATION_REFUSAL, LOCATION_TURN, mark_location_turn
from aerys_v2.tools import video as video_mod
from aerys_v2.tools.remember import FACT_LIMIT

from test_video_library import CID, FakeDB, FakeForge, LOOK

PHONE_LINK = "https://cdn.discordapp.com/attachments/1/3/VID_20261206_183012.mp4?ex=6b17&is=6b16&hm=8e9d"


def _jpeg(w=512, h=288):
    """A minimal JPEG header with a real frame size (enough for jpeg_size; Jev is faked here)."""
    sof = b"\xff\xc0\x00\x11\x08" + h.to_bytes(2, "big") + w.to_bytes(2, "big") + b"\x03" + b"\x00" * 9
    return base64.b64encode(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + sof
                            + b"\xff\xd9").decode()


FRAME = _jpeg()
SILENT = {**LOOK, "speech": [], "audio": True, "nearly_silent": True,
          "frames": [{"t": 0.1 * i, "at": f"0:0{i}", "jpeg": FRAME} for i in range(9)]}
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


class Judge:
    """A fake judge: answers keep/not from `keep`; None = unavailable. Records what it was shown."""

    def __init__(self, keep=True):
        self.keep, self.calls = keep, []

    def __call__(self, frames, timeline, description, earlier=None):
        self.calls.append({"frames": frames, "timeline": timeline, "description": description, "earlier": earlier})
        if self.keep is None:
            return None
        return video_judge.Verdict(keep=self.keep, scores={"describes": 0.9 if self.keep else 0.1})


@pytest.fixture
def watched(monkeypatch):
    """A silent phone clip watched whole; returns (db, the turn's messages)."""
    monkeypatch.setattr(video_mod, "_caller", lambda: "owner-id")
    db = FakeDB()

    def handler(request):
        if request.url.path.endswith("/look"):
            return httpx.Response(200, json=SILENT)
        return FakeForge.handler(FakeForge(), request)
    watch = video_mod.build_watch_video_tool(base_url="http://forge:8397", token="k", library=db.connect,
                                             client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = watch.invoke({"url": PHONE_LINK})
    msgs = [AIMessage(content="", tool_calls=[{"id": "w1", "name": "watch_video", "args": {"url": PHONE_LINK}}]),
            ToolMessage(content=out, tool_call_id="w1", name="watch_video")]
    return db, msgs


def _arm(db, writer=None, judge=None):
    video_memory.configure(library=db.connect, memory_writer=writer, judge=judge)


@pytest.fixture(autouse=True)
def _disarm():
    yield
    video_memory.configure(library=None, memory_writer=None, judge=None)
    video_memory._applied.clear()


def _entry(db):
    return db.entries[("owner-id", CID)]


def test_a_silent_phone_clip_is_found_by_her_judged_words(watched, monkeypatch):
    db, msgs = watched
    from test_video_library import _tools
    _, _, recall = _tools(db, FakeForge())
    assert recall.invoke({"words": "christmas lights"}) == "No video in your library matches those words."
    j = Judge()
    _arm(db, Writer(), j)
    video_memory.after_turn(msgs, REPLY, OWNER, wait=True)
    assert _entry(db)["summary"] == REPLY
    assert recall.invoke({"words": "christmas lights"})[0]["text"].startswith("1 video(s) match")
    (call,) = j.calls
    assert call["frames"] == [FRAME] * 9 and call["description"] == REPLY and call["earlier"] is None
    assert "nearly silent" in call["timeline"]


def test_one_memory_of_hers_with_the_turns_privacy(watched):
    db, msgs = watched
    w = Writer()
    _arm(db, w, Judge())
    video_memory.after_turn(msgs, REPLY, OWNER, wait=True)
    (r,) = w.records
    assert r["key_label"] == f"aerys.watched.video_{CID}" and r["trust"] == "assistant" and r["origin"] == "video_library"
    assert r["privacy_level"] == "private" and r["supersede_key"] is True and r["owner_asked"] is False
    assert r["fact"].startswith("Aerys watched a 11-second video Chris sent her on Dec 6, 2026") and REPLY in r["fact"]
    assert len(r["fact"]) <= FACT_LIMIT and _entry(db)["memory_kept_at"] == "now"
    video_memory.after_turn(msgs, REPLY, {**OWNER, "privacy_context": "public"}, wait=True)
    assert w.records[-1]["privacy_level"] == "public"


@pytest.mark.parametrize("keep", [False, None])
def test_a_take_the_judge_doesnt_back_stores_nothing(watched, keep):
    db, msgs = watched
    w = Writer()
    _arm(db, w, Judge(keep))
    video_memory.after_turn(msgs, "Oh nice!", OWNER, wait=True)
    assert w.records == [] and _entry(db)["summary"] == "" and _entry(db).get("memory_kept_at") is None


def test_a_later_look_replaces_her_words_only_on_the_judges_yes(watched):
    db, msgs = watched
    w = Writer()
    _arm(db, w, Judge())
    video_memory.after_turn(msgs, REPLY, OWNER, wait=True)
    j = Judge(False)
    _arm(db, w, j)
    video_memory.after_turn(msgs, "Yep, same video!", OWNER, wait=True)
    assert j.calls[0]["earlier"] == REPLY, "the judge compares against what she said before"
    assert _entry(db)["summary"] == REPLY and len(w.records) == 1, "a weaker take changes nothing"
    better = "Looking again, those are the neighbour's lights across the street: warm white roofline, blue hedge."
    _arm(db, w, Judge(True))
    video_memory.after_turn(msgs, better, OWNER, wait=True)
    assert _entry(db)["summary"] == better and len(w.records) == 2 and better in w.records[1]["fact"]


@pytest.mark.parametrize("reply,why", [
    ("The code on the sign says 4417-2290-1183-5521, cute lights.", "secret"),
    ("I can't see the frames of this video, sorry.", "I3"),
])
def test_a_refused_reply_stores_nothing_anywhere(watched, caplog, reply, why):
    db, msgs = watched
    j, w = Judge(), Writer()
    _arm(db, w, j)
    video_memory.after_turn(msgs, reply, OWNER, wait=True)
    assert j.calls == [] and w.records == [] and _entry(db)["summary"] == ""
    assert "not stored" in caplog.text and reply not in caplog.text, "logged without her words"


def test_the_turns_place_guard_reaches_the_worker(watched, caplog):
    db, msgs = watched
    j, w = Judge(), Writer()
    _arm(db, w, j)
    token = LOCATION_TURN.set(set())
    try:
        mark_location_turn(["Elm Hollow"])
        video_memory.after_turn(msgs, "Lovely lights over at Elm Hollow tonight.", OWNER, wait=True)
    finally:
        LOCATION_TURN.reset(token)
    assert j.calls == [] and _entry(db)["summary"] == "" and "a place" in caplog.text


def test_an_older_look_never_overwrites_a_newer_one(watched):
    db, msgs = watched
    w = Writer()
    _arm(db, w, Judge())
    looks = video_memory.looks_in(msgs)
    video_memory._keep(looks, "Newer: the hedge lights are blue.", OWNER, 5)
    video_memory._keep(looks, "Older: the hedge lights are green.", OWNER, 4)
    assert _entry(db)["summary"].startswith("Newer") and len(w.records) == 1


def test_only_a_kept_whole_watch_counts(watched):
    db, msgs = watched
    _arm(db, Writer(), Judge())
    zoom_out = [{"type": "text", "text": "a zoom with no kept line"}]
    zoom = [msgs[0], ToolMessage(content=zoom_out, tool_call_id="w1", name="watch_video")]
    assert video_memory.after_turn(zoom, REPLY, OWNER, wait=True) is None
    assert video_memory.after_turn(msgs, "   ", OWNER, wait=True) is None
    video_memory.configure(library=None, memory_writer=None, judge=None)
    assert video_memory.after_turn(msgs, REPLY, OWNER, wait=True) is None


def test_no_judge_keeps_nothing_and_says_so(watched, caplog):
    db, msgs = watched
    _arm(db, Writer(), None)
    video_memory.after_turn(msgs, REPLY, OWNER, wait=True)
    assert _entry(db)["summary"] == "" and "no judge armed" in caplog.text


def test_a_refused_memory_is_reported_and_retried_next_time(watched, caplog):
    db, msgs = watched
    _arm(db, Writer(LOCATION_REFUSAL), Judge())
    video_memory.after_turn(msgs, REPLY, OWNER, wait=True)
    assert "location guard" in caplog.text and _entry(db).get("memory_kept_at") is None


def test_another_persons_turn_finds_no_entry(watched, caplog):
    db, msgs = watched
    w = Writer()
    _arm(db, w, Judge())
    video_memory.after_turn(msgs, REPLY, {**OWNER, "user_id": "friend-id"}, wait=True)
    assert w.records == [] and _entry(db)["summary"] == "" and "no library entry" in caplog.text


def test_her_words_are_never_cut_mid_sentence_nor_at_an_abbreviation():
    when = dt.datetime(2026, 12, 6, 23)
    s1 = "That is Dr. Lee's house on the corner, lit in warm white from end to end."
    long = " ".join([s1] + [f"Sentence number {i} goes on about the hedge and the blue lights for a while." for i in range(12)])
    fact = video_memory.memory_fact(name="Chris", when=when, duration=11.0, reply=long)
    quoted = fact.split(': "', 1)[1].split(' ..."', 1)[0]
    assert len(fact) <= FACT_LIMIT and quoted.startswith(s1) and long.startswith(quoted) and quoted.endswith(".")
    assert video_memory._sentences("Hi Dr. Lee. The U.S. flag is up. Done.") == ["Hi Dr. Lee.", "The U.S. flag is up.",
                                                                               "Done."]
    assert video_memory.memory_fact(name="Chris", when=when, duration=11.0, reply="x" * 600) is None
    short = video_memory.memory_fact(name="Chris", when=when, duration=300.0, reply="Nice.")
    assert "5-minute video" in short


def test_her_memory_is_labelled_as_her_own_words_in_recall():
    from aerys_v2.services import memory
    row = {"key_label": f"aerys.watched.video_{CID}", "category": ["trust:assistant", "video_library"]}
    assert memory.source_mark(row)[0] == "hers"


def test_a_real_one_loop_turn_hands_its_messages_and_final_reply_over(watched, monkeypatch):
    from test_d79_text_one_loop import Action, run
    _, msgs = watched
    seen = []
    monkeypatch.setattr(video_memory, "after_turn", lambda messages, reply, identity, **kw: seen.append(
        (messages, reply, identity)))
    out = run("look at my lights " + PHONE_LINK, action=Action([*msgs, AIMessage(content=REPLY)]))
    assert out == REPLY
    (messages, reply, identity), = seen
    assert reply == REPLY and identity.get("user_id")
    (look,) = video_memory.looks_in(messages)
    assert look["url"] == PHONE_LINK and len(look["frames"]) == 9 and look["clip_id"] == CID


def test_a_blank_reply_hands_nothing_over(monkeypatch):
    from test_d79_text_one_loop import Action, run
    seen = []
    monkeypatch.setattr(video_memory, "after_turn", lambda *a, **kw: seen.append(a))
    run("hi", action=Action(""))
    assert seen == []


# ---- the judge itself --------------------------------------------------------------------------------------------

class Answers:
    def __init__(self, scores):
        self.answers = {q: type("A", (), {"noul": v})() for q, v in scores.items()}


class Client:
    def __init__(self, scores=None, boom=False):
        self.scores, self.boom, self.calls = scores or {}, boom, []

    def system_one(self, **kw):
        self.calls.append(kw)
        if self.boom:
            raise TimeoutError("slow")
        return Answers({q: self.scores.get(q, 0.9) for q in kw["questions"]})


def test_the_judge_sends_the_frames_as_pictures_and_asks_the_later_questions_only_with_earlier_words():
    c = Client()
    v = video_judge.VideoJudge(c)([FRAME] * 9, "timeline", REPLY)
    call = c.calls[0]
    assert v.keep and set(call["questions"]) == {"describes", "accurate"}
    assert call["extra_headers"] == {"TypeSafe-Danger-Zone-Images": "true"}
    assert len(call["extra_body"]["assets"]) == video_judge.MAX_FRAMES and call["state"]["frame_1"] == "frame-1"
    video_judge.VideoJudge(c)([FRAME], "timeline", REPLY, earlier="before")
    assert set(c.calls[1]["questions"]) == {"describes", "accurate", "more_accurate", "as_detailed"}


@pytest.mark.parametrize("scores,keep", [({"describes": 0.9}, True), ({"describes": 0.5}, False),
                                         ({"accurate": 0.2}, False)])
def test_the_judge_keeps_only_on_every_yes(scores, keep):
    assert video_judge.VideoJudge(Client(scores))([FRAME], "t", REPLY).keep is keep


@pytest.mark.parametrize("client", [Client(boom=True), Client({"describes": 1.7}), Client({"accurate": True})])
def test_an_unavailable_or_bad_judge_is_none(client):
    assert video_judge.VideoJudge(client)([FRAME], "t", REPLY) is None


def test_no_frames_no_judgement():
    assert video_judge.VideoJudge(Client())([], "t", REPLY) is None


def test_frames_outside_typesafes_limits_are_left_out_never_resized():
    assert video_judge.jpeg_size(base64.b64decode(_jpeg(512, 288))) == (512, 288)
    assert video_judge.fit_frame(_jpeg(512, 288)) == _jpeg(512, 288) and video_judge.fit_frame(_jpeg(288, 512))
    assert video_judge.fit_frame(_jpeg(512, 219)) is None and video_judge.fit_frame(_jpeg(2000, 1200)) is None
    assert video_judge.fit_frame("not base64!") == video_judge.MALFORMED
    assert video_judge.fit_frame(base64.b64encode(b"png").decode()) == video_judge.MALFORMED
    assert video_judge.spread(list(range(20))) == [0, 4, 8, 11, 15, 19]
    c = Client()
    assert video_judge.VideoJudge(c)([_jpeg(512, 219)], "t", REPLY) is None and c.calls == [], "no picture, no judge"


def test_a_real_forge_frame_is_read_correctly():
    """The forge's frames are real JPEGs from ffmpeg; the reader must find their size (a progressive one too)."""
    import pathlib
    import subprocess
    import tempfile
    try:
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d) / "f.jpg"
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=512x288",
                            "-frames:v", "1", str(out)], check=True, timeout=30)
            assert video_judge.jpeg_size(out.read_bytes()) == (512, 288)
    except FileNotFoundError:
        pytest.skip("no ffmpeg here")


# ---- the writer's supersede --------------------------------------------------------------------------------------

class _Conn:
    def __init__(self, foreign=()):
        self.sql, self.committed, self.rolled, self.foreign = [], False, False, list(foreign)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params):
        self.sql.append((" ".join(sql.split()), dict(params)))
        flat = " ".join(sql.split())
        if "NOT ('video_library'" in flat:
            rows = [(f,) for f in self.foreign]
        elif "FROM memories" in flat and "video_library" in flat:
            rows = [("old-video-1",)]
        else:
            rows = []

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
    conns, answers, foreign = [], ["inserted"], []
    monkeypatch.setattr(context, "embedder_from_settings", lambda s: (lambda text: [0.0] * 1536))
    monkeypatch.setattr(psycopg, "connect", lambda *a, **kw: conns.append(_Conn(foreign)) or conns[-1])
    monkeypatch.setattr(extraction, "triage_memory", lambda conn, **kw: answers[0])
    w = factory.remember_writer_for(Settings(_env_file=None, anthropic_api_key="x", embeddings_api_key="e",
                                             memories_database_url="postgresql://x@nas/aerys"))
    w.foreign = foreign
    return w, conns, answers


def _rec(**kw):
    base = {"person_id": "owner-id", "fact": "Aerys watched a video.", "key_label": f"aerys.watched.video_{CID}",
            "privacy_level": "private", "trust": "assistant", "read": [], "origin": "video_library",
            "owner_asked": False, "supersede_key": True, "source_platform": "discord", "channel": "dm-1"}
    return {**base, **kw}


def test_the_writer_locks_then_retires_only_its_own_origins_rows(real_writer):
    from aerys_v2.factory import SUPERSEDE_SELECT_SQL
    w, conns, _ = real_writer
    assert w(_rec()) == "inserted"
    sql = [s for s, _ in conns[-1].sql]
    assert sql[0].startswith("SELECT pg_advisory_xact_lock"), "serialized per person and key, first"
    assert " ".join(SUPERSEDE_SELECT_SQL.split()) in sql and "'video_library' = ANY" in SUPERSEDE_SELECT_SQL
    retired = [p["old_id"] for s, p in conns[-1].sql if s.startswith("UPDATE memories SET deleted_at")]
    assert retired == ["old-video-1"] and conns[-1].committed


def test_a_write_that_isnt_kept_rolls_the_retire_back(real_writer):
    w, conns, answers = real_writer
    answers[0] = "skipped"
    assert w(_rec()) == "skipped" and conns[-1].rolled and not conns[-1].committed


@pytest.mark.parametrize("rec", [_rec(origin="remember"), _rec(key_label="aerys.told.lights"), _rec(supersede_key=False)])
def test_nothing_else_can_supersede(real_writer, rec):
    w, conns, _ = real_writer
    w(rec)
    assert not any(s.startswith(("UPDATE memories SET deleted_at", "SELECT pg_advisory")) for s, _ in conns[-1].sql)


def test_a_key_another_writer_holds_is_never_touched(real_writer, monkeypatch):
    """Codex vmem r2 #2: triage's own dedup would update a remember-tool row under the key; write nothing instead."""
    from aerys_v2.workers import extraction
    w, conns, _ = real_writer
    w.foreign.append("remember-row-7")
    called = []
    monkeypatch.setattr(extraction, "triage_memory", lambda conn, **kw: called.append(1) or "updated")
    assert w(_rec()) == "skipped" and called == []
    sql = [s for s, _ in conns[-1].sql]
    assert not any(s.startswith("UPDATE memories SET deleted_at") for s in sql) and conns[-1].rolled


def test_an_unavailable_judge_is_tried_again_and_a_no_is_not(watched, monkeypatch, caplog):
    db, msgs = watched
    monkeypatch.setattr(video_memory, "RETRY_AFTER_S", (0.05, 0.05))

    class Flaky(Judge):
        def __call__(self, *a, **kw):
            self.keep = None if len(self.calls) == 0 else True
            return super().__call__(*a, **kw)
    j = Flaky()
    _arm(db, Writer(), j)
    video_memory.after_turn(msgs, REPLY, OWNER, wait=True)
    import time
    for _ in range(100):
        if _entry(db)["summary"]:
            break
        time.sleep(0.02)
    assert len(j.calls) == 2 and _entry(db)["summary"] == REPLY and "trying again" in caplog.text
    no = Judge(False)
    _arm(db, Writer(), no)
    video_memory.after_turn(msgs, "Oh nice!", OWNER, wait=True)
    time.sleep(0.2)
    assert len(no.calls) == 1 and "NOT KEPT" in caplog.text


def test_an_always_unavailable_judge_gives_up_loudly(watched, monkeypatch, caplog):
    db, msgs = watched
    monkeypatch.setattr(video_memory, "RETRY_AFTER_S", (0.02,))
    j = Judge(None)
    _arm(db, Writer(), j)
    video_memory.after_turn(msgs, REPLY, OWNER, wait=True)
    import time
    for _ in range(100):
        if "unavailable 2 times" in caplog.text:
            break
        time.sleep(0.02)
    assert len(j.calls) == 2 and "NOT KEPT" in caplog.text and _entry(db)["summary"] == ""


def test_the_judge_never_approves_words_it_didnt_see(caplog):
    c = Client()
    long = "The hedge lights are blue. " * 300
    assert video_judge.VideoJudge(c)([FRAME], "t", long) is None and c.calls == []
    assert video_judge.VideoJudge(c)([FRAME], "t", REPLY, earlier=long) is None and c.calls == []
    assert video_judge.VideoJudge(c)([FRAME], "x" * 12001, REPLY) is None and "Jev is shown whole" in caplog.text
    video_judge.VideoJudge(c)([FRAME], "t", REPLY, earlier="before")
    assert c.calls[0]["state"]["description"] == REPLY and c.calls[0]["state"]["earlier"] == "before"


def test_a_malformed_frame_stops_the_judgement(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="aerys_v2.video_judge")
    c = Client()
    bad = base64.b64encode(b"not a jpeg at all").decode()
    assert video_judge.VideoJudge(c)([FRAME, bad], "t", REPLY) is None and c.calls == []
    assert "aren't readable JPEGs" in caplog.text
    assert video_judge.VideoJudge(c)([FRAME, _jpeg(512, 219)], "t", REPLY).keep and "left out" in caplog.text


def test_the_clip_comes_from_the_kept_line_not_the_link(watched):
    db, msgs = watched
    other = "fedcba9876543210"
    tool = msgs[1]
    content = list(tool.content)
    content[0] = {**content[0], "text": content[0]["text"].replace(CID, other)}
    swapped = [msgs[0], ToolMessage(content=content, tool_call_id="w1", name="watch_video")]
    (look,) = video_memory.looks_in(swapped)
    assert look["clip_id"] == other
    w = Writer()
    _arm(db, w, Judge())
    video_memory._keep([look], REPLY, OWNER, 99)
    assert w.records == [] and _entry(db)["summary"] == "", "no entry for that clip: nothing written to another one"


class _Unreachable:
    """A connection that fails the test if triage ever gets far enough to use it."""

    def execute(self, *a, **kw):
        raise AssertionError("triage reached the database")


@pytest.mark.parametrize("category", [None, ["trust:assistant", "remember"], ["source:portable"],
                                      ["trust:owner", "remember", "from:video_library_lookalike"]])
@pytest.mark.parametrize("key", [f"aerys.watched.video_{CID}", f"AERYS.Watched.Video_{CID}", "aerys.watched.video_x"])
def test_no_other_writer_can_file_a_row_under_a_video_key(category, key, monkeypatch):
    """Codex vmem r3 #1: the namespace is the library's alone, in the memory service itself, so no ordinary write can
    land under a video key between the supersede's check and its write (no race left to win)."""
    from aerys_v2.workers import extraction
    monkeypatch.setattr(extraction, "memory_secret_kind", lambda *a, **kw: None)
    out = extraction.triage_memory(_Unreachable(), person_id="00000000-0000-0000-0000-000000000001", key_label=key,
                                   value_text="Aerys watched a video", content="Aerys watched a video", context=None,
                                   event_date=None, embedding="[0]", source_platform="discord",
                                   privacy_level="private", created_at="2026-12-07T10:00:00Z", category=category)
    assert out == "skipped"


def test_the_library_itself_passes_the_reservation(monkeypatch):
    from aerys_v2.workers import extraction
    monkeypatch.setattr(extraction, "memory_secret_kind", lambda *a, **kw: None)
    with pytest.raises(AssertionError, match="reached the database"):
        extraction.triage_memory(_Unreachable(), person_id="00000000-0000-0000-0000-000000000001",
                                 key_label=f"aerys.watched.video_{CID}", value_text="Aerys watched a video",
                                 content="Aerys watched a video", context=None, event_date=None, embedding="[0]",
                                 source_platform="discord", privacy_level="private",
                                 created_at="2026-12-07T10:00:00Z", category=["trust:assistant", "video_library"])


def test_the_writers_prefix_is_the_reserved_one():
    from aerys_v2 import factory
    from aerys_v2.workers import extraction
    assert factory.SUPERSEDE_KEY_PREFIX == extraction.VIDEO_KEY_PREFIX == "aerys.watched.video_"


def test_a_malformed_frame_anywhere_stops_the_judgement_before_sampling(caplog):
    """Codex vmem r3 #2: nine frames, the bad one at index 1 (which sampling would skip): still refused."""
    c = Client()
    bad = base64.b64encode(b"not a jpeg").decode()
    frames = [FRAME] * 9
    frames[1] = bad
    assert video_judge.spread(list(range(9)))[1] != 1, "the sample really would have skipped it"
    assert video_judge.VideoJudge(c)(frames, "t", REPLY) is None and c.calls == []


def test_sampling_is_logged(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="aerys_v2.video_judge")
    c = Client()
    video_judge.VideoJudge(c)([FRAME] * 9, "t", REPLY)
    assert "showing 6 of 9 frames" in caplog.text and len(c.calls[0]["extra_body"]["assets"]) == 6
