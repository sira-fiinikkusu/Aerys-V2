"""#305 (owner 12/07 09:42, 09:59, 10:59; Codex vmem r1-r5): what she watched comes back on its own.

Right after a whole watch is kept in her library, her own model writes a private note of what the video shows (not
what she says to him); the note is refused outright if it holds a secret, a place (the turn's own location context,
carried into the worker) or an "I can't" claim; otherwise Jev, shown every frame and the timeline, judges whether it
describes the video and is accurate (and, on a later look, more accurate and at least as detailed than the earlier
note). Only a clear yes writes the library summary and her one memory of the video."""
import base64
import datetime as dt

import httpx
import pytest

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
OWNER = {"user_id": "owner-id", "display_name": "Chris", "privacy_context": "private", "platform": "discord",
         "channel_id": "dm-1"}


class Writer:
    def __init__(self, answer="inserted"):
        self.records, self.answer = [], answer

    def __call__(self, record):
        self.records.append(record)
        return self.answer


class Judge:
    """A fake judge: keep/not from `keep`; None = unavailable. Records what it was shown."""

    def __init__(self, keep=True):
        self.keep, self.calls = keep, []

    def __call__(self, frames, timeline, description, earlier=None):
        self.calls.append({"frames": frames, "timeline": timeline, "description": description, "earlier": earlier})
        if self.keep is None:
            return None
        return video_judge.Verdict(keep=self.keep, scores={"describes": 0.9 if self.keep else 0.1})


class Narrator:
    """A fake note writer: returns each note in turn (None = unavailable). Records what it was shown."""

    def __init__(self, *notes):
        self.notes, self.calls = list(notes) or [NOTE], []

    def __call__(self, frames, timeline):
        self.calls.append({"frames": frames, "timeline": timeline})
        return self.notes.pop(0) if len(self.notes) > 1 else self.notes[0]


GIST = "A house at night with Christmas lights on the roofline and the hedge."
NOTE = (GIST + "\nThe clip shows the roofline lit in warm white and blue and white Christmas lights on the hedge.")


@pytest.fixture
def watched(monkeypatch):
    """A silent phone clip watched whole through the real tool, with the memory spy in place of the worker start;
    returns (db, the look the tool handed over)."""
    monkeypatch.setattr(video_mod, "_identity", lambda: dict(OWNER))
    db = FakeDB()
    handed = []
    monkeypatch.setattr(video_memory, "after_watch", lambda **kw: handed.append(kw))

    def handler(request):
        if request.url.path.endswith("/look"):
            return httpx.Response(200, json=SILENT)
        return FakeForge.handler(FakeForge(), request)
    watch = video_mod.build_watch_video_tool(base_url="http://forge:8397", token="k", library=db.connect,
                                             client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = watch.invoke({"url": PHONE_LINK})
    monkeypatch.undo()
    monkeypatch.setattr(video_mod, "_identity", lambda: dict(OWNER))
    (kw,) = handed
    return db, {"clip_id": kw["clip_id"], "frames": kw["frames"], "timeline": kw["timeline"], "out": out,
                "identity": kw["identity"]}


def _arm(db, writer=None, judge=None, narrator=None):
    video_memory.configure(library=db.connect, memory_writer=writer, judge=judge,
                           narrator=narrator if narrator is not None else Narrator())


def _run(look, identity=None, seq=None):
    video_memory._keep({k: look[k] for k in ("clip_id", "frames", "timeline")}, dict(identity or OWNER),
                       seq if seq is not None else next(video_memory._seq))


@pytest.fixture(autouse=True)
def _disarm():
    yield
    video_memory.configure(library=None, memory_writer=None, judge=None, narrator=None)
    video_memory._applied.clear()


def _entry(db):
    return db.entries[("owner-id", CID)]


def test_the_watch_hands_over_the_clip_its_frames_and_who(watched):
    _, look = watched
    assert look["clip_id"] == CID and look["frames"] == [FRAME] * 9 and look["identity"]["user_id"] == "owner-id"
    assert "nearly silent" in look["timeline"] and "Answer like a friend" not in look["timeline"]
    assert "Answer like a friend" in look["out"][0]["text"], "her reply gets the guidance; the note writer doesn't"


def test_a_zoom_hands_nothing_over(monkeypatch):
    monkeypatch.setattr(video_mod, "_identity", lambda: dict(OWNER))
    handed = []
    monkeypatch.setattr(video_memory, "after_watch", lambda **kw: handed.append(kw))
    db = FakeDB()
    watch = video_mod.build_watch_video_tool(base_url="http://forge:8397", token="k", library=db.connect,
                                             client=FakeForge().client())
    watch.invoke({"url": PHONE_LINK, "start": "2", "end": "4"})
    assert handed == []


def test_a_failed_start_never_breaks_the_watch(monkeypatch, caplog):
    monkeypatch.setattr(video_mod, "_identity", lambda: dict(OWNER))
    monkeypatch.setattr(video_memory, "after_watch", lambda **kw: 1 / 0)
    watch = video_mod.build_watch_video_tool(base_url="http://forge:8397", token="k", library=FakeDB().connect,
                                             client=FakeForge().client())
    out = watch.invoke({"url": PHONE_LINK})
    assert out[0]["text"].endswith(video_mod.KEPT_LINE.format(cid=CID)) and "private note couldn't be started" in caplog.text


def test_her_private_note_not_her_reply_is_what_gets_judged_and_kept(watched):
    db, look = watched
    n, j, w = Narrator(), Judge(), Writer()
    _arm(db, w, j, n)
    _run(look)
    assert n.calls[0]["frames"] == [FRAME] * 9 and set(n.calls[0]) == {"frames", "timeline"}, "nothing else steers it"
    assert j.calls[0]["description"] == NOTE and j.calls[0]["frames"] == [FRAME] * 9
    assert _entry(db)["summary"] == NOTE
    (r,) = w.records
    assert r["fact"].startswith('Aerys watched a 11-second video Chris sent her on Dec 6, 2026: "') and GIST in r["fact"]
    assert "roofline lit in warm white" not in r["fact"], "the detail line stays in the library"
    assert r["key_label"] == f"aerys.watched.video_{CID}" and r["trust"] == "assistant" and r["origin"] == "video_library"
    assert r["privacy_level"] == "private" and r["supersede_key"] is True and _entry(db)["memory_kept_at"] == "now"


def test_a_silent_phone_clip_is_found_by_her_note(watched):
    db, look = watched
    from test_video_library import _tools
    _, _, recall = _tools(db, FakeForge())
    assert recall.invoke({"words": "christmas lights"}) == "No video in your library matches those words."
    _arm(db, Writer(), Judge())
    _run(look)
    assert recall.invoke({"words": "christmas lights"})[0]["text"].startswith("1 video(s) match")


def test_the_turns_privacy_reaches_the_memory(watched):
    db, look = watched
    w = Writer()
    _arm(db, w, Judge())
    _run(look, {**OWNER, "privacy_context": "public"})
    assert w.records[0]["privacy_level"] == "public"


@pytest.mark.parametrize("keep", [False])
def test_a_note_the_judge_doesnt_back_stores_nothing(watched, keep):
    db, look = watched
    w = Writer()
    _arm(db, w, Judge(keep))
    _run(look)
    assert w.records == [] and _entry(db)["summary"] == "" and _entry(db).get("memory_kept_at") is None


def test_a_later_look_replaces_the_note_only_on_the_judges_yes(watched):
    db, look = watched
    w = Writer()
    _arm(db, w, Judge())
    _run(look)
    j = Judge(False)
    _arm(db, w, j, Narrator("Same video as before."))
    _run(look)
    assert j.calls[0]["earlier"] == NOTE and _entry(db)["summary"] == NOTE and len(w.records) == 1
    better = "A house at night lit in warm white and blue.\nThe roofline is warm white and the hedge lights cycle blue and white."
    _arm(db, w, Judge(True), Narrator(better))
    _run(look)
    assert _entry(db)["summary"] == better and len(w.records) == 2
    assert better.splitlines()[0] in w.records[1]["fact"] and "roofline" not in w.records[1]["fact"]


@pytest.mark.parametrize("note,why", [
    ("The clip shows a sign with the code 4417-2290-1183-5521 on it.", "secret"),
    ("I can't see the frames of this video.", "I3"),
])
def test_a_refused_note_stores_nothing_anywhere(watched, caplog, note, why):
    db, look = watched
    j, w = Judge(), Writer()
    _arm(db, w, j, Narrator(note))
    _run(look)
    assert j.calls == [] and w.records == [] and _entry(db)["summary"] == ""
    assert "NOT KEPT" in caplog.text and note not in caplog.text, "logged without the note"


def test_the_turns_place_guard_reaches_the_worker(watched, caplog):
    db, look = watched
    j, w = Judge(), Writer()
    _arm(db, w, j, Narrator("The clip shows the lights over at Elm Hollow."))
    token = LOCATION_TURN.set(set())
    try:
        mark_location_turn(["Elm Hollow"])
        video_memory.after_watch(clip_id=look["clip_id"], frames=look["frames"], timeline=look["timeline"],
                                 identity=OWNER, wait=True)
    finally:
        LOCATION_TURN.reset(token)
    assert j.calls == [] and _entry(db)["summary"] == "" and "a place" in caplog.text


def test_an_older_look_never_overwrites_a_newer_one(watched):
    db, look = watched
    w = Writer()
    _arm(db, w, Judge(), Narrator("Newer: a house with blue hedge lights.\nThe hedge lights are blue."))
    _run(look, seq=5)
    _arm(db, w, Judge(), Narrator("Older: a house with green hedge lights.\nThe hedge lights are green."))
    _run(look, seq=4)
    assert _entry(db)["summary"].startswith("Newer") and len(w.records) == 1


@pytest.mark.parametrize("missing", ["judge", "narrator"])
def test_nothing_armed_keeps_nothing_and_says_so(watched, caplog, missing):
    db, look = watched
    video_memory.configure(library=db.connect, memory_writer=Writer(),
                           judge=None if missing == "judge" else Judge(),
                           narrator=None if missing == "narrator" else Narrator())
    _run(look)
    assert _entry(db)["summary"] == "" and "NOT KEPT" in caplog.text


def test_unarmed_after_watch_does_nothing():
    assert video_memory.after_watch(clip_id=CID, frames=[FRAME], timeline="t", identity=OWNER, wait=True) is None


def test_a_refused_memory_is_reported(watched, caplog):
    db, look = watched
    _arm(db, Writer(LOCATION_REFUSAL), Judge())
    _run(look)
    assert "location guard" in caplog.text and _entry(db).get("memory_kept_at") is None


def test_another_persons_turn_finds_no_entry(watched, caplog):
    db, look = watched
    w = Writer()
    _arm(db, w, Judge())
    _run(look, {**OWNER, "user_id": "friend-id"})
    assert w.records == [] and _entry(db)["summary"] == "" and "no library entry" in caplog.text


@pytest.mark.parametrize("gist,detail", [
    ('A sign reads "Welcome home."', "The garage has three doors."),            # Codex vmem r10: a closing quote
    ("A flag waves above the house in the U.S.", "The garage has three doors."),  # a sentence-final abbreviation
    ("That is Dr. Lee's house on the corner, lit in warm white.", "The garage has three doors."),
])
def test_her_memory_keeps_exactly_the_gist_line_never_a_detail(gist, detail):
    when = dt.datetime(2026, 12, 6, 23)
    fact = video_memory.memory_fact(name="Chris", when=when, duration=11.0, note=gist + "\n" + detail)
    assert gist in fact and "three doors" not in fact and len(fact) <= FACT_LIMIT
    assert fact.endswith("Her fuller note and any stills she kept are in her video library (recall_video brings it back).")


def test_a_note_without_a_gist_line_gets_no_memory():
    when = dt.datetime(2026, 12, 6, 23)
    assert video_memory.memory_fact(name="Chris", when=when, duration=11.0,
                                    note='A sign reads "Welcome home." The garage has three doors.') is None
    assert video_memory.memory_fact(name="Chris", when=when, duration=11.0, note="   ") is None
    assert video_memory.memory_fact(name="Chris", when=when, duration=11.0, note="x" * 1000 + "\nmore") is None
    assert "5-minute video" in video_memory.memory_fact(name="Chris", when=when, duration=300.0, note="Nice.\nMore.")


def test_her_memory_is_labelled_as_her_own_words_in_recall():
    from aerys_v2.services import memory
    row = {"key_label": f"aerys.watched.video_{CID}", "category": ["trust:assistant", "video_library"]}
    assert memory.source_mark(row)[0] == "hers"


def test_the_one_loop_no_longer_hands_anything_over():
    from aerys_v2 import service
    assert "video_memory" not in open(service.__file__).read()


# ---- her note writer ---------------------------------------------------------------------------------------------

class Model:
    def __init__(self, text="The clip shows lights.", boom=False):
        self.text, self.boom, self.calls = text, boom, []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.boom:
            raise TimeoutError("slow")
        return type("Out", (), {"content": self.text})()


def test_the_note_writer_shows_her_model_every_frame_and_the_timeline():
    from aerys_v2.video_note import VideoNarrator
    m = Model()
    assert VideoNarrator(m)([FRAME] * 9, "nearly silent") == "The clip shows lights."
    system, human = m.calls[0]
    assert "someone sent you" in system.content and "nobody else reads it" in system.content
    assert "{" not in system.content, "no caller text is ever formatted into her instructions"
    assert human.content[0]["text"].endswith("nearly silent") and sum(b["type"] == "image" for b in human.content) == 9


@pytest.mark.parametrize("model", [Model(boom=True), Model(text="   "), Model(text=[{"type": "text", "text": None}]),
                                   Model(text=None), Model(text=[{"type": "text", "text": 5}]),
                                   Model(text=[{"type": "text", "text": "The clip shows lights."}, None]),
                                   Model(text=[{"type": "text", "text": "The clip shows lights."}, 5]),
                                   Model(text=[{"type": "text", "text": "The clip shows lights."}, {"type": "tool_use"}])])
def test_a_note_writer_that_fails_is_none(model):
    from aerys_v2.video_note import VideoNarrator
    assert VideoNarrator(model)([FRAME], "t") is None


def test_no_frames_no_note():
    from aerys_v2.video_note import VideoNarrator
    assert VideoNarrator(Model())([], "t") is None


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
    v = video_judge.VideoJudge(c)([FRAME] * 9, "timeline", NOTE)
    call = c.calls[0]
    assert v.keep and set(call["questions"]) == {"describes", "accurate"}
    assert call["extra_headers"] == {"TypeSafe-Danger-Zone-Images": "true"}
    assert len(call["extra_body"]["assets"]) == 9 and call["state"]["frame_9"] == "frame-9", "every frame she saw"
    video_judge.VideoJudge(c)([FRAME], "timeline", NOTE, earlier="before")
    assert set(c.calls[1]["questions"]) == {"describes", "accurate", "more_accurate", "as_detailed"}


@pytest.mark.parametrize("scores,earlier,keep", [
    ({"describes": 0.9}, None, True), ({"describes": 0.7}, None, True), ({"describes": 0.69}, None, False),
    ({"accurate": 0.2}, None, False), ({"accurate": 0.49}, None, False), ({"accurate": 0.5}, None, True),
    ({"accurate": 0.55}, None, True),
    ({"more_accurate": 0.69}, "before", False), ({"more_accurate": 0.7}, "before", True),
    ({"as_detailed": 0.69}, "before", False), ({"as_detailed": 0.7}, "before", True),
    ({"accurate": 0.5}, "before", True),
])
def test_the_judge_keeps_only_on_every_yes(scores, earlier, keep):
    """Codex vmem r9 #3: each question's own bar, at its boundary, every other answer passing (Client answers 0.9)."""
    assert video_judge.VideoJudge(Client(scores))([FRAME], "t", NOTE, earlier=earlier).keep is keep


@pytest.mark.parametrize("client", [Client(boom=True), Client({"describes": 1.7}), Client({"accurate": True})])
def test_an_unavailable_or_bad_judge_is_none(client):
    assert video_judge.VideoJudge(client)([FRAME], "t", NOTE) is None


def test_no_frames_no_judgement():
    assert video_judge.VideoJudge(Client())([], "t", NOTE) is None


def test_frames_outside_typesafes_limits_are_left_out_never_resized():
    assert video_judge.jpeg_size(base64.b64decode(_jpeg(512, 288))) == (512, 288)
    assert video_judge.fit_frame(_jpeg(512, 288)) == _jpeg(512, 288) and video_judge.fit_frame(_jpeg(288, 512))
    assert video_judge.fit_frame(_jpeg(512, 219)) is None and video_judge.fit_frame(_jpeg(2000, 1200)) is None
    assert video_judge.fit_frame("not base64!") == video_judge.MALFORMED
    assert video_judge.fit_frame(base64.b64encode(b"png").decode()) == video_judge.MALFORMED
    c = Client()
    assert video_judge.VideoJudge(c)([_jpeg(512, 219)], "t", NOTE) is None and c.calls == [], "no picture, no judge"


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


def test_an_unavailable_judge_or_note_writer_is_tried_again_and_a_no_is_not(watched, monkeypatch, caplog):
    db, look = watched
    monkeypatch.setattr(video_memory, "RETRY_AFTER_S", (0.05, 0.05))
    import time

    class Flaky(Judge):
        def __call__(self, *a, **kw):
            self.keep = None if len(self.calls) == 0 else True
            return super().__call__(*a, **kw)
    j = Flaky()
    n = Narrator(None, NOTE)
    _arm(db, Writer(), j, n)
    _run(look)
    for _ in range(150):
        if _entry(db)["summary"]:
            break
        time.sleep(0.02)
    assert len(n.calls) == 2 and len(j.calls) == 2 and _entry(db)["summary"] == NOTE
    assert caplog.text.count("trying again") == 2
    no = Judge(False)
    _arm(db, Writer(), no, Narrator("Same video."))
    _run(look)
    time.sleep(0.2)
    assert len(no.calls) == 1 and "NOT KEPT" in caplog.text


def test_an_always_unavailable_judge_gives_up_loudly(watched, monkeypatch, caplog):
    db, look = watched
    monkeypatch.setattr(video_memory, "RETRY_AFTER_S", (0.02,))
    j = Judge(None)
    _arm(db, Writer(), j)
    _run(look)
    import time
    for _ in range(100):
        if "unavailable 2 times" in caplog.text:
            break
        time.sleep(0.02)
    assert len(j.calls) == 2 and "NOT KEPT" in caplog.text and _entry(db)["summary"] == ""


def test_the_judge_sees_every_word_whatever_its_length():
    """Owner 12/07 19:42 (a): no length of ours; long notes, earlier words and timelines go to Jev whole, never cut."""
    c = Client()
    long = "The hedge lights are blue. " * 300
    timeline = "0:01 said: \"we finally got the lights up\"\n" * 2000              # ~90k characters
    assert video_judge.VideoJudge(c)([FRAME], timeline, long, earlier=long) is not None
    state = c.calls[0]["state"]
    assert state["timeline"] == timeline and state["description"] == long and state["earlier"] == long
    assert not hasattr(video_judge, "TIMELINE_MAX") and not hasattr(video_judge, "TEXT_MAX")


def test_jevs_own_limit_is_said_and_never_retried(watched, caplog, monkeypatch):
    """Past Jev's own ceiling ('max_tokens_exceeded', ~90 min of talk measured 12/07): TooLong, NOT KEPT, no retry."""
    class Full(Client):
        def system_one(self, **kw):
            self.calls.append(kw)
            raise RuntimeError('400 {"detail":{"error_type":"max_tokens_exceeded"}}')
    with pytest.raises(video_judge.TooLong):
        video_judge.VideoJudge(Full())([FRAME], "t" * 200_000, NOTE)
    db, look = watched
    monkeypatch.setattr(video_memory, "RETRY_AFTER_S", (0.01, 0.01, 0.01))

    class TooLongJudge(Judge):
        def __call__(self, *a, **kw):
            super().__call__(*a, **kw)
            raise video_judge.TooLong
    j, n = TooLongJudge(), Narrator("Take one.", "Take two.")
    _arm(db, Writer(), j, n)
    _run(look)
    import time
    time.sleep(0.1)
    assert len(j.calls) == 1 and len(n.calls) == 1 and _entry(db)["summary"] == ""
    assert "more than Jev reads in one look" in caplog.text and "90 minutes" not in caplog.text


def test_a_malformed_frame_stops_the_judgement(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="aerys_v2.video_judge")
    c = Client()
    bad = base64.b64encode(b"not a jpeg at all").decode()
    assert video_judge.VideoJudge(c)([FRAME, bad], "t", NOTE) is None and c.calls == []
    assert "aren't readable JPEGs" in caplog.text
    assert video_judge.VideoJudge(c)([FRAME, _jpeg(512, 219)], "t", NOTE).keep and "left out" in caplog.text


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
    assert video_judge.VideoJudge(c)(frames, "t", NOTE) is None and c.calls == []


def test_jev_sees_every_frame_of_a_full_look():
    c = Client()
    video_judge.VideoJudge(c)([FRAME] * 100, "t", NOTE)
    assert len(c.calls[0]["extra_body"]["assets"]) == 100


def test_a_malformed_note_is_logged_and_retried_never_a_dead_worker(watched, monkeypatch, caplog):
    """Codex vmem r6 #2: a model answer with a text block of None ended the worker with no retry and no log."""
    from aerys_v2.video_note import VideoNarrator
    db, look = watched
    monkeypatch.setattr(video_memory, "RETRY_AFTER_S", (0.02,))

    class Flip:
        def __init__(self):
            self.n = 0

        def invoke(self, messages):
            self.n += 1
            body = [{"type": "text", "text": None}] if self.n == 1 else NOTE
            return type("Out", (), {"content": body})()
    _arm(db, Writer(), Judge(), VideoNarrator(Flip()))
    _run(look)
    import time
    for _ in range(100):
        if _entry(db)["summary"]:
            break
        time.sleep(0.02)
    assert "malformed" in caplog.text and "trying again" in caplog.text and _entry(db)["summary"] == NOTE


def test_the_library_keeps_the_timeline_without_the_reply_guidance(watched):
    db, _ = watched
    stored = _entry(db)["timeline"]
    assert "Answer like a friend" not in stored and "nearly silent" in stored


def test_her_models_reasoning_blocks_are_skipped_on_purpose():
    from aerys_v2.video_note import VideoNarrator
    m = Model(text=[{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "The clip shows lights."}])
    assert VideoNarrator(m)([FRAME], "t") == "The clip shows lights."


def test_her_note_opens_with_the_gist_that_her_memory_keeps():
    """Owner 12/07 11:25: the memory kept a first sentence about the house, not the lights. The note's first LINE is the
    gist, and (12/07 calibration) only that line enters the memory."""
    from aerys_v2.video_note import PROMPT
    assert "On the FIRST LINE, alone, write ONE short sentence" in PROMPT
    assert "under 450" in PROMPT and "Christmas" not in PROMPT, "no example from his own clips"
    assert "say less rather than guess" in PROMPT
    fact = video_memory.memory_fact(name="Chris", when=dt.datetime(2026, 12, 7, 11), duration=10.0,
                                    note=GIST + "\nA three-car garage sits on the right.")
    assert GIST in fact and "three-car" not in fact, "a detail Jev can't vouch for never enters her memory"


def test_the_note_writer_keeps_her_gist_line_and_tidies_each_line():
    from aerys_v2.video_note import VideoNarrator
    out = VideoNarrator(Model(text="  A house at night with lights.  \n\n  The  roofline   is warm white. \n"))([FRAME], "t")
    assert out == "A house at night with lights.\nThe roofline is warm white."


def test_a_first_note_jev_turns_down_gets_one_fresh_rewrite(watched, caplog):
    """12/07 real-Jev variance: a correct note can score just under the bar; a fresh note is new words, judged anew."""
    import logging
    caplog.set_level(logging.INFO, logger="aerys_v2.video_memory")
    db, look = watched

    class FirstNo(Judge):
        def __call__(self, *a, **kw):
            self.keep = len(self.calls) > 0
            return super().__call__(*a, **kw)
    j, n = FirstNo(), Narrator("First take.", NOTE)
    _arm(db, Writer(), j, n)
    _run(look)
    assert len(n.calls) == 2 and [c["description"] for c in j.calls] == ["First take.", NOTE]
    assert _entry(db)["summary"] == NOTE and "writing a fresh one" in caplog.text


def test_turned_down_notes_are_retried_on_the_schedule_then_said(watched, caplog, monkeypatch):
    """Owner 12/07 19:45 (7): after the fresh notes at once, a fresh note again on each RETRY_AFTER_S step; when every
    one is turned down, NOT KEPT names them all. A later look still never rewrites."""
    import time
    db, look = watched
    monkeypatch.setattr(video_memory, "RETRY_AFTER_S", (0.02, 0.02))
    j, n = Judge(False), Narrator("Take one.", "Take two.", "Take three.", "Take four.", "Take five.")
    _arm(db, Writer(), j, n)
    _run(look)
    for _ in range(100):
        if "NOT KEPT" in caplog.text:
            break
        time.sleep(0.02)
    assert len(j.calls) == video_memory.FIRST_NOTE_TRIES + 2 == len(n.calls)
    assert [c["description"] for c in j.calls] == ["Take one.", "Take two.", "Take three.", "Take four."]
    assert _entry(db)["summary"] == "" and "all 4 of her notes out" in caplog.text
    db.entries[("owner-id", CID)]["summary"] = NOTE
    j2, n2 = Judge(False), Narrator("Later take.")
    _arm(db, Writer(), j2, n2)
    _run(look)
    assert len(j2.calls) == 1 and len(n2.calls) == 1 and _entry(db)["summary"] == NOTE



def test_the_rewrite_count_survives_an_outage(watched, monkeypatch):
    """Codex vmem r9 #1: rejection -> fresh note -> judge unavailable -> retry -> rejection: still exactly 2 notes."""
    db, look = watched
    monkeypatch.setattr(video_memory, "RETRY_AFTER_S", (0.02,))
    answers = [False, None, False]

    class Scripted(Judge):
        def __call__(self, *a, **kw):
            self.keep = answers[len(self.calls)] if len(self.calls) < len(answers) else False
            return super().__call__(*a, **kw)
    j, n = Scripted(), Narrator("Take one.", "Take two.", "Take three.")
    _arm(db, Writer(), j, n)
    _run(look)
    import time
    for _ in range(100):
        if len(j.calls) >= 3:
            break
        time.sleep(0.02)
    time.sleep(0.1)
    assert len(n.calls) == 2 and len(j.calls) == 3 and _entry(db)["summary"] == ""


def test_a_refused_fresh_note_never_reaches_jev_or_storage(watched, caplog):
    """Codex vmem r9 #2."""
    db, look = watched
    j, w = Judge(False), Writer()
    _arm(db, w, j, Narrator("Take one.", "I can't see the frames of this video."))
    _run(look)
    assert [c["description"] for c in j.calls] == ["Take one."] and w.records == [] and _entry(db)["summary"] == ""
    assert "the fresh note was not stored" in caplog.text and "I can't see" not in caplog.text


def test_no_fresh_note_is_tried_again_like_the_first(watched, caplog):
    db, look = watched
    j = Judge(False)
    _arm(db, Writer(), j, Narrator("Take one.", None))
    _run(look)
    assert len(j.calls) == 1 and "trying again in" in caplog.text and _entry(db)["summary"] == ""



def test_an_unavailable_honesty_judge_says_why_and_how_long(caplog):
    """12/07: three unchecked replies after video turns left no reason behind."""
    from aerys_v2 import service
    from aerys_v2.honesty_judge import UNAVAILABLE, Verdict

    class Slow:
        honesty_judge = staticmethod(lambda asked, reply, receipts: Verdict(UNAVAILABLE, reasons=["timeout"], latency_s=1.02))
    v = service._one_loop_judged(Slow(), "look", "nice", [{"name": "watch_video"}])
    assert v.outcome == UNAVAILABLE
    assert "honesty judge unavailable: timeout after 1.02s (1 receipts: watch_video)" in caplog.text

    class Boom:
        def honesty_judge(self, *a):
            raise RuntimeError("x")
    service._one_loop_judged(Boom(), "look", "nice", [])
    assert "honesty judge unavailable: RuntimeError" in caplog.text



def test_a_pre_gist_note_is_replaced_like_a_first_look(watched):
    """12/07: a long one-block note from before the gist format could never be beaten on as_detailed by a short gist-first
    note (real Jev 0.36-0.5), so its memory could never be corrected. It is judged as a first look."""
    db, look = watched
    db.entries[("owner-id", CID)]["summary"] = "The clip shows a single-story house with pale stucco walls at night. " * 8
    j, w = Judge(), Writer()
    _arm(db, w, j)
    _run(look)
    assert j.calls[0]["earlier"] is None and _entry(db)["summary"] == NOTE and len(w.records) == 1
    j2 = Judge(False)
    _arm(db, Writer(), j2, Narrator("Shorter.\nLess."))
    _run(look)
    assert j2.calls[0]["earlier"] == NOTE, "a gist-format earlier note is still compared"


def test_a_videos_words_are_labeled_but_never_hold_her():
    """The video tools' answers are labeled outside text (she knows the words came from the clip), but they never hold
    a remember or a reach-out for his tap (owner 12/07 20:11/20:16: "im trying to give her autonomy")."""
    from aerys_v2.outside_guard import HOLDING_READERS, READERS, UNHELD_READERS
    video = {"watch_video", "grab_still", "recall_video", "read_video_text", "find_in_video", "compare_videos"}
    assert video <= READERS and video == UNHELD_READERS - {"cookbook", "save_recipe", "look_at_this"} and not (video & HOLDING_READERS)
    assert {"analyze_image", "read_web_page"} <= HOLDING_READERS


def test_a_scheduled_fresh_note_that_passes_is_kept(watched, monkeypatch):
    """Owner 12/07 19:45: retry until the judge passes one (on the existing schedule)."""
    import time
    db, look = watched
    monkeypatch.setattr(video_memory, "RETRY_AFTER_S", (0.02, 0.02, 0.02))

    class ThirdYes(Judge):
        def __call__(self, *a, **kw):
            self.keep = len(self.calls) >= 2
            return super().__call__(*a, **kw)
    j, n = ThirdYes(), Narrator("Take one.", "Take two.", NOTE)
    _arm(db, Writer(), j, n)
    _run(look)
    for _ in range(100):
        if _entry(db)["summary"]:
            break
        time.sleep(0.02)
    assert _entry(db)["summary"] == NOTE and len(n.calls) == 3


def test_jevs_limit_is_read_from_the_sdks_own_error():
    """Codex vmem57 #2: the SDK renders the message ('400 Input exceeds model context'), not the code."""
    import httpx2
    from typesafe_sdk._core.errors import TypeSafeBadRequestError
    err = TypeSafeBadRequestError(400, {"detail": {"error_type": "max_tokens_exceeded",
                                                   "message": "Input exceeds model context"}}, httpx2.Headers())
    assert "max_tokens_exceeded" not in str(err)

    class Full(Client):
        def system_one(self, **kw):
            self.calls.append(kw)
            raise err
    with pytest.raises(video_judge.TooLong):
        video_judge.VideoJudge(Full())([FRAME], "t", NOTE)
    other = TypeSafeBadRequestError(400, {"detail": {"error_type": "invalid_image"}}, httpx2.Headers())

    class Bad(Client):
        def system_one(self, **kw):
            raise other
    assert video_judge.VideoJudge(Bad())([FRAME], "t", NOTE) is None, "any other refusal stays 'unavailable'"


def test_the_note_count_carries_through_a_note_writer_outage(watched, caplog, monkeypatch):
    """Codex vmem57 #1: refusals, then her note-writer down on a scheduled step, then more refusals: one count."""
    import time
    db, look = watched
    monkeypatch.setattr(video_memory, "RETRY_AFTER_S", (0.02, 0.02, 0.02))
    j, n = Judge(False), Narrator("Take one.", "Take two.", None, "Take three.", "Take four.")
    _arm(db, Writer(), j, n)
    _run(look)
    for _ in range(150):
        if "NOT KEPT" in caplog.text:
            break
        time.sleep(0.02)
    assert len(n.calls) == 5 and [c["description"] for c in j.calls] == ["Take one.", "Take two.", "Take three.", "Take four."]
    assert "all 4 of her notes out" in caplog.text and _entry(db)["summary"] == ""
