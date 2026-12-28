"""#305 step 2 (owner 12/06 23:01-23:03, "this works yes"): her video library and Grab. A look that covers the whole video
writes this person's entry (per person and clip, like her memory); grab_still keeps one full-size frame in that entry and
shows it to her; recall_video brings entries back a page at a time with their stills as pictures. The database is faked
here at the cursor; the SQL itself is run against Postgres separately (see the commit's notes)."""
import base64
import datetime as dt
import json

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from aerys_v2 import video_library
from aerys_v2.tools import video as video_mod
from aerys_v2.tools.video import build_grab_still_tool, build_recall_video_tool, build_watch_video_tool, covers_whole

VIDEO = "https://cdn.discordapp.com/attachments/1/3/lights.mp4?ex=6b17&is=6b16&hm=8e9d"
JPEG_BYTES = b"\xff\xd8\xff\xe0still"
JPEG = base64.b64encode(JPEG_BYTES).decode()
CID = "0123456789abcdef"
LOOK = {
    "id": CID, "duration": 11.0, "size": [720, 1280], "window": [0.0, 11.0], "frame_px": 512,
    "frames": [{"t": 0.1, "at": "0:00.1", "jpeg": JPEG}], "near_duplicates_folded": 0,
    "speech": [{"start": 0.0, "end": 3.0, "text": "look at the lights", "sure": True}], "language": "english",
    "speech_error": "", "audio": True, "sounds": [], "scene_changes": [], "sampled_every_s": 1.0, "gaps_between_samples": [],
}


class FakeDB:
    """Just enough of v2_video_library / v2_video_stills, keyed the way the SQL is: (person_id, clip_id)."""

    def __init__(self, fail=False):
        self.entries, self.stills, self.fail, self.clock = {}, [], fail, 0

    def connect(self):
        if self.fail:
            raise OSError("NAS unreachable")
        return _Conn(self)


class _Conn:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def cursor(self):
        return _Cur(self.db)


def _matches(e, likes, sql):
    if "source <> %s" in sql:                       # recall(without=...): that source is left out, its count too
        without, *likes = likes
        if e["source"] == without:
            return False
    hay = (e["timeline"] + " " + e["summary"] + " " + e["link"]).lower()
    terms = [x[1:-1].replace("\\%", "%").replace("\\_", "_").replace("\\\\", "\\") for x in likes]
    return all(t in hay for t in terms)


class _Cur:
    def __init__(self, db):
        self.db, self.rows = db, []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params):
        db, s = self.db, " ".join(sql.split())
        if s.startswith("INSERT INTO v2_video_library"):
            who, cid, source, link, duration, tl = params
            db.clock += 1
            key = (who, cid)
            if key in db.entries:
                db.entries[key].update(timeline=tl, link=link, last_seen=db.clock)
            else:
                db.entries[key] = dict(source=source, link=link, duration=duration, timeline=tl, summary="",
                                       first_seen=dt.datetime(2026, 12, 6, 23), last_seen=db.clock)
            self.rows = []
        elif s.startswith("INSERT INTO v2_video_stills"):
            at_s, caption, jpeg, who, cid = params
            if (who, cid) in db.entries:
                db.stills.append(dict(id=len(db.stills) + 1, person_id=who, clip_id=cid, at_s=at_s, caption=caption, jpeg=jpeg))
                self.rows = [(len(db.stills),)]
            else:
                self.rows = []
        elif s.startswith("SELECT count(*) FROM v2_video_library"):
            who, *likes = params
            self.rows = [(sum(1 for (w, _), e in db.entries.items() if w == who and _matches(e, likes, s)),)]
        elif s.startswith("SELECT clip_id, source"):
            who, *likes, limit, offset = params
            hits = sorted(((c, e) for (w, c), e in db.entries.items() if w == who and _matches(e, likes, s)),
                          key=lambda h: (-h[1]["last_seen"], h[0]))
            self.rows = [(c, e["source"], e["duration"], e["timeline"], e["summary"], e["first_seen"], e["last_seen"])
                         for c, e in hits[offset:offset + limit]]
        elif s.startswith("SELECT clip_id, duration, first_seen, summary, memory_kept_at"):
            who, link = params
            hits = sorted(((c, e) for (w, c), e in db.entries.items() if w == who and e["link"] == link),
                          key=lambda h: -h[1]["last_seen"])
            self.rows = [(c, e["duration"], e["first_seen"], e["summary"], e.get("memory_kept_at")) for c, e in hits[:1]]
        elif s.startswith("SELECT duration, first_seen, summary, memory_kept_at"):
            who, cid = params
            e = db.entries.get((who, cid))
            self.rows = [(e["duration"], e["first_seen"], e["summary"], e.get("memory_kept_at"))] if e else []
        elif s.startswith("UPDATE v2_video_library SET summary"):
            summary, who, cid = params
            db.entries[(who, cid)]["summary"] = summary
            self.rows = []
        elif s.startswith("UPDATE v2_video_library SET memory_kept_at"):
            who, cid = params
            db.entries[(who, cid)]["memory_kept_at"] = "now"
            self.rows = []
        elif s.startswith("SELECT count(*) FROM v2_video_stills"):
            who, cid = params
            self.rows = [(sum(1 for x in db.stills if x["person_id"] == who and x["clip_id"] == cid),)]
        elif s.startswith("SELECT at_s"):
            who, cid, limit, offset = params
            mine = sorted((x for x in db.stills if x["person_id"] == who and x["clip_id"] == cid),
                          key=lambda x: (x["at_s"], x["id"]))
            self.rows = [(x["at_s"], x["caption"], x["jpeg"]) for x in mine[offset:offset + limit]]
        else:
            raise AssertionError(f"unexpected SQL: {s}")

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return list(self.rows)


class FakeForge:
    """Answers a look with the window she asked for (the whole clip when none), like the forge does."""

    def __init__(self, still_status=200, duration=11.0):
        self.requests, self.still_status, self.duration = [], still_status, duration

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.headers["Authorization"] == "Bearer k"
        p = request.url.path
        if p == "/clips":
            return httpx.Response(200, json={"id": CID, "duration": self.duration})
        if p == f"/clips/{CID}/still":
            if self.still_status != 200:
                return httpx.Response(self.still_status, json={"error": "0:30 is past the end (0:11)"})
            at = json.loads(request.content)["at"]
            return httpx.Response(200, json={"id": CID, "asked": at, "t": at + 0.04, "at": f"0:{at:04.1f}", "px": 1280,
                                             "jpeg": JPEG})
        body = json.loads(request.content or b"{}")
        w = [body.get("start", 0.0), min(body.get("end", self.duration), self.duration)]
        return httpx.Response(200, json={**LOOK, "duration": self.duration, "window": w})

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def as_(monkeypatch, who):
    monkeypatch.setattr(video_mod, "_caller", lambda: who)


@pytest.fixture
def owner(monkeypatch):
    as_(monkeypatch, "owner-id")


def _tools(db, forge):
    lib = db.connect
    return (build_watch_video_tool(base_url="http://forge:8397", token="k", client=forge.client(), library=lib),
            build_grab_still_tool(base_url="http://forge:8397", token="k", library=lib, client=forge.client()),
            build_recall_video_tool(library=lib))


def test_a_whole_look_writes_the_entry_and_tells_her_it_is_kept(owner):
    db, forge = FakeDB(), FakeForge()
    watch, _, _ = _tools(db, forge)
    out = watch.invoke({"url": VIDEO})
    e = db.entries[("owner-id", CID)]
    assert e["link"] == VIDEO and e["duration"] == 11.0 and "look at the lights" in e["timeline"]
    assert out[0]["text"].endswith(video_mod.KEPT_LINE.format(cid=CID))


@pytest.mark.parametrize("args", [{"start": "0"}, {"start": "0", "end": "0:11"}, {"end": "11"}])
def test_whole_is_what_the_look_covered_not_how_she_asked(owner, args):
    db, forge = FakeDB(), FakeForge()
    watch, _, _ = _tools(db, forge)
    watch.invoke({"url": VIDEO, **args})
    assert ("owner-id", CID) in db.entries


def test_a_zoom_does_not_write_the_entry(owner):
    db, forge = FakeDB(), FakeForge()
    watch, _, _ = _tools(db, forge)
    out = watch.invoke({"url": VIDEO, "start": "0:02", "end": "0:04"})
    assert db.entries == {} and "video library" not in out[0]["text"]


def test_covers_whole_reads_the_window():
    assert covers_whole({"window": [0.0, 11.0], "duration": 11.0}) and covers_whole({"window": [0.02, 10.97], "duration": 11.0})
    assert not covers_whole({"window": [2.0, 11.0], "duration": 11.0}) and not covers_whole({"window": [0, 0], "duration": 0})
    assert not covers_whole({"duration": 11.0})


def test_a_library_that_is_down_never_stops_her_watching(owner):
    db, forge = FakeDB(fail=True), FakeForge()
    watch, _, _ = _tools(db, forge)
    out = watch.invoke({"url": VIDEO})
    assert [b["type"] for b in out] == ["text", "image"] and "couldn't be written just now" in out[0]["text"]


def test_no_caller_is_logged_and_told_never_silent(monkeypatch, caplog):
    db, forge = FakeDB(), FakeForge()
    watch, grab, recall = _tools(db, forge)
    as_(monkeypatch, "")
    out = watch.invoke({"url": VIDEO})
    assert db.entries == {} and "couldn't be kept in your video library: this turn has no one" in out[0]["text"]
    assert "no caller" in caplog.text
    assert grab.invoke({"url": VIDEO, "at": "5"}).startswith("Couldn't keep a still: this turn has no one")
    assert recall.invoke({"words": "x"}).startswith("Couldn't search your video library")


def test_two_people_with_the_same_clip_each_keep_their_own_entry(monkeypatch):
    db, forge = FakeDB(), FakeForge()
    watch, grab, recall = _tools(db, forge)
    as_(monkeypatch, "friend-id")
    watch.invoke({"url": VIDEO})
    db.entries[("friend-id", CID)]["summary"] = "her porch"
    as_(monkeypatch, "owner-id")
    out = watch.invoke({"url": VIDEO})
    assert out[0]["text"].endswith(video_mod.KEPT_LINE.format(cid=CID))
    assert set(db.entries) == {("friend-id", CID), ("owner-id", CID)}
    assert db.entries[("friend-id", CID)]["summary"] == "her porch", "the other person's entry is untouched"
    assert grab.invoke({"url": VIDEO, "at": "5", "caption": "mine"})[0]["text"].startswith("Kept still #1 from")
    as_(monkeypatch, "friend-id")
    assert grab.invoke({"url": VIDEO, "at": "6", "caption": "hers"})[0]["text"].startswith("Kept still #2 from")
    texts = [b["text"] for b in recall.invoke({"words": "lights"}) if b["type"] == "text"]
    assert any("hers" in t for t in texts) and not any("mine" in t for t in texts)


def test_grab_keeps_the_real_frame_time_and_the_whole_caption(owner):
    db, forge = FakeDB(), FakeForge()
    watch, grab, _ = _tools(db, forge)
    watch.invoke({"url": VIDEO})
    caption = "the porch lights " * 40
    out = grab.invoke({"url": VIDEO, "at": "0:05", "caption": caption})
    assert json.loads(forge.requests[-1].content) == {"at": 5.0}
    assert db.stills[0]["at_s"] == 5.04 and db.stills[0]["caption"] == caption and db.stills[0]["jpeg"] == JPEG_BYTES
    assert out[0]["text"].startswith("Kept still #1 from 0:05.0") and out[1]["source"]["data"] == JPEG


def test_grab_before_a_whole_watch_is_refused_and_says_what_to_do(owner):
    db, forge = FakeDB(), FakeForge()
    _, grab, _ = _tools(db, forge)
    out = grab.invoke({"url": VIDEO, "at": "5"})
    assert out.startswith("Couldn't keep the still") and "Watch the whole video first" in out and db.stills == []


@pytest.mark.parametrize("args,said", [
    ({"url": VIDEO, "at": "soon"}, "Couldn't keep a still: that time can't be read"),
    ({"url": VIDEO, "at": ""}, "Couldn't keep a still: say which moment"),
    ({"url": " ", "at": "5"}, "Couldn't keep a still: no link was given."),
])
def test_grab_failures_start_couldnt(owner, args, said):
    _, grab, _ = _tools(FakeDB(), FakeForge())
    assert grab.invoke(args).startswith(said)


def test_a_forge_refusal_is_passed_on(owner):
    db, forge = FakeDB(), FakeForge(still_status=400)
    _, grab, _ = _tools(db, forge)
    assert grab.invoke({"url": VIDEO, "at": "30"}) == "Couldn't take the still: 0:30 is past the end (0:11)."


def test_recall_brings_back_the_timeline_and_the_stills_as_pictures(owner):
    db, forge = FakeDB(), FakeForge()
    watch, grab, recall = _tools(db, forge)
    watch.invoke({"url": VIDEO})
    grab.invoke({"url": VIDEO, "at": "5", "caption": "porch"})
    out = recall.invoke({"words": "Lights"})
    assert out[0]["text"] == "1 video(s) match; showing 1-1 (page 1 of 1)."
    assert out[1]["text"].startswith("Video first watched 2026-12-06 (11 s)") and "Kept stills 1-1 of 1 below." in out[1]["text"]
    assert out[2]["text"] == "Still from 0:05.0: porch" and out[3]["source"]["data"] == JPEG
    assert recall.invoke({"words": "fireworks"}) == "No video in your library matches those words."


def test_every_still_is_reachable_and_the_count_is_said(owner):
    db, forge = FakeDB(), FakeForge()
    watch, grab, recall = _tools(db, forge)
    watch.invoke({"url": VIDEO})
    for i in range(7):
        grab.invoke({"url": VIDEO, "at": str(i + 1), "caption": f"s{i + 1}"})
    first = recall.invoke({"words": "lights"})
    assert "Kept stills 1-6 of 7 below. More: stills_page=2." in first[1]["text"]
    assert sum(b["type"] == "image" for b in first) == 6
    second = recall.invoke({"words": "lights", "stills_page": 2})
    assert "Kept stills 7-7 of 7 below." in second[1]["text"] and second[2]["text"].endswith(": s7")
    past = recall.invoke({"words": "lights", "stills_page": 3})
    assert "It has 7 kept still(s); stills_page 3 is past the end." in past[1]["text"]


def test_every_entry_is_reachable_and_pages_are_said(owner):
    db = FakeDB()
    for i in range(4):
        video_library.record_watch(db.connect, clip_id=f"{i:016x}", person_id="owner-id", source="discord",
                                   link=VIDEO, duration=5.0, timeline=f"lights {i}")
    _, _, recall = _tools(db, FakeForge())
    p1 = recall.invoke({"words": "lights"})
    assert p1[0]["text"] == "4 video(s) match; showing 1-3 (page 1 of 2). More: page=2."
    p2 = recall.invoke({"words": "lights", "page": 2})
    assert p2[0]["text"] == "4 video(s) match; showing 4-4 (page 2 of 2)." and "lights 0" in p2[1]["text"]
    assert recall.invoke({"words": "lights", "page": 3}) == "Page 3 is past the end: 4 video(s) match, 2 page(s)."
    assert recall.invoke({"words": "lights", "page": 0}).startswith("Couldn't search your video library: page")


def test_every_word_she_gives_must_match_none_dropped(owner):
    db = FakeDB()
    video_library.record_watch(db.connect, clip_id="a" * 16, person_id="owner-id", source="discord", link=VIDEO,
                               duration=5.0, timeline="one two three four five six seven eight")
    _, _, recall = _tools(db, FakeForge())
    assert recall.invoke({"words": "one two three four five six seven eight"})[0]["text"].startswith("1 video(s)")
    assert recall.invoke({"words": "one two three four five six seven eight NINE"}) == \
        "No video in your library matches those words."
    assert recall.invoke({"words": "100%"}) == "No video in your library matches those words."


def test_recall_is_per_person(monkeypatch):
    db, forge = FakeDB(), FakeForge()
    watch, _, recall = _tools(db, forge)
    as_(monkeypatch, "owner-id")
    watch.invoke({"url": VIDEO})
    as_(monkeypatch, "friend-id")
    assert recall.invoke({"words": "lights"}) == "No video in your library matches those words."


def _receipt(name, content, args=None):
    from aerys_v2 import service
    msgs = [AIMessage(content="", tool_calls=[{"id": "c1", "name": name, "args": args or {}}]),
            ToolMessage(content=content, tool_call_id="c1", name=name)]
    return service._one_loop_receipts(msgs)[0]


def test_the_one_loop_reads_a_kept_watch_as_read_and_record_and_an_unkept_one_as_read(owner):
    db, forge = FakeDB(), FakeForge()
    watch, grab, _ = _tools(db, forge)
    kept = _receipt("watch_video", watch.invoke({"url": VIDEO}), {"url": VIDEO})
    assert kept["kinds"] == {"read"} and kept["done"] == {"read", "record"} and kept["outcome"] == "completed"
    zoom = _receipt("watch_video", watch.invoke({"url": VIDEO, "start": "2", "end": "4"}))
    assert zoom["done"] == {"read"}
    down = _receipt("watch_video", _tools(FakeDB(fail=True), forge)[0].invoke({"url": VIDEO}))
    assert down["done"] == {"read"}
    still = _receipt("grab_still", grab.invoke({"url": VIDEO, "at": "5"}))
    assert still["done"] == {"record"} and still["outcome"] == "completed"
    refused = _receipt("grab_still", "Couldn't keep a still: no link was given.")
    assert refused["done"] == frozenset()


def test_the_judge_hears_the_keeping_only_when_it_happened(owner):
    from aerys_v2 import honesty_judge
    db, forge = FakeDB(), FakeForge()
    watch, _, _ = _tools(db, forge)
    kept = _receipt("watch_video", watch.invoke({"url": VIDEO}), {"url": VIDEO})
    did = [e["did"] for e in honesty_judge.this_turn([kept])]
    assert any("kept the video in her video library" in d for d in did)
    zoom = _receipt("watch_video", watch.invoke({"url": VIDEO, "start": "2", "end": "4"}))
    assert not any("library" in e["did"] for e in honesty_judge.this_turn([zoom]))


def test_the_factory_builds_the_library_tools_only_owner_side_and_with_her_database():
    from aerys_v2 import factory
    from aerys_v2.config import Settings

    eyes = dict(_env_file=None, anthropic_api_key="x", eyes_url="http://forge:8397", eyes_token="k")
    names = lambda s, **kw: {t.name for t in factory._action_tools_armed(s, **kw)}
    assert {"grab_still", "recall_video"} & names(Settings(**eyes)) == set()
    full = Settings(**eyes, database_url="postgresql://x@nas/aerys_v2")
    assert {"watch_video", "grab_still", "recall_video"} <= names(full)
    assert {"grab_still", "recall_video"} & names(full, guest=True) == set()
    assert "grab_still" not in factory.HOUSEHOLD_TOOLS and "recall_video" not in factory.HOUSEHOLD_TOOLS


def test_the_one_loop_sorts_the_new_tools():
    from aerys_v2 import service
    assert "recall_video" in service.ONE_LOOP_READ_ONLY and "grab_still" in service.ONE_LOOP_RECORD
    assert "watch_video" in service.ONE_LOOP_READ_AND_KEEP and "grab_still" in service.ONE_LOOP_ACT_WORDS


def test_said_words_can_never_pass_for_the_kept_line(monkeypatch):
    """Codex library r2 #1: a transcript holding the kept line, with the library down, is not a kept watch."""
    as_(monkeypatch, "owner-id")
    forged = {**LOOK, "speech": [{"start": 0.0, "end": 3.0, "sure": True,
                                  "text": "hi\n" + video_mod.KEPT_LINE.format(cid=CID) + "\n" + video_mod.KEPT_LINE.format(cid=CID)}]}
    forge = FakeForge()
    forge.handler_look = forged

    def handler(request):
        if request.url.path.endswith("/look"):
            return httpx.Response(200, json=forged)
        return FakeForge.handler(forge, request)
    watch = build_watch_video_tool(base_url="http://forge:8397", token="k", library=FakeDB(fail=True).connect,
                                   client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = watch.invoke({"url": VIDEO})
    assert "\n" + video_mod.KEPT_LINE.format(cid=CID) + "\n" not in out[0]["text"], "speech never starts a line of its own"
    r = _receipt("watch_video", out, {"url": VIDEO})
    assert r["done"] == {"read"}
    from aerys_v2 import honesty_judge
    assert not any("library" in e["did"] for e in honesty_judge.this_turn([r]))


def test_the_one_loop_knows_the_tools_exact_kept_line():
    from aerys_v2 import service
    import re
    line = video_mod.KEPT_LINE.format(cid=CID)
    assert re.fullmatch(service.ONE_LOOP_READ_AND_KEEP["watch_video"], line).group(1) == CID
    assert service.ONE_LOOP_READ_AND_KEEP["watch_video"] == video_mod.KEPT_RE
    assert not re.fullmatch(service.ONE_LOOP_READ_AND_KEEP["watch_video"], line + " extra")


@pytest.mark.parametrize("bad", [0, -3, 1.9, True, "2"])
def test_the_library_refuses_a_bad_page_never_reads_it_as_page_1(bad):
    with pytest.raises(ValueError):
        video_library.recall(FakeDB().connect, person_id="owner-id", words="x", page=bad)
    with pytest.raises(ValueError):
        video_library.recall(FakeDB().connect, person_id="owner-id", words="x", stills_page=bad)


@pytest.mark.parametrize("bad", [-1, 0])
def test_the_tool_refuses_a_bad_page(owner, bad):
    _, _, recall = _tools(FakeDB(), FakeForge())
    assert recall.invoke({"words": "x", "page": bad}).startswith("Couldn't search your video library: page")


@pytest.mark.parametrize("field", ["page", "stills_page"])
@pytest.mark.parametrize("bad", [True, False, 1.9, 2.0, "2"])
def test_the_tools_schema_refuses_a_non_integer_page_and_never_reaches_the_library(owner, field, bad):
    """Codex library r3 #1: pydantic must not turn true into page 1 (or 1.9/"2" into anything) before the body runs."""
    import pydantic
    calls = []
    db = FakeDB()

    def connect():
        calls.append(1)
        return db.connect()
    recall = build_recall_video_tool(library=connect)
    with pytest.raises(pydantic.ValidationError):
        recall.invoke({"words": "x", field: bad})
    assert calls == []
    assert recall.args_schema.model_json_schema()["properties"][field]["type"] == "integer"


def test_a_source_left_out_is_left_out_of_the_count_too():
    from aerys_v2.video_library import recall, record_watch
    db = FakeDB()
    for cid, source in (("a" * 16, "discord"), ("b" * 16, "desktop")):
        record_watch(db.connect, clip_id=cid, person_id="p", source=source, link=source, duration=1.0, timeline="lights")
    assert recall(db.connect, person_id="p", words="lights")["total"] == 2
    left = recall(db.connect, person_id="p", words="lights", without="desktop")
    assert left["total"] == 1 and [e["source"] for e in left["entries"]] == ["discord"]
