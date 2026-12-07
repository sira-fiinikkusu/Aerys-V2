"""#305 step 2 (owner 12/06 23:01-23:03, "this works yes"): her video library and Grab. A whole look at a video writes
its entry (per person, like her memory); grab_still keeps one full-size frame in that entry and shows it to her;
recall_video brings an entry back with its stills as pictures. The database is faked here at the cursor; the SQL itself
is checked against Postgres separately (see the commit's notes)."""
import base64
import datetime as dt
import json

import httpx
import pytest

from aerys_v2.tools import video as video_mod
from aerys_v2.tools.video import build_grab_still_tool, build_recall_video_tool, build_watch_video_tool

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
    """Just enough of v2_video_library / v2_video_stills, keyed the way the SQL is."""

    def __init__(self, fail=False):
        self.entries, self.stills, self.fail = {}, [], fail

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
            vid, who, source, link, duration, tl = params
            if vid in db.entries:
                db.entries[vid].update(timeline=tl, link=link, last_seen=dt.datetime(2026, 12, 7, 1))
            else:
                db.entries[vid] = dict(person_id=who, source=source, link=link, duration=duration, timeline=tl,
                                       summary="", first_seen=dt.datetime(2026, 12, 6, 23), last_seen=dt.datetime(2026, 12, 6, 23))
            self.rows = []
        elif s.startswith("INSERT INTO v2_video_stills"):
            at_s, caption, jpeg, vid, who = params
            e = db.entries.get(vid)
            if e and e["person_id"] == who:
                db.stills.append(dict(id=len(db.stills) + 1, video_id=vid, at_s=at_s, caption=caption, jpeg=jpeg))
                self.rows = [(len(db.stills),)]
            else:
                self.rows = []
        elif s.startswith("SELECT id, source"):
            who, *likes, limit = params
            terms = [x[1:-1].replace("\\%", "%").replace("\\_", "_").replace("\\\\", "\\") for x in likes]
            hits = [(vid, e) for vid, e in db.entries.items() if e["person_id"] == who
                    and all(t in (e["timeline"] + " " + e["summary"] + " " + e["link"]).lower() for t in terms)]
            hits.sort(key=lambda h: h[1]["last_seen"], reverse=True)
            self.rows = [(vid, e["source"], e["duration"], e["timeline"], e["summary"], e["first_seen"], e["last_seen"])
                         for vid, e in hits[:limit]]
        elif s.startswith("SELECT at_s"):
            vid, limit = params
            self.rows = [(x["at_s"], x["caption"], x["jpeg"]) for x in sorted(db.stills, key=lambda x: x["at_s"])
                         if x["video_id"] == vid][:limit]
        else:
            raise AssertionError(f"unexpected SQL: {s}")

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return list(self.rows)


class FakeForge:
    def __init__(self, still_status=200):
        self.requests, self.still_status = [], still_status

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.headers["Authorization"] == "Bearer k"
        p = request.url.path
        if p == "/clips":
            return httpx.Response(200, json={"id": CID, "duration": 11.0})
        if p == f"/clips/{CID}/still":
            if self.still_status != 200:
                return httpx.Response(self.still_status, json={"error": "0:30 is past the end (0:11)"})
            at = json.loads(request.content)["at"]
            return httpx.Response(200, json={"id": CID, "asked": at, "t": 5.04, "at": "0:05.0", "px": 1280, "jpeg": JPEG})
        return httpx.Response(200, json=LOOK)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setattr(video_mod, "_caller", lambda: "owner-id")


def _tools(db, forge):
    lib = db.connect
    return (build_watch_video_tool(base_url="http://forge:8397", token="k", client=forge.client(), library=lib),
            build_grab_still_tool(base_url="http://forge:8397", token="k", library=lib, client=forge.client()),
            build_recall_video_tool(library=lib))


def test_a_whole_look_writes_the_entry_and_tells_her_it_is_kept(owner):
    db, forge = FakeDB(), FakeForge()
    watch, _, _ = _tools(db, forge)
    out = watch.invoke({"url": VIDEO})
    e = db.entries[CID]
    assert e["person_id"] == "owner-id" and e["link"] == VIDEO and e["duration"] == 11.0
    assert "look at the lights" in e["timeline"] and "Kept in your video library" in out[0]["text"]


def test_a_zoom_does_not_overwrite_the_entry(owner):
    db, forge = FakeDB(), FakeForge()
    watch, _, _ = _tools(db, forge)
    watch.invoke({"url": VIDEO, "start": "0:02", "end": "0:04"})
    assert db.entries == {}, "only a whole-clip look is the library's timeline"


def test_a_library_that_is_down_never_stops_her_watching(owner):
    db, forge = FakeDB(fail=True), FakeForge()
    watch, _, _ = _tools(db, forge)
    out = watch.invoke({"url": VIDEO})
    assert [b["type"] for b in out] == ["text", "image"] and "couldn't be written just now" in out[0]["text"]


def test_grab_keeps_the_real_frame_time_and_shows_the_still(owner):
    db, forge = FakeDB(), FakeForge()
    watch, grab, _ = _tools(db, forge)
    watch.invoke({"url": VIDEO})
    out = grab.invoke({"url": VIDEO, "at": "0:05", "caption": "the porch lights"})
    assert json.loads(forge.requests[-1].content) == {"at": 5.0}
    assert db.stills == [dict(id=1, video_id=CID, at_s=5.04, caption="the porch lights", jpeg=JPEG_BYTES)]
    assert out[0]["text"].startswith("Kept still #1 from 0:05.0") and out[1]["source"]["data"] == JPEG


def test_grab_before_a_whole_watch_is_refused_and_says_what_to_do(owner):
    db, forge = FakeDB(), FakeForge()
    _, grab, _ = _tools(db, forge)
    out = grab.invoke({"url": VIDEO, "at": "5"})
    assert out.startswith("Couldn't keep the still") and "Watch the whole video first" in out and db.stills == []


def test_a_still_never_joins_another_persons_entry(monkeypatch):
    db, forge = FakeDB(), FakeForge()
    watch, grab, _ = _tools(db, forge)
    monkeypatch.setattr(video_mod, "_caller", lambda: "friend-id")
    watch.invoke({"url": VIDEO})
    monkeypatch.setattr(video_mod, "_caller", lambda: "owner-id")
    out = grab.invoke({"url": VIDEO, "at": "5"})
    assert out.startswith("Couldn't keep the still") and db.stills == []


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
    assert out[0]["text"].startswith("Video first watched 2026-12-06 (11 s)") and "1 kept still(s) below." in out[0]["text"]
    assert out[1]["text"] == "Still from 0:05.0: porch" and out[2]["source"]["data"] == JPEG
    assert recall.invoke({"words": "fireworks"}) == "No video in your library matches those words."


def test_recall_is_per_person(monkeypatch):
    db, forge = FakeDB(), FakeForge()
    watch, _, recall = _tools(db, forge)
    monkeypatch.setattr(video_mod, "_caller", lambda: "owner-id")
    watch.invoke({"url": VIDEO})
    monkeypatch.setattr(video_mod, "_caller", lambda: "friend-id")
    assert recall.invoke({"words": "lights"}) == "No video in your library matches those words."


def test_no_caller_no_library(monkeypatch):
    db, forge = FakeDB(), FakeForge()
    watch, grab, recall = _tools(db, forge)
    monkeypatch.setattr(video_mod, "_caller", lambda: "")
    watch.invoke({"url": VIDEO})
    assert db.entries == {}
    assert grab.invoke({"url": VIDEO, "at": "5"}).startswith("Couldn't keep a still: this turn has no one")
    assert recall.invoke({"words": "x"}).startswith("Couldn't search your video library")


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
