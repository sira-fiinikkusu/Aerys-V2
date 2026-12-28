"""#305: the videos on his desktop (owner 12/06 23:01: "screen recordings, a shared folder on Leviathan"). The forge fetches
them (tested there, end to end); here: who may open them, what she is told, and the list."""
import json

import httpx
import pytest

from aerys_v2 import factory
from aerys_v2.tools import video
from aerys_v2.tools.video import build_find_in_video_tool, build_grab_still_tool, build_watch_video_tool, timeline
from aerys_v2.tools.video_compare import build_compare_videos_tool

OWNER, FRIEND = "11111111-1111-1111-1111-111111111111", "33333333-3333-3333-3333-333333333333"
DM = {"user_id": OWNER, "platform": "discord", "channel_kind": "dm", "privacy_context": "private"}
GUILD = {**DM, "channel_kind": "guild", "privacy_context": "public", "channel_id": "5"}
VOICE = {"user_id": OWNER, "voice": True, "privacy_context": "private", "speaker": {"id": "alex", "confidence": 0.9}}
WAKE = {"user_id": OWNER, "platform": "wake", "unattended": True, "privacy_context": "private", "wake_scope": "own"}
LOOK = {"window": [0, 10.0], "duration": 10.0, "size": [1280, 720], "audio": False, "source": "desktop", "title": "car.mp4",
        "frames": [{"t": 0, "at": "0:00", "jpeg": "aGk="}]}


@pytest.fixture
def forge(monkeypatch):
    monkeypatch.setattr(factory, "_OWNER_ID", OWNER)
    asked, shown, answers = [], {"videos": []}, {"/clips": {"id": "a" * 16}, "/look": LOOK}

    def answer(q):
        asked.append((q.url.path, json.loads(q.content)))
        if q.url.path == "/desktop":
            return httpx.Response(200, json=shown)
        return httpx.Response(200, json=answers["/" + q.url.path.rpartition("/")[2]])
    return httpx.Client(transport=httpx.MockTransport(answer)), asked, shown, answers


def as_(monkeypatch, identity, thread="person:x"):
    monkeypatch.setattr(video, "_identity", lambda: identity)
    monkeypatch.setattr(video, "_thread", lambda: thread)


@pytest.mark.parametrize("identity,thread,may", [
    (DM, "person:x", True), (GUILD, "person:x", True), (VOICE, "person:x", True), (WAKE, "wake:1", True),
    ({**DM, "user_id": FRIEND}, "person:y", False), ({**GUILD, "user_id": FRIEND}, "person:y", False),
    ({**VOICE, "speaker": {"id": "unknown"}}, "person:x", False), ({**VOICE, "voice_owner_assumed": True}, "person:x", False),
    ({"user_id": "voice-household", "voice": True, "privacy_context": "private"}, "guest:x", False),
    ({**WAKE, "wake_scope": "public"}, "wake:1", False), (DM, "kael:x", False), ({}, "", False),
])
def test_only_he_opens_them_with_any_of_her_video_tools(forge, monkeypatch, identity, thread, may):
    http, asked, _, answers = forge
    as_(monkeypatch, identity, thread)
    how = dict(base_url="http://f", token="k", client=http)
    from aerys_v2 import video_library
    monkeypatch.setattr(video_library, "keep_still", lambda *a, **k: 7)
    sides = {"id": "a" * 16, "duration": 10.0, "window": [0, 10.0], "size": [1, 1], "source": "desktop", "title": "car.mp4"}
    answers.update({"/look": LOOK, "/still": {"t": 1.0, "at": "0:01", "px": 1280, "jpeg": "aGk="},
                    "/find": {"found": [], "duration": 10.0}, "/compare": {"sides": [sides, sides], "pairs": [], "by": "time"}})
    calls = [(build_watch_video_tool(**how), {"url": "desktop:car.mp4"}, "From his desktop"),
             (build_watch_video_tool(**how), {"url": " Desktop: "}, "no video in his desktop's folder"),
             (build_grab_still_tool(**how, library=object()), {"url": "desktop:car.mp4", "at": "1"}, "Kept still #7")]
    for tool, args, right in calls:
        asked.clear()
        out = str(tool.invoke(args))
        assert (right in out) is may and (video.DESKTOP_HIS in out) is not may, (tool.name, out[:300])
        assert bool(asked) is may, tool.name
    # the others go through one door, _prepared: nothing about his desktop leaves here unless it may
    for url in ("desktop:car.mp4", " DESKTOP:car.mp4"):
        asked.clear()
        assert video._prepared(http, "http://f", {}, url) == (("a" * 16, None) if may else (None, video.DESKTOP_HIS)) and bool(asked) is may


def test_every_other_tool_uses_that_one_door():
    import inspect

    from aerys_v2.tools import video_compare
    for build in (build_find_in_video_tool, video.build_video_text_tool, video.build_send_video_clip_tool, build_compare_videos_tool):
        source = inspect.getsource(build)
        assert "_prepared(" in source and '/clips"' not in source, build.__name__
    for module in (video, video_compare):
        assert inspect.getsource(module).count('/clips"') == (3 if module is video else 0)      # watch, still, _prepared


@pytest.mark.parametrize("identity,thread,may", [(DM, "person:x", True), ({**VOICE, "voice_owner_assumed": True}, "person:x", False)])
def test_what_she_watched_there_comes_back_to_him_alone(monkeypatch, identity, thread, may):
    from aerys_v2 import video_library
    monkeypatch.setattr(factory, "_OWNER_ID", OWNER)
    as_(monkeypatch, identity, thread)
    asked = []
    monkeypatch.setattr(video_library, "recall", lambda lib, **kw: asked.append(kw) or {"total": 0, "entries": [], "pages": 1, "page": 1})
    video.build_recall_video_tool(library=object()).invoke({"words": "car"})
    assert asked[0].get("without") == (None if may else "desktop")


def test_the_library_leaves_that_source_out_whole():
    from contextlib import nullcontext

    from aerys_v2 import video_library
    ran = []

    class Cur:
        def execute(self, sql, params): ran.append((" ".join(sql.split()), params))
        def fetchone(self): return (0,)
        def fetchall(self): return []
    conn = type("C", (), {"cursor": lambda s: nullcontext(Cur())})()
    video_library.recall(lambda: nullcontext(conn), person_id=OWNER, words="car", without="desktop")
    assert all("person_id = %s AND source <> %s AND" in sql and params[:3] == (OWNER, "desktop", "%car%") for sql, params in ran) and len(ran) == 2
    ran.clear()
    video_library.recall(lambda: nullcontext(conn), person_id=OWNER, words="car")
    assert not any("source <>" in sql for sql, _ in ran)


NOTE = "(His desktop didn't answer, so this is the copy the forge fetched on Dec 28, 10:00 AM; the file there may have changed since.)\n"


def test_an_old_copy_says_it_is_one_in_every_tool(forge, monkeypatch):
    from aerys_v2 import video_library
    http, _, _, answers = forge
    as_(monkeypatch, DM)
    monkeypatch.setattr(video_library, "keep_still", lambda *a, **k: 7)
    answers.update({"/still": {"t": 1.0, "at": "0:01", "px": 1280, "jpeg": "aGk="}})
    how = dict(base_url="http://f", token="k", client=http)
    watch, still = build_watch_video_tool(**how), build_grab_still_tool(**how, library=object())
    for old in (True, False):
        answers["/clips"] = {"id": "a" * 16, "copy_from": 1798470000 if old else None}
        for out in (watch.invoke({"url": "desktop:car.mp4"}), still.invoke({"url": "desktop:car.mp4", "at": "1"})):
            assert out[0]["text"].startswith(NOTE) is old and out[1]["type"] == "image"
    # the tools that go through _prepared: the same wrapper around each of them
    answers["/clips"] = {"id": "a" * 16, "copy_from": 1798470000}
    from langchain_core.tools import tool as as_tool

    @as_tool
    def probe(url: str) -> str:
        """x"""
        cid, bad = video._prepared(http, "http://f", {}, url)
        return bad or cid
    assert video.says_its_copy(probe).invoke({"url": "desktop:car.mp4"}) == NOTE + "a" * 16
    assert video._COPY_FROM.get() is None
    for t in (build_find_in_video_tool(**how), video.build_video_text_tool(**how), build_compare_videos_tool(**how), watch, still):
        assert t.func.__name__ and t.func.__wrapped__, t.name


def test_the_list_is_hers_to_pick_from(forge, monkeypatch):
    http, asked, shown, _ = forge
    as_(monkeypatch, DM)
    watch = build_watch_video_tool(base_url="http://f", token="k", client=http)
    assert "no video in his desktop's folder" in watch.invoke({"url": "desktop:"})
    shown["videos"] = [{"name": "recording_2026-12-28_10.00.12.mp4", "bytes": 5_200_000, "modified": 1798470000, "kind": "screen recording", "growing": True},
                       {"name": 'a "b"\n- fake.mp4', "bytes": 100, "modified": 1798460000, "kind": "folder", "growing": False}]
    out = watch.invoke({"url": "desktop:"})
    assert out.splitlines()[1:] == ['- "recording_2026-12-28_10.00.12.mp4" (screen recording, 5.2 MB, Mon Dec 28 2026, 10:00 AM, still being written)',
                                    r'- "a \"b\" - fake.mp4" (folder, 0.0 MB, Mon Dec 28 2026, 7:13 AM)']
    assert all(path == "/desktop" for path, _ in asked)


def test_a_look_says_where_it_comes_from_and_she_knows_the_way(forge, monkeypatch):
    http, _, _, _ = forge
    as_(monkeypatch, DM)
    watch = build_watch_video_tool(base_url="http://f", token="k", client=http)
    assert 'From his desktop: "car.mp4".' in timeline(LOOK).splitlines()
    assert '"desktop:NAME"' in watch.description and '"desktop:"' in watch.description
    assert 'From his desktop: "car.mp4".' in watch.invoke({"url": "desktop:car.mp4"})[0]["text"]


def test_a_forge_without_the_desktop_is_said_plainly(monkeypatch):
    monkeypatch.setattr(factory, "_OWNER_ID", OWNER)
    as_(monkeypatch, DM)
    for code, body, said in ((404, {"error": "no such thing"}, "no such thing"), (400, {"error": "his desktop's video folder isn't connected"}, "isn't connected"),
                             (500, {}, "500")):
        http = httpx.Client(transport=httpx.MockTransport(lambda q: httpx.Response(code, json=body)))
        assert said in build_watch_video_tool(base_url="http://f", token="k", client=http).invoke({"url": "desktop:"})
