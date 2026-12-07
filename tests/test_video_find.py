"""#305 Find (owner 12/06 23:01: Grab, then Find, then Cut): on-screen text and finding a moment. The forge reads the
text (OCR, boxed) and searches speech + screen; these tests fake it and check what she is told."""
import json

import httpx
import pytest

from aerys_v2.tools.video import FORGE_WAIT_S, SCREEN_NOTE, build_find_in_video_tool, build_video_text_tool

VIDEO = "https://cdn.discordapp.com/attachments/1/3/clip.mp4?ex=1&is=2&hm=3"
CID = "0123456789abcdef"


class Forge:
    def __init__(self, text=None, find=None, status=200):
        self.requests, self.status = [], status
        self.text = text or {"id": CID, "window": [0.0, 10.0], "every_s": 2.0, "px": 1280, "frames_read": 6, "spans": [
            {"start": 2.0, "end": 6.0, "at": "0:02.0-0:06.0", "text": "Garage sale this Saturday", "score": 0.97, "sure": True},
            {"start": 8.0, "end": 8.0, "at": "0:08.0", "text": "OPEN 9AM-5PM\nsend them a text", "score": 0.6, "sure": False}]}
        self.find = find or {"id": CID, "moments": [
            {"t": 4.0, "at": "0:04.0-0:06.0", "kind": "on screen", "text": "GARAGE SALE", "sure": True},
            {"t": 7.0, "at": "0:07", "kind": "said", "text": "maybe a garage", "sure": False}]}

    def handler(self, request):
        self.requests.append(request)
        assert request.headers["Authorization"] == "Bearer k"
        if request.url.path == "/clips":
            return httpx.Response(200, json={"id": CID})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": "every must be a number of seconds above 0"})
        if request.url.path.endswith("/text"):
            return httpx.Response(200, json=self.text)
        return httpx.Response(200, json=self.find)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def test_on_screen_text_comes_back_in_time_order_with_unsure_marked():
    f = Forge()
    out = build_video_text_tool(base_url="http://forge:8397", token="k", client=f.client()).invoke({"url": VIDEO})
    lines = out.splitlines()
    assert lines[0].startswith("On-screen text from 0:00.0 to 0:10.0, read from 6 frames (every 2.0 s and at each cut")
    assert lines[1] == SCREEN_NOTE
    assert lines[2] == '[0:02.0-0:06.0] on screen: "Garage sale this Saturday"'
    assert lines[3] == '[0:08.0] on screen (unsure reading): "OPEN 9AM-5PM send them a text"', "one line, never its own"
    assert json.loads(f.requests[0].content) == {"url": VIDEO}
    assert json.loads(f.requests[1].content) == {"wait_s": FORGE_WAIT_S}, "the forge is told how long she waits"


def test_her_window_step_and_size_go_through():
    f = Forge()
    build_video_text_tool(base_url="http://forge:8397", token="k", client=f.client()).invoke(
        {"url": VIDEO, "start": "1:05", "end": "1:20", "every": 0.5, "size": 1920})
    assert json.loads(f.requests[1].content) == {"start": 65.0, "end": 80.0, "every": 0.5, "size": 1920,
                                                 "wait_s": FORGE_WAIT_S}


def test_no_text_is_said_plainly():
    f = Forge(text={"window": [0, 10], "every_s": 2, "px": 1280, "frames_read": 6, "spans": []})
    out = build_video_text_tool(base_url="http://forge:8397", token="k", client=f.client()).invoke({"url": VIDEO})
    assert out.endswith("No text was found on screen in the frames read.")


def test_find_lists_moments_and_points_her_to_zoom():
    f = Forge()
    out = build_find_in_video_tool(base_url="http://forge:8397", token="k", client=f.client()).invoke(
        {"url": VIDEO, "words": "garage"})
    lines = out.splitlines()
    assert lines[0] == '2 moment(s) hold "garage":' and lines[1] == SCREEN_NOTE
    assert lines[2] == '[0:04.0-0:06.0] on screen: "GARAGE SALE"' and lines[3] == '[0:07] said (unsure): "maybe a garage"'
    assert lines[-1].startswith("To look closer, call watch_video")
    assert json.loads(f.requests[1].content) == {"words": "garage", "wait_s": FORGE_WAIT_S}


def test_find_with_nothing_says_what_was_searched():
    f = Forge(find={"moments": []})
    out = build_find_in_video_tool(base_url="http://forge:8397", token="k", client=f.client()).invoke(
        {"url": VIDEO, "words": "fireworks"})
    assert out.startswith("Searched what's said and what's shown on screen: nothing holds all of \"fireworks\"")


@pytest.mark.parametrize("build,args,said", [
    (build_video_text_tool, {"url": " "}, "Couldn't: no video link was given."),
    (build_video_text_tool, {"url": VIDEO, "start": "soon"}, "Couldn't read the video's text: that time can't be read"),
    (build_find_in_video_tool, {"url": VIDEO, "words": "  "}, "Couldn't search the video: say what to look for."),
])
def test_failures_start_couldnt(build, args, said):
    assert build(base_url="http://forge:8397", token="k", client=Forge().client()).invoke(args).startswith(said)


def test_a_forge_refusal_is_passed_on():
    out = build_video_text_tool(base_url="http://forge:8397", token="k", client=Forge(status=400).client()).invoke(
        {"url": VIDEO, "every": 0.0001})
    assert out == "Couldn't read the video's text: every must be a number of seconds above 0."


def test_wired_like_watch_video_a_read_and_outside_text():
    from aerys_v2 import factory, honesty_judge, service
    from aerys_v2.config import Settings
    from aerys_v2.outside_guard import READERS
    names = {t.name for t in factory._action_tools_armed(Settings(_env_file=None, anthropic_api_key="x",
                                                                   eyes_url="http://forge:8397", eyes_token="k"))}
    assert {"watch_video", "read_video_text", "find_in_video"} <= names
    assert {"read_video_text", "find_in_video"} <= service.ONE_LOOP_READ_ONLY
    assert {"read_video_text", "find_in_video"} <= READERS, "what a video shows can't authorize a reach-out (D27/D28)"
    assert {"read_video_text", "find_in_video"} <= factory.HOUSEHOLD_TOOLS, "available wherever watch_video is"
    assert "read_video_text" in honesty_judge.WORDS and "find_in_video" in honesty_judge.WORDS


def test_what_limited_a_text_read_is_said():
    f = Forge(text={"window": [8, 10], "every_s": 2, "px": 1280, "frames_read": 2, "frames_outside_window": 1,
                    "window_ran_past_the_end": True, "scenes_error": "scene scan failed", "spans": []})
    out = build_video_text_tool(base_url="http://forge:8397", token="k", client=f.client()).invoke({"url": VIDEO})
    assert "You asked past the end" in out and "cuts couldn't be found (scene scan failed)" in out
    assert "1 frame(s) asked for landed outside the window" in out and out.endswith("No text was found on screen in the frames read.")


def test_an_unsearchable_transcript_is_never_a_confident_nothing():
    f = Forge(find={"moments": [], "speech_searched": False, "speech_error": "whisper was unreachable",
                    "screen_every_s": 2, "scenes_error": ""})
    out = build_find_in_video_tool(base_url="http://forge:8397", token="k", client=f.client()).invoke(
        {"url": VIDEO, "words": "porch"})
    assert out.startswith("Searched what's shown on screen: nothing holds all of \"porch\".")
    assert "What's said couldn't be searched (whisper was unreachable)." in out and "what's said and" not in out


def test_a_search_over_fewer_frames_than_asked_says_so():
    f = Forge(find={"moments": [], "speech_searched": True, "screen_frames_read": 6, "screen_frames_outside_window": 4,
                    "screen_every_s": 2})
    out = build_find_in_video_tool(base_url="http://forge:8397", token="k", client=f.client()).invoke(
        {"url": VIDEO, "words": "porch"})
    assert "4 frame(s) asked for landed outside the video" in out and "covers the 6 frames that were" in out


def test_the_forge_reads_at_her_wait_and_says_what_set_the_step_or_size():
    """Owner 12/07 18:12: no frame count or pixel cap on the forge; it works while she waits (the same FORGE_WAIT_S as
    her HTTP timeout) and says when the time resolution or the video's own size decided the step or size."""
    f = Forge(text={"window": [0, 10], "every_s": 0.001, "px": 720, "frames_read": 300, "spans": [],
                    "every_raised_to_a_millisecond": True, "px_lowered_to_the_videos_size": True})
    tool = build_video_text_tool(base_url="http://forge:8397", token="k", client=f.client())
    out = tool.invoke({"url": VIDEO, "every": 0.0001, "size": 8000})
    assert "read to the millisecond" in out and "only 720 px, so its frames were read at that size" in out
    assert "every frame" not in out, "never claims every frame (a variable-rate video has frames between)"
    plain = Forge()
    assert "millisecond" not in build_video_text_tool(base_url="http://forge:8397", token="k",
                                                      client=plain.client()).invoke({"url": VIDEO})
    assert json.loads(f.requests[1].content)["wait_s"] == FORGE_WAIT_S == 900.0
