"""#305: she watches videos herself (owner 12/06 20:46-20:55). The forge (aerys-eyes) does the heavy work; these
tests fake it with httpx.MockTransport and check what she gets: a timeline in time order and the frames as pictures,
carried through the plan adapter right after the tool's result line."""
import json

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from aerys_v2 import images
from aerys_v2.tools.video import build_watch_video_tool, parse_time, timeline

VIDEO = "https://cdn.discordapp.com/attachments/1/3/lights.mp4?ex=6b17&is=6b16&hm=8e9d"
JPEG = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAP"

LOOK = {
    "id": "0123456789abcdef", "duration": 11.0, "size": [720, 1280], "window": [0.0, 11.0], "frame_px": 512,
    "frames": [{"t": 0.1, "at": "0:00.1", "jpeg": JPEG}, {"t": 5.2, "at": "0:05.2", "jpeg": JPEG, "alike_to": "0:10.5"}],
    "near_duplicates_folded": 4, "speech": [{"start": 0.0, "end": 6.83, "text": "And so my fellow Americans", "sure": True}],
    "language": "english", "speech_error": "", "audio": True, "sounds": [{"start": 7.0, "end": 9.0, "what": "quiet"}],
    "scene_changes": [5.0], "sampled_every_s": 0.9, "gaps_between_samples": [],
}


class FakeForge:
    def __init__(self, look=None, prepare_status=200, look_status=200):
        self.requests = []
        self.look = look or LOOK
        self.prepare_status, self.look_status = prepare_status, look_status

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.headers["Authorization"] == "Bearer k"
        if request.url.path == "/clips":
            if self.prepare_status != 200:
                return httpx.Response(self.prepare_status, json={"error": "only Discord attachment links for now"})
            return httpx.Response(200, json={"id": "0123456789abcdef", "duration": 11.0})
        if self.look_status != 200:
            return httpx.Response(self.look_status, json={"error": "the window 0:20-0:30 is empty"})
        return httpx.Response(200, json=self.look)

    def tool(self):
        return build_watch_video_tool(base_url="http://forge:8397", token="k",
                                      client=httpx.Client(transport=httpx.MockTransport(self.handler)))


def test_times_read_as_clock_or_seconds():
    assert parse_time("1:05") == 65 and parse_time("83") == 83 and parse_time("0:04.5") == 4.5 and parse_time("") is None
    assert parse_time("1:02:03") == 3723 and parse_time("0:00:04.5") == 4.5 and parse_time("75:03") == 4503
    for bad in ("a minute in", "1:2:3:4", "1:", ":05", "-3", "1:02:"):
        with pytest.raises(ValueError):
            parse_time(bad)


def test_a_look_is_a_timeline_in_time_order_and_every_frame_a_picture():
    forge = FakeForge()
    out = forge.tool().invoke({"url": VIDEO})
    assert isinstance(out, list) and out[0]["type"] == "text"
    pictures = [b for b in out if b["type"] == "image"]
    assert len(pictures) == 2 and pictures[0]["source"] == {"type": "base64", "media_type": "image/jpeg", "data": JPEG}
    text = out[0]["text"]
    order = [text.index(x) for x in ('said: "And so', 'frame 1', "cuts to something new", "frame 2", "quiet")]
    assert order == sorted(order), text
    assert "samples up to 0:10.5 looked the same" in text and "4 more samples looked the same as the frame before them" in text
    assert "about every 0.9 s with no wide gaps" in text and "The pictures below are what you looked at." in text
    assert json.loads(forge.requests[0].content) == {"url": VIDEO}, "the link goes on EXACTLY, signature kept"


def test_a_zoom_sends_its_window_and_only_what_she_asked_for():
    forge = FakeForge(look={**LOOK, "window": [65.0, 80.0], "duration": 300.0, "gaps_between_samples": ["1:10-1:14"]})
    out = forge.tool().invoke({"url": VIDEO, "start": "1:05", "end": "1:20", "frames": 30})
    assert json.loads(forge.requests[1].content) == {"start": 65.0, "end": 80.0, "frames": 30}
    assert "it did not check between 1:10-1:14." in out[0]["text"]


FAILURES = [
    (dict(prepare_status=400), {"url": VIDEO}, "Couldn't prepare the video: only Discord attachment links"),
    (dict(look_status=400), {"url": VIDEO, "start": "20"}, "Couldn't look at the video: the window 0:20-0:30 is empty"),
    (dict(), {"url": VIDEO, "start": "soon"}, "Couldn't watch: that time can't be read"),
    (dict(), {"url": " "}, "Couldn't watch: no link was given."),
]


@pytest.mark.parametrize("forge_kw,args,said", FAILURES)
def test_failures_are_said_plainly_and_never_count_as_watched(forge_kw, args, said):
    """Codex 12/06: a failed watch must never back "I watched it" (her read-refusal classifier)."""
    from aerys_v2.service import _one_loop_done_kinds
    out = FakeForge(**forge_kw).tool().invoke(args)
    assert isinstance(out, str) and out.startswith(said), out
    assert _one_loop_done_kinds("watch_video", args, out) == frozenset()


def test_a_forge_that_is_down_is_said_and_never_counts_as_watched():
    from aerys_v2.service import _one_loop_done_kinds

    def down(request):
        raise httpx.ConnectError("refused")
    dead = build_watch_video_tool(base_url="http://forge:8397", token="k", client=httpx.Client(transport=httpx.MockTransport(down)))
    out = dead.invoke({"url": VIDEO})
    assert out.startswith("Couldn't reach the forge") and _one_loop_done_kinds("watch_video", {"url": VIDEO}, out) == frozenset()


def test_a_real_look_counts_as_watched():
    from aerys_v2.service import _one_loop_done_kinds
    out = FakeForge().tool().invoke({"url": VIDEO})
    assert _one_loop_done_kinds("watch_video", {"url": VIDEO}, out) == frozenset({"read"})


def test_unsure_speech_is_kept_and_marked_never_erased():
    text = timeline({**LOOK, "nearly_silent": True, "speech": [
        {"start": 0.0, "end": 10.0, "text": "awning.", "sure": False, "why": "the sound there is near silence"}]})
    assert 'maybe said, unsure (the sound there is near silence): "awning."' in text
    assert "nearly silent: no clear speech" in text and "Speech is in" not in text


def test_a_failed_scan_is_named_not_shown_as_nothing():
    text = timeline({**LOOK, "scene_changes": [], "scenes_error": "the scene-change scan failed"})
    assert "The cuts aren't marked: the scene-change scan failed." in text


def test_no_sound_and_no_speech_are_told_apart():
    assert "no sound track" in timeline({**LOOK, "audio": False, "speech": []})
    assert "No clear speech" in timeline({**LOOK, "speech": []})
    assert "nearly silent" in timeline({**LOOK, "speech": [], "nearly_silent": True})
    assert "No transcript: the transcript failed" in timeline({**LOOK, "speech": [], "speech_error": "the transcript failed: boom"})


def test_the_plan_adapter_carries_a_tools_pictures_right_after_its_result():
    from aerys_v2.oauth_model import _prompt_blocks

    blocks_out = FakeForge().tool().invoke({"url": VIDEO})
    prompt = [SystemMessage(content="soul"), HumanMessage(content="what do you think?"),
              AIMessage(content="", tool_calls=[{"id": "c1", "name": "watch_video", "args": {"url": VIDEO}}]),
              ToolMessage(content=blocks_out, tool_call_id="c1")]
    blocks = _prompt_blocks(prompt)
    kinds = [b["type"] for b in blocks]
    i = next(n for n, b in enumerate(blocks) if b["type"] == "text" and "[Tool result watch_video]" in b["text"])
    assert kinds[i + 1:i + 3] == ["image", "image"], kinds
    assert "frame 1" in blocks[i]["text"]


def test_the_text_only_lifeboat_is_told_it_has_not_seen_the_pictures():
    """Codex 12/06: stripping the pictures also strips the line that says she looked at them."""
    msgs = images.without_images([ToolMessage(content=FakeForge().tool().invoke({"url": VIDEO}), tool_call_id="c1")])
    blocks = msgs[0].content
    assert not any(isinstance(b, dict) and b.get("type") == "image" for b in blocks)
    assert "you have NOT seen them" in blocks[0]["text"]
    assert not any("what you looked at" in b.get("text", "") for b in blocks)


def test_a_request_never_carries_more_than_the_models_100_pictures():
    """Codex 12/06: the limit is per REQUEST; an earlier look's frames give way first, his photos never."""
    from aerys_v2.oauth_model import MODEL_MAX_PICTURES, _prompt_blocks
    pic = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": JPEG}}
    look1 = [{"type": "text", "text": "look one"}] + [pic] * 60
    look2 = [{"type": "text", "text": "look two"}] + [pic] * 60
    photo = HumanMessage(content=[{"type": "text", "text": "and this photo"}, pic])
    prompt = [SystemMessage(content="soul"), photo,
              AIMessage(content="", tool_calls=[{"id": "a", "name": "watch_video", "args": {"url": VIDEO}}]),
              ToolMessage(content=look1, tool_call_id="a"),
              AIMessage(content="", tool_calls=[{"id": "b", "name": "watch_video", "args": {"url": VIDEO, "start": "1"}}]),
              ToolMessage(content=look2, tool_call_id="b")]
    blocks = _prompt_blocks(prompt)
    assert sum(b["type"] == "image" for b in blocks) == MODEL_MAX_PICTURES == 100
    text = "".join(b.get("text", "") for b in blocks if b["type"] == "text")
    assert "pictures 1-21 of this result were left out" in text and "the 39 picture(s) that follow are the last 39" in text
    i = next(n for n, b in enumerate(blocks) if b["type"] == "text" and "and this photo" in b["text"])
    assert blocks[i + 1]["type"] == "image", "his photo stays"


def test_with_watching_on_the_video_note_carries_the_link_for_the_tool():
    out = images.inline_current_images([HumanMessage(content=f"old {VIDEO}"), AIMessage(content="ok"),
                                        HumanMessage(content=f"look {VIDEO}")], fetch=lambda u: None, watch=True)
    assert out[-1].content == f"look [a video was attached: watch it yourself with watch_video, link: {VIDEO} ]"
    assert "watch_video can look at it again" in out[0].content and VIDEO in out[0].content
    plain = images.inline_current_images([HumanMessage(content=f"look {VIDEO}")], fetch=lambda u: None)
    assert plain[-1].content == f"look {images.VIDEO_NOTE}", "without the tool, the note never points at it"


def test_analyze_image_points_a_video_to_watch_video_when_it_exists():
    from aerys_v2.tools.media import build_analyze_image_tool

    sent = []
    vision = build_analyze_image_tool(api_key="or-key", watch_video=True,
                                      client=httpx.Client(transport=httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(500))))
    out = vision.invoke({"url": VIDEO})
    assert sent == [] and "watch it with watch_video" in out


def test_the_factory_builds_watch_video_only_with_the_forge_and_its_key():
    from aerys_v2 import factory
    from aerys_v2.config import Settings

    names = lambda s: {t.name for t in factory._action_tools_armed(s)}
    assert "watch_video" not in names(Settings(_env_file=None, anthropic_api_key="x"))
    assert "watch_video" in names(Settings(_env_file=None, anthropic_api_key="x", eyes_url="http://forge:8397", eyes_token="k"))


def test_the_action_graph_turns_the_video_note_on_only_with_the_tool_bound(monkeypatch):
    from aerys_v2 import factory
    seen = {}
    real = factory._action_prompt_builder

    def spy(*a, **kw):
        seen["watch"] = kw.get("watch_video")
        return real(*a, **kw)
    monkeypatch.setattr(factory, "_action_prompt_builder", spy)
    from aerys_v2.action_loop import build_agent_action_graph
    from aerys_v2.tools.video import build_watch_video_tool
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from aerys_v2.action_loop import AgentToolModels
    m = FakeListChatModel(responses=["ok"])
    build_agent_action_graph(AgentToolModels(m, (m, False), (m, False)), "soul",
                             [build_watch_video_tool(base_url="http://f", token="k")])
    assert seen.get("watch") is True


def test_his_own_pictures_give_way_last_and_the_line_says_so():
    """Codex 12/06 r2: no request ever carries more than 100 pictures, even from his own messages."""
    from aerys_v2.oauth_model import _prompt_blocks
    pic = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": JPEG}}
    prompt = [SystemMessage(content="soul"), HumanMessage(content=[{"type": "text", "text": "so many"}] + [pic] * 101)]
    blocks = _prompt_blocks(prompt)
    assert sum(b["type"] == "image" for b in blocks) == 100
    assert "1 of his pictures here were left out" in "".join(b.get("text", "") for b in blocks)


def test_a_window_past_the_end_and_an_empty_window_are_said():
    assert "you asked past the end" in timeline({**LOOK, "window": [8.0, 11.0], "window_ran_past_the_end": True})
    empty = timeline({**LOOK, "frames": [], "window": [0.98, 0.99]})
    assert "returned no frames" in empty and "Nothing in this window was checked." in empty and "no wide gaps" not in empty
    assert "you asked past the end" in timeline({**LOOK, "duration": 1.0, "window": [0.0, 1.0], "window_ran_past_the_end": True})
