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
    "frames": [{"t": 0.1, "at": "0:00.1", "jpeg": JPEG}, {"t": 5.2, "at": "0:05.2", "jpeg": JPEG, "same_until": "0:10.5"}],
    "near_duplicates_dropped": 4, "speech": [{"start": 0.0, "end": 6.83, "text": "And so my fellow Americans"}],
    "language": "english", "speech_error": "", "audio": True, "sounds": [{"start": 7.0, "end": 9.0, "what": "quiet"}],
    "scene_changes": [5.0], "not_seen_yet": [],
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
    with pytest.raises(ValueError):
        parse_time("a minute in")


def test_a_look_is_a_timeline_in_time_order_and_every_frame_a_picture():
    forge = FakeForge()
    out = forge.tool().invoke({"url": VIDEO})
    assert isinstance(out, list) and out[0]["type"] == "text"
    pictures = [b for b in out if b["type"] == "image"]
    assert len(pictures) == 2 and pictures[0]["source"] == {"type": "base64", "media_type": "image/jpeg", "data": JPEG}
    text = out[0]["text"]
    order = [text.index(x) for x in ('said: "And so', 'frame 1', "cuts to something new", "frame 2", "quiet")]
    assert order == sorted(order), text
    assert "the picture holds to 0:10.5" in text and "4 near-identical frames skipped" in text
    assert "You have now seen the whole clip." in text and "describe them as yours" in text
    assert json.loads(forge.requests[0].content) == {"url": VIDEO}, "the link goes on EXACTLY, signature kept"


def test_a_zoom_sends_its_window_and_only_what_she_asked_for():
    forge = FakeForge(look={**LOOK, "window": [65.0, 80.0], "duration": 300.0, "not_seen_yet": ["0:00-1:05", "1:20-5:00"]})
    out = forge.tool().invoke({"url": VIDEO, "start": "1:05", "end": "1:20", "frames": 30})
    assert json.loads(forge.requests[1].content) == {"start": 65.0, "end": 80.0, "frames": 30}
    assert "Not seen yet: 0:00-1:05, 1:20-5:00." in out[0]["text"]


def test_failures_are_said_plainly_never_as_unseen_pictures():
    assert "couldn't be prepared: only Discord attachment links" in FakeForge(prepare_status=400).tool().invoke({"url": VIDEO})
    assert "the window 0:20-0:30 is empty" in FakeForge(look_status=400).tool().invoke({"url": VIDEO, "start": "20"})
    assert "couldn't read that time" in FakeForge().tool().invoke({"url": VIDEO, "start": "soon"})

    def down(request):
        raise httpx.ConnectError("refused")
    dead = build_watch_video_tool(base_url="http://forge:8397", token="k", client=httpx.Client(transport=httpx.MockTransport(down)))
    assert "didn't answer" in dead.invoke({"url": VIDEO})


def test_no_sound_and_no_speech_are_told_apart():
    assert "no sound track" in timeline({**LOOK, "audio": False, "speech": []})
    assert "No speech heard" in timeline({**LOOK, "speech": []})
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


def test_the_text_only_lifeboat_is_told_a_tools_pictures_were_there():
    msgs = images.without_images([ToolMessage(content=FakeForge().tool().invoke({"url": VIDEO}), tool_call_id="c1")])
    assert not any(isinstance(b, dict) and b.get("type") == "image" for b in msgs[0].content)
    assert "2 pictures came with this result" in msgs[0].content[-1]["text"]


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
