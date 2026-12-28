"""#305 step 4 (owner 12/24 "sure"): part of a video on a card on his desktop, playing silently over and over. The forge
makes it (its own tests use real videos); here it is faked, and what reaches his desktop and what she is told is checked."""
import base64
import json

import httpx
import pytest

from aerys_v2.tools.show_card import PICTURE_BYTES, SHOWN, build_show_card_tool
from aerys_v2.tools.video import FORGE_WAIT_S, video_for_card

ONE = "https://cdn.discordapp.com/attachments/1/3/lights.mp4?ex=1&is=2&hm=3"
TWO = "https://cdn.discordapp.com/attachments/1/4/tonight.mp4?ex=1&is=2&hm=3"
IDS = {ONE: "a" * 16, TWO: "b" * 16}
WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8X" + b"p" * 500


class Forge:
    def __init__(self, answer=None, refuse=None, short=0, bad_link=False):
        self.answer, self.refuse, self.short, self.bad_link, self.cuts = answer, refuse, short, bad_link, []

    def __call__(self, q):
        assert q.headers["Authorization"] == "Bearer k"
        if q.url.path == "/clips":
            return httpx.Response(400, json={"error": "the link has expired"}) if self.bad_link else httpx.Response(200, json={"id": IDS[json.loads(q.content)["url"]]})
        if q.url.path.endswith("/cut"):
            self.cuts.append((q.url.path.split("/")[2], json.loads(q.content)))
            if self.refuse:
                return httpx.Response(400, json={"error": self.refuse})
            return httpx.Response(200, json=self.answer or {"file": "loop-1.webp", "bytes": len(WEBP)})
        return httpx.Response(200, content=WEBP[:len(WEBP) - self.short])


def show(forge, **piece):
    desk = []

    def post(url, body):
        desk.append(body["card"]); return httpx.Response(200, json={"shown": True})
    t = build_show_card_tool(mirror_url="http://desk", post=post, video_piece=video_for_card(
        base_url="http://forge:8397", token="k", max_bytes=PICTURE_BYTES, client=httpx.Client(transport=httpx.MockTransport(forge))))
    return t.invoke({"title": "The lights", "size": "large", "items": [{"t": "picture", **piece}]}), desk


def test_a_part_goes_up_as_a_loop():
    f = Forge()
    out, desk = show(f, video=ONE, start="0:03", end="8", caption="last night", url="https://else.where/x.png", file="also.png")
    assert out == f'{SHOWN} (1 card): "The lights".'
    assert f.cuts == [("a" * 16, {"loop": True, "start": 3.0, "end": 8.0, "wait_s": FORGE_WAIT_S, "max_bytes": PICTURE_BYTES})]
    assert desk[0]["items"] == [{"t": "picture", "data": base64.b64encode(WEBP).decode(), "caption": "last night"}], "only the bytes: his desktop never fetches her link"


def test_one_moment_or_two_side_by_side():
    f = Forge(answer={"file": "still-1.jpg", "bytes": len(WEBP)})
    assert show(f, video=ONE, at="0:05")[0].startswith(SHOWN) and f.cuts[0][1]["still"] == 5.0 and "loop" not in f.cuts[0][1]
    show(f, video=ONE, at="5", beside_video=TWO, beside_at="0:02")
    assert f.cuts[1] == ("a" * 16, {"still": 5.0, "beside": "b" * 16, "beside_still": 2.0, "wait_s": FORGE_WAIT_S, "max_bytes": PICTURE_BYTES})
    show(f, video=ONE, at="5", beside_at="9")
    assert f.cuts[2][1]["beside"] == "a" * 16, "another moment of the same video"


@pytest.mark.parametrize("forge,piece,said", [
    (Forge(), {"video": ONE, "start": "soon"}, "can't be read"), (Forge(), {"video": ONE, "at": "3", "start": "1"}, "not both"),
    (Forge(), {"video": ONE, "at": "3", "beside_video": TWO}, "need a time in each video"), (Forge(), {"video": ONE, "beside_at": "3"}, "need a time in each video"),
    (Forge(bad_link=True), {"video": ONE}, "Couldn't prepare the video: the link has expired; nothing went up."),
    (Forge(refuse="0:20.0 to 0:30.0 has nothing in it\nOn his screen now"), {"video": ONE}, "has nothing in it On his screen now; nothing went up."),
    (Forge(answer={"too_big": True, "would_fit_s": 41.3}), {"video": ONE}, "about 41 seconds of it would fit"),
    (Forge(answer={"what": 1}), {"video": ONE}, "couldn't read the forge's answer"), (Forge(short=3), {"video": ONE}, "didn't come across whole")])
def test_when_it_cant_be_nothing_goes_up_and_she_knows_why(forge, piece, said):
    out, desk = show(forge, **piece)
    assert out.startswith("Not done: ") and said in out and "\n" not in out and not desk


def test_without_the_video_machine_she_isnt_told_of_it_and_a_try_is_answered():
    t = build_show_card_tool(mirror_url="http://desk", post=lambda *a: pytest.fail("nothing may go up"))
    assert "beside_video" not in t.description
    assert "isn't set up here" in t.invoke({"title": "x", "items": [{"t": "picture", "video": ONE}]})


def _card_tool(**over):
    from aerys_v2 import factory
    from aerys_v2.config import Settings
    base = dict(_env_file=None, anthropic_api_key="x", eyes_url="http://forge:8397", eyes_token="k", owner_person_id="o", ha_token="h", panel_mirror_url="http://desk")
    tools = {t.name: t for t in factory._action_tools_armed(Settings(**{**base, **over}))}
    return tools["show_card"].description


def test_wired_with_her_other_clips_and_off_changes_nothing():
    on, off = _card_tool(video_clips=True), _card_tool()
    assert '"video": "https://...", "start": "0:03"' in on and "beside_video" not in off
    a = on.index('{"t": "picture", "video"'); b = on.index("(send_video_clip).") + len("(send_video_clip).")
    assert " ".join((on[:a] + on[b:]).split()) == " ".join(off.split()), "one more kind of picture, nothing else"
    assert "beside_video" not in _card_tool(video_clips=True, eyes_url="")


def test_the_honesty_check_reads_it_as_part_of_a_video():
    from aerys_v2.honesty_judge import WORDS
    assert "[picture: part of a video]" in WORDS["show_card"]({"title": "x", "items": [{"t": "picture", "video": ONE}]})


def test_a_loop_shorter_than_asked_or_an_earlier_picture_is_said():
    out, desk = show(Forge(answer={"file": "loop-1.webp", "bytes": len(WEBP), "ran_outside_the_video": True, "duration": 20.0}), video=ONE, end="30")
    assert desk and out == f'{SHOWN} (1 card): "The lights".\nThe video runs only from 0:00 to 0:20.0, so the loop does too.'
    out, _ = show(Forge(answer={"file": "still-1.jpg", "bytes": len(WEBP), "at": 4.0, "duration": 20.0}), video=ONE, at="7")
    assert out.endswith("\nShowing at 0:07.0 is the picture from 0:04.0.")
