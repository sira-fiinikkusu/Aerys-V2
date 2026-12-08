"""put_on_fridge (#292, owner 12/07 20:43): a photo sent to her goes up on the hallway planner's photo spot through
Home Assistant's own media upload. The fake below is Home Assistant's upload endpoint: it records exactly what landed,
so every test reads back the file, its name and the folder it was put in."""
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolRuntime

from aerys_v2.images import TURN_IMAGES, with_turn_images
from aerys_v2.tools.fridge import NAME_MAX, build_fridge_tool, file_name, sent_links

ALBUM = "media-source://media_source/local/fridge_photos"
NOW = datetime(2026, 12, 8, 14, 15, 3, tzinfo=ZoneInfo("America/New_York"))
LINK = ("https://cdn.discordapp.com/attachments/1000/2000/beach.jpg"
        "?ex=6756a1b2&is=67555032&hm=0f1e2d3c4b5a69788796a5b4c3d2e1f0")


JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 4096 + b"a phone photo"     # recognised by its first bytes, sent as is
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 2048


class FakeHA:
    def __init__(self, status=200, down=False):
        self.status, self.down, self.uploads, self.auth = status, down, [], []

    def handler(self, request):
        if self.down:
            raise httpx.ConnectError("no route", request=request)
        assert request.method == "POST" and request.url.path == "/api/media_source/local_source/upload"
        self.auth.append(request.headers["authorization"])
        body = request.content
        ctype = request.headers["content-type"]
        boundary = ctype.split("boundary=")[1].encode()
        parts = {}
        for part in body.split(b"--" + boundary)[1:-1]:
            head, _, data = part.strip(b"\r\n").partition(b"\r\n\r\n")
            name = head.split(b'name="')[1].split(b'"')[0].decode()
            fname = head.split(b'filename="')[1].split(b'"')[0].decode() if b"filename=" in head else None
            parts[name] = (fname, data)
        self.uploads.append(parts)
        if self.status != 200:
            return httpx.Response(self.status, text="not allowed")
        return httpx.Response(200, json={"media_content_id": ALBUM + "/" + parts["file"][0]})


def rt(*messages):
    """The conversation the tool runs in (what was sent to her)."""
    return ToolRuntime(state={"messages": list(messages)}, context=None, stream_writer=lambda *_: None, store=None,
                       config={"configurable": {"thread_id": "t"}}, tool_call_id="c1")


SENT = rt(HumanMessage(content=f"put this on the fridge {LINK}"))


def run(t, runtime=SENT, **args):
    return t.func(runtime=runtime, **args)


def tool(ha, fetch=lambda url: JPEG):
    return build_fridge_tool(base_url="http://ha.local:8123", token="house-token", album=ALBUM,
                             client=httpx.Client(transport=httpx.MockTransport(ha.handler)), fetch=fetch,
                             now_fn=lambda: NOW)


def test_a_discord_photo_goes_up_exactly_as_sent_and_named():
    ha, asked = FakeHA(), []
    t = tool(ha, fetch=lambda url: asked.append(url) or JPEG)
    out = run(t, url=LINK, name="beach day!!")
    digest = __import__("hashlib").sha256(JPEG).hexdigest()[:8]
    assert out.startswith(f"ON THE FRIDGE: '2026-12-08 141503 beach day {digest}.jpg'")
    assert asked == [LINK], "the link exactly as sent, signature kept"
    up = ha.uploads[0]
    assert up["media_content_id"] == (None, ALBUM.encode()) and ha.auth == ["Bearer house-token"]
    assert up["file"] == (f"2026-12-08 141503 beach day {digest}.jpg", JPEG), "the bytes as sent, nothing changed"


def test_a_telegram_photo_in_this_message_goes_up_without_a_link():
    ha = FakeHA()
    t = tool(ha, fetch=lambda url: pytest.fail("no fetch for a Telegram photo"))
    out = with_turn_images([("image/png", PNG)], run, t, runtime=rt(HumanMessage(content="[a photo] for the fridge")))
    digest = __import__("hashlib").sha256(PNG).hexdigest()[:8]
    assert out.startswith(f"ON THE FRIDGE: '2026-12-08 141503 {digest}.png'") and ha.uploads[0]["file"] == (f"2026-12-08 141503 {digest}.png", PNG)


@pytest.mark.parametrize("url", [
    "https://example.com/beach.jpg",                                     # a web image: not sent to her
    "http://cdn.discordapp.com/attachments/1/2/beach.jpg",               # not https
    "https://cdn.discordapp.com/attachments/1/2/clip.mp4?ex=1",          # a video
    "https://cdn.discordapp.com.evil.example/attachments/1/2/beach.jpg",
])
def test_only_a_photo_sent_on_discord_is_fetched(url):
    ha = FakeHA()
    t = tool(ha, fetch=lambda u: pytest.fail("must not fetch " + u))
    out = run(t, runtime=rt(HumanMessage(content=f"look {url}")), url=url)
    assert out.startswith("NOT DONE:") and not ha.uploads


def test_nothing_to_put_up_is_said():
    ha = FakeHA()
    assert TURN_IMAGES.get() == ()
    out = run(tool(ha), runtime=rt(HumanMessage(content="put it on the fridge")))
    assert out.startswith("NOT DONE: there's no photo") and not ha.uploads


def test_a_photo_that_did_not_load_or_is_not_a_photo_is_said():
    ha = FakeHA()
    assert run(tool(ha, fetch=lambda u: None), url=LINK).startswith("NOT DONE: the photo didn't load")
    assert run(tool(ha, fetch=lambda u: b"not a picture at all"), url=LINK).startswith("NOT DONE: that file isn't a photo")
    assert not ha.uploads


def test_home_assistant_refusing_or_unreachable_is_never_on_the_fridge():
    refused = FakeHA(status=401)
    out = run(tool(refused), url=LINK)
    assert out.startswith("NOT DONE: Home Assistant refused it (HTTP 401: not allowed)") and len(refused.uploads) == 1
    down = FakeHA(down=True)
    assert run(tool(down), url=LINK).startswith("NOT DONE: Home Assistant couldn't be reached")


def test_file_names_keep_only_plain_words_and_two_photos_never_share_one():
    assert file_name("../../etc/passwd", NOW, "jpg", "abcd1234") == ("2026-12-08 141503 etcpasswd abcd1234.jpg", False)
    assert file_name("  Sam's   birthday  ", NOW, "png", "abcd1234") == ("2026-12-08 141503 Sams birthday abcd1234.png", False)
    # Codex fridge r1 #1: the same second, the same words, two different photos: two names, neither replaces the other
    ha = FakeHA()
    t1, t2 = tool(ha, fetch=lambda u: JPEG), tool(ha, fetch=lambda u: JPEG + b"another photo")
    a, b = run(t1, url=LINK), run(t2, url=LINK)
    assert a.startswith("ON THE FRIDGE") and b.startswith("ON THE FRIDGE")
    assert ha.uploads[0]["file"][0] != ha.uploads[1]["file"][0]


def test_long_words_are_kept_whole_until_a_file_name_cannot_hold_them_and_then_it_says_so():
    # Codex fridge r1 #4: no cut of my own; only the file system's limit, and the answer says when it applied
    ok, short = file_name("x" * 61, NOW, "jpg", "abcd1234")
    assert "x" * 61 in ok and not short
    words = " ".join(["birthday"] * 40)
    name, short = file_name(words, NOW, "jpg", "abcd1234")
    assert short and len(name.encode()) <= NAME_MAX and name.endswith(" abcd1234.jpg") and "birthday birthday" in name
    ha = FakeHA()
    out = run(tool(ha), url=LINK, name=words)
    assert out.startswith("ON THE FRIDGE") and "(the words were shortened to fit a file name)" in out


def test_a_link_nobody_sent_is_never_fetched():
    """Codex fridge r1 #2: a CDN-shaped link from a tool's answer, a web page or her own words is not a photo sent to
    her; only a link in a person's message is."""
    ha = FakeHA()
    t = tool(ha, fetch=lambda u: pytest.fail("must not fetch " + u))
    for runtime in (rt(), rt(HumanMessage(content="put the beach one on the fridge"),
                              AIMessage(content=f"here it is {LINK}"), ToolMessage(content=f"page text {LINK}", tool_call_id="x"))):
        out = run(t, runtime=runtime, url=LINK)
        assert out.startswith("NOT DONE: that photo link isn't in anyone's message") and not ha.uploads
    assert sent_links({"messages": [HumanMessage(content=[{"type": "text", "text": f"see {LINK}"}])]}) == {LINK}


def test_a_link_that_is_not_a_url_is_said_never_raised():
    """Codex fridge r1 #3: a CDN-shaped link with a NUL in it."""
    ha = FakeHA()
    bad = LINK.replace("beach", "be\x00ach")
    out = run(tool(ha, fetch=lambda u: pytest.fail("no fetch")), runtime=rt(HumanMessage(content=bad)), url=bad)
    assert out.startswith("NOT DONE:") and not ha.uploads
