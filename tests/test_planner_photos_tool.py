"""put_on_planner (#292, named put_on_fridge until 12/08 18:42, owner 12/07 20:43): a photo sent to her goes up on the hallway planner's photo spot through
Home Assistant's own media upload. The fake below is Home Assistant's upload endpoint: it records exactly what landed,
so every test reads back the file, its name and the folder it was put in."""
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolRuntime

from aerys_v2 import images
from aerys_v2.images import TURN_IMAGES, note_sent_photos, was_sent, with_turn_images
from aerys_v2.tools.planner_photos import NAME_MAX, build_planner_photo_tool, file_name

ALBUM = "media-source://media_source/local/hallway_photos"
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


@pytest.fixture(autouse=True)
def _sent(monkeypatch):
    """Each test starts with nothing sent; LINK was sent on thread 't' (as service.ask records a person's turn)."""
    monkeypatch.setattr(images, "_SENT", {})
    monkeypatch.setattr(images, "_expiry_of", lambda link: 4102444800.0)     # 2100: not expired
    note_sent_photos("t", f"put this on the planner {LINK}")


def rt(*messages, thread="t"):
    """The conversation the tool runs in."""
    return ToolRuntime(state={"messages": list(messages)}, context=None, stream_writer=lambda *_: None, store=None,
                       config={"configurable": {"thread_id": thread}}, tool_call_id="c1")


SENT = rt(HumanMessage(content=f"put this on the planner {LINK}"))


def run(t, runtime=SENT, **args):
    return t.func(runtime=runtime, **args)


def tool(ha, fetch=lambda url: JPEG):
    return build_planner_photo_tool(base_url="http://ha.local:8123", token="house-token", album=ALBUM,
                             client=httpx.Client(transport=httpx.MockTransport(ha.handler)), fetch=fetch,
                             now_fn=lambda: NOW)


def test_a_discord_photo_goes_up_exactly_as_sent_and_named():
    ha, asked = FakeHA(), []
    t = tool(ha, fetch=lambda url: asked.append(url) or JPEG)
    out = run(t, url=LINK, name="beach day!!")
    digest = __import__("hashlib").sha256(JPEG).hexdigest()[:8]
    assert out.startswith(f"ON THE PLANNER: '2026-12-08 141503 beach day {digest}.jpg'")
    assert asked == [LINK], "the link exactly as sent, signature kept"
    up = ha.uploads[0]
    assert up["media_content_id"] == (None, ALBUM.encode()) and ha.auth == ["Bearer house-token"]
    assert up["file"] == (f"2026-12-08 141503 beach day {digest}.jpg", JPEG), "the bytes as sent, nothing changed"


def test_a_telegram_photo_in_this_message_goes_up_without_a_link():
    ha = FakeHA()
    t = tool(ha, fetch=lambda url: pytest.fail("no fetch for a Telegram photo"))
    out = with_turn_images([("image/png", PNG)], run, t, runtime=rt(HumanMessage(content="[a photo] for the planner")))
    digest = __import__("hashlib").sha256(PNG).hexdigest()[:8]
    assert out.startswith(f"ON THE PLANNER: '2026-12-08 141503 {digest}.png'") and ha.uploads[0]["file"] == (f"2026-12-08 141503 {digest}.png", PNG)


@pytest.mark.parametrize("url", [
    "https://example.com/beach.jpg",                                     # a web image: not sent to her
    "http://cdn.discordapp.com/attachments/1/2/beach.jpg",               # not https
    "https://cdn.discordapp.com/attachments/1/2/clip.mp4?ex=1",          # a video
    "https://cdn.discordapp.com.evil.example/attachments/1/2/beach.jpg",
])
def test_only_a_photo_sent_on_discord_is_fetched(url):
    ha = FakeHA()
    t = tool(ha, fetch=lambda u: pytest.fail("must not fetch " + u))
    note_sent_photos("t", f"look {url}")
    out = run(t, url=url)
    assert out.startswith("NOT DONE:") and not ha.uploads


def test_nothing_to_put_up_is_said():
    ha = FakeHA()
    assert TURN_IMAGES.get() == ()
    out = run(tool(ha), runtime=rt(HumanMessage(content="put it on the planner")))
    assert out.startswith("NOT DONE: there's no photo") and not ha.uploads


def test_a_photo_that_did_not_load_or_is_not_a_photo_is_said():
    ha = FakeHA()
    assert run(tool(ha, fetch=lambda u: None), url=LINK).startswith("NOT DONE: the photo didn't load")
    assert run(tool(ha, fetch=lambda u: b"not a picture at all"), url=LINK).startswith("NOT DONE: that file isn't a photo")
    assert not ha.uploads


def test_home_assistant_refusing_or_unreachable_is_never_on_the_planner():
    refused = FakeHA(status=401)
    out = run(tool(refused), url=LINK)
    assert out.startswith("NOT DONE: Home Assistant refused it (HTTP 401: not allowed)") and len(refused.uploads) == 1
    down = FakeHA(down=True)
    assert run(tool(down), url=LINK).startswith("NOT DONE: Home Assistant couldn't be reached")


def test_file_names_keep_only_plain_words_and_two_photos_never_share_one():
    assert file_name("../../etc/passwd", NOW, "jpg", "abcd1234") == ("2026-12-08 141503 etcpasswd abcd1234.jpg", False, True)
    assert file_name("  Sam's   birthday  ", NOW, "png", "abcd1234") == ("2026-12-08 141503 Sams birthday abcd1234.png", False, True)
    assert file_name("beach day", NOW, "png", "abcd1234") == ("2026-12-08 141503 beach day abcd1234.png", False, False)
    # Codex fridge r1 #1: the same second, the same words, two different photos: two names, neither replaces the other
    ha = FakeHA()
    t1, t2 = tool(ha, fetch=lambda u: JPEG), tool(ha, fetch=lambda u: JPEG + b"another photo")
    a, b = run(t1, url=LINK), run(t2, url=LINK)
    assert a.startswith("ON THE PLANNER") and b.startswith("ON THE PLANNER")
    assert ha.uploads[0]["file"][0] != ha.uploads[1]["file"][0]


def test_long_words_are_kept_whole_until_a_file_name_cannot_hold_them_and_then_it_says_so():
    # Codex fridge r1 #4: no cut of my own; only the file system's limit, and the answer says when it applied
    ok, short, _ = file_name("x" * 61, NOW, "jpg", "abcd1234")
    assert "x" * 61 in ok and not short
    words = " ".join(["birthday"] * 40)
    name, short, _ = file_name(words, NOW, "jpg", "abcd1234")
    assert short and len(name.encode()) <= NAME_MAX and name.endswith(" abcd1234.jpg") and "birthday birthday" in name
    ha = FakeHA()
    out = run(tool(ha), url=LINK, name=words)
    assert out.startswith("ON THE PLANNER") and "(the words were shortened to fit a file name)" in out


def test_a_link_nobody_sent_is_never_fetched():
    """Codex fridge r1 #2: only a link a person sent on THIS thread counts. One that is merely in the conversation's
    messages (her words, a tool's answer, a note stored as a message, a wake's seed) or sent on another thread is not."""
    ha = FakeHA()
    t = tool(ha, fetch=lambda u: pytest.fail("must not fetch " + u))
    other = LINK.replace("beach", "sunset")
    for runtime, link in ((rt(AIMessage(content=f"here it is {other}"), ToolMessage(content=f"page {other}", tool_call_id="x"),
                                 HumanMessage(content=f"[Kael's note] {other}")), other),
                          (rt(thread="another"), LINK)):
        out = run(t, runtime=runtime, url=link)
        assert out.startswith("NOT DONE: that photo link wasn't sent to you") and not ha.uploads


def test_only_a_persons_turn_records_a_link_and_it_lasts_until_its_own_expiry(monkeypatch):
    import inspect
    from aerys_v2 import service
    assert "note_sent_photos(thread_id, text)" in inspect.getsource(service.ask)
    monkeypatch.setattr(images, "_expiry_of", lambda link: 1000.0)       # long expired
    note_sent_photos("old", f"x {LINK}")
    assert not was_sent("old", LINK)
    monkeypatch.undo()
    assert images._expiry_of(LINK) == float(int("6756a1b2", 16)), "Discord's own ex= expiry"


def test_a_link_that_is_not_a_url_is_said_never_raised():
    """Codex fridge r1 #3: a CDN-shaped link with a NUL in it."""
    ha = FakeHA()
    bad = LINK.replace("beach", "be\x00ach")
    note_sent_photos("t", bad)
    out = run(tool(ha, fetch=lambda u: pytest.fail("no fetch")), url=bad)
    assert out.startswith("NOT DONE:") and not ha.uploads


def test_letters_in_any_script_are_kept_and_anything_left_out_is_said():
    """Codex fridge r2b #1: 'Café Montréal' kept whole; a label in another script kept; a cut counted in UTF-8 bytes,
    never half a character; anything left out is said."""
    assert file_name("Café Montréal", NOW, "jpg", "abcd1234") == ("2026-12-08 141503 Café Montréal abcd1234.jpg", False, False)
    assert file_name("海边的一天", NOW, "jpg", "abcd1234")[0] == "2026-12-08 141503 海边的一天 abcd1234.jpg"
    long_name, short, _ = file_name("海边" * 60, NOW, "jpg", "abcd1234")
    assert short and len(long_name.encode()) <= NAME_MAX and long_name.encode().decode("utf-8") == long_name
    ha = FakeHA()
    out = run(tool(ha), url=LINK, name="Café / Montréal!")
    assert "Café  Montréal" not in out and "Café Montréal" in out and "(some characters a file name can't hold were left out)" in out
    assert "left out" not in run(tool(FakeHA()), url=LINK, name="Café Montréal")
