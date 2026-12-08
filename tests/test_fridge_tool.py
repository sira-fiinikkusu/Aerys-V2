"""put_on_fridge (#292, owner 12/07 20:43): a photo sent to her goes up on the hallway planner's photo spot through
Home Assistant's own media upload. The fake below is Home Assistant's upload endpoint: it records exactly what landed,
so every test reads back the file, its name and the folder it was put in."""
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest
from aerys_v2.images import TURN_IMAGES, with_turn_images
from aerys_v2.tools.fridge import build_fridge_tool, file_name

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


def tool(ha, fetch=lambda url: JPEG):
    return build_fridge_tool(base_url="http://ha.local:8123", token="house-token", album=ALBUM,
                             client=httpx.Client(transport=httpx.MockTransport(ha.handler)), fetch=fetch,
                             now_fn=lambda: NOW)


def test_a_discord_photo_goes_up_exactly_as_sent_and_named():
    ha, asked = FakeHA(), []
    t = tool(ha, fetch=lambda url: asked.append(url) or JPEG)
    out = t.invoke({"url": LINK, "name": "beach day!!"})
    assert out.startswith("ON THE FRIDGE: '2026-12-08 141503 beach day.jpg'")
    assert asked == [LINK], "the link exactly as sent, signature kept"
    up = ha.uploads[0]
    assert up["media_content_id"] == (None, ALBUM.encode()) and ha.auth == ["Bearer house-token"]
    assert up["file"] == ("2026-12-08 141503 beach day.jpg", JPEG), "the bytes as sent, nothing changed"


def test_a_telegram_photo_in_this_message_goes_up_without_a_link():
    ha = FakeHA()
    t = tool(ha, fetch=lambda url: pytest.fail("no fetch for a Telegram photo"))
    out = with_turn_images([("image/png", PNG)], t.invoke, {"name": ""})
    assert out.startswith("ON THE FRIDGE: '2026-12-08 141503.png'") and ha.uploads[0]["file"] == ("2026-12-08 141503.png", PNG)


@pytest.mark.parametrize("url", [
    "https://example.com/beach.jpg",                                     # a web image: not sent to her
    "http://cdn.discordapp.com/attachments/1/2/beach.jpg",               # not https
    "https://cdn.discordapp.com/attachments/1/2/clip.mp4?ex=1",          # a video
    "https://cdn.discordapp.com.evil.example/attachments/1/2/beach.jpg",
])
def test_only_a_photo_sent_on_discord_is_fetched(url):
    ha = FakeHA()
    t = tool(ha, fetch=lambda u: pytest.fail("must not fetch " + u))
    out = t.invoke({"url": url})
    assert out.startswith("NOT DONE:") and not ha.uploads


def test_nothing_to_put_up_is_said():
    ha = FakeHA()
    assert TURN_IMAGES.get() == ()
    out = tool(ha).invoke({})
    assert out.startswith("NOT DONE: there's no photo") and not ha.uploads


def test_a_photo_that_did_not_load_or_is_not_a_photo_is_said():
    ha = FakeHA()
    assert tool(ha, fetch=lambda u: None).invoke({"url": LINK}).startswith("NOT DONE: the photo didn't load")
    assert tool(ha, fetch=lambda u: b"not a picture at all").invoke({"url": LINK}).startswith("NOT DONE: that file isn't a photo")
    assert not ha.uploads


def test_home_assistant_refusing_or_unreachable_is_never_on_the_fridge():
    refused = FakeHA(status=401)
    out = tool(refused).invoke({"url": LINK})
    assert out.startswith("NOT DONE: Home Assistant refused it (HTTP 401: not allowed)") and len(refused.uploads) == 1
    down = FakeHA(down=True)
    assert tool(down).invoke({"url": LINK}).startswith("NOT DONE: Home Assistant couldn't be reached")


def test_file_names_keep_only_plain_words_and_never_collide_within_a_day():
    assert file_name("../../etc/passwd", NOW) == "2026-12-08 141503 etcpasswd.jpg"
    assert file_name("  Sam's   birthday  ", NOW) == "2026-12-08 141503 Sams birthday.jpg"
    assert file_name("", NOW) != file_name("", NOW.replace(second=4))
