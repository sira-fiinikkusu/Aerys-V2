"""Offline tests for the media tools — fake OpenRouter + fake CDN (httpx.MockTransport).

What these prove: signed Discord CDN URLs travel VERBATIM (query params intact —
the split('?')[0] regression), document extensions route BEFORE the image
catch-all, extraction works on real pdf/docx/txt bytes, and every failure mode
comes back as an honest string, never an exception (the ToolNode contract).
"""

import re
from io import BytesIO

import httpx
import pytest

from aerys_v2.channels.vision_ladder import VISION_MODEL
from aerys_v2.tools.media import (
    DOC_MAX_CHARS,
    TRANSCRIPT_PART_CHARS,
    build_analyze_image_tool,
    build_media_tools,
    build_read_document_tool,
    build_youtube_summary_tool,
)

# A realistic signed Discord CDN URL — the ?ex=&is=&hm= params are the signature
# that MUST survive end-to-end (quirk rule 1).
SIGNED_IMAGE_URL = (
    "https://cdn.discordapp.com/attachments/123/456/photo.png"
    "?ex=66aa11bb&is=66aa00aa&hm=deadbeefcafe"
)
SIGNED_PDF_URL = (
    "https://cdn.discordapp.com/attachments/123/456/report.pdf"
    "?ex=66aa11bb&is=66aa00aa&hm=deadbeefcafe"
)


# ---- fixture bytes ---------------------------------------------------------------

def make_pdf_bytes(text: str) -> bytes:
    """A minimal valid one-page PDF whose page shows `text` (pypdf-extractable)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref_pos = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objs) + 1,
        xref_pos,
    )
    return bytes(out)


def make_docx_bytes(text: str) -> bytes:
    from docx import Document

    buf = BytesIO()
    doc = Document()
    doc.add_paragraph(text)
    doc.save(buf)
    return buf.getvalue()


# ---- fakes -----------------------------------------------------------------------

class FakeOpenRouter:
    """Records every request; answers /chat/completions like OpenRouter would."""

    def __init__(self, reply: str = "A cat on a keyboard.", status: int = 200,
                 payload: dict | None = None):
        self.requests: list[httpx.Request] = []
        self.reply = reply
        self.status = status
        self.payload = payload  # overrides the default completion shape

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status >= 400:
            return httpx.Response(self.status, json={"error": {"message": "nope"}})
        body = self.payload if self.payload is not None else {
            "choices": [{"message": {"role": "assistant", "content": self.reply}}]
        }
        return httpx.Response(200, json=body)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def sent_json(self, idx: int = -1) -> dict:
        import json
        return json.loads(self.requests[idx].content)


@pytest.fixture(autouse=True)
def _every_name_is_public(monkeypatch):
    """No DNS in tests: every made-up host answers with one public address (#349)."""
    from aerys_v2 import public_fetch
    monkeypatch.setattr(public_fetch, "addresses", lambda host, port: ["93.184.216.34"])


class FakeCDN:
    """Serves document bytes; records the FULL URL each fetch used (by the name the site was asked for)."""

    def __init__(self, content: bytes, status: int = 200, content_type: str = ""):
        self.content = content
        self.status = status
        self.headers = {"content-type": content_type} if content_type else {}
        self.urls: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.urls.append(str(request.url.copy_with(host=request.headers["host"])))
        if self.status >= 400:
            return httpx.Response(self.status)
        return httpx.Response(200, content=self.content, headers=self.headers)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def make_vision(openrouter: FakeOpenRouter):
    return build_analyze_image_tool(api_key="or-key", client=openrouter.client())


def make_reader(cdn: FakeCDN):
    return build_read_document_tool(client=cdn.client())


# ---- analyze_image: vision via OpenRouter ----------------------------------------

def test_vision_call_shape_and_reply():
    router = FakeOpenRouter(reply="Two screenshots of a stack trace.")
    out = make_vision(router).invoke({"url": SIGNED_IMAGE_URL, "question": "what error?"})
    assert out == "Two screenshots of a stack trace."
    req = router.requests[0]
    assert str(req.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer or-key"
    body = router.sent_json()
    assert body["model"] == VISION_MODEL  # one constant, no ladder
    parts = body["messages"][0]["content"]
    assert parts[0]["type"] == "image_url" and parts[1]["text"] == "what error?"


def test_vision_url_signature_preserved_verbatim():
    # THE regression test: the signed URL reaches the API byte-identical —
    # query params intact, nothing stripped, nothing re-encoded (quirk rule 1).
    router = FakeOpenRouter()
    make_vision(router).invoke({"url": SIGNED_IMAGE_URL, "question": ""})
    sent_url = router.sent_json()["messages"][0]["content"][0]["image_url"]["url"]
    assert sent_url == SIGNED_IMAGE_URL
    assert "?ex=66aa11bb&is=66aa00aa&hm=deadbeefcafe" in sent_url


def test_vision_empty_question_gets_default_prompt():
    router = FakeOpenRouter()
    make_vision(router).invoke({"url": SIGNED_IMAGE_URL})
    assert router.sent_json()["messages"][0]["content"][1]["text"] == (
        "Describe this image in detail"
    )


def test_vision_403_on_signed_url_explains_expired_signature():
    out = make_vision(FakeOpenRouter(status=403)).invoke(
        {"url": SIGNED_IMAGE_URL, "question": "?"}
    )
    assert "expired" in out and "never strip the query string" in out


def _fetch_failed(fetch_status: int, url: str) -> FakeOpenRouter:
    """The provider's real answer when IT could not fetch the image (seen live 2026-11-27)."""
    fake = FakeOpenRouter(status=400)
    body = {"error": {"message": f"Received {fetch_status} status code when fetching image from URL: {url}",
                      "code": 400, "metadata": {"provider_name": None}}}
    fake.handler = lambda request: (fake.requests.append(request), httpx.Response(400, json=body))[1]
    return fake


def test_vision_says_why_when_the_image_itself_could_not_be_fetched():
    """Her gap #195: the provider answers 400 and the real reason (the image's host said 404)
    is inside the message. She used to hear only 'failed with HTTP 400'."""
    web = "https://example.com/private/cat.png"
    out = make_vision(_fetch_failed(404, web)).invoke({"url": web, "question": "?"})
    assert "could not be fetched" in out and "HTTP 404" in out and "nothing was looked at" in out
    assert "HTTP 400" not in out and out.startswith("Vision call failed with HTTP 404")
    out = make_vision(_fetch_failed(403, web)).invoke({"url": web, "question": "?"})
    assert "HTTP 403" in out and "expired" in out and "Discord" not in out
    # a signed Discord link whose fetch failed gets the expired-signature explanation
    out = make_vision(_fetch_failed(404, SIGNED_IMAGE_URL)).invoke({"url": SIGNED_IMAGE_URL, "question": "?"})
    assert "Discord CDN signature" in out and "never strip the query string" in out and "HTTP 404" in out


def test_a_failed_image_fetch_is_recorded_as_a_failed_call():
    """Review finding (11/27): the turn record and the honesty judge decide 'did she look at an
    image' from the tool's own words. Every wording of a failed fetch must read as FAILED there,
    or an unfetched image would count as looked at."""
    from aerys_v2.turns import classify_tool_result

    def recorded_as_failed(text: str) -> bool:
        return classify_tool_result(text, "success") == "http_error"   # the real classifier

    web = "https://example.com/private/cat.png"
    for status, url in ((404, web), (403, web), (500, web), (429, web), (404, SIGNED_IMAGE_URL), (403, SIGNED_IMAGE_URL), (500, SIGNED_IMAGE_URL)):
        out = make_vision(_fetch_failed(status, url)).invoke({"url": url, "question": "?"})
        assert recorded_as_failed(out), (status, url, out)
        assert "nothing was looked at" in out or "expired" in out
    # and a successful look is not
    ok = make_vision(FakeOpenRouter(reply="a cat on a sofa")).invoke({"url": web, "question": "?"})
    assert classify_tool_result(ok, "success") is None


def test_vision_other_400s_keep_the_plain_line():
    """A 400 that is NOT a failed image fetch, or an unreadable body, is reported as before."""
    out = make_vision(FakeOpenRouter(status=400)).invoke({"url": "https://example.com/a.png", "question": "?"})
    assert out == "OpenRouter vision call failed with HTTP 400."
    fake = FakeOpenRouter(status=400)
    fake.handler = lambda request: httpx.Response(400, text="<html>bad gateway</html>")
    out = make_vision(fake).invoke({"url": "https://example.com/a.png", "question": "?"})
    assert out == "OpenRouter vision call failed with HTTP 400."
    for odd in ({"error": "text"}, {"error": {"message": 7}}, [], {"error": {"message": "Received lots of status"}}):
        fake = FakeOpenRouter(status=400)
        fake.handler = lambda request, odd=odd: httpx.Response(400, json=odd)
        out = make_vision(fake).invoke({"url": "https://example.com/a.png", "question": "?"})
        assert out == "OpenRouter vision call failed with HTTP 400.", odd


def test_vision_unreachable_and_malformed_are_honest_strings():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    dead = build_analyze_image_tool(
        api_key="or-key", client=httpx.Client(transport=httpx.MockTransport(boom))
    )
    assert "unreachable" in dead.invoke({"url": SIGNED_IMAGE_URL, "question": ""})
    # malformed completion payload -> relayed as words, never raised
    mangled = FakeOpenRouter(payload={"choices": []})
    assert "malformed" in make_vision(mangled).invoke({"url": SIGNED_IMAGE_URL})
    assert "nothing to look at" in make_vision(FakeOpenRouter()).invoke({"url": "  "})


def test_vision_custom_base_url():
    router = FakeOpenRouter()
    tool = build_analyze_image_tool(
        api_key="or-key", base_url="http://local-llm:4000/v1/", client=router.client()
    )
    tool.invoke({"url": SIGNED_IMAGE_URL})
    assert str(router.requests[0].url) == "http://local-llm:4000/v1/chat/completions"


# ---- read_document: pdf / docx / txt ---------------------------------------------

def test_read_pdf_extracts_text_from_signed_url():
    cdn = FakeCDN(make_pdf_bytes("Hello from the PDF fixture"))
    out = make_reader(cdn).invoke({"url": SIGNED_PDF_URL})
    assert "Hello from the PDF fixture" in out
    assert out.startswith("Contents of report.pdf:")  # display name, params trimmed
    # signature preservation on the FETCH side: the full signed URL was requested
    assert cdn.urls == [SIGNED_PDF_URL]


def test_read_docx_extracts_text():
    cdn = FakeCDN(make_docx_bytes("Quarterly notes from the DOCX fixture"))
    out = make_reader(cdn).invoke({"url": "https://cdn.discordapp.com/attachments/1/2/notes.docx?ex=a&is=b&hm=c"})
    assert "Quarterly notes from the DOCX fixture" in out


def test_read_txt_decodes_plain_text():
    cdn = FakeCDN("line one\nline two — with unicode".encode())
    out = make_reader(cdn).invoke({"url": "https://example.com/readme.txt"})
    assert "line two — with unicode" in out


def test_a_long_document_comes_a_part_at_a_time_and_she_can_read_on():
    # 12/14 (his #324 answer 1): it used to stop at the first part with no way to the rest.
    text = ("q" * DOC_MAX_CHARS + "z" * 500).encode()
    out = make_reader(FakeCDN(text)).invoke({"url": "https://example.com/big.txt"})
    assert f"[the document continues: 500 more characters. To read on, call again with start={DOC_MAX_CHARS}]" in out
    assert "q" * DOC_MAX_CHARS in out and "z" not in out
    rest = make_reader(FakeCDN(text)).invoke({"url": "https://example.com/big.txt", "start": DOC_MAX_CHARS})
    assert "z" * 500 in rest and "q" not in rest and "continues" not in rest
    assert f"from character {DOC_MAX_CHARS} of {DOC_MAX_CHARS + 500}" in rest
    past = make_reader(FakeCDN(text)).invoke({"url": "https://example.com/big.txt", "start": 999999})
    assert "nothing at start=999999" in past


def test_extension_beats_image_catchall():
    # THE ordering regression (quirk rule 3): a signed CDN URL ending .pdf?ex=...
    # matches the image catch-all pattern too — it must route as a DOCUMENT.
    cdn = FakeCDN(make_pdf_bytes("routed as pdf"))
    out = make_reader(cdn).invoke({"url": SIGNED_PDF_URL})
    assert "routed as pdf" in out
    # ...while a picture's own name goes to analyze_image without a fetch.
    cdn2 = FakeCDN(b"")
    out2 = make_reader(cdn2).invoke({"url": SIGNED_IMAGE_URL})
    assert "analyze_image" in out2 and cdn2.urls == []


CDN = "https://cdn.discordapp.com/attachments/1/2/{}?ex=66aa11bb&is=66aa00aa&hm=deadbeefcafe"


@pytest.mark.parametrize("name,said,data,has", [
    ("notes.md", "text/markdown; charset=utf-8", "# Trip\n- caf\u00e9 at 9".encode(), "- caf\u00e9 at 9"),
    ("spend.csv", "text/csv", b"item,price\nmilk,3.49\n", "milk,3.49"),
    ("state.json", "application/json", b'{"on": true}', '{"on": true}'),
    ("brain.log", "", b"03:12 ok\n03:13 failed\n", "03:13 failed"),
    ("old.txt", "text/plain", "Se\u00f1or, 5\u20ac".encode("cp1252"), "Se\u00f1or, 5\u20ac"),
    ("export.txt", "text/plain", "hi there".encode("utf-16"), "hi there"),
    ("page.html", "text/html", b"<!DOCTYPE html><style>p{}</style><p>Open &amp; free</p>", "Open & free")])
def test_any_text_file_is_read(name, said, data, has):
    """12/24: a name other than .pdf/.docx/.txt was never opened, and she was sent to the picture tool."""
    cdn = FakeCDN(data, content_type=said)
    out = make_reader(cdn).invoke({"url": CDN.format(name)})
    assert out.startswith(f"Contents of {name}:") and has in out and "<p>" not in out
    assert cdn.urls == [CDN.format(name)]


def test_a_file_without_its_extension_is_what_its_bytes_say():
    out = make_reader(FakeCDN(make_pdf_bytes("Invoice 12"), content_type="application/octet-stream")).invoke(
        {"url": "https://example.com/download/invoice?id=12"})
    assert "Invoice 12" in out
    out = make_reader(FakeCDN(make_docx_bytes("The plan"))).invoke({"url": "https://example.com/d/99"})
    assert "The plan" in out
    out = make_reader(FakeCDN(b"\x89PNG\r\n\x1a\n\x00\x00", content_type="image/png")).invoke({"url": "https://example.com/d/98"})
    assert "analyze_image" in out


def test_a_file_that_is_no_document_says_so():
    from aerys_v2.service import _one_loop_done_kinds
    out = make_reader(FakeCDN(b"PK\x03\x04\x00\x00junk\xff\xfe", content_type="application/zip")).invoke(
        {"url": CDN.format("photos.zip")})
    assert out.startswith("Couldn't read photos.zip: it is not a PDF, a Word file or text") and "application/zip" in out
    assert not _one_loop_done_kinds("read_document", {}, out)
    cdn = FakeCDN(b"")
    assert "is a video" in make_reader(cdn).invoke({"url": CDN.format("clip.mp4")}) and cdn.urls == []


def test_a_word_files_tables_are_read_where_they_stand():
    """12/24: a quote came back without its prices, and nothing said so."""
    from docx import Document
    doc, buf = Document(), BytesIO()
    doc.add_paragraph("Quote for the fence")
    table = doc.add_table(rows=3, cols=3)
    for row, cells in zip(table.rows, [("Item", "Qty", "Price"), ("Cedar post", "12", "$216.00"), ("Total", "", "$216.00")]):
        for cell, text in zip(row.cells, cells):
            cell.text = text
    table.rows[2].cells[0].merge(table.rows[2].cells[1])
    doc.add_paragraph("Valid until January 15")
    doc.save(buf)
    out = make_reader(FakeCDN(buf.getvalue())).invoke({"url": CDN.format("quote.docx")})
    assert out.endswith("Quote for the fence\nItem | Qty | Price\nCedar post | 12 | $216.00\nTotal | $216.00\n"
                        "Valid until January 15")


def test_read_document_redirects_youtube_links():
    cdn = FakeCDN(b"")
    out = make_reader(cdn).invoke({"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert "youtube_summary" in out and cdn.urls == []


def test_read_document_expired_signature_and_plain_404():
    out = make_reader(FakeCDN(b"", status=404)).invoke({"url": SIGNED_PDF_URL})
    assert "expired" in out and "never strip the query string" in out
    out = make_reader(FakeCDN(b"", status=404)).invoke({"url": "https://example.com/gone.pdf"})
    assert "HTTP 404" in out and "expired" not in out


def test_read_document_corrupt_pdf_is_honest_string_not_exception():
    cdn = FakeCDN(b"this is not a pdf at all")
    out = make_reader(cdn).invoke({"url": "https://example.com/broken.pdf"})
    assert "couldn't extract" in out


def test_read_document_unreachable_and_empty_url():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    dead = build_read_document_tool(client=httpx.Client(transport=httpx.MockTransport(boom)))
    assert "Couldn't fetch" in dead.invoke({"url": "https://example.com/a.pdf"})
    assert "nothing to read" in dead.invoke({"url": ""})


# ---- youtube_summary: transcript -> LLM ------------------------------------------

def make_yt(router: FakeOpenRouter, transcript="welcome to the video about seams"):
    fetched: list[str] = []

    def fetcher(video_id: str) -> str:
        fetched.append(video_id)
        if isinstance(transcript, Exception):
            raise transcript
        return transcript

    tool = build_youtube_summary_tool(
        api_key="or-key", client=router.client(), transcript_fetcher=fetcher
    )
    return tool, fetched


def test_youtube_summary_happy_path_long_and_short_links():
    router = FakeOpenRouter(reply="It's about dependency seams.")
    tool, fetched = make_yt(router)
    out = tool.invoke({"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
    assert out == "It's about dependency seams."
    out = tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert out == "It's about dependency seams."
    assert fetched == ["dQw4w9WgXcQ", "dQw4w9WgXcQ"]  # the 11-char ID, both forms
    body = router.sent_json(0)
    assert body["model"] == VISION_MODEL
    assert "seams" in body["messages"][0]["content"]  # transcript rode the prompt


def talk(minutes: int) -> str:
    """A talk's captions: about 150 words a minute, every word its own, so a lost one shows."""
    return " ".join(f"word{i:06d}" for i in range(minutes * 150))


def test_a_ninety_minute_talk_is_summarized_whole():
    """12/24: the transcript was cut at 12,000 characters (about 13 minutes) and she was not told."""
    router, words = FakeOpenRouter(reply="All of it."), talk(90)
    tool, _ = make_yt(router, transcript=words)
    assert tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"}) == "All of it."
    sent = " ".join(router.sent_json(i)["messages"][0]["content"] for i in range(len(router.requests)))
    assert set(words.split()) <= set(sent.split())


class Summarizer(FakeOpenRouter):
    """Answers each part by its number; FAILS lists the parts (or "whole") it refuses."""

    def __init__(self, fails=()):
        super().__init__()
        self.fails = fails

    def handler(self, request):
        import json
        self.requests.append(request)
        prompt = json.loads(request.content)["messages"][0]["content"]
        part = re.search(r"This is part (\d+) of (\d+)", prompt)
        name = int(part.group(1)) if part else "whole"
        if name in self.fails:
            return httpx.Response(502, json={"error": {"message": "nope"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": f"summary {name}"}}]})


def test_a_very_long_video_is_summarized_in_parts_and_then_together():
    words, router = talk(400), Summarizer()
    tool, _ = make_yt(router, transcript=words)
    assert len(words) > 4 * TRANSCRIPT_PART_CHARS
    assert tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"}) == "summary whole"
    prompts = [router.sent_json(i)["messages"][0]["content"] for i in range(len(router.requests))]
    parts = sorted(prompts[:-1], key=lambda p: int(re.search(r"This is part (\d+) of", p)[1]))      # they arrive side by side
    assert [w for p in parts for w in p.split("Transcript:\n", 1)[1].split()] == words.split()     # nothing lost or cut
    assert all(f"summary {i}" in prompts[-1] for i in range(1, len(parts) + 1))


def test_the_parts_are_read_three_at_a_time_and_told_in_order():
    """Stitch Loop 12/29: the parts of a very long video were summarized one after another."""
    import json
    import threading
    import time

    class Slow(Summarizer):
        together, lock, now, most = threading.Barrier(3), threading.Lock(), 0, 0

        def handler(self, request):
            prompt = json.loads(request.content)["messages"][0]["content"]
            part = re.search(r"This is part (\d+) of", prompt)
            if part is None:
                return super().handler(request)
            i = int(part[1])
            with self.lock:
                self.now += 1
                self.most = max(self.most, self.now)
            try:
                if i <= 3:
                    self.together.wait(timeout=5)       # breaks unless three are being read at once
                time.sleep(0.05 * max(1, 6 - i))              # the first part is the last to be done
                return super().handler(request)
            finally:
                with self.lock:
                    self.now -= 1

    router = Slow(fails=(1, 4))
    tool, _ = make_yt(router, transcript=talk(400))
    out = tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert "leaves out part 1, 4 (Summarizing the transcript failed with HTTP 502)" in out
    joined = router.sent_json(len(router.requests) - 1)["messages"][0]["content"]
    told = re.findall(r"^Part (\d+) of (\d+):\nsummary (\d+)$", joined, re.M)
    assert [int(i) for i, _, _ in told] == [i for i in range(1, int(told[0][1]) + 1) if i not in (1, 4)]
    assert all(i == words for i, _, words in told) and len(told) >= 3
    assert router.most == 3


def test_a_part_that_failed_is_named_and_a_failed_joining_keeps_the_parts():
    tool, _ = make_yt(Summarizer(fails=(2,)), transcript=talk(400))
    out = tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert out.startswith("summary whole") and "Not the whole video" in out and "leaves out part 2 (" in out
    tool, _ = make_yt(Summarizer(fails=("whole",)), transcript=talk(400))
    out = tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert "summary 1" in out and "summary 5" in out
    tool, _ = make_yt(Summarizer(fails=range(9)), transcript=talk(400))
    assert "failed with HTTP 502" in tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"})


def test_a_summary_that_ran_out_of_room_says_so():
    router = FakeOpenRouter(payload={"choices": [{"message": {"content": "First, then"}, "finish_reason": "length"}]})
    tool, _ = make_yt(router)
    assert tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"}) == "First, then\n[This summary was cut off here.]"


@pytest.mark.parametrize("captions,picked", [
    ([("es", False), ("en", True)], "en"), ([("fr", False), ("en-US", False), ("en", True)], "en-US"),
    ([("es", True)], "es"),                                             # Spanish only: read, not "captions disabled"
    ([("ar", False), ("de", False), ("de", True)], "de"), ([("ja", False), ("pt", False)], "ja")])
def test_captions_in_any_language_are_read(monkeypatch, captions, picked):
    """The library's own listing (1.2.4: list() yields hand-made transcripts first, then generated ones)."""
    import youtube_transcript_api as yta
    from types import SimpleNamespace as NS

    from aerys_v2.tools.media import _default_transcript_fetcher

    rows = [NS(language_code=code, is_generated=auto, fetch=lambda code=code: [NS(text=f"hello {code}"), NS(text="bye")])
            for code, auto in captions]
    monkeypatch.setattr(yta.YouTubeTranscriptApi, "list", lambda self, video_id: iter(rows))
    assert _default_transcript_fetcher("dQw4w9WgXcQ") == f"hello {picked} bye"


@pytest.mark.parametrize("link", [
    "https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share", "https://www.youtube.com/live/dQw4w9WgXcQ",
    "https://m.youtube.com/watch?app=desktop&v=dQw4w9WgXcQ", "https://www.youtube.com/watch?si=x_y&t=3&v=dQw4w9WgXcQ"])
def test_every_kind_of_youtube_link_is_one(link):
    from aerys_v2.tools.web_read import link_refusal

    tool, fetched = make_yt(FakeOpenRouter())
    tool.invoke({"url": link})
    assert fetched == ["dQw4w9WgXcQ"] and "youtube_summary" in link_refusal(link)


def test_youtube_summary_failure_modes_are_honest_strings():
    router = FakeOpenRouter()
    # not a youtube link at all -> no fetcher call, no HTTP
    tool, fetched = make_yt(router)
    out = tool.invoke({"url": "https://example.com/watch?v=nope"})
    assert "doesn't look like a YouTube link" in out and fetched == []
    # captions disabled -> the fetcher's raise becomes words (ToolNode contract)
    tool, _ = make_yt(router, transcript=RuntimeError("Subtitles are disabled"))
    out = tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert "Couldn't get a transcript" in out and "disabled" in out
    # empty transcript -> honest, no LLM spend
    tool, _ = make_yt(router, transcript="   ")
    assert "empty transcript" in tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert router.requests == []  # none of the failure paths hit OpenRouter
    # summarizer HTTP failure -> honest string
    tool, _ = make_yt(FakeOpenRouter(status=500))
    assert "HTTP 500" in tool.invoke({"url": "https://youtu.be/dQw4w9WgXcQ"})


# ---- aggregate builder -------------------------------------------------------------

def test_build_media_tools_names_match_what_prompts_call():
    # CLAUDE.md quirk: the tool name the LLM sees MUST match what prompts say —
    # V1's hidden toolWorkflow `name` property caused hallucinated tool calls.
    tools = build_media_tools(api_key="or-key")
    assert [t.name for t in tools] == ["analyze_image", "read_document", "youtube_summary"]
    # descriptions keep the concrete trigger she actually SEES (load-bearing for invocation). Until 12/09 this was
    # the CDN link string, but her prompt replaces every sent photo's link with a marker (images.ATTACHED /
    # images.EARLIER), so the markers are what she can match (#311).
    from aerys_v2.images import ATTACHED, EARLIER
    assert ATTACHED in tools[0].description and EARLIER in tools[0].description



def test_the_image_tool_never_tells_her_she_cannot_see():
    """T-25 (11/18): she has seen his current images herself since 9/28 (images.py). The old
    "ZERO visual capability" line made her tell him she couldn't see a screenshot she could."""
    import httpx
    from aerys_v2.tools.media import build_analyze_image_tool
    tool = build_analyze_image_tool(api_key='k', base_url='https://openrouter.example/api/v1',
                                    client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    text = tool.description
    assert 'ZERO visual capability' not in text and 'cannot see images' not in text
    assert 'already attached to your turn' in text and "never say you can't see an image" in text


def test_analyze_image_on_a_video_says_so_without_a_vision_call():
    """12/06: the vision call refused his .mp4 and she took the failure for 'I never saw your lights'."""
    openrouter = FakeOpenRouter()
    out = make_vision(openrouter).invoke({"url": "https://cdn.discordapp.com/attachments/1/3/clip.mp4?ex=1&is=2&hm=3"})
    assert openrouter.requests == [], "no vision call for a video"
    assert "video, not an image" in out and "images that loaded" in out
    assert make_vision(FakeOpenRouter()).invoke({"url": "https://example.com/a.MOV"}).startswith("That link is a video")


def test_an_image_url_with_mp4_in_its_name_or_query_is_still_an_image():
    """Codex 12/06: only the path's FINAL extension decides."""
    for url in ("https://cdn.discordapp.com/attachments/1/2/photo.png?name=x.mp4",
                "https://cdn.discordapp.com/attachments/1/2/photo.mp4.jpg?ex=1",
                "https://cdn.discordapp.com/attachments/1/2/photo.png?name=x.mp4z"):
        openrouter = FakeOpenRouter()
        make_vision(openrouter).invoke({"url": url})
        assert len(openrouter.requests) == 1, url


def test_analyze_image_refuses_a_link_it_cannot_parse_without_a_vision_call():
    """Codex 12/06 r2: a malformed URL is said so, never treated as an ordinary image."""
    openrouter = FakeOpenRouter()
    out = make_vision(openrouter).invoke({"url": "https://[invalid]/clip.mp4"})
    assert openrouter.requests == [] and "can't be read as a URL" in out


# ---- #311 (his 12/09 11:25 "your pick"): a photo sent to her, picked by the tool, newest first ---------------------

def _sent(*links_and_times):
    """As ask() fixes it when the turn enters: every photo sent on the thread, (link, when), newest first."""
    from aerys_v2.images import TURN_SENT_PHOTOS
    return TURN_SENT_PHOTOS.set(tuple(links_and_times))


def test_a_sent_photo_needs_no_link_from_her_newest_first_then_by_order():
    """Her prompt shows a sent photo as "[image attached]" / "[an image shared earlier]", never its link (the 12/08 root
    cause: all 4 analyze_image calls since 10/05 failed). With url empty the tool picks it: 0 = newest, 1 = before it."""
    from aerys_v2.images import TURN_SENT_PHOTOS
    newest = SIGNED_IMAGE_URL.replace("png", "jpg")
    older = SIGNED_IMAGE_URL
    token = _sent((newest, 1765230000.0), (older, 1765229000.0))
    try:
        router = FakeOpenRouter(reply="a cat in a garland")
        out = make_vision(router).invoke({"question": "who is this?"})
        assert out.startswith("(The photo sent at ") and "the newest sent here" in out and out.endswith("a cat in a garland")
        out1 = make_vision(router).invoke({"photos_back": 1})
        assert "1 before the newest" in out1
        sent_urls = [router.sent_json(i)["messages"][0]["content"][0]["image_url"]["url"] for i in range(len(router.requests))]
        assert sent_urls == [newest, older], "the link exactly as sent, signature kept"
        far = make_vision(FakeOpenRouter()).invoke({"photos_back": 2})
        assert far.startswith("There are 2 photos sent here") and "0 (the newest) to 1" in far
    finally:
        TURN_SENT_PHOTOS.reset(token)


def test_no_photo_sent_says_so_without_a_vision_call():
    from aerys_v2.images import TURN_SENT_PHOTOS
    assert TURN_SENT_PHOTOS.get() == ()
    router = FakeOpenRouter()
    out = make_vision(router).invoke({})
    assert out.startswith("No photo has been sent to you") and "nothing to look at" in out and router.requests == []


def test_a_web_image_link_she_can_read_still_works_as_before():
    router = FakeOpenRouter(reply="a sunset")
    out = make_vision(router).invoke({"url": "https://example.com/sunset.png"})
    assert out == "a sunset", "no 'which photo' line for a web image"


def test_the_tool_takes_no_required_link():
    assert make_vision(FakeOpenRouter()).args["url"].get("default") == ""
    assert "photos_back" in make_vision(FakeOpenRouter()).args


def test_photos_back_true_or_false_is_refused_and_a_number_as_text_is_that_number():
    """#311 Codex r1: pydantic would turn True into 1 (a photo she didn't mean). Refused with a reason; "1" and 1.0
    are the count she meant."""
    import pydantic
    from aerys_v2.images import TURN_SENT_PHOTOS
    newest, older = SIGNED_IMAGE_URL.replace("png", "jpg"), SIGNED_IMAGE_URL
    token = _sent((newest, 1765230000.0), (older, 1765229000.0))
    try:
        for bad in (True, False):
            router = FakeOpenRouter()
            try:
                make_vision(router).invoke({"photos_back": bad})
                raised = False
            except (pydantic.ValidationError, ValueError) as e:
                raised = "not true/false" in str(e)
            assert raised and router.requests == [], bad
        for good in ("1", 1.0):
            router = FakeOpenRouter(reply="ok")
            out = make_vision(router).invoke({"photos_back": good})
            assert "1 before the newest" in out and router.sent_json()["messages"][0]["content"][0]["image_url"]["url"] == older
    finally:
        TURN_SENT_PHOTOS.reset(token)
