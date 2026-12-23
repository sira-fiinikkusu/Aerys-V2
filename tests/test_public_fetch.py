"""#349: a link somebody gives her is fetched from the internet only, redirects included."""
import httpx
import pytest

from aerys_v2 import public_fetch
from aerys_v2.public_fetch import NotPublic, TooBig, checked_address, get_public
from aerys_v2.tools.media import build_read_document_tool

NAMES = {"docs.example.com": ["93.184.216.34"], "evil.example.com": ["93.184.216.35"], "home.example.com": ["192.168.1.107"],
         "both.example.com": ["93.184.216.34", "10.0.0.5"], "six.example.com": ["2606:2800:220:1::1", "93.184.216.36"]}


@pytest.fixture(autouse=True)
def names(monkeypatch):
    def look(host, port):
        if host not in NAMES:
            raise OSError("no such name")
        return NAMES[host]
    monkeypatch.setattr(public_fetch, "addresses", look)


class Web:
    """PAGES: 'host/path' -> text, or a Response. Every request is kept, by the address it went to and the name it asked for."""

    def __init__(self, pages):
        self.pages, self.seen, self.requests = pages, [], []

    def client(self):
        def answer(request):
            self.requests.append(request)
            name = request.headers["host"]
            self.seen.append((request.url.host, name + request.url.path))
            page = self.pages.get(name + request.url.path, httpx.Response(404))
            return page if isinstance(page, httpx.Response) else httpx.Response(200, text=page)
        return httpx.Client(transport=httpx.MockTransport(answer))


def to(where, code=302):
    return httpx.Response(code, headers={"location": where})


@pytest.mark.parametrize("url", [
    "http://192.168.1.107:8400/x.txt", "http://127.0.0.1/x.txt", "http://localhost/x.txt", "http://jetson.local/x.txt",
    "http://10.1.2.3/a.pdf", "http://172.17.0.1/a.pdf", "http://169.254.169.254/latest.txt", "http://100.64.0.1/a.txt",
    "http://[::1]/x.txt", "http://[::ffff:192.168.1.107]/x.txt", "http://[fd00::1]/x.txt", "http://[2002:c0a8:016b::]/x.txt",
    "http://[64:ff9b::c0a8:16b]/x.txt", "http://[::192.168.1.107]/x.txt", "http://[::ffff:0:192.168.1.107]/x.txt",
    "http://[fec0::1]/x.txt", "http://0.0.0.0/x.txt", "http://224.0.0.1/x.txt", "https://home.example.com/x.txt", "https://both.example.com/x.txt",
    "file:///etc/passwd.txt", "ftp://docs.example.com/a.txt", "http://docs.example.com\\@192.168.1.1/a.txt"])
def test_home_and_odd_links_are_refused_before_anything_is_sent(url):
    web = Web({})
    said = build_read_document_tool(client=web.client()).invoke({"url": url})
    assert "public internet only" in said and web.requests == []


@pytest.mark.parametrize("spelled", ["http://2130706433/x.txt", "http://0x7f.1/x.txt", "http://127.1/x.txt"])
def test_an_address_in_disguise_is_judged_by_what_it_resolves_to(monkeypatch, spelled):
    monkeypatch.setattr(public_fetch, "addresses", lambda host, port: ["127.0.0.1"])
    with pytest.raises(NotPublic):
        checked_address(spelled)


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_a_public_link_that_redirects_home_is_stopped_at_the_redirect(code):
    web = Web({"evil.example.com/a.txt": to("http://192.168.1.107:8400/memory", code), "192.168.1.107:8400/memory": "private"})
    said = build_read_document_tool(client=web.client()).invoke({"url": "https://evil.example.com/a.txt"})
    assert "public internet only" in said and "private" not in said
    assert web.seen == [("93.184.216.35", "evil.example.com/a.txt")]


def test_a_redirect_through_a_second_public_site_is_checked_too():
    web = Web({"evil.example.com/a.txt": to("https://docs.example.com/b"), "docs.example.com/b": to("//home.example.com/c")})
    with pytest.raises(NotPublic):
        get_public(web.client(), "https://evil.example.com/a.txt", max_bytes=1000)
    assert len(web.requests) == 2


def test_an_ordinary_redirect_still_works_and_the_whole_link_is_kept():
    web = Web({"evil.example.com/a.txt": to("https://docs.example.com/real.txt?sig=1&b=2"), "docs.example.com/real.txt": "hello there"})
    said = build_read_document_tool(client=web.client()).invoke({"url": "https://evil.example.com/a.txt?x=1"})
    assert "hello there" in said
    assert web.requests[0].url.query == b"x=1" and web.requests[1].url.query == b"sig=1&b=2"


def test_it_connects_to_the_address_it_checked_under_the_sites_own_name():
    """A name that says "public" to the check and "home" a moment later gets the connection to the checked address."""
    web = Web({"docs.example.com/a.txt": "x"})
    get_public(web.client(), "https://docs.example.com/a.txt", max_bytes=1000)
    sent = web.requests[0]
    assert sent.url.host == "93.184.216.34" and sent.headers["host"] == "docs.example.com"
    assert sent.extensions["sni_hostname"] == "docs.example.com" and sent.headers["connection"] == "close"


def test_nothing_is_carried_between_sites_on_one_address():
    web = Web({"docs.example.com/a.txt": httpx.Response(200, text="x", headers={"set-cookie": "who=me"})})
    http = web.client()
    get_public(http, "https://docs.example.com/a.txt", max_bytes=1000); get_public(http, "https://docs.example.com/a.txt", max_bytes=1000)
    assert "cookie" not in web.requests[1].headers


def test_ipv4_is_used_when_there_is_one():
    assert checked_address("https://six.example.com/") == "93.184.216.36"


def test_a_redirect_loop_and_an_unknown_name_come_back_as_words():
    web = Web({"docs.example.com/a.txt": to("https://docs.example.com/a.txt")})
    read = build_read_document_tool(client=web.client())
    assert "Couldn't fetch" in read.invoke({"url": "https://docs.example.com/a.txt"})
    assert "Couldn't fetch" in read.invoke({"url": "https://nowhere.example.com/a.txt"})


BROKEN = ["https://a..b.com/x.txt", "https://" + "a" * 70 + ".com/x.txt", "https://xn--zzzz-.example/x.txt",
          "https://docs.example.com/\ud800.txt", "http://[::1/x.txt"]


@pytest.mark.parametrize("url", BROKEN)
def test_a_broken_link_is_words_never_a_crash(monkeypatch, url):
    """Straight, and as the place a public page redirects to: either would have ended her turn."""
    monkeypatch.setattr(public_fetch, "addresses", lambda host, port: [host.encode("idna") and "93.184.216.34"])
    for client, link in ((Web({}).client(), url), (Web({"evil.example.com/a.txt": to(url.encode("utf-8", "replace").decode())}).client(),
                                                  "https://evil.example.com/a.txt")):
        said = build_read_document_tool(client=client).invoke({"url": link})
        assert "Couldn't" in said or "failed" in said


def test_a_name_with_its_own_letters_is_asked_for_the_same_way_everywhere(monkeypatch):
    monkeypatch.setattr(public_fetch, "addresses", lambda host, port: ["93.184.216.34"])
    web = Web({})
    get_public(web.client(), "https://fa\u00df.example/a.txt", max_bytes=1000)
    sent = web.requests[0]
    assert sent.headers["host"] == sent.extensions["sni_hostname"] == "xn--fa-hia.example"


class Stream(httpx.SyncByteStream):
    """A body sent piece by piece; `given` counts the pieces that were really taken."""

    def __init__(self, pieces, size):
        self.pieces, self.size, self.given, self.closed = pieces, size, 0, False

    def __iter__(self):
        for _ in range(self.pieces):
            self.given += 1
            yield b"x" * self.size

    def close(self):
        self.closed = True


@pytest.mark.parametrize("says", [{}, {"content-length": "10"}, {"content-length": "nonsense"}])
def test_a_file_over_the_limit_is_stopped_part_way_whatever_it_claims(says):
    body = Stream(100, 65536)
    web = Web({"docs.example.com/a.txt": httpx.Response(200, headers=says, stream=body)})
    with pytest.raises(TooBig):
        get_public(web.client(), "https://docs.example.com/a.txt", max_bytes=200_000)
    assert body.given <= 5 and body.closed


def test_a_file_that_says_it_is_too_big_is_not_downloaded_at_all():
    body = Stream(100, 65536)
    web = Web({"docs.example.com/a.txt": httpx.Response(200, headers={"content-length": "6553600"}, stream=body)})
    with pytest.raises(TooBig):
        get_public(web.client(), "https://docs.example.com/a.txt", max_bytes=200_000)
    assert body.given == 0 and body.closed


def test_a_small_packed_file_that_unpacks_huge_is_stopped():
    import gzip
    packed = gzip.compress(b"0" * 5_000_000)
    web = Web({"docs.example.com/a.txt": httpx.Response(200, headers={"content-encoding": "gzip"}, stream=httpx.ByteStream(packed))})
    assert len(packed) < 200_000
    with pytest.raises(TooBig):
        get_public(web.client(), "https://docs.example.com/a.txt", max_bytes=200_000)


def test_exactly_the_limit_is_read_whole_and_she_says_so_when_it_is_over(monkeypatch):
    from aerys_v2.tools import media
    web = Web({"docs.example.com/a.txt": "y" * 1000, "docs.example.com/b.txt": "y" * 1001})
    assert len(get_public(web.client(), "https://docs.example.com/a.txt", max_bytes=1000).content) == 1000
    assert media.DOC_MAX_BYTES == 100_000_000
    monkeypatch.setattr(media, "DOC_MAX_BYTES", 1000)
    said = build_read_document_tool(client=web.client()).invoke({"url": "https://docs.example.com/b.txt"})
    assert "none of it was read" in said and "yyy" not in said
