"""A file on its way to him is never whole in her memory (Stitch Loop, 12/29: a 50 MB one took about 95). Real httpx against a
server on this machine: a fake answer that already holds its bytes can't show it."""
import hashlib
import threading
import tracemalloc
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from aerys_v2.tools import video as video_mod
from aerys_v2.tools.send_file import FileSends, build_send_file_tool, deliver_for
from aerys_v2.tools.video import build_send_video_clip_tool

OWNER = "person-owner"
PIECE = bytes(range(256)) * 256                 # 64 KB
MB = 1024 * 1024


class Places(BaseHTTPRequestHandler):
    """Her home machine, the forge and Discord in one: each file is SIZE bytes; an upload answers with the next of ANSWERS."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def _say(self, status, body=b"", **headers):
        self.send_response(status)
        for name, value in {"Content_Length": str(len(body)), **headers}.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        at = self.server.at
        size = at.sizes.pop(0)
        self._say(at.gives, b"", Content_Length=str(size), X_File_Name="vacation.mp4")
        for _ in range(size // len(PIECE)):
            self.wfile.write(PIECE)

    def do_POST(self):
        at, left, seen, head = self.server.at, int(self.headers["Content-Length"]), hashlib.sha256(), b""
        while left:
            piece = self.rfile.read(min(left, MB))
            left -= len(piece)
            head = head or piece[:2000]
            seen.update(piece)
        if self.path.endswith("/cut"):
            return self._say(200, at.cuts.pop(0))
        if self.path == "/clips":
            return self._say(200, b'{"id": "0123456789abcdef"}')
        if self.path.endswith("/users/@me/channels"):
            return self._say(200, b'{"id": "dm-1"}')
        at.uploads.append((int(self.headers["Content-Length"]), head, seen.hexdigest()))
        self._say(at.answers.pop(0) if at.answers else 200, b"{}")


@contextmanager
def places(*sizes, answers=(), cuts=(), gives=200):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Places)
    server.daemon_threads = True
    server.at = SimpleNamespace(sizes=list(sizes), answers=list(answers), cuts=list(cuts), gives=gives, uploads=[],
                                url=f"http://127.0.0.1:{server.server_port}")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.at
    finally:
        server.shutdown()
        server.server_close()


def _deliver(at):
    def post(url, **kw):
        return httpx.post(at.url + "/" + url.split("//", 1)[1].split("/", 1)[1], timeout=60.0, **kw)
    return deliver_for(SimpleNamespace(discord_bot_token=SecretStr("b"), telegram_bot_token=SecretStr("t")), post=post,
                       owner_id=lambda platform: "user-1")


def _peak(run):
    """(what RUN answers, the most memory it held at once, in MB)."""
    tracemalloc.start()
    try:
        return run(), tracemalloc.get_traced_memory()[1] / MB
    finally:
        tracemalloc.stop()


def _file(at, ledger, platform="telegram", **kw):
    tool = build_send_file_tool(home_url=at.url, home_token="k", owner_person_id=OWNER, deliver=_deliver(at), ledger=ledger, **kw)
    return tool.invoke({"path": "vacation.mp4"},
                       config={"configurable": {"identity": {"user_id": OWNER, "platform": platform}, "thread_id": "t"}})


def test_a_file_her_home_job_made_goes_through_the_disk_and_arrives_whole():
    ledger, size = FileSends(), 40 * MB
    with places(size) as at:
        said, held = _peak(lambda: _file(at, ledger))
    assert said == f"SENT: vacation.mp4 ({size} bytes) is in his Telegram chat."
    (length, head, _), = at.uploads
    assert size < length < size + 2000 and b'filename="vacation.mp4"' in head and PIECE[:500] in head
    assert ledger.rows[0][1].bytes == size
    assert held < 15, f"{held:.0f} MB in memory for a file of 40"


@pytest.mark.parametrize("answers, words, kept", [
    ([413], "NOT SENT: Telegram refused it as too big, and it is 6.3 MB.", 0),
    ([502], "MAY HAVE GONE: the upload to Telegram got an error back (HTTP 502)", 1),
    ([403], "NOT SENT: I got the file from my home machine, but Telegram wouldn't take it (HTTP 403).", 0),
])
def test_what_she_says_when_it_isnt_taken_is_the_same(answers, words, kept):
    ledger = FileSends()
    with places(6 * MB, answers=answers) as at:
        assert _file(at, ledger).startswith(words) and len(ledger.rows) == kept


def test_one_that_is_too_big_after_all_is_named_with_its_whole_size():
    with places(40 * MB) as at:
        said, held = _peak(lambda: _file(at, FileSends(), platform="discord"))
    assert said.startswith("NOT SENT: it is 42 MB, and Discord takes 21 MB from me") and not at.uploads and held < 15


def test_a_file_the_home_machine_wont_give_is_said_as_before():
    with places(0, gives=404) as at:
        assert _file(at, FileSends()).startswith("NOT SENT: there's no file at vacation.mp4")


def test_a_full_disk_of_her_own_is_not_told_as_the_home_machine_being_away(monkeypatch):
    import errno

    from aerys_v2.tools import on_disk

    def full():
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(on_disk.tempfile, "TemporaryFile", full)
    with places(MB) as at:
        said = _file(at, FileSends())
    assert said.startswith("NOT SENT:") and "No space left on device" in said and "reach my home machine" not in said


def test_a_clip_goes_through_the_disk_too_also_the_second_smaller_one(monkeypatch):
    monkeypatch.setattr(video_mod, "_identity", lambda: {"user_id": OWNER})
    monkeypatch.setattr(video_mod, "_prepared", lambda *a: ("0123456789abcdef", None))
    import json

    def cut(size, smaller):
        return json.dumps({"start": 0.0, "end": 9.0, "duration": 10.0, "ran_outside_the_video": False, "file": "c.mp4",
                           "bytes": size, "width": 640, "height": 360, "smaller": smaller}).encode()
    big, small = 32 * MB, 12 * MB
    with places(big, small, answers=[413], cuts=[cut(big, False), cut(small, True)]) as at:
        tool = build_send_video_clip_tool(base_url=at.url, token="k", owner_person_id=OWNER, deliver=_deliver(at),
                                          max_bytes=50 * MB, ledger=FileSends())
        said, held = _peak(lambda: tool.invoke({"url": "https://a.example/v.mp4", "start": "0", "end": "9"}))
    assert said.startswith("SENT: the clip from") and "(12.0 MB) is in his Discord DM" in said and "(it refused 32.0 MB)" in said
    assert [length // MB for length, _, _ in at.uploads] == [32, 12]            # nothing of the first is left in the second
    assert held < 15, f"{held:.0f} MB in memory for clips of 32 and 12"
