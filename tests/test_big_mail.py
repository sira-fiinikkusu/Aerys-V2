"""A mail with a big attachment is read without the attachment (Stitch Loop, 12/29: 10 MB took 105 in memory, only to say how
big it is). The mailbox is a small IMAP server on a socket pair, so the real imaplib asks and takes the answers apart; what she
is told is compared with what the whole mail, read as before, says."""
import re
import socket
import threading
import tracemalloc
from email.message import EmailMessage
from email.policy import SMTP
from functools import lru_cache

import pytest

from aerys_v2.tools import big_mail
from aerys_v2.tools.email_tool import BODY_TRUNCATE_AT, build_email_tools

MB = 1024 * 1024
NOISE = bytes((i * 7919 + i // 251) % 256 for i in range(3 * MB // 4))


@lru_cache(maxsize=None)
def _split(raw):
    """(the part's header lines with their empty line, its body, the raw parts in it)."""
    head, body = raw.split(b"\r\n\r\n", 1)
    bound = re.search(rb'(?i)^content-type:\s*multipart/.*?boundary="?([^"\r\n;]+)', head, re.S | re.M)
    kids = [p[2:-2] for p in body.split(b"--" + bound[1])[1:-1]] if bound else []
    return head + b"\r\n\r\n", body, kids


def _field(head, name, otherwise):
    got = re.search(rb"(?i)^" + name + rb":\s*([^;\r\n]+)", head, re.M)
    return got[1].strip() if got else otherwise


class Mailbox:
    """One mail, uid 7. FETCHES: what was asked. SENT: how many bytes of mail went over the wire."""

    def __init__(self, raw, structure=None):
        self.raw, self.structure, self.fetches, self.sent = raw, structure, [], 0

    def _shape(self, raw):
        head, body, kids = _split(raw)
        kind, _, sub = _field(head, b"content-type", b"text/plain").upper().partition(b"/")
        if kids:
            return b"(" + b"".join(map(self._shape, kids)) + b' "%s" ("BOUNDARY" "x (y) \\"z\\"") NIL NIL)' % sub
        how = _field(head, b"content-transfer-encoding", b"7bit").upper()
        text = b" 1" if kind == b"TEXT" else b""
        name = "Pächter (1).pdf".encode()             # a name that isn't plain comes as a literal, in the middle of it all
        return (b'("%s" "%s" ("NAME" {%d}\r\n' % (kind, sub, len(name)) + name
                + b') NIL NIL "%s" %d%s NIL ("ATTACHMENT" ("FILENAME" "a.b")) NIL)' % (how, len(body), text))

    def _section(self, where):
        raw, last = self.raw, where.rpartition(b".")[2]
        if where == b"":
            return raw
        steps = [w for w in where.split(b".") if w.isdigit()]
        for step in steps:
            kids = _split(raw)[2]
            if not kids:                              # "1" of a mail in one piece is its body
                assert steps == [b"1"]
                break
            raw = kids[int(step) - 1]
        head, body, _ = _split(raw)
        return head if last in (b"MIME", b"HEADER") else body

    def _answer(self, spec):
        out = []
        for item in re.findall(rb"BODYSTRUCTURE|BODY\.PEEK\[[^\]]*\](?:<\d+\.\d+>)?", spec):
            if item == b"BODYSTRUCTURE":
                out.append(b"BODYSTRUCTURE " + (self.structure or self._shape(self.raw)))
                continue
            where, start, size = re.fullmatch(rb"BODY\.PEEK\[([^\]]*)\](?:<(\d+)\.(\d+)>)?", item).groups()
            got = self._section(where)
            if start is not None:
                got = got[int(start):int(start) + int(size)]
            self.sent += len(got)
            out.append(b"BODY[%s]%s {%d}\r\n" % (where, b"<%s>" % start if start is not None else b"", len(got)) + got)
        return b"* 1 FETCH (UID 7 " + b" ".join(out) + b")\r\n"

    def _serve(self, far):
        f = far.makefile("rwb")
        f.write(b"* OK ready\r\n")
        f.flush()
        while line := f.readline():
            tag, rest = line.rstrip(b"\r\n").split(b" ", 1)
            if rest.startswith(b"UID FETCH"):
                self.fetches.append(rest.split(b" ", 3)[3].decode())
                f.write(self._answer(rest))
            elif rest.startswith(b"CAPABILITY"):
                f.write(b"* CAPABILITY IMAP4rev1\r\n")
            f.write(tag + b" OK done\r\n")
            f.flush()

    def client(self):
        import imaplib
        near, far = socket.socketpair()
        threading.Thread(target=self._serve, args=(far,), daemon=True).start()

        class Client(imaplib.IMAP4):
            def _create_socket(self, timeout):
                return near

        c = Client("test")
        c.state = "AUTH"
        return c

    def reader(self):
        return build_email_tools(imap_factory=self.client, smtp_factory=None, self_address="her@home.example")[1]


def _mail(text="Here it is.", html=None, files=(), first=False):
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = "Sam <sam@example.net>", "her@home.example", "the lease é"
    m["Date"] = "Tue, 29 Dec 2026 10:00:00 -0500"
    if text is not None:
        m.set_content(text)
        if html:
            m.add_alternative(html, subtype="html")
    else:
        m.set_content(html, subtype="html")
    for data, main, sub, name, kw in files:
        m.add_attachment(data, maintype=main, subtype=sub, filename=name, **kw)
    if first:                                         # the attachments stand before the text
        m._payload = m._payload[1:] + m._payload[:1]
    return m.as_bytes(policy=SMTP)


PDF = (NOISE, "application", "pdf", "Lease 2027 é.pdf", {})
PHOTO = (NOISE[:300_001], "image", "jpeg", "porch.jpg", {})
SMALL = (b"a,b\r\n1,2\r\n", "text", "csv", "rooms.csv", {})
INLINE = (NOISE[:400_000], "image", "png", None, {"disposition": "inline"})


def _wrapped(width):
    """The PDF with lines of another length than the usual 76."""
    raw = _mail(files=[PDF])
    at = raw.index(b"\r\n\r\n", raw.index(b"application/pdf")) + 4
    end = raw.index(b"\r\n--", at)
    data = raw[at:end].replace(b"\r\n", b"")
    return raw[:at] + b"\r\n".join(data[i:i + width] for i in range(0, len(data), width)) + raw[end:]


def _uneven():
    raw = _mail(files=[PDF])
    at = raw.index(b"\r\n\r\n", raw.index(b"application/pdf")) + 4 + 78 * 2000
    return raw[:at] + raw[at:at + 40] + b"\r\n" + raw[at + 40:]


def _forwarded():
    inner = EmailMessage()
    inner["Subject"] = "the one before"
    inner.set_content("inside")
    inner.add_attachment(NOISE[:300_000], maintype="image", subtype="png", filename="inside.png")
    m = EmailMessage()
    m["From"], m["Subject"] = "sam@example.net", "fwd"
    m.set_content("see below")
    m.add_attachment(inner)
    return m.as_bytes(policy=SMTP)


BIG = {
    "a pdf": _mail(html="<p>Here it <b>is</b>.</p>", files=[PDF]),
    "photos before the words": _mail(files=[PHOTO, PHOTO, SMALL], first=True),
    "sizes to the byte": _mail(files=[(NOISE[:n], "application", "zip", f"{n}.zip", {}) for n in (300_000, 300_001, 300_002, 56, 57, 58, 0)]),
    "only a web page": _mail(text=None, html="<p>Hello</p>", files=[PDF]),
    "no words at all": _mail(text=" ", files=[PDF]),
    "a picture with no name": _mail(files=[INLINE, PDF]),
    "quoted-printable": _mail(text="Gr\u00fc\u00dfe, " * 50, files=[(NOISE[:120_000], "application", "zip", "a.zip", {"cte": "quoted-printable"})]),
    "words as they are": _mail(files=[(b"plain words\r\n" * 30_000, "text", "plain", "log.txt", {"cte": "7bit"})]),
    "lines of 60": _wrapped(60),
    "uneven lines": _uneven(),
    "a mail in a mail": _forwarded(),
    "one long text": _mail(text="word " * 80_000),
}


@pytest.mark.parametrize("name", list(BIG))
def test_a_big_mail_says_what_it_said_when_it_was_read_whole(name, monkeypatch):
    raw = BIG[name]
    assert len(raw) > big_mail.HEAD_BYTES
    now = Mailbox(raw).reader().invoke({"uid": "7"})
    monkeypatch.setattr(big_mail, "HEAD_BYTES", 100 * MB)                      # as before: all of it, whatever its size
    before = Mailbox(raw).reader().invoke({"uid": "7"})
    assert now == before and "From: " in now and "failed" not in now


@pytest.mark.parametrize("name", ["a pdf", "photos before the words", "sizes to the byte", "lines of 60", "only a web page"])
def test_the_attachments_stay_where_they_are(name):
    box = Mailbox(BIG[name])
    box.reader().invoke({"uid": "7"})
    assert box.sent < big_mail.HEAD_BYTES + 20_000 and "(BODY.PEEK[])" not in box.fetches


def test_ten_megabytes_take_next_to_no_memory():
    box = Mailbox(_mail(files=[(NOISE * 14, "application", "pdf", "plans.pdf", {})]))
    read = box.reader()
    read.invoke({"uid": "7"})                         # the mailbox has taken its mail apart; its copies don't count
    tracemalloc.start()
    try:
        said = read.invoke({"uid": "7"})
        held = tracemalloc.get_traced_memory()[1] / MB
    finally:
        tracemalloc.stop()
    assert f"plans.pdf ({len(NOISE) * 14} bytes)" in said
    assert held < 8, f"{held:.0f} MB in memory for a mail of {len(box.raw) / MB:.0f}"


@pytest.mark.parametrize("structure", [b"NIL", b"(", b'("APPLICATION" "PDF" NIL NIL NIL "BASE64" 12)',
                                       b'(("TEXT" "PLAIN" NIL NIL NIL "7BIT" 12 1)("TEXT" "PLAIN" NIL NIL NIL "7BIT" 12 1) "MIXED")'])
def test_a_structure_that_makes_no_sense_means_the_whole_mail_is_read(structure):
    box = Mailbox(BIG["a pdf"], structure=structure)
    said = box.reader().invoke({"uid": "7"})
    assert said == Mailbox(BIG["a pdf"]).reader().invoke({"uid": "7"})


def test_a_small_mail_is_one_trip_as_ever():
    box = Mailbox(_mail())
    assert box.reader().invoke({"uid": "7"}).endswith("\n\nHere it is.") and len(box.fetches) == 1


def who(person, thread="t"):
    return {"configurable": {"identity": {"user_id": person}, "thread_id": thread}}


def test_reading_on_opens_the_mail_once_and_only_for_who_opened_it():
    box = Mailbox(_mail(text="word " * 5000, files=[SMALL]))
    read, on = box.reader(), {"uid": "7", "start": BODY_TRUNCATE_AT}
    fresh = box.reader().invoke(on)
    box.fetches.clear()
    read.invoke({"uid": "7"}, config=who("a"))
    assert read.invoke(on, config=who("a")) == fresh and len(box.fetches) == 1
    assert "rooms.csv" in fresh and fresh.startswith("From: Sam")
    for other in (who("b"), who("a", "another room")):
        n = len(box.fetches)
        assert read.invoke(on, config=other) == fresh and len(box.fetches) == n + 1
    n = len(box.fetches)
    read.invoke({"uid": "7"}, config=who("a"))                                 # from the start: read anew
    assert len(box.fetches) == n + 1
