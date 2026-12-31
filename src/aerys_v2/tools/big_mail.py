"""One mail, opened without its attachments (Stitch Loop, 12/29: a mail with a 10 MB attachment took 105 in memory, only for
read_email to say how big it is).

The server is asked how the mail is built (BODYSTRUCTURE), then for each part's own header lines, then for the words, and of an
attachment only for its two ends, which is enough to tell its size to the byte. What comes back is the mail as email's own parser
would have built it, so whoever reads it reads it as before; an attachment left with the server carries its size in `size_there`.
Anything that is not as expected (a mail inside the mail, a server's odd answer, attachments with uneven lines) gives None: then
the whole mail is read, as before.
"""
from __future__ import annotations

import email
import email.policy
import imaplib
import logging
import re
from email.message import EmailMessage
from itertools import takewhile
from typing import Any

log = logging.getLogger(__name__)

#: A mail up to this size is simply read whole, in one trip (the mail watcher's number).
HEAD_BYTES = 256 * 1024
#: The ends of an attachment. The last must hold a whole line (76 characters at most, RFC 2045) and its line ends.
FIRST, LAST = 1000, 100

_TOKEN = re.compile(rb'\(|\)|"((?:[^"\\]|\\.)*)"|[^\s()"]+')
_LITERAL = re.compile(rb"\{\d+\}$")
_SECTION = re.compile(rb"BODY\[([^\]]*)\](?:<(\d+)>)?")


def _shape(data: Any) -> list:
    """The BODYSTRUCTURE of the answer as lists in lists."""
    open_lists: list[list] = [[]]
    for item in data:
        line, literal = item if isinstance(item, tuple) else (item, None)
        for t in _TOKEN.finditer(line if literal is None else _LITERAL.sub(b"", line)):
            if t[0] == b"(":
                open_lists.append([])
            elif t[0] == b")":
                done = open_lists.pop()
                open_lists[-1].append(done)
            else:
                open_lists[-1].append(t[0] if t[1] is None else t[1])
        if literal is not None:
            open_lists[-1].append(literal)
    said = open_lists[0][-1]
    return said[said.index(b"BODYSTRUCTURE") + 1]


def _kids(node: list) -> list[list]:
    return list(takewhile(lambda n: isinstance(n, list), node))


def _base64_size(octets: int, first: bytes, last: bytes) -> int:
    """How many bytes OCTETS of base64 in even lines are, from their FIRST and LAST bytes. ValueError if they aren't even."""
    width, ended = first.index(b"\r\n") + 2, last.rstrip(b"\r\n")
    octets -= len(last) - len(ended)
    breaks = (octets - 1) // width
    if len(ended.rpartition(b"\r\n")[2]) != octets - breaks * width or (octets - 2 * breaks) % 4 or b"\r\n" not in ended:
        raise ValueError("uneven lines")
    return (octets - 2 * breaks) // 4 * 3 - ended.count(b"=")


def opened(imap: Any, uid: str) -> EmailMessage | None:
    """The mail UID of the selected mailbox, or None: read it whole."""

    def fetch(*items: str) -> dict[tuple[str, int], bytes]:
        _typ, data = imap.uid("FETCH", uid, f"({' '.join(items)})")
        got = {}
        for item in data or []:
            if isinstance(item, tuple):
                where, start = _SECTION.findall(item[0])[-1]
                got[where.decode(), int(start or 0)] = item[1]
        return got

    try:
        _typ, data = imap.uid("FETCH", uid, "(BODYSTRUCTURE)")
        shape = _shape(data)

        def places(node: list, at: str = "") -> list[str]:
            return [at] + [p for i, kid in enumerate(_kids(node), 1) for p in places(kid, f"{at}.{i}".lstrip("."))]

        heads = fetch(*(f"BODY.PEEK[{f'{at}.MIME' if at else 'HEADER'}]" for at in places(shape)))
        where: dict[int, tuple[str, int]] = {}            # a part's place in the mail, and how long it is there

        def build(node: list, at: str = "") -> EmailMessage:
            part = email.message_from_bytes(heads[f"{at}.MIME" if at else "HEADER", 0], policy=email.policy.default)
            kids = _kids(node)
            if bool(kids) != (part.get_content_maintype() == "multipart") or part.get_content_maintype() == "message":
                raise ValueError("not a plain part")
            if kids:
                part.set_payload([build(kid, f"{at}.{i}".lstrip(".")) for i, kid in enumerate(kids, 1)])
            else:
                where[id(part)] = at or "1", int(node[6])
            return part

        msg = build(shape)
        words = [id(p) for p in (msg.get_body(("plain",)), msg.get_body(("html",))) if p is not None]
        whole, ends = [], []
        for part in msg.walk():
            how = str(part.get("content-transfer-encoding", "7bit")).lower()
            if id(part) in words:
                whole.append(part)
            elif id(part) in where and (part.get_filename() or part.get_content_disposition() == "attachment"):
                size = where[id(part)][1]
                if how == "base64" and size > FIRST + LAST:
                    ends.append(part)
                elif how in ("7bit", "8bit", "binary"):
                    part.size_there = size
                else:
                    whole.append(part)
        asked = [f"BODY.PEEK[{where[id(p)][0]}]" for p in whole]
        for part in ends:
            at, size = where[id(part)]
            asked += [f"BODY.PEEK[{at}]<0.{FIRST}>", f"BODY.PEEK[{at}]<{size - LAST}.{LAST}>"]
        got = fetch(*asked) if asked else {}
        for part in whole:
            part.set_payload(got[where[id(part)][0], 0].decode("ascii", "surrogateescape"))
        for part in ends:
            at, size = where[id(part)]
            part.size_there = _base64_size(size, got[at, 0], got[at, size - LAST])
        return msg
    except imaplib.IMAP4.abort:
        raise                                             # the line is gone: the caller tries again on a new one
    except (imaplib.IMAP4.error, ValueError, IndexError, KeyError, TypeError, AttributeError) as e:
        log.info("read_email: a big mail is read whole (%s)", type(e).__name__)
        return None
