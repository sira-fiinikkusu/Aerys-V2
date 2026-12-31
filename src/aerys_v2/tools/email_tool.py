"""email_tool — the EMAIL TOOLS: search/read her own Gmail inbox over IMAP, plus
draft-then-confirm sending over SMTP as her own address.

n8n mapping: this file replaces V1's 05-03 Email Sub-Agent (kbKrKBVUgwU6n9gg) —
an AI Agent sub-workflow hung off the Core Agent by a toolWorkflow node, with a
Check Email Auth gate that HAD to be wired before Parse Email Intent (miswire it
and every caller got email access). Here there is no sub-agent and no wiring
order to get wrong: these are four flat LangChain tools the action graph binds,
and the send capability is gated by an explicit `confirmed` parameter instead of
a workflow branch.

DATABASE: none of its own. This module receives no conn. The mailbox itself is
the durable store (Gmail keeps the Sent copy). send_email asks email_sent.py
(fence item 18) whether every recipient was already emailed with his yes; the
outside guard writes that ledger after a real send.

The injection seam (same philosophy as build_home_control_tool): the integrator
wires credentials by passing two zero-arg factories —

  imap_factory() -> an authenticated imaplib.IMAP4_SSL-shaped object
                    (imap.gmail.com, already logged in; a fake in tests)
  smtp_factory() -> an authenticated smtplib.SMTP_SSL-shaped object
                    (smtp.gmail.com, already logged in; a fake in tests)

and self_address, the ONLY From address sends ever use. The tools NEVER read
Settings and open nothing at import time — construction knows config, behavior
doesn't. Connections are opened per call and closed best-effort, so a stale
socket can never wedge a later turn.

Contracts every tool here obeys (same as tools/home_control.py, tools/web_search.py):

1. HONEST FAILURE — every error path returns a plain STRING the model must
   relay. NEVER raise out of a tool: an exception inside a ToolNode kills the
   whole action turn (the V1 failed-webhook-kills-execution outage mode). A
   dead IMAP server, a malformed message, an SMTP refusal — all come back as
   honest words.
2. DRAFT-THEN-CONFIRM — draft_email has ZERO side effects; it exists so the
   fully-formatted draft lands in the conversation where the owner can read it.
   send_email refuses unless confirmed=true, and its description spells out the
   concrete trigger ("the owner has seen this exact draft and explicitly said
   to send it in their most recent message") — the V1 lesson that generic
   instructions get skipped but unmistakable triggers get followed.
3. ANTI-PLACEHOLDER — the presence-gate-placeholder-trap lesson: a model that
   must fill a `to` field will invent one. Both draft_email and send_email
   describe-and-enforce "never invent an address": descriptions say to ASK when
   the owner didn't give one, and a format backstop refuses example.com-style
   placeholders and non-address strings outright.
4. READ-ONLY READS — search/read select the mailbox readonly, so peeking at
   the inbox can never flip \\Seen flags or otherwise change anything.
"""

import email
import email.policy
import imaplib
import logging
import re
import smtplib
import time
from email.header import decode_header, make_header
from email.message import EmailMessage
from typing import Any, Callable

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from aerys_v2 import email_sent
from aerys_v2.tools import big_mail
from aerys_v2.tools.gmail_drafts import html_text, part_of
from aerys_v2.tools.kept_text import KeptTexts, whose

log = logging.getLogger(__name__)

# The seams: zero-arg callables returning connected+authenticated clients.
ImapFactory = Callable[[], Any]
SmtpFactory = Callable[[], Any]

# Result-count ceiling for search — enough to disambiguate, few enough to not
# blow the tool-message budget (same knob philosophy as home_control.SEARCH_LIMIT).
SEARCH_LIMIT_MAX = 10
SEARCH_LIMIT_DEFAULT = 5

# How much of a message read_email gives at once (as for his mail); start= reads on (12/24).
BODY_TRUNCATE_AT = 12_000

# Per-line header trims for the compact search listing.
FROM_TRUNCATE_AT = 60
SUBJECT_TRUNCATE_AT = 100

# One fresh-session retry for READ-ONLY mailbox ops after a short backoff —
# the home_control._get_with_retry pattern, ported (gap #28, 2026-08-07: a
# single transient IMAP hiccup cost a whole model round-trip to recover).
# Sends stay single-shot on purpose: a retried send could double-deliver.
TRANSIENT_RETRY_BACKOFF_S = 0.6

# The refusal send_email returns when confirmed isn't true — a fixed sentence so
# tests (and the model) see one stable contract, not paraphrase drift.
UNCONFIRMED_REFUSAL = (
    "NOT SENT: send_email requires confirmed=true. Show the owner the exact "
    "draft (use draft_email) and get an explicit yes in their most recent "
    "message before setting confirmed=true."
)

# Anti-placeholder backstop (reference_presence_gate_placeholder_trap): the
# classic invented addresses a model reaches for when it was never given one.
_PLACEHOLDER_DOMAINS = frozenset({"example.com", "example.org", "example.net"})
_PLACEHOLDER_LOCALPARTS = frozenset(
    {"recipient", "someone", "placeholder", "email", "address", "name", "user"}
)


def shape_problem(addr: str) -> str | None:
    """None if `addr` has the shape of one address (exactly one @, a dotted domain, no whitespace at all); an honest
    reason if not. The outside-text card checks this too before it shows a `To:` line (review r1: a line break in
    `to` could spoof the card)."""
    a = addr.strip()
    if not a:
        return "no recipient address was given"
    # CR/LF inside an address is header injection ('a\nb@c.io' — .strip() only
    # trims the ends) and crashes EmailMessage header assembly (review finding
    # 2026-07-11). Any whitespace, not just literal space.
    if any(c.isspace() for c in a) or a.count("@") != 1:
        return f"'{a}' is not a valid email address"
    local, _, domain = a.partition("@")
    if not local or "." not in domain:
        return f"'{a}' is not a valid email address"
    return None


def _addr_problem(addr: str) -> str | None:
    """None if `addr` looks like a real single address; an honest reason if not.

    Deliberately shallow (shape_problem, then the placeholder trap) — not RFC 5322
    validation. Gmail rejects genuinely bad addresses and that failure comes back
    honestly from send anyway.
    """
    problem = shape_problem(addr)
    if problem:
        return problem
    a = addr.strip()
    local, _, domain = a.partition("@")
    if domain.lower() in _PLACEHOLDER_DOMAINS or local.lower() in _PLACEHOLDER_LOCALPARTS:
        return (
            f"'{a}' looks like a placeholder, not a real address — the owner "
            "never gave this address. Ask the owner for the recipient's actual "
            "email address; never invent one."
        )
    return None


def _validate_recipients(to: str) -> tuple[list[str], str | None]:
    """Split a comma-separated `to` into clean addresses; (addrs, problem)."""
    addrs = [a.strip() for a in (to or "").split(",") if a.strip()]
    if not addrs:
        return [], "no recipient address was given"
    for a in addrs:
        problem = _addr_problem(a)
        if problem:
            return [], problem
    return addrs, None


def unknown_recipient(addrs: list[str], people) -> str | None:
    """D27: mail goes only to an address on exactly one person's record. None when every one is, else why not. The one
    check for a draft, his Approve card and the send (12/24: only the send asked, so he said yes to mail that could
    not go). Raises when the records can't be read."""
    for address in addrs:
        found = people("email", address) if people is not None else []
        matches = {(str(p.get("person_id") or ""), str(p.get("address") or "").strip().lower()) for p in found}
        if len(matches) != 1 or not next(iter(matches))[0] or next(iter(matches))[1] != address.lower():
            return (f"that email address ({address}) is not one known, unambiguous recipient in the people records. If "
                    "Chris gave you the address, save it to that person with save_contact_email and try again; else ask "
                    "him whose it is.")
    return None


def _imap_quote(text: str) -> str:
    """Quote a string for use inside an IMAP SEARCH command.

    CR/LF are stripped, not escaped: a newline inside the quoted string ends
    the IMAP command line and starts a NEW command (injection surface — the
    trigger path is prompt-injected mail steering tool args; review finding
    2026-07-11). Search terms lose nothing meaningful by dropping newlines.
    """
    clean = text.replace("\r", " ").replace("\n", " ")
    return '"' + clean.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _decode_hdr(value: Any) -> str:
    """RFC 2047 header → readable str, never raising (malformed → best effort)."""
    if not value:
        return ""
    try:
        decoded = str(make_header(decode_header(str(value))))
    except Exception:
        decoded = str(value)
    return " ".join(decoded.split())  # collapse folded-header newlines/runs


def _trim(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit].rstrip() + "…"


def _fetch_payload(data: Any) -> bytes | None:
    """Extract the literal bytes from an imaplib FETCH response.

    imaplib returns a list mixing b')' terminators and (envelope, payload)
    tuples; the message bytes are the second element of a tuple item.
    """
    for item in data or []:
        if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], (bytes, bytearray)):
            return bytes(item[1])
    return None


#: Whose headers these are, as the server says it (RFC 3501: the answer to a UID FETCH always names the uid).
_ANSWERED_UID = re.compile(rb"\bUID (\d+)", re.I)


def _headers_by_uid(imap: Any, uids: list[str]) -> dict[str, bytes]:
    """The listing headers of these messages by uid, in one trip (12/24: one trip over the internet for each).

    The answers come in the server's order, not ours, and a message that is gone is simply not among them, so each is
    filed under the uid it names; that may stand after the headers. A server that refuses the whole lot over one
    message is asked one by one, so the others still show.
    """
    found: dict[str, bytes] = {}

    def ask(which: str) -> bool:
        typ, data = imap.uid("FETCH", which, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
        items = list(data or [])
        for item, after in zip(items, items[1:] + [b""]):
            raw = _fetch_payload([item])
            if raw is None:
                continue
            named = _ANSWERED_UID.search(item[0]) or (isinstance(after, bytes) and _ANSWERED_UID.search(after))
            if named:
                found.setdefault(named.group(1).decode("ascii"), raw)
        return typ == "OK"

    if not ask(",".join(uids)) and len(uids) > 1:
        for uid in uids:
            ask(uid)
    return found


def _size(part: Any) -> int:
    """How big an attachment is; one that stayed with the server says it itself (big_mail)."""
    there = getattr(part, "size_there", None)
    return len(part.get_payload(decode=True) or b"") if there is None else there


def _close_quietly(client: Any, method_names: tuple[str, ...]) -> None:
    """Best-effort teardown — a hung LOGOUT/QUIT must never cost the turn."""
    for name in method_names:
        fn = getattr(client, name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
            return


def build_email_tools(
    *,
    imap_factory: ImapFactory,
    smtp_factory: SmtpFactory,
    self_address: str,
    people=None,
) -> list:
    """Close over the mailbox seams and return the four email tools.

    Everything injectable, same seam as build_home_control_tool: tests pass
    fakes; the factory passes real imaplib/smtplib constructors closed over the
    Gmail app-password credentials. self_address is the owner-agent's own Gmail
    address — the only From identity sends ever carry.
    """
    if not self_address or "@" not in self_address:
        # Construction-time honesty (the build_web_search_tool blank-key rule):
        # a bogus self address is a wiring bug, caught here, not at first send.
        raise ValueError("build_email_tools needs a real self_address (got %r)" % self_address)
    sender = self_address.strip()
    kept = KeptTexts()

    def _uid_search_utf8(imap: Any, query: str) -> list[bytes]:
        """The same search for a query with an accent or a curly quote (12/24): imaplib writes plain ASCII only, so
        the words go as a UTF-8 literal, which it sends after the command. One literal a command, so the fallback is
        TEXT alone (it covers the headers too)."""
        said = " ".join(query.split()).encode("utf-8")
        for key in ("X-GM-RAW", "TEXT"):
            imap.literal = said
            try:
                typ, data = imap.uid("SEARCH", "CHARSET", "UTF-8", key)
            except imaplib.IMAP4.abort:
                raise
            except Exception:
                if key == "TEXT":
                    raise
                continue
            if typ == "OK":
                return (data[0] or b"").split()
        raise RuntimeError(f"IMAP search returned {typ}")

    def _uid_search(imap: Any, query: str) -> list[bytes]:
        """UID SEARCH: Gmail X-GM-RAW first (full gmail search syntax), plain
        SUBJECT/FROM/TEXT OR-search as the fallback. Raises on hard failure —
        callers wrap in the honest-string try/except."""
        if not query.isascii():
            return _uid_search_utf8(imap, query)
        q = _imap_quote(query)
        data = None
        try:
            typ, data = imap.uid("SEARCH", "X-GM-RAW", q)
            if typ != "OK":
                data = None
        except Exception:
            # Not Gmail (or the extension refused) — fall through to plain SEARCH.
            data = None
        if data is None:
            typ, data = imap.uid(
                "SEARCH", "OR", "OR", "SUBJECT", q, "FROM", q, "TEXT", q
            )
            if typ != "OK":
                raise RuntimeError(f"IMAP search returned {typ}")
        return (data[0] or b"").split()

    def _read_with_retry(op_name: str, op: Callable[[Any], str]) -> str:
        """Run a read-only mailbox op; ONE fresh-session retry on any failure.

        Reads (readonly SELECT + BODY.PEEK) are side-effect-free, so a second
        attempt can never double-do anything — while a transient IMAP blip
        (TLS handshake flake, dropped session, Gmail momentarily grumpy) heals
        invisibly instead of surfacing as a failed tool call the model has to
        notice and retry itself. Hard failures still come back as the same
        honest strings as before, just after two attempts instead of one.
        """
        for final in (False, True):
            try:
                imap = imap_factory()
            except Exception as e:
                if final:
                    return (
                        f"email {op_name} failed: the mailbox is unreachable "
                        f"right now ({e})."
                    )
                time.sleep(TRANSIENT_RETRY_BACKOFF_S)
                continue
            try:
                return op(imap)
            except Exception as e:
                if final:
                    return f"email {op_name} failed: {e}."
                time.sleep(TRANSIENT_RETRY_BACKOFF_S)
            finally:
                _close_quietly(imap, ("logout", "close"))
        raise AssertionError("unreachable")  # pragma: no cover

    @tool
    def search_email(query: str, limit: int = SEARCH_LIMIT_DEFAULT, start: int = 0) -> str:
        """Search your own Gmail inbox (yours, Aerys's; not Chris's mail) for messages.

        CALL THIS TOOL whenever someone asks about your email — "did you get an
        email from...", "any mail about the invoice?", "find that message from
        Delta", "check your inbox". You have NO access to the mailbox except
        through this tool; never claim to know what's in the inbox without
        calling it.

        query: what to look for. Gmail search syntax works here — e.g.
        "from:delta.com", "subject:invoice", "newer_than:7d flight" — and plain
        words match sender/subject/body as a fallback.
        limit: how many results to return (default 5, max 10).
        start: how many of the newest to pass over, to see older ones; the last
        line says how many match in all and which start comes next.

        Returns the newest matches first, one per line:
        `uid | from | date | subject`. To read a message's body, call
        read_email with the uid from this listing.
        """
        q = (query or "").strip()
        if not q:
            return "search_email needs a query — there is nothing to search for."
        try:
            count = int(limit)
        except (TypeError, ValueError):
            count = SEARCH_LIMIT_DEFAULT
        count = max(1, min(count, SEARCH_LIMIT_MAX))

        def _search(imap: Any) -> str:
            imap.select("INBOX", readonly=True)
            uids = _uid_search(imap, q)
            if not uids:
                return f"No emails in the inbox match {q!r}."
            # UIDs ascend with arrival — take the newest `count`, newest first.
            whole, at = len(uids), max(0, start)
            if at >= whole:
                return f"Only {whole} email{'s match' if whole != 1 else ' matches'} {q!r}; there is nothing at start={at}."
            picked = uids[::-1][at:at + count]
            wanted = [uid.decode("ascii", "replace") for uid in picked]
            found = _headers_by_uid(imap, wanted)
            lines: list[str] = []
            for uid_s in wanted:
                raw = found.get(uid_s)
                if raw is None:
                    lines.append(f"{uid_s} | (headers unavailable)")
                    continue
                msg = email.message_from_bytes(raw)
                lines.append(
                    f"{uid_s}"
                    f" | {_trim(_decode_hdr(msg.get('From')), FROM_TRUNCATE_AT) or '(unknown sender)'}"
                    f" | {_decode_hdr(msg.get('Date')) or '(no date)'}"
                    f" | {_trim(_decode_hdr(msg.get('Subject')), SUBJECT_TRUNCATE_AT) or '(no subject)'}"
                )
            shown = at + len(picked)
            lines.append(f"[showing {at + 1} to {shown} of {whole} matching"
                         + (f"; for older ones call again with start={shown}]" if shown < whole else "; no older ones]"))
            return "\n".join(lines)

        return _read_with_retry("search", _search)

    @tool
    def read_email(uid: str, config: RunnableConfig, start: int = 0) -> str:
        """Read ONE email from your own inbox — headers, its text, and what is attached.

        CALL THIS TOOL after search_email, passing a uid from its results, when
        the user wants to know what a message actually says. Never summarize an
        email you have not read through this tool.

        uid: the message uid exactly as search_email listed it.
        start: where to read from, in characters. A long message comes a part at
        a time; when it says it continues, call again with the start it gives.

        Returns From/To/Date/Subject headers, the decoded text body (a mail that
        is only a web page is turned into text), and the names and sizes of any
        attachments: say when there is one; you can't open it.
        """
        uid_s = (uid or "").strip() if isinstance(uid, str) else str(uid)
        if not uid_s:
            return "read_email needs the uid of a message — call search_email first."
        # uids are digits, full stop. Anything else spliced into imap.uid() is
        # protocol text under model control (review finding 2026-07-11).
        if not uid_s.isdigit():
            return (
                f"'{uid_s}' is not a message uid — uids are plain numbers from "
                "search_email's results."
            )

        def _told(about: tuple[str, str], body: str) -> str:
            headers, attached = about
            return headers + "\n\n" + part_of(body, start, BODY_TRUNCATE_AT) + attached

        key = (*whose(config), uid_s)
        opened = kept.get(key) if start > 0 else None      # reading on in what this person opened here minutes ago
        if opened is not None:
            return _told(*opened)
        kept.drop(key)

        def _read(imap: Any) -> str:
            imap.select("INBOX", readonly=True)

            def _raw(what: str) -> bytes | None:
                typ, data = imap.uid("FETCH", uid_s, f"(BODY.PEEK[]{what})")
                return _fetch_payload(data) if typ == "OK" else None

            raw = _raw(f"<0.{big_mail.HEAD_BYTES}>")
            msg = None
            if raw is not None and len(raw) >= big_mail.HEAD_BYTES:      # there is more of it: without its attachments
                msg = big_mail.opened(imap, uid_s)
                raw = _raw("") if msg is None else raw
            if raw is None:
                return (
                    f"No email with uid {uid_s} was found — the uid may be stale; "
                    "run search_email again for fresh uids."
                )
            if msg is None:
                msg = email.message_from_bytes(raw, policy=email.policy.default)
            header_lines = [
                f"From: {_decode_hdr(msg.get('From')) or '(unknown)'}",
                f"To: {_decode_hdr(msg.get('To')) or '(unknown)'}",
                f"Date: {_decode_hdr(msg.get('Date')) or '(unknown)'}",
                f"Subject: {_decode_hdr(msg.get('Subject')) or '(no subject)'}",
            ]
            body = ""
            for kind in ("plain", "html"):              # 12/24: an HTML-only mail is read, as his mail's reader does
                body_part = None if body else msg.get_body(preferencelist=(kind,))
                if body_part is not None:
                    body = str(body_part.get_content()).strip()
                    body = html_text(body) if kind == "html" else body
            body = body or "(this message has no readable text body)"
            attached = [f"{_trim(_decode_hdr(p.get_filename()), 300) or '(unnamed)'} ({_size(p)} bytes)"
                        for p in msg.walk() if p.get_filename() or p.get_content_disposition() == "attachment"]
            about = ("\n".join(header_lines),
                     "\n\nAttachments (names and sizes only):\n" + "\n".join(attached) if attached else "")
            if len(body) > BODY_TRUNCATE_AT:
                kept.put(key, about, body)
            return _told(about, body)

        return _read_with_retry("read", _read)

    @tool
    def draft_email(to: str, subject: str, body: str) -> str:
        """Compose an email DRAFT from your own address. This tool NEVER sends anything — zero side effects.

        CALL THIS TOOL whenever a draft is needed: the user asks you to email,
        reply to or send mail to someone you have not already emailed with his
        yes, or anywhere but his own direct conversation. Then you MUST show the returned draft
        to the owner VERBATIM and ask whether to send it — do not call send_email
        until the owner has read this exact draft and explicitly said yes.
        In his own direct conversation with you, someone you have already emailed
        with his yes you can write to with send_email directly; a new person
        always sees the draft first.

        to: the recipient's email address, EXACTLY as the owner gave it. NEVER
        invent, guess, or fill in a placeholder address — if the owner has not
        given you the recipient's actual address, ASK for it instead of calling
        this tool.
        subject: the subject line.
        body: the full plain-text message body.

        Returns the fully-formatted draft to show the owner.
        """
        addrs, problem = _validate_recipients(to)
        if not problem:
            try:
                problem = unknown_recipient(addrs, people)
            except Exception:
                problem = None              # records unreadable right now: the draft can be shown, the send asks again
        if problem:
            return f"DRAFT NOT CREATED: {problem}"
        subj = (subject or "").strip()
        text = (body or "").strip()
        if not text:
            return "DRAFT NOT CREATED: the body is empty — there is nothing to say yet."
        return (
            "DRAFT (not sent):\n"
            f"From: {sender}\n"
            f"To: {', '.join(addrs)}\n"
            f"Subject: {subj or '(no subject)'}\n"
            "\n"
            f"{text}\n"
            "\n"
            "Show this draft to the owner word-for-word and ask whether to send "
            "it. Only call send_email with confirmed=true after they explicitly "
            "say yes to THIS draft."
        )

    @tool
    def send_email(to: str, subject: str, body: str, config: RunnableConfig, confirmed: bool = False) -> str:
        """SEND an email from your own address (yours, not Chris's). IRREVERSIBLE — real mail goes out.

        HARD RULE — confirmed: only set confirmed=true after the owner has SEEN
        this exact draft (shown via draft_email) and EXPLICITLY said to send it
        in their MOST RECENT message — an explicit "yes, send it" / "send that".
        An earlier general request to "email Bob" is NOT confirmation of a draft
        the owner has not read. If in any doubt, call with confirmed=false (or
        show the draft again) — the tool will refuse and nothing is sent.
        The one exception, in his own direct conversation with you: someone you
        have already emailed with his yes you can write to without confirmed. A new person
        sees the draft first.

        Only recipients already in the people records can receive mail. After
        reading outside text, the owner's Approve button (showing this exact email)
        decides instead of confirmed: it goes only once he taps.

        to: the recipient's address EXACTLY as the owner gave it. NEVER invent
        or guess an address — if the owner never stated the recipient's actual
        email address, do not call this tool; ask them for the address.
        subject: the subject line, matching the confirmed draft when one was shown.
        body: the plain-text body, matching the confirmed draft when one was shown.
        confirmed: true ONLY under the hard rule above; without it, only people
        you have already emailed with his yes get the mail.

        On success returns "Sent: ..." — relay it. On refusal or failure returns
        an honest message; relay that too and never claim the email was sent.
        """
        # Strict truthiness: the model must assert True, not hand back a string
        # that merely LOOKS affirmative ("false" is truthy — the classic trap).
        is_confirmed = confirmed is True or (
            isinstance(confirmed, str) and confirmed.strip().lower() == "true"
        )
        # Fence item 18 (Chris 12/14): someone she has already emailed with his yes (email_sent.py) needs no
        # confirmed. Every recipient must be known; anything else is a new-recipient send and refuses exactly as
        # before, ahead of any other check. The outside-text tap and the draft gate sit in front of this tool.
        # Only in a turn that is his own (email_sent.his_own_turn, decided once per turn by the outside guard's
        # prepare_origin): Kael's line, the lens, the panel, a shared room, a wake-up keep today's rule.
        if not is_confirmed and not (email_sent.turn_is_his((config or {}).get("configurable"))
                                     and email_sent.all_known(to)):
            return UNCONFIRMED_REFUSAL

        addrs, problem = _validate_recipients(to)
        if problem:
            return f"NOT SENT: {problem}"
        try:
            unknown = unknown_recipient(addrs, people)
        except Exception:
            return "NOT SENT: I couldn't check the recipient, so nothing was sent."
        if unknown:
            return f"NOT SENT: {unknown}"
        text = (body or "").strip()
        if not text:
            return "NOT SENT: the body is empty — draft the message first."

        # Header assembly must sit inside the tool's never-raise contract:
        # msg['Subject'] raises ValueError on embedded CR/LF ('Header values
        # may not contain linefeed...'), and a raising ToolNode kills the whole
        # action turn (review finding 2026-07-11, reproduced empirically).
        # Subjects are one line by definition — collapse rather than refuse.
        try:
            msg = EmailMessage()
            msg["From"] = sender
            msg["To"] = ", ".join(addrs)
            msg["Subject"] = " ".join((subject or "").split())
            msg.set_content(text)  # EmailMessage handles UTF-8; plain text only in v1
        except Exception as e:
            return f"NOT SENT: couldn't assemble the message headers ({e})."

        try:
            smtp = smtp_factory()
        except Exception as e:
            return f"NOT SENT: the mail server is unreachable right now ({e})."
        try:
            smtp.send_message(msg)
        except (smtplib.SMTPRecipientsRefused, smtplib.SMTPSenderRefused, smtplib.SMTPResponseException) as e:
            # The server answered with a refusal: it did not take the message.
            return f"NOT SENT: the mail server refused the message ({e})."
        except Exception as e:
            # G3 (Codex review of 8a765bd): a break mid-send (a timeout after DATA, a dropped connection) may
            # come after the server took it. Never call that "not sent", and never send it again unasked.
            return (f"MAY HAVE GONE: the connection to the mail server broke while sending ({e}). Don't send it "
                    "again; tell him it may or may not have arrived.")
        finally:
            _close_quietly(smtp, ("quit", "close"))
        # No WRITE_OK_PREFIX here on purpose: an email send has no visible device
        # effect, so the spoken/text confirmation IS the feedback channel (the
        # timer-START reasoning, not the light-toggle one).
        return f"Sent: email to {', '.join(addrs)} — subject {msg['Subject'] or '(no subject)'!r}."

    return [search_email, read_email, draft_email, send_email]
