"""Offline tests for the email tools — fake IMAP/SMTP objects recording calls.

What these prove: search hits Gmail's X-GM-RAW extension first and falls back to
a plain SUBJECT/FROM/TEXT OR-search, results come back compact and newest-first,
read decodes RFC 2047 headers + the body (a part at a time when it is long), draft_email touches NOTHING (zero factory calls — pure string out),
send_email with confirmed=false NEVER touches smtp_factory, confirmed=true sends
exactly the confirmed content as self_address, placeholder/invented addresses
are refused, and every failure mode is an HONEST string (never a raise — the
ToolNode contract). No network, no real mailbox.
"""

import pytest

from aerys_v2.tools.email_tool import (
    BODY_TRUNCATE_AT,
    SEARCH_LIMIT_MAX,
    UNCONFIRMED_REFUSAL,
    build_email_tools,
)

SELF = "aerys@siravaultlore.work"


# ---- fakes ------------------------------------------------------------------------

def _headers(from_, date, subject):
    return (
        f"From: {from_}\r\nDate: {date}\r\nSubject: {subject}\r\n\r\n"
    ).encode()


PLAIN_MSG = (
    b"From: Delta <no-reply@delta.com>\r\n"
    b"To: Chris <chris@example-owner.dev>\r\n"
    b"Date: Fri, 10 Jul 2026 09:00:00 -0400\r\n"
    b"Subject: =?utf-8?q?Flight_confirmation_=E2=9C=88?=\r\n"
    b"Content-Type: text/plain; charset=utf-8\r\n"
    b"\r\n"
    b"Your flight DL123 departs at 9am.\r\n"
)

HTML_ONLY_MSG = (
    b"From: a@b.co\r\n"
    b"Subject: shiny\r\n"
    b"Content-Type: text/html; charset=utf-8\r\n"
    b"\r\n"
    b"<p>hello</p>\r\n"
)


class FakeIMAP:
    """Records every call; answers uid SEARCH/FETCH like imaplib would."""

    def __init__(self, *, uids=b"3 7 12", fetch_raw=PLAIN_MSG, gm_raw="ok"):
        # gm_raw: "ok" = X-GM-RAW works, "no" = returns NO, "raise" = raises
        self.calls: list[tuple] = []
        self.uids = uids
        self.fetch_raw = fetch_raw
        self.gm_raw = gm_raw
        self.logged_out = False

    def select(self, mailbox, readonly=False):
        self.calls.append(("select", mailbox, readonly))
        return ("OK", [b"3"])

    def uid(self, command, *args):
        self.calls.append(("uid", command, *args))
        if command == "SEARCH":
            if args and args[0] == "X-GM-RAW":
                if self.gm_raw == "raise":
                    raise Exception("X-GM-RAW unknown")
                if self.gm_raw == "no":
                    return ("NO", [None])
                return ("OK", [self.uids])
            return ("OK", [self.uids])  # the plain fallback search
        if command == "FETCH":
            uids, spec = args
            data = []
            for uid_s in sorted(uids.split(","), key=int):      # a server answers in its own order, and names the uid
                if "HEADER.FIELDS" in spec:
                    raw = _headers(
                        f"sender{uid_s}@mail.test",
                        "Thu, 9 Jul 2026 12:00:00 -0400",
                        f"subject for {uid_s}",
                    )
                else:
                    raw = self.fetch_raw
                if raw is not None:
                    data += [(f"1 (UID {uid_s} BODY[] {{{len(raw)}}}".encode(), raw), b")"]
            return ("OK", data or [None])
        raise AssertionError(f"unexpected uid command {command}")

    def logout(self):
        self.calls.append(("logout",))
        self.logged_out = True


class FakeSMTP:
    def __init__(self, *, fail=False):
        self.sent = []
        self.fail = fail
        self.quit_called = False

    def send_message(self, msg):
        if self.fail:
            # What smtplib really raises when the server answers with a refusal (G3: a refusal is "not sent";
            # a break mid-send is "may have gone", below).
            import smtplib
            raise smtplib.SMTPDataError(550, b"relaying denied")
        self.sent.append(msg)

    def quit(self):
        self.quit_called = True


class CountingFactory:
    """Wraps a fake; records how many times the seam was opened."""

    def __init__(self, obj=None, raise_on_call=False):
        self.obj = obj
        self.calls = 0
        self.raise_on_call = raise_on_call

    def __call__(self):
        self.calls += 1
        if self.raise_on_call:
            raise Exception("connection refused")
        return self.obj


def known_people(platform, address):
    return [{"person_id": "known-person", "address": address}] if address == "real.person@company.io" else []


def make_tools(imap=None, smtp=None):
    imap_f = CountingFactory(imap or FakeIMAP())
    smtp_f = CountingFactory(smtp or FakeSMTP())
    search, read, draft, send = build_email_tools(
        imap_factory=imap_f, smtp_factory=smtp_f, self_address=SELF, people=known_people
    )
    return search, read, draft, send, imap_f, smtp_f


# ---- search_email -----------------------------------------------------------------

def test_search_uses_gm_raw_and_formats_newest_first():
    imap = FakeIMAP(uids=b"3 7 12")
    search, *_ = make_tools(imap=imap)
    out = search.invoke({"query": "from:delta.com"})
    # X-GM-RAW rode the first SEARCH, quoted
    search_calls = [c for c in imap.calls if len(c) > 1 and c[1] == "SEARCH"]
    assert search_calls[0][2] == "X-GM-RAW"
    assert search_calls[0][3] == '"from:delta.com"'
    # newest (highest uid) first, compact pipe format
    lines = out.splitlines()
    assert lines[0].startswith("12 | sender12@mail.test | ")
    assert lines[-2].startswith("3 | ")
    assert lines[-1] == "[showing 1 to 3 of 3 matching; no older ones]"
    assert "subject for 12" in lines[0]
    # reads are readonly — peeking never flips \Seen
    assert ("select", "INBOX", True) in imap.calls
    assert imap.logged_out


def test_search_falls_back_to_plain_search_when_gm_raw_refused():
    for mode in ("no", "raise"):
        imap = FakeIMAP(uids=b"5", gm_raw=mode)
        search, *_ = make_tools(imap=imap)
        out = search.invoke({"query": "invoice"})
        search_calls = [c for c in imap.calls if len(c) > 1 and c[1] == "SEARCH"]
        assert len(search_calls) == 2
        # fallback is the SUBJECT/FROM/TEXT OR-search
        assert search_calls[1][2:] == (
            "OR", "OR", "SUBJECT", '"invoice"', "FROM", '"invoice"', "TEXT", '"invoice"'
        )
        assert out.startswith("5 | ")


def test_search_limit_clamped_to_max():
    imap = FakeIMAP(uids=b"1 2 3 4 5 6 7 8 9 10 11 12")
    search, *_ = make_tools(imap=imap)
    out = search.invoke({"query": "q", "limit": 99})
    assert len(out.splitlines()) == SEARCH_LIMIT_MAX + 1


def test_search_says_how_many_match_and_reaches_the_older_ones():
    """12/24: "how many mails did the school send?" was answered 5, the page size."""
    uids = " ".join(str(n) for n in range(101, 131)).encode()
    search, *_ = make_tools(imap=FakeIMAP(uids=uids))
    out = search.invoke({"query": "from:school"})
    assert out.startswith("130 | ") and out.endswith("[showing 1 to 5 of 30 matching; for older ones call again with start=5]")
    out = search.invoke({"query": "from:school", "start": 28})
    assert out.startswith("102 | ") and out.endswith("[showing 29 to 30 of 30 matching; no older ones]")
    assert "nothing at start=30" in search.invoke({"query": "from:school", "start": 30})


class Wire:
    """A tiny IMAP server on a socket pair, so the REAL imaplib encodes and writes the commands (a fake mailbox that
    takes any string can't show an accent failing)."""

    def __init__(self, gmail=True, matches=b"7", fetched=None):
        import socket
        import threading
        self.near, self.far = socket.socketpair()
        self.gmail, self.searches = gmail, []
        self.matches, self.fetched, self.fetches = matches, fetched, []      # fetched(uids) -> (what it sends, OK / NO)
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        f = self.far.makefile("rwb")
        def say(line):
            f.write(line + b"\r\n"); f.flush()
        say(b"* OK ready")
        while line := f.readline():
            tag, rest = line.rstrip(b"\r\n").split(b" ", 1)
            literal = b""
            if rest.endswith(b"}"):
                say(b"+ go on")
                literal = f.read(int(rest[rest.rindex(b"{") + 1:-1]))
                f.readline()
            word = rest.upper()
            if word.startswith(b"CAPABILITY"):
                say(b"* CAPABILITY IMAP4rev1")
            elif word.startswith((b"EXAMINE", b"SELECT")):
                say(b"* 2 EXISTS")
            elif word.startswith(b"UID SEARCH"):
                self.searches.append((rest, literal))
                if not self.gmail and b"X-GM-RAW" in rest:
                    say(tag + b" BAD unknown key")
                    continue
                say(b"* SEARCH " + self.matches)
            elif word.startswith(b"UID FETCH") and self.fetched:
                self.fetches.append(rest.split()[2].decode())
                sent, how = self.fetched(self.fetches[-1].split(","))
                f.write(sent)
                say(tag + b" " + how)
                continue
            elif word.startswith(b"UID FETCH"):
                head = _headers("jose@example.net", "Thu, 9 Jul 2026 12:00:00 -0400", "hola")
                f.write(b"* 1 FETCH (UID 7 BODY[HEADER.FIELDS (FROM SUBJECT DATE)] {%d}\r\n" % len(head) + head + b")\r\n")
            say(tag + b" OK done")
            if word.startswith(b"LOGOUT"):
                return

    def client(self):
        import imaplib
        wire = self

        class Client(imaplib.IMAP4):
            def _create_socket(self, timeout):
                return wire.near

        c = Client("test")
        c.state = "AUTH"
        return c


@pytest.mark.parametrize("gmail", [True, False])
@pytest.mark.parametrize("query", ["Jos\u00e9", "from:jos\u00e9 \u201cfinal\u201d", "Sam\u2019s invoice"])
def test_a_name_with_an_accent_is_searched_for(gmail, query, monkeypatch):
    """12/24: "email search failed: 'ascii' codec can't encode character"."""
    monkeypatch.setattr("aerys_v2.tools.email_tool.TRANSIENT_RETRY_BACKOFF_S", 0)
    wire = Wire(gmail)
    search, *_ = build_email_tools(imap_factory=wire.client, smtp_factory=CountingFactory(FakeSMTP()), self_address=SELF,
                                   people=known_people)
    out = search.invoke({"query": query})
    assert out.startswith("7 | jose@example.net"), out
    command, words = wire.searches[-1]
    assert words.decode("utf-8") == query
    assert command.startswith(b"UID SEARCH CHARSET UTF-8 " + (b"X-GM-RAW" if gmail else b"TEXT"))


def _over_the_wire(fetched, matches=b"3 5 7 9"):
    wire = Wire(matches=matches, fetched=fetched)
    search, *_ = build_email_tools(imap_factory=wire.client, smtp_factory=CountingFactory(FakeSMTP()), self_address=SELF,
                                   people=known_people)
    return search.invoke({"query": "q"}), wire.fetches


def _answer(uid, uid_last=False, head=None):
    head = _headers(f"sam{uid}@example.net", "Thu, 9 Jul 2026 12:00:00 -0400", f"about {uid}") if head is None else head
    what = b"BODY[HEADER.FIELDS (FROM SUBJECT DATE)] {%d}\r\n" % len(head) + head
    named = b"UID %s" % uid.encode()
    return b"* 4 FETCH (" + (what + b" " + named if uid_last else named + b" " + what) + b")\r\n"


def _line(uid):
    return f"{uid} | sam{uid}@example.net | Thu, 9 Jul 2026 12:00:00 -0400 | about {uid}"


END = "[showing 1 to 4 of 4 matching; no older ones]"


@pytest.mark.parametrize("uid_last", [False, True])
def test_the_list_is_one_trip_and_every_line_has_its_own_headers(uid_last):
    """12/24: one trip over the internet for each message. The server answers in its own order; one message is gone."""
    def fetched(uids):
        return b"".join(_answer(u, uid_last) for u in ("5", "9", "3") if u in uids), b"OK done"

    out, trips = _over_the_wire(fetched)
    assert out.splitlines() == [_line(9), "7 | (headers unavailable)", _line(5), _line(3), END]
    assert trips == ["9,7,5,3"]


def test_a_message_with_no_headers_at_all_is_not_a_missing_one():
    out, _ = _over_the_wire(lambda uids: (_answer("7", head=b""), b"OK done"), matches=b"7")
    assert out.splitlines()[0] == "7 | (unknown sender) | (no date) | (no subject)"


def test_one_message_the_server_refuses_does_not_hide_the_others():
    def fetched(uids):
        if "5" in uids:
            return b"", b"NO some messages could not be fetched"
        return b"".join(_answer(u) for u in uids), b"OK done"

    out, trips = _over_the_wire(fetched)
    assert out.splitlines() == [_line(9), _line(7), "5 | (headers unavailable)", _line(3), END]
    assert trips == ["9,7,5,3", "9", "7", "5", "3"]


def test_search_no_matches_is_honest_string():
    search, *_ = make_tools(imap=FakeIMAP(uids=b""))
    out = search.invoke({"query": "nonexistent thing"})
    assert "No emails" in out


def test_search_blank_query_never_opens_imap():
    search, _, _, _, imap_f, _ = make_tools()
    out = search.invoke({"query": "   "})
    assert "nothing to search" in out
    assert imap_f.calls == 0


def test_search_dead_mailbox_is_honest_string_not_exception(monkeypatch):
    monkeypatch.setattr("aerys_v2.tools.email_tool.TRANSIENT_RETRY_BACKOFF_S", 0)
    imap_f = CountingFactory(raise_on_call=True)
    search, *_ = build_email_tools(
        imap_factory=imap_f, smtp_factory=CountingFactory(FakeSMTP()), self_address=SELF, people=known_people
    )
    out = search.invoke({"query": "q"})
    assert out.startswith("email search failed:") and "unreachable" in out
    assert imap_f.calls == 2  # one fresh-session retry, then the honest string


# ---- transient retry (gap #28) ----------------------------------------------------


class FlakyOnceFactory:
    """Raises on the FIRST open, hands out the fake on the second — the
    transient-IMAP-blip shape that motivated the retry (gap #28)."""

    def __init__(self, obj):
        self.obj = obj
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.calls == 1:
            raise Exception("[Errno 104] Connection reset by peer")
        return self.obj


def test_search_retries_once_through_a_transient_connect_failure(monkeypatch):
    monkeypatch.setattr("aerys_v2.tools.email_tool.TRANSIENT_RETRY_BACKOFF_S", 0)
    imap_f = FlakyOnceFactory(FakeIMAP(uids=b"3"))
    search, *_ = build_email_tools(
        imap_factory=imap_f, smtp_factory=CountingFactory(FakeSMTP()), self_address=SELF, people=known_people
    )
    out = search.invoke({"query": "delta"})
    assert not out.startswith("email search failed")
    assert "3 |" in out
    assert imap_f.calls == 2


def test_read_retries_once_when_the_session_dies_mid_op(monkeypatch):
    monkeypatch.setattr("aerys_v2.tools.email_tool.TRANSIENT_RETRY_BACKOFF_S", 0)

    class DiesOnceIMAP(FakeIMAP):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.selects = 0

        def select(self, *a, **kw):
            self.selects += 1
            if self.selects == 1:
                raise Exception("EOF occurred in violation of protocol")
            return super().select(*a, **kw)

    imap = DiesOnceIMAP()
    _, read, *_rest = build_email_tools(
        imap_factory=CountingFactory(imap),
        smtp_factory=CountingFactory(FakeSMTP()),
        self_address=SELF, people=known_people,
    )
    out = read.invoke({"uid": "7"})
    assert not out.startswith("email read failed")
    assert "Subject:" in out
    assert imap.selects == 2


def test_search_success_and_no_match_never_retry():
    for uids in (b"3", b""):
        imap_f = CountingFactory(FakeIMAP(uids=uids))
        search, *_ = build_email_tools(
            imap_factory=imap_f,
            smtp_factory=CountingFactory(FakeSMTP()),
            self_address=SELF, people=known_people,
        )
        search.invoke({"query": "q"})
        assert imap_f.calls == 1  # both are answers, not failures


# ---- read_email -------------------------------------------------------------------

def test_read_returns_decoded_headers_and_plain_body():
    _, read, *_ = make_tools(imap=FakeIMAP())
    out = read.invoke({"uid": "12"})
    assert "From: Delta <no-reply@delta.com>" in out
    assert "Subject: Flight confirmation ✈" in out  # RFC 2047 decoded
    assert "Your flight DL123 departs at 9am." in out


def test_a_long_message_comes_in_parts_and_she_can_read_on():
    long_body = b"x" * BODY_TRUNCATE_AT + b"and so it ends."
    raw = (
        b"From: a@b.co\r\nSubject: big\r\n"
        b"Content-Type: text/plain; charset=utf-8\r\n\r\n" + long_body
    )
    _, read, *_ = make_tools(imap=FakeIMAP(fetch_raw=raw))
    out = read.invoke({"uid": "1"})
    assert f"[the message continues: 15 more characters. To read on, call again with start={BODY_TRUNCATE_AT}]" in out
    assert "it ends" not in out
    rest = read.invoke({"uid": "1", "start": BODY_TRUNCATE_AT})
    assert "and so it ends." in rest and "xx" not in rest and "continues" not in rest


def test_an_html_only_mail_is_read_as_text():
    """12/24: an order confirmation came back as "HTML-only, which v1 does not render"."""
    _, read, *_ = make_tools(imap=FakeIMAP(fetch_raw=HTML_ONLY_MSG))
    out = read.invoke({"uid": "1"})
    assert out.endswith("\n\nhello") and "<p>" not in out


def test_what_is_attached_is_named():
    from email.message import EmailMessage
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = "sam@example.net", SELF, "the lease"
    msg.set_content("Here it is.")
    msg.add_alternative("<style>p{}</style><p>Here it is.</p>", subtype="html")
    msg.add_attachment(b"%PDF-1.4 ...", maintype="application", subtype="pdf", filename="Lease 2027 \u00e9.pdf")
    msg.add_attachment(b"\x89PNG....", maintype="image", subtype="png", filename="porch.png")
    _, read, *_ = make_tools(imap=FakeIMAP(fetch_raw=msg.as_bytes()))
    out = read.invoke({"uid": "1"})
    assert out.endswith("Here it is.\n\nAttachments (names and sizes only):\nLease 2027 \u00e9.pdf (12 bytes)\nporch.png (8 bytes)")
    assert "Attachments" not in make_tools(imap=FakeIMAP())[1].invoke({"uid": "1"})


def test_read_missing_uid_is_honest_string():
    _, read, *_ = make_tools(imap=FakeIMAP(fetch_raw=None))
    out = read.invoke({"uid": "999"})
    assert "999" in out and "stale" in out


def test_read_empty_uid_never_opens_imap():
    _, read, _, _, imap_f, _ = make_tools()
    out = read.invoke({"uid": ""})
    assert "search_email first" in out
    assert imap_f.calls == 0


# ---- draft_email — ZERO side effects ----------------------------------------------

def test_draft_returns_formatted_draft_and_touches_nothing():
    _, _, draft, _, imap_f, smtp_f = make_tools()
    out = draft.invoke({
        "to": "real.person@company.io",
        "subject": "Dinner Friday",
        "body": "Bringing wine — see you at 7.",
    })
    assert out.startswith("DRAFT (not sent):")
    assert f"From: {SELF}" in out
    assert "To: real.person@company.io" in out
    assert "Subject: Dinner Friday" in out
    assert "Bringing wine — see you at 7." in out
    # the draft itself instructs the show-then-ask step
    assert "confirmed=true" in out and "explicitly" in out
    # NO side effects: neither seam was ever opened
    assert imap_f.calls == 0
    assert smtp_f.calls == 0


def test_a_draft_to_someone_not_in_the_records_says_so_before_he_says_yes():
    """12/24: the draft was shown without a word, he said yes, and only then was the address refused."""
    _, _, draft, send, *_ = make_tools()
    mail = {"to": "robin@robin-home.dev", "subject": "Dinner Friday", "body": "See you at 7."}
    out = draft.invoke(mail)
    assert out.startswith("DRAFT NOT CREATED: that email address (robin@robin-home.dev) is not one known")
    assert "save_contact_email" in out
    assert out.split(": ", 1)[1] == send.invoke({**mail, "confirmed": True}).split(": ", 1)[1]      # one check, one answer


def test_a_draft_is_still_shown_when_the_records_cannot_be_read():
    def down(platform, address):
        raise OSError("down")
    _, _, draft, send = build_email_tools(imap_factory=CountingFactory(FakeIMAP()), smtp_factory=CountingFactory(FakeSMTP()),
                                          self_address=SELF, people=down)
    mail = {"to": "real.person@company.io", "subject": "s", "body": "b"}
    assert draft.invoke(mail).startswith("DRAFT (not sent):")
    assert send.invoke({**mail, "confirmed": True}).startswith("NOT SENT: I couldn't check the recipient")


def test_draft_refuses_placeholder_address():
    _, _, draft, _, imap_f, smtp_f = make_tools()
    for bogus in ("recipient@example.com", "someone@gmail.com", "not-an-address"):
        out = draft.invoke({"to": bogus, "subject": "s", "body": "b"})
        assert out.startswith("DRAFT NOT CREATED:")
    assert smtp_f.calls == 0 and imap_f.calls == 0


def test_draft_refuses_empty_body():
    _, _, draft, *_ = make_tools()
    out = draft.invoke({"to": "real.person@company.io", "subject": "s", "body": "  "})
    assert out.startswith("DRAFT NOT CREATED:") and "empty" in out


# ---- send_email — the confirmation gate --------------------------------------------

def test_send_unconfirmed_never_touches_smtp_factory():
    _, _, _, send, _, smtp_f = make_tools()
    out = send.invoke({
        "to": "real.person@company.io",
        "subject": "s",
        "body": "b",
        "confirmed": False,
    })
    assert out == UNCONFIRMED_REFUSAL
    assert smtp_f.calls == 0  # the seam was NEVER opened — not opened-then-aborted


def test_send_confirmed_missing_defaults_to_refusal():
    _, _, _, send, _, smtp_f = make_tools()
    out = send.invoke({"to": "real.person@company.io", "subject": "s", "body": "b"})
    assert out == UNCONFIRMED_REFUSAL
    assert smtp_f.calls == 0


def test_send_stringly_false_is_still_refused():
    # "false" is truthy in Python — the gate must check identity, not truthiness.
    _, _, _, send, _, smtp_f = make_tools()
    out = send.invoke({
        "to": "real.person@company.io", "subject": "s", "body": "b", "confirmed": "false",
    })
    assert out == UNCONFIRMED_REFUSAL
    assert smtp_f.calls == 0


def test_send_confirmed_true_sends_as_self_address():
    smtp = FakeSMTP()
    _, _, _, send, _, smtp_f = make_tools(smtp=smtp)
    out = send.invoke({
        "to": "real.person@company.io",
        "subject": "Résumé attached",
        "body": "Hi — see below. — Chris",
        "confirmed": True,
    })
    assert out.startswith("Sent:")
    assert smtp_f.calls == 1
    assert len(smtp.sent) == 1
    msg = smtp.sent[0]
    assert msg["From"] == SELF
    assert msg["To"] == "real.person@company.io"
    assert msg["Subject"] == "Résumé attached"
    assert "Hi — see below. — Chris" in msg.get_content()
    assert smtp.quit_called  # connection closed best-effort


def test_send_confirmed_refuses_placeholder_address_without_sending():
    _, _, _, send, _, smtp_f = make_tools()
    out = send.invoke({
        "to": "recipient@example.com", "subject": "s", "body": "b", "confirmed": True,
    })
    assert out.startswith("NOT SENT:") and "placeholder" in out
    assert smtp_f.calls == 0


def test_send_smtp_failure_is_honest_string_not_exception():
    _, _, _, send, _, _ = make_tools(smtp=FakeSMTP(fail=True))
    out = send.invoke({
        "to": "real.person@company.io", "subject": "s", "body": "b", "confirmed": True,
    })
    assert out.startswith("NOT SENT:") and "550" in out


def test_a_break_mid_send_is_may_have_gone_never_not_sent():
    class Breaks(FakeSMTP):
        def send_message(self, msg):
            raise TimeoutError("timed out after DATA")
    _, _, _, send, _, _ = make_tools(smtp=Breaks())
    out = send.invoke({"to": "real.person@company.io", "subject": "s", "body": "b", "confirmed": True})
    assert out.startswith("MAY HAVE GONE:") and "NOT SENT" not in out


def test_send_dead_smtp_factory_is_honest_string():
    search_t, read_t, draft_t, send = build_email_tools(
        imap_factory=CountingFactory(FakeIMAP()),
        smtp_factory=CountingFactory(raise_on_call=True),
        self_address=SELF, people=known_people,
    )
    out = send.invoke({
        "to": "real.person@company.io", "subject": "s", "body": "b", "confirmed": True,
    })
    assert out.startswith("NOT SENT:") and "unreachable" in out


# ---- construction + name/description contract (the V1 tool-name-mismatch guard) ----

def test_bogus_self_address_rejected_at_construction():
    with pytest.raises(ValueError):
        build_email_tools(
            imap_factory=CountingFactory(), smtp_factory=CountingFactory(),
            self_address="",
        )
    with pytest.raises(ValueError):
        build_email_tools(
            imap_factory=CountingFactory(), smtp_factory=CountingFactory(),
            self_address="not-an-address",
        )


def test_tool_names_match_prompt_references():
    tools = build_email_tools(
        imap_factory=CountingFactory(FakeIMAP()),
        smtp_factory=CountingFactory(FakeSMTP()),
        self_address=SELF, people=known_people,
    )
    assert [t.name for t in tools] == [
        "search_email", "read_email", "draft_email", "send_email",
    ]


def test_descriptions_carry_the_hard_won_trigger_language():
    search, read, draft, send, *_ = make_tools()
    # concrete triggers, not generalities (V1 lesson: specificity beats generality)
    # 12/14: the inbox is HERS (self_address is the only From; his mail is search_his_email). The description
    # used to say "the owner's OWN Gmail inbox" with "check my inbox" as its trigger, against the code.
    assert "check your inbox" in search.description.lower()
    assert "your own gmail inbox" in search.description.lower() and "not chris's mail" in search.description.lower()
    assert "owner's" not in search.description.lower() and "owner's" not in read.description.lower()
    assert "your own inbox" in read.description.lower()
    assert "from your own address" in send.description.lower() and "from your own address" in draft.description.lower()
    # draft: always show, always ask, never invent
    d = draft.description.lower()
    assert "never sends" in d
    assert "verbatim" in d
    assert "never" in d and "invent" in d
    # send: explicit-yes-on-this-exact-draft gate + anti-placeholder
    s = send.description.lower()
    assert "explicitly said" in s
    assert "most recent message" in s
    assert "exact draft" in s
    assert "never invent" in s
    assert "ask" in s


# ---- review-hardening regressions (2026-07-11) -------------------------------------

def test_send_multiline_subject_never_raises_and_collapses_to_one_line():
    """EmailMessage raises ValueError on CR/LF in header values; that must
    surface as an honest string (or a clean send), never a raise out of the
    tool (review finding, reproduced empirically)."""
    smtp = FakeSMTP()
    _, _, _, send, _, _ = make_tools(smtp=smtp)
    out = send.invoke({
        "to": "real.person@company.io",
        "subject": "line one\nline two\r\nline three",
        "body": "hello",
        "confirmed": True,
    })
    assert out.startswith("Sent:")
    assert smtp.sent[0]["Subject"] == "line one line two line three"


def test_send_crlf_in_address_is_refused_not_header_injected():
    _, _, _, send, _, smtp_f = make_tools()
    out = send.invoke({
        "to": "a\nb@c.io",
        "subject": "hi",
        "body": "hello",
        "confirmed": True,
    })
    assert out.startswith("NOT SENT")
    assert smtp_f.calls == 0


def test_read_rejects_non_digit_uid_without_touching_imap():
    _, read, _, _, imap_f, _ = make_tools()
    out = read.invoke({"uid": "12 (BODY[])\r\nUID STORE 1 +FLAGS \\Deleted"})
    assert "not a message uid" in out
    assert imap_f.calls == 0


def test_search_strips_crlf_from_query_before_imap():
    imap = FakeIMAP(gm_raw="no")  # force the plain fallback (quoted terms path)
    search, *_ = make_tools(imap=imap)
    search.invoke({"query": 'invoice\r\nUID STORE 1 +FLAGS \\Deleted'})
    for call in imap.calls:
        for part in call:
            if isinstance(part, str):
                assert "\r" not in part and "\n" not in part


def test_unknown_recipient_and_unreadable_people_never_open_smtp():
    for lookup in (None, lambda *a: [], lambda *a: [{"person_id": "p", "address": "different@company.io"}]):
        smtp = CountingFactory(FakeSMTP())
        *_, send = build_email_tools(imap_factory=CountingFactory(FakeIMAP()), smtp_factory=smtp,
                                    self_address=SELF, people=lookup)
        out = send.invoke({'to': 'unknown@company.io', 'subject': 's', 'body': 'b', 'confirmed': True})
        assert out.startswith('NOT SENT:') and smtp.calls == 0
