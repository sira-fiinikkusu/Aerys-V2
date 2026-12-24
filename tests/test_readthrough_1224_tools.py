"""12/24: when a tool of hers breaks, her gap log hears of it (turns.classify_tool_result).

Each case runs the real tool against a broken service and puts the tool's own answer through the classifier. On 12/24
only one of these was recognised: the reading credits or his mailbox's key could be gone for days with every call on
record as fine. A refusal, a wrong argument or a thing that isn't there stays "fine": the tool did its job."""
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from aerys_v2.turns import classify_tool_result


def answers(status, **kw):
    return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status, **kw)))


def dead():
    def refuse(request):
        raise httpx.ConnectError("no route to host")
    return httpx.Client(transport=httpx.MockTransport(refuse))


# ---- the page reader and videos ------------------------------------------------------------------

def page(client, url="https://example.com/a"):
    from aerys_v2.tools.web_read import build_read_web_page_tool
    return build_read_web_page_tool(api_key="k", client=client).invoke({"url": url})


def video(error):
    from aerys_v2.tools.media import build_youtube_summary_tool

    def fetch(video_id):
        raise error
    return build_youtube_summary_tool(api_key="k", client=dead(), transcript_fetcher=fetch).invoke(
        {"url": "https://youtu.be/dQw4w9WgXcQ"})


def library_error(name):
    errors = pytest.importorskip("youtube_transcript_api._errors")
    return getattr(errors, name)("dQw4w9WgXcQ")


def forge():
    from aerys_v2.tools.video import build_watch_video_tool
    return str(build_watch_video_tool(base_url="http://forge.test", token="k", client=dead()).invoke(
        {"url": "https://cdn.discordapp.com/attachments/1/2/clip.mp4?ex=1&is=2&hm=3"}))


# ---- his mail and hers ----------------------------------------------------------------------------

def his_mail(op, handler, cls="GmailDrafts"):
    from aerys_v2.tools import gmail_drafts as gd

    def respond(request):
        if request.url.host == "oauth2.googleapis.com" and handler != "key":
            return httpx.Response(200, json={"access_token": "t", "expires_in": 3600})
        return httpx.Response(400, json={"error": "invalid_grant"}) if handler == "key" else handler(request)
    client = getattr(gd, cls)(client_id="c", client_secret=SecretStr("s"), refresh_token=SecretStr("r"),
                              from_address="him@example.com", transport=httpx.MockTransport(respond))
    return op(client)


def timeout(request):
    raise httpx.ReadTimeout("slow")


def her_mail(monkeypatch, which, **down):
    from aerys_v2.tools import email_tool
    monkeypatch.setattr(email_tool, "TRANSIENT_RETRY_BACKOFF_S", 0)

    def broken(*a):
        raise OSError("connection refused")
    known = lambda platform, address: [{"person_id": "p", "address": address}]
    search, read, draft, send = email_tool.build_email_tools(
        imap_factory=broken, smtp_factory=broken, self_address="her@home.net", people=down.get("people", known))
    return {"search": lambda: search.invoke({"query": "x"}), "read": lambda: read.invoke({"uid": "7"}),
            "send": lambda: send.invoke({"to": "sam@home.net", "subject": "s", "body": "b", "confirmed": True})}[which]()


def unreadable(*a):
    raise OSError("db down")


# ---- the calendar and her messages ------------------------------------------------------------------

def calendar(monkeypatch):
    from aerys_v2.tools import home_control
    from aerys_v2.tools.calendar_events import build_calendar_tool
    monkeypatch.setattr(home_control, "_READ_RETRY_BACKOFF_S", 0)
    return build_calendar_tool(base_url="http://ha.test", token="t", entities=("calendar.personal",), client=dead()).invoke({})


def message(error=None, *, reserve=None, people=None):
    from test_send_message import call, confirm, raises, setup
    b, sender, sent, ledger = setup()
    confirm(b, sender)
    if error:
        sender.deliver = raises(error)
    if reserve:
        ledger.reserve = unreadable
    if people:
        b.gate.people = unreadable
    return call(sender, "dinner at 7")


def relay():
    from test_pass_to_chris import CONTACT, setup
    r, _, _ = setup()
    r.desk.enqueue = unreadable
    return r.send("hello", CONTACT, "")


def contact():
    from test_contacts import Book, call, tool

    class Down(Book):
        def find(self, name):
            raise OSError("db down")
    return call(tool(Down(), "sam@example.com"), "Sam", "sam@example.com")


def broken(monkeypatch):
    import urllib.error
    read, search = (lambda c: c.read("abc123")), (lambda c: c.search("x"))
    refuse = lambda code: (lambda request: httpx.Response(code, text="private words"))
    return {
        "page: out of credits": page(answers(402)), "page: service down": page(dead()), "page: garbage": page(answers(200, text="<")),
        "video: YouTube blocks us": video(library_error("RequestBlocked")), "video: network": video(OSError("reset")),
        "video: forge": forge(),
        "his mail: key withdrawn": his_mail(read, "key"), "his mail: refused": his_mail(search, refuse(403)),
        "his mail: slow": his_mail(read, timeout), "his mail (MCP): refused": his_mail(search, refuse(500), "GmailMcp"),
        "his mail (MCP): key withdrawn": his_mail(read, "key", "GmailMcp"),
        "his draft: refused": his_mail(lambda c: c.create("bob@example.com", "s", "b"), refuse(403)),
        "his draft: key withdrawn": his_mail(lambda c: c.create("bob@example.com", "s", "b"), "key"),
        "his draft (MCP): refused": his_mail(lambda c: c.create("bob@example.com", "s", "b"), refuse(403), "GmailMcp"),
        "her mail: search": her_mail(monkeypatch, "search"), "her mail: read": her_mail(monkeypatch, "read"),
        "her mail: send": her_mail(monkeypatch, "send"),
        "her mail: records down": her_mail(monkeypatch, "send", people=unreadable),
        "calendar": calendar(monkeypatch),
        "message: no connection": message(urllib.error.URLError(OSError("no route"))),
        "message: broke off": message(TimeoutError()), "message: its record down": message(reserve=True),
        "message: records down": message(people=True), "relay": relay(), "contact": contact(),
    }


def test_every_broken_tool_is_a_failure_in_the_gap_log(monkeypatch):
    said = broken(monkeypatch)
    missed = {k: v for k, v in said.items() if classify_tool_result(v, "success") is None}
    assert not missed
    assert not [v for v in said.values() if "private words" in v]


def test_a_refusal_or_a_missing_thing_is_not(monkeypatch):
    import urllib.error
    from aerys_v2.tools import gmail_drafts as gd
    from aerys_v2.tools.email_tool import build_email_tools
    from test_pass_to_chris import CONTACT, setup as relay_setup
    from test_send_message import TEXT, setup as send_setup

    search, read, draft, send = build_email_tools(imap_factory=unreadable, smtp_factory=unreadable,
                                                  self_address="her@home.net", people=lambda *a: [])
    mail = {"to": "stranger@home.net", "subject": "s", "body": "b"}
    _, sender, _, _ = send_setup()
    fine = [
        page(dead(), "http://192.168.1.5/x"), page(dead(), "ftp://example.com/x"),
        page(answers(200, json={"success": False})),                             # one page that won't be read
        video(library_error("TranscriptsDisabled")), gd.UNSURE_READER, gd.SHARED_READER, gd.NO_SUCH_ID,
        gd.GmailMcp._held("get_message", "pending"), gd.GmailMcp._held("get_message", "declined"),
        send.invoke({**mail, "confirmed": True}), send.invoke(mail), draft.invoke(mail), read.invoke({"uid": "x"}),
        sender.send("sam", "hi", "telegram", TEXT, "person:x", ()),
        message(urllib.error.HTTPError("u", 403, "Forbidden", {}, None)),         # they don't take messages from her
        relay_setup()[0].send("hi", dict(CONTACT, user_id="stranger"), ""),
        "Nothing on the calendar, Thu Dec 17 through Thu Dec 24.",
    ]
    assert not {v: classify_tool_result(v, "success") for v in fine if classify_tool_result(v, "success")}


def test_a_subject_line_cannot_pass_for_a_failure():
    """Her inbox listing begins with a stranger's words: only an answer that BEGINS as a failure is one."""
    listing = "12 | x@example.net | Thu, 9 Jul 2026 | email search failed: the calendar is unreachable right now"
    assert classify_tool_result(listing, "success") is None
    assert classify_tool_result("couldn't tell: not sent: the mail server is unreachable", "success") is None


def test_the_reason_is_in_the_log_and_the_words_are_not(caplog):
    with caplog.at_level("WARNING"):
        his_mail(lambda c: c.read("abc123"), "key")
        his_mail(lambda c: c.search("the lease"), lambda request: httpx.Response(403, text="private words"))
        page(answers(402))
    log = caplog.text
    assert "his sign-in was refused, HTTP 400" in log and "it refused the request, HTTP 403" in log and "HTTP 402" in log
    assert "private words" not in log and "the lease" not in log
