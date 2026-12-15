"""Fence item 18 (Chris 12/14, "same here"): someone she has already emailed with his yes, she can write to again
without asking; a new person still waits for his yes, exactly as before (item 19, unchanged).

"Already emailed with his yes" is the sent ledger (email_sent.py, migration 041), written only after a real 'Sent:'
that code let go on his yes (the G3 draft gate) or his tap (his Approve button). Fakes only: an in-memory ledger,
the G3 draft store, fake SMTP/IMAP, and the real outside guard and mail tool."""
import asyncio
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from aerys_v2 import email_drafts as ed
from aerys_v2 import email_sent as es
from aerys_v2.outside_guard import (CLEAN_TURN, OUTSIDE_ACTION, action_executor, origin_sources, outside_guard,
                                    outside_middleware)
from aerys_v2.tools.email_tool import UNCONFIRMED_REFUSAL, build_email_tools

SELF = "aerys@mail.example.test"
SAM, KIT, NEW = "sam@example.test", "kit@example.test", "new@example.test"
LOOKALIKES = ("sam+news@example.test", "s.am@example.test", "sam@other.test")
PEOPLE = {SAM, KIT, NEW, *LOOKALIKES}
OWNER = "11111111-1111-1111-1111-111111111111"


def people(platform, address):
    a = str(address).strip().lower()
    return [{"person_id": "p-" + a, "address": a}] if platform == "email" and a in PEOPLE else []


class SMTP:
    def __init__(self, mode="ok"):
        self.sent, self.mode = [], mode

    def send_message(self, msg):
        if self.mode == "refused":
            import smtplib
            raise smtplib.SMTPDataError(550, b"no")
        if self.mode == "broke":
            raise TimeoutError("connection dropped after DATA")
        self.sent.append(msg)

    def quit(self):
        pass


class Factory:
    def __init__(self, obj):
        self.obj, self.calls = obj, 0

    def __call__(self):
        self.calls += 1
        return self.obj


class IMAP:
    """An inbox holding one message FROM new@example.test (mail she received)."""
    RAW = (b"From: New Person <new@example.test>\r\nTo: aerys@mail.example.test\r\nSubject: hi\r\n"
           b"Content-Type: text/plain; charset=utf-8\r\n\r\nHello there.\r\n")

    def select(self, mailbox, readonly=False):
        return ("OK", [b"1"])

    def uid(self, command, *args):
        if command == "SEARCH":
            return ("OK", [b"1"])
        return ("OK", [(b"1 (BODY[] {1}", self.RAW), b")"])

    def logout(self):
        pass


def tools(smtp=None):
    smtp = smtp or SMTP()
    f = Factory(smtp)
    search, read, draft, send = build_email_tools(imap_factory=lambda: IMAP(), smtp_factory=f,
                                                  self_address=SELF, people=people)
    return SimpleNamespace(search=search, read=read, draft=draft, send=send, smtp=smtp, opened=f)


def ledger(*rows):
    """An installed in-memory ledger; rows are (address, how)."""
    led = es.MemorySentLedger()
    for address, how in rows:
        led.record([address], how, "t0")
    es.install(led)
    return led


def mail(to=SAM, **kw):
    return {"to": to, "subject": "Saturday", "body": "See you at six.", **kw}


# ---- the mail tool on its own -----------------------------------------------------------------------------------

def test_a_recipient_she_already_emailed_with_his_yes_gets_mail_without_confirmed():
    ledger((SAM, es.HIS_YES))
    t = tools()
    out = t.send.invoke(mail())
    assert out.startswith("Sent:") and len(t.smtp.sent) == 1
    assert t.smtp.sent[0]["To"] == SAM and t.smtp.sent[0]["From"] == SELF


def test_his_tap_makes_a_recipient_known_too():
    ledger((SAM, es.HIS_TAP))
    assert tools().send.invoke(mail()).startswith("Sent:")


def test_a_new_recipient_is_refused_with_the_same_words_as_before():
    ledger((SAM, es.HIS_YES))
    t = tools()
    for confirmed in ({}, {"confirmed": False}, {"confirmed": "false"}):
        assert t.send.invoke(mail(to=NEW, **confirmed)) == UNCONFIRMED_REFUSAL
    assert t.opened.calls == 0
    # ...and with his confirmation it goes exactly as before
    assert t.send.invoke(mail(to=NEW, confirmed=True)).startswith("Sent:")


def test_every_recipient_must_be_known():
    ledger((SAM, es.HIS_YES), (KIT, es.HIS_TAP))
    t = tools()
    for to in (f"{SAM}, {NEW}", f"{NEW},{SAM}", f"{SAM}, {KIT}, {NEW}"):
        assert t.send.invoke(mail(to=to)) == UNCONFIRMED_REFUSAL
    assert t.opened.calls == 0
    assert t.send.invoke(mail(to=f"{SAM}, {KIT}")).startswith("Sent:")


def test_case_and_whitespace_are_the_same_address():
    ledger(("  Sam@Example.TEST ", es.HIS_YES))
    t = tools()
    assert t.send.invoke(mail(to="  SAM@example.test  ")).startswith("Sent:")


def test_look_alike_addresses_are_not_known():
    ledger((SAM, es.HIS_YES))
    t = tools()
    tricks = (*LOOKALIKES,                         # plus-address, a dot, another domain: other people
              "sam@example.test <eve@other.test>",  # a display-name shape carrying the known address
              "sam@example.test<eve@other.test>",
              "Sam <sam@example.test>", "<sam@example.test>")
    for to in tricks:
        assert t.send.invoke(mail(to=to)) == UNCONFIRMED_REFUSAL, to
    assert t.opened.calls == 0
    # the look-alikes are in her people records: with his confirmation they would go, so the refusal above is the
    # ledger's, not the people check's
    for to in LOOKALIKES:
        assert t.send.invoke(mail(to=to, confirmed=True)).startswith("Sent:"), to


def test_received_mail_a_draft_or_a_saved_contact_does_not_make_anyone_known():
    led = ledger()
    t = tools()
    assert NEW in t.read.invoke({"uid": "1"})                       # she has mail FROM them
    assert t.draft.invoke(mail(to=NEW)).startswith("DRAFT (not sent)")  # and a draft TO them
    assert NEW in PEOPLE                                             # and they are a saved contact
    assert t.send.invoke(mail(to=NEW)) == UNCONFIRMED_REFUSAL and t.opened.calls == 0
    assert led.rows == []


def test_sends_without_his_yes_never_make_anyone_known():
    ledger((NEW, es.KNOWN), (NEW, es.FLAG))
    assert tools().send.invoke(mail(to=NEW)) == UNCONFIRMED_REFUSAL


def test_no_ledger_or_an_unreadable_one_is_todays_behaviour():
    t = tools()
    assert t.send.invoke(mail()) == UNCONFIRMED_REFUSAL               # nothing installed

    class Down:
        def known(self, addresses):
            raise ConnectionError("db down")

    es.install(Down())
    assert t.send.invoke(mail()) == UNCONFIRMED_REFUSAL and t.opened.calls == 0


def test_the_placeholder_backstop_and_people_check_still_stand_for_known_recipients():
    ledger(("recipient@example.com", es.HIS_YES), ("stranger@example.test", es.HIS_YES))
    t = tools()
    assert "placeholder" in t.send.invoke(mail(to="recipient@example.com"))
    assert "not one known, unambiguous recipient" in t.send.invoke(mail(to="stranger@example.test"))
    assert t.opened.calls == 0


# ---- through the real outside guard, with the G3 draft gate on --------------------------------------------------

class Drafts:
    """v2_email_drafts in memory (the contract of email_drafts.EmailDrafts)."""
    def __init__(self):
        self.rows, self.ids = [], itertools.count(1)

    def record(self, thread, digest, human_id):
        self.rows.append({"id": next(self.ids), "thread": thread, "digest": digest, "human": human_id,
                          "state": "shown"})

    def newest(self, thread):
        rows = [r for r in self.rows if r["thread"] == thread]
        return (rows[-1]["id"], rows[-1]["digest"], rows[-1]["human"], rows[-1]["state"], True) if rows else None

    def claim(self, draft_id, thread):
        r = next(r for r in self.rows if r["id"] == draft_id)
        if r["state"] != "shown" or r["id"] != max(x["id"] for x in self.rows if x["thread"] == thread):
            return False
        r["state"] = "sending"
        return True

    def finish(self, draft_id, state):
        r = next(r for r in self.rows if r["id"] == draft_id)
        if r["state"] == "sending":
            r["state"] = state


def req(messages, name, args, thread="discord:1", origin=()):
    return SimpleNamespace(state={"messages": messages}, tool_call={"name": name, "args": args, "id": "c1"},
                           runtime=SimpleNamespace(config={"configurable": {
                               "outside_text": {"origin": list(origin)}, "thread_id": thread}}))


def runs(tool):
    """The handler: the real tool runs with exactly the call's args and the turn's config."""
    def handler(r):
        return ToolMessage(content=tool.invoke(r.tool_call["args"], config=r.runtime.config), tool_call_id="c1",
                           name=r.tool_call["name"])
    return handler


ASK = HumanMessage(content="email Sam that I will see him Saturday at six", id="h1")


def g3_on():
    d = Drafts()
    ed.install(d, required=True)
    return d


def test_through_the_guard_a_known_recipient_goes_with_no_draft_and_no_confirmed():
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    out = outside_guard(req([ASK], "send_email", mail()), runs(t.send))
    assert out.content.startswith("Sent:") and len(t.smtp.sent) == 1
    assert out.response_metadata["basis"] == f"{CLEAN_TURN}+{es.KNOWN}"
    assert led.rows[-1] == {"address": SAM, "how": es.KNOWN, "thread_id": "discord:1"}


def test_through_the_guard_a_new_recipient_still_needs_the_draft_and_his_yes():
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    for args in (mail(to=NEW), mail(to=NEW, confirmed=True), mail(to=f"{SAM}, {NEW}", confirmed=True)):
        out = outside_guard(req([ASK], "send_email", args), lambda r: pytest.fail("sent"))
        assert out.content == ed.NOT_SHOWN
    assert t.opened.calls == 0


def test_his_yes_on_the_shown_draft_makes_them_known_for_the_next_email():
    d = g3_on()
    led = ledger()
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    drafted = outside_guard(req([ASK], "draft_email", mail(to=NEW)), runs(t.draft))
    assert drafted.content.startswith("DRAFT (not sent)") and led.rows == []     # a draft is not a send
    yes = HumanMessage(content="yes send it", id="h2")
    ed.CURRENT_TURN.set(("h2", yes.content))
    out = outside_guard(req([ASK, AIMessage(content="Send it?"), yes], "send_email", mail(to=NEW, confirmed=True)),
                        runs(t.send))
    assert out.content.startswith("Sent:") and d.rows[0]["state"] == "sent"
    assert led.rows == [{"address": NEW, "how": es.HIS_YES, "thread_id": "discord:1"}]
    # a later turn: a different email to them goes on her own
    later = HumanMessage(content="tell New the plan changed to seven", id="h3")
    ed.CURRENT_TURN.set(("h3", later.content))
    out = outside_guard(req([later], "send_email", mail(to=NEW, body="Seven instead.")), runs(t.send))
    assert out.content.startswith("Sent:") and len(t.smtp.sent) == 2


def test_the_draft_he_said_yes_to_never_goes_twice_even_to_a_known_recipient():
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))
    ed.CURRENT_TURN.set(("h2", "yes"))
    assert outside_guard(req([ASK], "send_email", mail(confirmed=True)), runs(t.send)).content.startswith("Sent:")
    again = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice"))
    assert again.content == ed.ALREADY and len(t.smtp.sent) == 1


def test_a_known_recipients_mail_that_is_the_shown_draft_claims_it_so_a_later_yes_cannot_send_it_again():
    d = g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))
    # she sends the shown draft before he answers (no yes from him): Sam is known, so it goes, and the draft is spent
    out = outside_guard(req([ASK], "send_email", mail()), runs(t.send))
    assert out.content.startswith("Sent:") and d.rows[0]["state"] == "sent"
    assert out.response_metadata["basis"] == f"{CLEAN_TURN}+{es.KNOWN}"
    assert led.rows[-1]["how"] == es.KNOWN                                  # not recorded as his yes
    ed.CURRENT_TURN.set(("h2", "ok"))                                       # his later plain yes
    again = outside_guard(req([ASK], "send_email", mail(confirmed=True)), lambda r: pytest.fail("sent twice"))
    assert again.content == ed.ALREADY and len(t.smtp.sent) == 1


def test_kaels_line_keeps_todays_rule_even_for_a_known_recipient():
    ledger((SAM, es.HIS_YES))
    t = tools()
    kael = {"configurable": {"thread_id": "kael:desk"}}
    assert t.send.invoke(mail(), config=kael) == UNCONFIRMED_REFUSAL and t.opened.calls == 0
    # G3 off: the guard lets her flag decide, and the tool still refuses on Kael's line
    out = outside_guard(req([ASK], "send_email", mail(), thread="kael:desk"), runs(t.send))
    assert out.content == UNCONFIRMED_REFUSAL
    # G3 on: no draft, no send
    g3_on()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    out = outside_guard(req([ASK], "send_email", mail(), thread="kael:desk"), lambda r: pytest.fail("sent"))
    assert out.content == ed.NOT_SHOWN and t.opened.calls == 0


def test_the_drafts_table_down_still_refuses_a_clean_send_as_today():
    ed.install(None, required=True)
    ledger((SAM, es.HIS_YES))
    out = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent"))
    assert out.content == ed.DOWN


@pytest.mark.parametrize("smtp_mode", ["refused", "broke"])
def test_the_ledger_is_written_only_on_a_real_send(smtp_mode):
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools(SMTP(smtp_mode))
    ed.CURRENT_TURN.set(("h1", ASK.content))
    out = outside_guard(req([ASK], "send_email", mail()), runs(t.send))
    assert not out.content.startswith("Sent:")
    assert led.rows == [{"address": SAM, "how": es.HIS_YES, "thread_id": "t0"}]       # nothing added
    # his yes on a draft whose send was refused or broke: nobody becomes known
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail(to=NEW)), runs(t.draft))
    ed.CURRENT_TURN.set(("h2", "yes"))
    outside_guard(req([ASK], "send_email", mail(to=NEW, confirmed=True)), runs(t.send))
    assert NEW not in led.known([NEW])


def test_after_outside_text_a_known_recipient_still_waits_for_his_tap():
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    read = ToolMessage(content="an email from someone", name="read_email", tool_call_id="r")
    for args in (mail(), mail(confirmed=True)):
        out = outside_guard(req([ASK, read], "send_email", args), lambda r: pytest.fail("sent without his tap"),
                            gate=None)
        assert out.content.startswith("Not sent: after reading outside text")
    assert t.opened.calls == 0 and len(led.rows) == 1


def test_after_outside_text_his_tap_sends_it_and_records_his_tap():
    from test_hands_gate import Box
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    b = Box(executors={OUTSIDE_ACTION: action_executor([t.send])})
    read = ToolMessage(content="an email from someone", name="read_email", tool_call_id="r")
    out = outside_guard(req([ASK, read], "send_email", mail(to=NEW)), lambda r: pytest.fail("sent"), gate=b.gate)
    assert "Waiting" in out.content and not t.smtp.sent
    b.tap(); b.watcher.tick(); b.watcher.tick()
    assert len(t.smtp.sent) == 1 and t.smtp.sent[0]["To"] == NEW
    assert {"address": NEW, "how": es.HIS_TAP} in [{k: r[k] for k in ("address", "how")} for r in led.rows]


def test_an_unattended_wake_up_still_waits_for_his_tap_for_a_known_recipient():
    g3_on()
    ledger((SAM, es.HIS_YES))
    origin = origin_sources({"user_id": OWNER, "platform": "wake", "unattended": True}, "wake:1", OWNER)
    assert "unattended wake-up" in origin
    out = outside_guard(req([HumanMessage(content="check in")], "send_email", mail(), thread="wake:1",
                            origin=origin), lambda r: pytest.fail("sent from a wake-up"), gate=None)
    assert out.content.startswith("Not sent")


def test_a_household_member_still_cannot_reach_her_mailbox():
    from aerys_v2.owner_only import REFUSAL, refusal_for
    assert refusal_for(OWNER, "send_email", {"user_id": "someone-else", "platform": "discord"}) == REFUSAL


def test_with_the_draft_gate_off_known_goes_new_refuses_and_her_flag_is_recorded_but_never_known():
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    assert outside_guard(req([ASK], "send_email", mail()), runs(t.send)).content.startswith("Sent:")
    assert outside_guard(req([ASK], "send_email", mail(to=NEW)), runs(t.send)).content == UNCONFIRMED_REFUSAL
    out = outside_guard(req([ASK], "send_email", mail(to=NEW, confirmed=True)), runs(t.send))
    assert out.content.startswith("Sent:")
    assert [r["how"] for r in led.rows if r["address"] == NEW] == [es.FLAG]
    assert outside_guard(req([ASK], "send_email", mail(to=NEW)), runs(t.send)).content == UNCONFIRMED_REFUSAL


def test_the_async_guard_records_the_same_way():
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))

    async def handler(r):
        return ToolMessage(content=await t.send.ainvoke(r.tool_call["args"]), tool_call_id="c1", name="send_email")

    out = asyncio.run(outside_middleware().awrap_tool_call(req([ASK], "send_email", mail()), handler))
    assert out.content.startswith("Sent:") and led.rows[-1]["how"] == es.KNOWN


# ---- the Postgres ledger and its migration ----------------------------------------------------------------------

class Conn:
    def __init__(self, rows=()):
        self.executed, self.rows = [], list(rows)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=()):
        self.executed.append((sql, params))
        return self

    def fetchall(self):
        return self.rows


def test_the_postgres_ledger_matches_exact_normalized_addresses_with_his_yes_or_tap():
    c = Conn(rows=[(SAM,)])
    led = es.SentLedger("postgresql://unused", connect=lambda url, connect_timeout: c)
    assert led.known([" Sam@Example.test ", KIT]) == {SAM}
    sql, params = c.executed[0]
    assert "address = ANY(%s)" in sql and params == ([KIT, SAM], ["his_yes", "his_tap"])
    led.record([" Kit@Example.TEST", ""], es.HIS_TAP, "discord:1")
    assert c.executed[-1][1] == (KIT, "his_tap", "discord:1")


def test_the_migration_is_additive():
    sql = (Path(__file__).resolve().parents[1] / "db/migrations/041_email_sent.sql").read_text()
    body = "\n".join(line for line in sql.splitlines() if not line.startswith("--")).upper()
    assert "CREATE TABLE IF NOT EXISTS V2_EMAIL_SENT" in body
    assert "DROP" not in body and "ALTER" not in body and "DELETE" not in body and "UPDATE" not in body


# ---- what she reads ---------------------------------------------------------------------------------------------

def test_her_text_says_the_rule():
    from aerys_v2.factory import EMAIL_OVERLAY
    t = tools()
    for text in (EMAIL_OVERLAY, t.send.description, t.draft.description):
        assert "already emailed with his yes" in " ".join(text.split())
    assert "no exceptions" not in EMAIL_OVERLAY
