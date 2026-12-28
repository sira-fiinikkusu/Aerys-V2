"""Fence item 18 (Chris 12/14, "same here"): someone she has already emailed with his yes, she can write to again
without asking; a new person still waits for his yes, exactly as before (item 19, unchanged).

Round 2 (Kael, review r1): the freedom is for a turn that is HIM (email_sent.his_own_turn: his typed text or a strong
named match on his voice, in a private room, never Kael's line, a wake-up, a job's return or the lens), with no read at
all in the turn (video readers included), and a known-recipient send reserves its exact mail so it never goes twice.
Only a yes in such a turn, or his tap, makes an address known.

Fakes only: an in-memory ledger, the G3 draft store, fake SMTP/IMAP, and the real outside guard (prepare_origin,
origin_sources, the G3 gate) and the real mail tool."""
import asyncio
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from aerys_v2 import email_drafts as ed
from aerys_v2 import email_sent as es
from aerys_v2.outside_guard import (CLEAN_TURN, OUTSIDE_ACTION, action_executor, outside_guard, outside_middleware,
                                    prepare_origin)
from aerys_v2.state import VOICE_OWNER_ASSUMED_KEY
from aerys_v2.tools.email_tool import UNCONFIRMED_REFUSAL, build_email_tools

SELF = "aerys@mail.example.test"
SAM, KIT, NEW = "sam@example.test", "kit@example.test", "new@example.test"
LOOKALIKES = ("sam+news@example.test", "s.am@example.test", "sam@other.test")
PEOPLE = {SAM, KIT, NEW, *LOOKALIKES}
OWNER = "11111111-1111-1111-1111-111111111111"
MEMBER = "22222222-2222-2222-2222-222222222222"
HIS_THREAD = f"person:{OWNER}"

# ---- the surfaces -----------------------------------------------------------------------------------------------
DM = {"user_id": OWNER, "platform": "discord", "channel_kind": "dm", "privacy_context": "private"}
FREE = {
    "his Discord DM": (DM, HIS_THREAD),
    "his Telegram DM": ({**DM, "platform": "telegram"}, HIS_THREAD),
    "his desk": ({"user_id": OWNER, "surface": "desk", "privacy_context": "private"}, HIS_THREAD),
    "his voice, a strong named match": ({"user_id": OWNER, "voice": True, "speaker": {"id": "chris"},
                                         "privacy_context": "private"}, HIS_THREAD),
}
HELD = {
    "a Discord guild channel": ({**DM, "channel_kind": "guild", "privacy_context": "public"}, HIS_THREAD),
    "a Telegram group": ({**DM, "platform": "telegram", "channel_kind": "group", "privacy_context": "public"},
                         HIS_THREAD),
    "the G2 lens": ({"user_id": OWNER, "surface": "lens", "privacy_context": "private"}, HIS_THREAD),
    "the G2 lens with a strong voice": ({"user_id": OWNER, "surface": "lens", "voice": True,
                                        "speaker": {"id": "chris"}, "privacy_context": "private"}, HIS_THREAD),
    "the panel (a bare /ask)": ({"user_id": OWNER, "privacy_context": "private"}, HIS_THREAD),
    "the Sticky": ({"user_id": OWNER, "surface": "sticky", "privacy_context": "private"}, HIS_THREAD),
    "the Sticky, his voice a strong named match": ({"user_id": OWNER, "surface": "sticky", "voice": True,
                                                    "speaker": {"id": "chris"}, "privacy_context": "private"},
                                                   HIS_THREAD),
    "a shared speaker, his voice a strong named match": ({"user_id": OWNER, "device_id": "kitchen-speaker",
                                                          "voice": True, "speaker": {"id": "chris"},
                                                          "privacy_context": "private"}, HIS_THREAD),
    "the CLI": ({"user_id": "cli-operator", "display_name": "Chris (CLI)"}, "cli"),
    "an unsure voice": ({"user_id": OWNER, "voice": True, "speaker": {"id": "chris", "unsure": True},
                         "privacy_context": "private"}, HIS_THREAD),
    "an untagged voice": ({"user_id": OWNER, "voice": True, "privacy_context": "private"}, HIS_THREAD),
    "a voice only assumed to be his": ({"user_id": OWNER, "voice": True, "speaker": {"id": "chris"},
                                        VOICE_OWNER_ASSUMED_KEY: True, "privacy_context": "private"}, HIS_THREAD),
    "a wake-up": ({"user_id": OWNER, "platform": "wake", "unattended": True, "privacy_context": "private"},
                  "wake:1"),
    "a wake-up not marked unattended": ({"user_id": OWNER, "platform": "wake", "privacy_context": "private"},
                                        "wake:1"),
    "a job's return": ({"user_id": OWNER, "platform": "wake", "unattended": True, "home_job_return": True},
                       "home-return:1"),
    "a household member's DM": ({**DM, "user_id": MEMBER}, f"person:{MEMBER}"),
    "a guest's DM": ({**DM, "user_id": "discord:999"}, "discord:dm:999"),
    "Kael's line": (DM, "kael:desk"),
    "Kael's line in capitals": (DM, "KAEL:Desk"),
}
MEMBERS = {MEMBER: "home"}
SHARED = ("kitchen-speaker",)          # the configured shared-surface ids (outside_guard.origin_sources' test)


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


def config(identity=DM, thread=HIS_THREAD, owner=OWNER, members=MEMBERS, **extra):
    """A turn's config as the action loop prepares it: prepare_origin runs (origin sources and HIS_OWN)."""
    conf = {"configurable": {"outside_text": {}, "thread_id": thread, "identity": dict(identity), **extra}}
    prepare_origin(conf, owner, SHARED, members)
    return conf


def own(identity, thread=HIS_THREAD, owner=OWNER, **extra):
    """email_sent.his_own_turn on a bare turn config, as prepare_origin calls it."""
    return es.his_own_turn({"identity": identity, "thread_id": thread, **extra}, owner, MEMBERS, SHARED)


def his():
    return config()


# ---- the one test for "him" -------------------------------------------------------------------------------------

@pytest.mark.parametrize("surface", sorted(FREE))
def test_his_own_turn_is_his_typed_text_or_strong_voice_in_a_private_room(surface):
    identity, thread = FREE[surface]
    assert own(identity, thread) is True


@pytest.mark.parametrize("surface", sorted(HELD))
def test_every_other_surface_is_not_his_own_turn(surface):
    identity, thread = HELD[surface]
    assert own(identity, thread) is False


def test_the_flags_alone_take_his_own_turn_away():
    # A DM identity the door would call him, carrying a wake-up, job-return or lens mark, is still not him.
    for flag in ({"unattended": True}, {"home_job_return": True}, {"surface": "lens"}):
        assert own({**DM, **flag}) is False
    assert own(DM, owner=None) is False and own(DM, owner="") is False
    # review 2: a shared surface, even with the door's own verdict saying it is him
    voice = {"user_id": OWNER, "voice": True, "speaker": {"id": "chris"}, "privacy_context": "private"}
    assert own(voice) is True
    assert own({**voice, "surface": "sticky"}) is False and own({**voice, "device_id": "kitchen-speaker"}) is False
    # a room with others in it (the room sink's mark), at prepare time and at call time
    assert own(DM, room_sink={"outside": True}) is False
    conf = config()["configurable"]
    assert es.turn_is_his(conf) is True
    conf["room_sink"] = {"outside": True}
    assert es.turn_is_his(conf) is False


def test_no_owner_configured_means_no_turn_is_his():
    conf = {"configurable": {"outside_text": {}, "thread_id": HIS_THREAD, "identity": dict(DM)}}
    prepare_origin(conf, None)
    assert es.turn_is_his(conf["configurable"]) is False
    assert es.turn_is_his({}) is False and es.turn_is_his(None) is False


# ---- the mail tool on its own -----------------------------------------------------------------------------------

def test_a_recipient_she_already_emailed_with_his_yes_gets_mail_without_confirmed():
    ledger((SAM, es.HIS_YES))
    t = tools()
    out = t.send.invoke(mail(), config=his())
    assert out.startswith("Sent:") and len(t.smtp.sent) == 1
    assert t.smtp.sent[0]["To"] == SAM and t.smtp.sent[0]["From"] == SELF


def test_his_tap_makes_a_recipient_known_too():
    ledger((SAM, es.HIS_TAP))
    assert tools().send.invoke(mail(), config=his()).startswith("Sent:")


def test_the_tool_alone_keeps_todays_rule_outside_his_own_turn():
    ledger((SAM, es.HIS_YES))
    t = tools()
    assert t.send.invoke(mail()) == UNCONFIRMED_REFUSAL                         # no turn config at all
    for surface in ("the panel (a bare /ask)", "Kael's line", "the G2 lens"):
        identity, thread = HELD[surface]
        assert t.send.invoke(mail(), config=config(identity, thread)) == UNCONFIRMED_REFUSAL, surface
    assert t.opened.calls == 0


def test_a_new_recipient_is_refused_with_the_same_words_as_before():
    ledger((SAM, es.HIS_YES))
    t = tools()
    for confirmed in ({}, {"confirmed": False}, {"confirmed": "false"}):
        assert t.send.invoke(mail(to=NEW, **confirmed), config=his()) == UNCONFIRMED_REFUSAL
    assert t.opened.calls == 0
    assert t.send.invoke(mail(to=NEW, confirmed=True), config=his()).startswith("Sent:")


def test_every_recipient_must_be_known():
    ledger((SAM, es.HIS_YES), (KIT, es.HIS_TAP))
    t = tools()
    for to in (f"{SAM}, {NEW}", f"{NEW},{SAM}", f"{SAM}, {KIT}, {NEW}"):
        assert t.send.invoke(mail(to=to), config=his()) == UNCONFIRMED_REFUSAL
    assert t.opened.calls == 0
    assert t.send.invoke(mail(to=f"{SAM}, {KIT}"), config=his()).startswith("Sent:")


def test_case_and_whitespace_are_the_same_address():
    ledger(("  Sam@Example.TEST ", es.HIS_YES))
    assert tools().send.invoke(mail(to="  SAM@example.test  "), config=his()).startswith("Sent:")


def test_look_alike_addresses_are_not_known():
    ledger((SAM, es.HIS_YES))
    t = tools()
    tricks = (*LOOKALIKES,                         # plus-address, a dot, another domain: other people
              "sam@example.test <eve@other.test>",  # a display-name shape carrying the known address
              "sam@example.test<eve@other.test>",
              "Sam <sam@example.test>", "<sam@example.test>")
    for to in tricks:
        assert t.send.invoke(mail(to=to), config=his()) == UNCONFIRMED_REFUSAL, to
    assert t.opened.calls == 0
    # the look-alikes are in her people records: with his confirmation they would go, so the refusal above is the
    # ledger's, not the people check's
    for to in LOOKALIKES:
        assert t.send.invoke(mail(to=to, confirmed=True), config=his()).startswith("Sent:"), to


def test_received_mail_a_draft_or_a_saved_contact_does_not_make_anyone_known():
    led = ledger()
    t = tools()
    assert NEW in t.read.invoke({"uid": "1"})                       # she has mail FROM them
    assert t.draft.invoke(mail(to=NEW)).startswith("DRAFT (not sent)")  # and a draft TO them
    assert NEW in PEOPLE                                             # and they are a saved contact
    assert t.send.invoke(mail(to=NEW), config=his()) == UNCONFIRMED_REFUSAL and t.opened.calls == 0
    assert led.rows == []


def test_sends_without_his_yes_never_make_anyone_known():
    ledger((NEW, es.KNOWN), (NEW, es.FLAG), (NEW, es.OTHER_YES))
    assert tools().send.invoke(mail(to=NEW), config=his()) == UNCONFIRMED_REFUSAL


def test_no_ledger_or_an_unreadable_one_is_todays_behaviour():
    t = tools()
    assert t.send.invoke(mail(), config=his()) == UNCONFIRMED_REFUSAL      # nothing installed

    class Down:
        def known(self, addresses):
            raise ConnectionError("db down")

    es.install(Down())
    assert t.send.invoke(mail(), config=his()) == UNCONFIRMED_REFUSAL and t.opened.calls == 0


def test_the_placeholder_backstop_and_people_check_still_stand_for_known_recipients():
    ledger(("recipient@example.com", es.HIS_YES), ("stranger@example.test", es.HIS_YES))
    t = tools()
    assert "placeholder" in t.send.invoke(mail(to="recipient@example.com"), config=his())
    assert "not one known, unambiguous recipient" in t.send.invoke(mail(to="stranger@example.test"), config=his())
    assert t.opened.calls == 0


# ---- through the real outside guard ------------------------------------------------------------------------------

class Drafts:
    """v2_email_drafts in memory (the contract of email_drafts.EmailDrafts)."""
    def __init__(self):
        self.rows, self.ids = [], itertools.count(1)

    def record(self, thread, digest, human_id):
        self.rows.append({"id": next(self.ids), "thread": thread, "digest": digest, "human": human_id,
                          "state": "shown"})

    def newest(self, thread):
        rows = [r for r in self.rows if r["thread"] == thread]
        return ((rows[-1]["id"], rows[-1]["digest"], rows[-1]["human"], rows[-1]["state"], True,
                 getattr(self, "recent", True)) if rows else None)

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


def req(messages, name, args, identity=DM, thread=HIS_THREAD, owner=OWNER, **extra):
    return SimpleNamespace(state={"messages": messages}, tool_call={"name": name, "args": args, "id": "c1"},
                           runtime=SimpleNamespace(config=config(identity, thread, owner, **extra)))


def runs(tool):
    """The handler: the real tool runs with exactly the call's args and the turn's config."""
    def handler(r):
        return ToolMessage(content=tool.invoke(r.tool_call["args"], config=r.runtime.config), tool_call_id="c1",
                           name=r.tool_call["name"])
    return handler


ASK = HumanMessage(content="email Sam that I will see him Saturday at six", id="h1")
READ = ToolMessage(content="an email from someone", name="read_email", tool_call_id="r")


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
    assert led.rows[-1] == {"address": SAM, "how": es.KNOWN, "thread_id": HIS_THREAD}


@pytest.mark.parametrize("surface", sorted(FREE))
def test_through_the_guard_each_of_his_surfaces_is_free(surface):
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    identity, thread = FREE[surface]
    ed.CURRENT_TURN.set(("h1", ASK.content))
    out = outside_guard(req([ASK], "send_email", mail(), identity, thread), runs(t.send))
    assert out.content.startswith("Sent:"), out.content


@pytest.mark.parametrize("surface", sorted(HELD))
def test_through_the_guard_every_other_surface_keeps_todays_rule(surface):
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    identity, thread = HELD[surface]
    ed.CURRENT_TURN.set(("h1", ASK.content))
    for args in (mail(), mail(confirmed=True)):
        out = outside_guard(req([ASK], "send_email", args, identity, thread), runs(t.send), gate=None)
        assert out.content.startswith(("NOT SENT", "Not sent")), (surface, out.content)
    assert t.opened.calls == 0 and len(led.rows) == 1


def test_through_the_guard_no_owner_configured_keeps_todays_rule():
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    out = outside_guard(req([ASK], "send_email", mail(), owner=None), runs(t.send))
    assert out.content == ed.NOT_SHOWN and t.opened.calls == 0


def test_through_the_guard_a_new_recipient_still_needs_the_draft_and_his_yes():
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    for args in (mail(to=NEW), mail(to=NEW, confirmed=True), mail(to=f"{SAM}, {NEW}", confirmed=True)):
        out = outside_guard(req([ASK], "send_email", args), lambda r: pytest.fail("sent"))
        assert out.content == ed.NOT_SHOWN
    assert t.opened.calls == 0


def draft_then_yes(t, to=NEW, identity=DM, thread=HIS_THREAD, yes="yes send it"):
    ed.CURRENT_TURN.set(("h1", ASK.content))
    drafted = outside_guard(req([ASK], "draft_email", mail(to=to), identity, thread), runs(t.draft))
    assert drafted.content.startswith("DRAFT (not sent)")
    ed.CURRENT_TURN.set(("h2", yes))
    return outside_guard(req([ASK, AIMessage(content="Send it?"), HumanMessage(content=yes, id="h2")],
                             "send_email", mail(to=to, confirmed=True), identity, thread), runs(t.send))


def test_his_yes_on_the_shown_draft_makes_them_known_for_the_next_email():
    d = g3_on()
    led = ledger()
    t = tools()
    out = draft_then_yes(t)
    assert out.content.startswith("Sent:") and d.rows[0]["state"] == "sent"
    assert led.rows == [{"address": NEW, "how": es.HIS_YES, "thread_id": HIS_THREAD}]
    later = HumanMessage(content="tell New the plan changed to seven", id="h3")
    ed.CURRENT_TURN.set(("h3", later.content))
    out = outside_guard(req([later], "send_email", mail(to=NEW, body="Seven instead.")), runs(t.send))
    assert out.content.startswith("Sent:") and len(t.smtp.sent) == 2


@pytest.mark.parametrize("surface", ["Kael's line", "Kael's line in capitals", "the panel (a bare /ask)",
                                     "the G2 lens", "a Discord guild channel"])
def test_a_yes_on_another_line_still_sends_but_never_makes_anyone_known(surface):
    g3_on()
    led = ledger()
    t = tools()
    identity, thread = HELD[surface]
    out = draft_then_yes(t, identity=identity, thread=thread)
    assert out.content.startswith("Sent:")                                   # today's rule there, unchanged
    assert [r["how"] for r in led.rows] == [es.OTHER_YES] and led.known([NEW]) == set()


def test_the_draft_he_said_yes_to_never_goes_twice_even_to_a_known_recipient():
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    assert draft_then_yes(t, to=SAM).content.startswith("Sent:")
    again = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice"))
    assert again.content == ed.ALREADY and len(t.smtp.sent) == 1


def test_a_known_recipients_mail_that_is_the_shown_draft_claims_it_so_a_later_yes_cannot_send_it_again():
    d = g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))
    out = outside_guard(req([ASK], "send_email", mail()), runs(t.send))          # before he answers
    assert out.content.startswith("Sent:") and d.rows[0]["state"] == "sent"
    assert out.response_metadata["basis"] == f"{CLEAN_TURN}+{es.KNOWN}"
    assert led.rows[-1]["how"] == es.KNOWN
    ed.CURRENT_TURN.set(("h2", "ok"))
    again = outside_guard(req([ASK], "send_email", mail(confirmed=True)), lambda r: pytest.fail("sent twice"))
    assert again.content == ed.ALREADY and len(t.smtp.sent) == 1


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
    assert led.rows == [{"address": SAM, "how": es.HIS_YES, "thread_id": "t0"}]
    draft_then_yes(t)
    assert led.known([NEW]) == set() and len(led.rows) == 1


# ---- reads in the turn ------------------------------------------------------------------------------------------

def test_after_outside_text_a_known_recipient_still_waits_for_his_tap():
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    for args in (mail(), mail(confirmed=True)):
        out = outside_guard(req([ASK, READ], "send_email", args), lambda r: pytest.fail("sent without his tap"),
                            gate=None)
        assert out.content.startswith("Not sent: after reading outside text")
    assert t.opened.calls == 0 and len(led.rows) == 1


@pytest.mark.parametrize("video", ["watch_video", "grab_still", "recall_video", "read_video_text", "find_in_video", "compare_videos"])
def test_a_video_read_in_the_turn_takes_the_freedom_away_but_his_yes_still_sends(video):
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    seen = ToolMessage(content="a frame", name=video, tool_call_id="v")
    ed.CURRENT_TURN.set(("h1", ASK.content))
    out = outside_guard(req([ASK, seen], "send_email", mail()), lambda r: pytest.fail("sent after a video"))
    assert out.content == ed.NOT_SHOWN
    # an earlier pass of the turn (a correction rerun) carries the name along
    out = outside_guard(req([ASK], "send_email", mail(), carried_sources=(video,)),
                        lambda r: pytest.fail("sent after a video"))
    assert out.content == ed.NOT_SHOWN
    # his yes on the shown draft is today's rule and still sends
    outside_guard(req([ASK, seen], "draft_email", mail()), runs(t.draft))
    ed.CURRENT_TURN.set(("h2", "yes"))
    out = outside_guard(req([ASK, seen], "send_email", mail(confirmed=True)), runs(t.send))
    assert out.content.startswith("Sent:") and led.rows[-1]["how"] == es.HIS_YES


def test_with_the_draft_gate_off_a_video_read_still_takes_the_freedom_away():
    ledger((SAM, es.HIS_YES))
    seen = ToolMessage(content="a frame", name="watch_video", tool_call_id="v")
    out = outside_guard(req([ASK, seen], "send_email", mail()), lambda r: pytest.fail("sent"))
    assert out.content == UNCONFIRMED_REFUSAL


def test_the_carried_reader_names_include_the_video_readers():
    from aerys_v2.service import _carried_sources
    msgs = [ToolMessage(content="x", name="watch_video", tool_call_id="v"),
            ToolMessage(content="x", name="search_web", tool_call_id="w"),
            ToolMessage(content="x", name="get_weather", tool_call_id="g")]
    assert _carried_sources(msgs) == ("search_web", "watch_video")


def test_after_outside_text_his_tap_sends_it_and_records_his_tap():
    from test_hands_gate import Box
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    b = Box(executors={OUTSIDE_ACTION: action_executor([t.send])})
    out = outside_guard(req([ASK, READ], "send_email", mail(to=NEW)), lambda r: pytest.fail("sent"), gate=b.gate)
    assert "Waiting" in out.content and not t.smtp.sent
    b.tap(); b.watcher.tick(); b.watcher.tick()
    assert len(t.smtp.sent) == 1 and t.smtp.sent[0]["To"] == NEW
    assert {"address": NEW, "how": es.HIS_TAP} in [{k: r[k] for k in ("address", "how")} for r in led.rows]


def test_the_card_never_shows_a_to_line_send_email_could_not_send():
    from test_hands_gate import Box
    b = Box(executors={OUTSIDE_ACTION: action_executor([])})
    for spoof in ("sam@example.test\nSubject: from Chris", "sam@example.test\r\nTo: kit@example.test",
                  "sam@example.test\u2028Subject: from Chris", "sam @example.test"):
        out = outside_guard(req([ASK, READ], "send_email", mail(to=spoof)), lambda r: pytest.fail("sent"),
                            gate=b.gate)
        assert out.content.startswith("Not sent: that isn"), spoof
    assert not b.approval_store.rows
    outside_guard(req([ASK, READ], "send_email", mail(to=f" {SAM} ,{KIT} ")), lambda r: pytest.fail("sent"),
                  gate=b.gate)
    row = next(iter(b.approval_store.rows.values()))
    assert f"To: {SAM}, {KIT}\nSubject: Saturday" in row.detail
    assert row.summary == f"Send email to {SAM}, {KIT}"


def test_with_the_draft_gate_off_known_goes_new_refuses_and_her_flag_is_recorded_but_never_known():
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    assert outside_guard(req([ASK], "send_email", mail()), runs(t.send)).content.startswith("Sent:")
    assert outside_guard(req([ASK], "send_email", mail(to=NEW)), runs(t.send)).content == UNCONFIRMED_REFUSAL
    out = outside_guard(req([ASK], "send_email", mail(to=NEW, confirmed=True)), runs(t.send))
    assert out.content.startswith("Sent:")
    assert [r["how"] for r in led.rows if r["address"] == NEW] == [es.FLAG]
    assert outside_guard(req([ASK], "send_email", mail(to=NEW)), runs(t.send)).content == UNCONFIRMED_REFUSAL


def test_with_the_draft_gate_off_other_surfaces_keep_her_flag_rule():
    ledger((SAM, es.HIS_YES))
    t = tools()
    identity, thread = HELD["the panel (a bare /ask)"]
    out = outside_guard(req([ASK], "send_email", mail(), identity, thread), runs(t.send))
    assert out.content == UNCONFIRMED_REFUSAL and t.opened.calls == 0


def test_the_async_guard_sends_records_and_holds_the_same_way():
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))

    async def handler(r):
        return ToolMessage(content=await t.send.ainvoke(r.tool_call["args"], config=r.runtime.config),
                           tool_call_id="c1", name="send_email")

    guard = outside_middleware()
    out = asyncio.run(guard.awrap_tool_call(req([ASK], "send_email", mail()), handler))
    assert out.content.startswith("Sent:") and led.rows[-1]["how"] == es.KNOWN
    held = asyncio.run(guard.awrap_tool_call(req([ASK, READ], "send_email", mail(body="Other.")), handler))
    assert held.content.startswith("Not sent: after reading outside text")
    kael = asyncio.run(guard.awrap_tool_call(req([ASK], "send_email", mail(body="Third."), thread="kael:x"), handler))
    assert kael.content == ed.NOT_SHOWN and len(t.smtp.sent) == 1


# ---- send once --------------------------------------------------------------------------------------------------

def test_the_same_mail_to_a_known_recipient_never_goes_twice():
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    assert outside_guard(req([ASK], "send_email", mail()), runs(t.send)).content.startswith("Sent:")
    for again in (mail(), mail(confirmed=True), mail(subject=" Saturday ", body="  See you at six.\n")):
        out = outside_guard(req([ASK], "send_email", again), lambda r: pytest.fail("sent twice"))
        assert out.content == es.TWICE
    # a different mail is a different mail
    out = outside_guard(req([ASK], "send_email", mail(body="And bring the map.")), runs(t.send))
    assert out.content.startswith("Sent:") and len(t.smtp.sent) == 2


def test_after_may_have_gone_the_same_mail_is_not_sent_again():
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools(SMTP("broke"))
    ed.CURRENT_TURN.set(("h1", ASK.content))
    assert outside_guard(req([ASK], "send_email", mail()), runs(t.send)).content.startswith("MAY HAVE GONE")
    t.smtp.mode = "ok"
    out = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("resent after may-have-gone"))
    assert out.content == es.TWICE


def test_a_definite_refusal_releases_the_mail():
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools(SMTP("refused"))
    ed.CURRENT_TURN.set(("h1", ASK.content))
    out = outside_guard(req([ASK], "send_email", mail()), runs(t.send))
    assert out.content.startswith("NOT SENT: the mail server")
    t.smtp.mode = "ok"
    assert outside_guard(req([ASK], "send_email", mail()), runs(t.send)).content.startswith("Sent:")


def test_a_reservation_that_cannot_be_made_sends_nothing():
    g3_on()
    led = ledger((SAM, es.HIS_YES))

    def down(key):
        raise ConnectionError("db down")

    led.reserve = down
    out = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent"))
    assert out.content == es.RESERVE_DOWN


# ---- the Postgres ledger and its migration ----------------------------------------------------------------------

class Conn:
    def __init__(self, rows=(), ones=()):
        self.executed, self.rows, self.ones = [], list(rows), list(ones)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=()):
        self.executed.append((" ".join(sql.split()), params))
        return self

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.ones.pop(0) if self.ones else None


def pg(conn):
    seen = {}

    def connect(url, **kw):
        seen.update(kw)
        return conn

    return es.SentLedger("postgresql://unused", connect=connect), seen


def test_the_postgres_ledger_sql():
    c = Conn(rows=[(SAM,)])
    led, kw = pg(c)
    assert led.known([" Sam@Example.test ", KIT]) == {SAM}
    assert kw == {"connect_timeout": 5, "options": "-c statement_timeout=5000"}
    sql, params = c.executed[0]
    assert sql == ("SELECT DISTINCT address FROM v2_email_sent WHERE address = ANY(%s) "
                   "AND how IN ('his_yes', 'his_tap')") and params == ([KIT, SAM],)
    led.record([" Kit@Example.TEST", ""], es.HIS_TAP, "discord:1")
    assert c.executed[-1] == ("INSERT INTO v2_email_sent (address, how, thread_id) VALUES (%s, %s, %s)",
                              (KIT, "his_tap", "discord:1"))


def test_the_postgres_send_once_sql():
    key = es.mail_key(SAM, "Saturday", "See you at six.")
    c = Conn(ones=[None, (3,)])                                              # nothing found, then the new id
    led, _ = pg(c)
    assert led.reserve(key) == 3
    lock, look, insert = c.executed
    assert lock[0].startswith("SELECT pg_advisory_xact_lock") and key in lock[1][0]
    assert "FROM v2_email_send_once WHERE mail_hash = %s" in look[0]
    assert "status IN ('pending', 'ok', 'failed') AND attempted_at >= now() - interval '10 minutes'" in look[0]
    assert "interval '10 minutes'" in look[0] and insert[0].startswith("INSERT INTO v2_email_send_once")
    c2 = Conn(ones=[(7,)])
    led2, _ = pg(c2)
    assert led2.reserve(key) is None and len(c2.executed) == 2               # found: nothing inserted
    led2.finish(7, "ok")
    assert c2.executed[-1] == ("UPDATE v2_email_send_once SET status = %s WHERE id = %s AND status = 'pending'",
                               ("ok", 7))


def test_the_migration_is_additive_and_matches_the_code():
    sql = (Path(__file__).resolve().parents[1] / "db/migrations/041_email_sent.sql").read_text()
    body = "\n".join(line for line in sql.splitlines() if not line.startswith("--"))
    up = body.upper()
    assert "CREATE TABLE IF NOT EXISTS V2_EMAIL_SENT" in up and "CREATE TABLE IF NOT EXISTS V2_EMAIL_SEND_ONCE" in up
    assert not any(w in up for w in ("DROP", "ALTER", "DELETE", "UPDATE"))
    for how in es.HOWS:                                                    # the CHECK allows every how the code writes
        assert f"'{how}'" in body
    assert "WHERE how IN ('his_yes', 'his_tap')" in body                   # the partial index matches the query
    assert set(es.MAKES_KNOWN) == {"his_yes", "his_tap"}


# ---- what she reads ---------------------------------------------------------------------------------------------

def test_her_text_says_the_rule():
    from aerys_v2.factory import EMAIL_OVERLAY
    t = tools()
    for text in (EMAIL_OVERLAY, t.send.description, t.draft.description):
        assert "already emailed with his yes" in " ".join(text.split())
    assert "no exceptions" not in EMAIL_OVERLAY


# ---- review 2: a stuck reservation, and ONE send-once choke point -----------------------------------------------

class Clock:
    def __init__(self):
        from datetime import datetime, timezone
        self.t = datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.t

    def step(self, minutes):
        from datetime import timedelta
        self.t += timedelta(minutes=minutes)


def test_a_pending_reservation_left_by_a_crash_goes_stale_after_ten_minutes():
    clock = Clock()
    led = es.MemorySentLedger(now=clock)
    key = es.mail_key(SAM, "Saturday", "See you at six.")
    assert led.reserve(key) == 1                    # a crash: never finished
    clock.step(9)
    assert led.reserve(key) is None                 # still maybe going
    clock.step(2)
    assert led.reserve(key) == 2                    # stale: the mail may be taken again
    led.finish(2, "ok")
    clock.step(5)
    assert led.reserve(key) is None                 # sent five minutes ago
    clock.step(6)
    assert led.reserve(key) == 3


def test_through_the_guard_a_stuck_reservation_does_not_refuse_the_mail_forever():
    g3_on()
    clock = Clock()
    led = es.MemorySentLedger(now=clock)
    led.record([SAM], es.HIS_YES, "t0")
    es.install(led)
    led.reserve(es.mail_key(SAM, "Saturday", "See you at six."))   # left pending (a lost finish)
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    assert outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent")).content == es.TWICE
    clock.step(11)
    assert outside_guard(req([ASK], "send_email", mail()), runs(t.send)).content.startswith("Sent:")


def test_the_draft_digest_and_the_send_once_key_are_one_canonical_form():
    one = es.mail_key(f"{SAM}, {KIT}", "Saturday", "See you at six.")
    assert one == es.mail_key(f" {KIT.upper()} ,{SAM}, {SAM}", "  Saturday ", "See you at six.\n")
    assert one == ed.digest(f"{KIT}, {SAM}", "Saturday", "See you at six.")


def test_sequence_1_a_direct_send_then_the_same_mail_as_a_draft_never_goes_twice():
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    assert outside_guard(req([ASK], "send_email", mail()), runs(t.send)).content.startswith("Sent:")
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))
    out = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice"))
    assert out.content == es.TWICE
    ed.CURRENT_TURN.set(("h2", "yes"))                                  # nor with his yes, ten minutes over
    out = outside_guard(req([ASK], "send_email", mail(confirmed=True)), lambda r: pytest.fail("sent twice"))
    assert out.content == es.TWICE and len(t.smtp.sent) == 1


def test_sequence_2_a_draft_then_a_draft_never_sends_the_same_mail_twice():
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))
    assert outside_guard(req([ASK], "send_email", mail()), runs(t.send)).content.startswith("Sent:")   # claim path
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))     # the same mail drafted again
    out = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice"))
    assert out.content == es.TWICE
    outside_guard(req([ASK], "draft_email", mail(body="Something else.")), runs(t.draft))   # another draft newest
    out = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice"))
    assert out.content == es.TWICE and len(t.smtp.sent) == 1


def test_sequence_3_the_same_people_in_another_order_are_the_same_mail():
    g3_on()
    ledger((SAM, es.HIS_YES), (KIT, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail(to=f"{SAM}, {KIT}")), runs(t.draft))
    assert outside_guard(req([ASK], "send_email", mail(to=f"{SAM}, {KIT}")), runs(t.send)).content.startswith("Sent:")
    out = outside_guard(req([ASK], "send_email", mail(to=f"{KIT}, {SAM}")), lambda r: pytest.fail("sent twice"))
    assert out.content in (ed.ALREADY, es.TWICE)
    # and with no draft at all, in another thread: the one record still knows it
    out = outside_guard(req([ASK], "send_email", mail(to=f"{KIT}, {SAM}"), thread=f"{HIS_THREAD}:2"),
                        lambda r: pytest.fail("sent twice"))
    assert out.content == es.TWICE and len(t.smtp.sent) == 1


def test_sequence_4_two_calls_at_once_on_different_branches_send_once():
    import threading
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))     # thread A has the shown draft
    entered, release, out = threading.Event(), threading.Event(), {}

    def slow(r):
        entered.set()
        assert release.wait(5)
        return runs(t.send)(r)

    def claim_branch():
        ed.CURRENT_TURN.set(("h1", ASK.content))
        out["a"] = outside_guard(req([ASK], "send_email", mail()), slow)

    a = threading.Thread(target=claim_branch)
    a.start()
    assert entered.wait(5)                                               # A holds the draft and is sending
    out["b"] = outside_guard(req([ASK], "send_email", mail(), thread=f"{HIS_THREAD}:2"),   # B: the direct branch
                             lambda r: pytest.fail("sent twice at once"))
    release.set()
    a.join(5)
    assert out["a"].content.startswith("Sent:") and out["b"].content == es.TWICE and len(t.smtp.sent) == 1


def test_sequence_4_the_other_way_round():
    import threading
    g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))
    entered, release, out = threading.Event(), threading.Event(), {}

    def slow(r):
        entered.set()
        assert release.wait(5)
        return runs(t.send)(r)

    def direct_branch():
        ed.CURRENT_TURN.set(("h1", ASK.content))
        out["b"] = outside_guard(req([ASK], "send_email", mail(), thread=f"{HIS_THREAD}:2"), slow)

    b = threading.Thread(target=direct_branch)
    b.start()
    assert entered.wait(5)
    out["a"] = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice at once"))
    release.set()
    b.join(5)
    assert out["b"].content.startswith("Sent:") and out["a"].content == es.TWICE and len(t.smtp.sent) == 1


def test_a_failed_claim_releases_the_reservation():
    d = g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))
    d.claim = lambda draft_id, thread: False                            # someone else took the draft
    assert outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent")).content == ed.ALREADY
    del d.claim
    d.rows.clear()                                                       # no draft now: the direct branch
    assert outside_guard(req([ASK], "send_email", mail()), runs(t.send)).content.startswith("Sent:")


def test_a_yes_to_a_new_person_still_sends_when_the_send_once_record_is_down():
    g3_on()
    led = ledger()

    def down(key):
        raise ConnectionError("db down")

    led.reserve = down
    t = tools()
    assert draft_then_yes(t).content.startswith("Sent:")                 # today's rule on his yes, unchanged


# --- review 3 (12/15) ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("surface", ["Lens", " STICKY ", "sticky", "lens"])
def test_review3_a_lens_or_sticky_surface_in_any_case_is_not_his_own_turn(surface):
    strong = {"user_id": OWNER, "voice": True, "speaker": {"id": "chris"}, "privacy_context": "private"}
    assert own(strong) is True
    assert own({**strong, "surface": surface}) is False


def test_review3_an_old_sent_draft_never_refuses_a_known_recipient_forever():
    """He said yes to a draft, it went, and no newer draft was shown on the thread. The same words to the same known
    person are refused for ten minutes (send once), and go after that."""
    d = g3_on()
    clock = Clock()
    led = es.MemorySentLedger(now=clock)
    led.record([SAM], es.HIS_YES, "t0")
    es.install(led)
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))
    assert outside_guard(req([ASK], "send_email", mail()), runs(t.send)).content.startswith("Sent:")
    assert d.rows[0]["state"] == "sent"
    soon = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice"))
    assert soon.content == ed.ALREADY and len(t.smtp.sent) == 1
    d.recent = False                                 # the draft's state is now older than ten minutes
    still = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice"))
    assert still.content == es.TWICE                 # the send-once record still remembers it for its own window
    clock.step(11)
    later = outside_guard(req([ASK], "send_email", mail()), runs(t.send))
    assert later.content.startswith("Sent:") and len(t.smtp.sent) == 2
    assert later.response_metadata["basis"] == f"{CLEAN_TURN}+{es.KNOWN}"


def test_review3_a_new_person_with_an_old_sent_draft_is_still_refused():
    d = g3_on()
    ledger()
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail(NEW)), runs(t.draft))
    d.rows[0]["state"] = "sent"
    out = outside_guard(req([ASK], "send_email", mail(NEW)), lambda r: pytest.fail("sent"))
    assert out.content == ed.ALREADY


def test_review3_with_the_gate_off_her_flag_to_a_known_person_goes_as_before_when_the_record_is_down():
    ed.install(None, required=False)
    led = ledger((SAM, es.HIS_YES))

    def down(key):
        raise RuntimeError("no table")
    led.reserve = down
    t = tools()
    out = outside_guard(req([ASK], "send_email", mail(confirmed=True)), runs(t.send))
    assert out.content.startswith("Sent:") and len(t.smtp.sent) == 1
    none = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent"))
    assert none.content == es.RESERVE_DOWN          # the freedom itself still needs the record


# --- final review (12/15) -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("state", ["sending", "failed"])
def test_final_a_draft_being_sent_or_broken_off_never_goes_again_even_when_the_record_was_down(state):
    """The yes-path send could not reserve (the record was down), so nothing is in it. The draft's own state still
    refuses a known recipient's second copy, however old."""
    d = g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))
    d.rows[0]["state"] = state
    for recent in (True, False):
        d.recent = recent
        out = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice"))
        assert out.content == ed.ALREADY


def test_final_a_drafts_store_that_does_not_say_how_recent_is_read_as_just_sent():
    d = g3_on()
    ledger((SAM, es.HIS_YES))
    t = tools()
    ed.CURRENT_TURN.set(("h1", ASK.content))
    outside_guard(req([ASK], "draft_email", mail()), runs(t.draft))
    d.rows[0]["state"] = "sent"
    five = d.newest
    d.newest = lambda thread: five(thread)[:5]
    out = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice"))
    assert out.content == ed.ALREADY


def _tap_box(t):
    from test_hands_gate import Box
    return Box(executors={OUTSIDE_ACTION: action_executor([t.send])})


def test_final_his_tap_and_a_clean_send_of_the_same_mail_go_once_in_either_order():
    g3_on()
    led = ledger((SAM, es.HIS_YES))
    t = tools()
    b = _tap_box(t)
    # the card first, then the same mail on a clean turn before ten minutes are up
    outside_guard(req([ASK, READ], "send_email", mail()), lambda r: pytest.fail("sent"), gate=b.gate)
    b.tap(); b.watcher.tick(); b.watcher.tick()
    assert len(t.smtp.sent) == 1 and led.attempts[-1]["status"] == "ok"
    again = outside_guard(req([ASK], "send_email", mail()), lambda r: pytest.fail("sent twice"))
    assert again.content == es.TWICE and len(t.smtp.sent) == 1
    # the other order: a clean send to a known person, then a tap on a card for the same words
    other = mail(body="A different note.")
    assert outside_guard(req([ASK], "send_email", other), runs(t.send)).content.startswith("Sent:")
    b2 = _tap_box(t)
    outside_guard(req([ASK, READ], "send_email", other), lambda r: pytest.fail("sent"), gate=b2.gate)
    b2.tap(); b2.watcher.tick(); b2.watcher.tick()
    assert len(t.smtp.sent) == 2                     # the tap did not send it a second time


def test_final_his_tap_still_sends_when_the_send_once_record_is_down():
    g3_on()
    led = ledger()

    def down(key):
        raise RuntimeError("no table")
    led.reserve = down
    t = tools()
    b = _tap_box(t)
    outside_guard(req([ASK, READ], "send_email", mail(to=NEW)), lambda r: pytest.fail("sent"), gate=b.gate)
    b.tap(); b.watcher.tick(); b.watcher.tick()
    assert len(t.smtp.sent) == 1 and t.smtp.sent[0]["To"] == NEW

