"""12/24, the third outside review: her last words win, her own voice is not his, nothing arrives fifty times."""
import urllib.error
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from aerys_v2 import kael_line as kl
from aerys_v2.transports.http_api import _asked_before_stop

HERS = "The garage door is still open. Do you want me to close it before the storm gets here tonight?"


@pytest.mark.parametrize("heard,his", [
    ("do you want me to clothes it be four the storm gets hear tonight that's enough", ""),
    ("is still open do you want me to close it before the storm gets here tonight turn off the lights that's enough", "turn off the lights"),
    ("clothes it be four the storm gets hear tonight that's enough", ""),
    ("Turn off the lights, that's enough", "Turn off the lights"),
    ("yes close the garage and dim the lamp, that's enough", "yes close the garage and dim the lamp"),
])
def test_her_own_voice_never_becomes_his_request(heard, his):
    assert _asked_before_stop(heard, HERS) == his


# ── a send that gets no answer ───────────────────────────────────────────────────────────────────

class Channel:
    """A Discord DM: what is in it, and what each send does."""

    def __init__(self, *does):
        self.there, self.does, self.sent, self.deaf = [], list(does), 0, False

    def snowflake(self):
        return str((int(datetime.now(timezone.utc).timestamp() * 1000) - 1420070400000) << 22)

    def send(self):
        self.sent += 1
        how = self.does.pop(0) if self.does else "ok"
        if how in ("ok", "arrives, no answer"):
            self.there.insert(0, {"id": self.snowflake(), "content": "Hello"})
        if how == "arrives, no answer" or how == "lost, no answer":
            raise TimeoutError("read timed out")
        if how == "never left":
            raise urllib.error.URLError("no route")

    def history(self):
        if self.deaf:
            raise TimeoutError("still nothing")
        return self.there

    def go(self):
        kl._once("c1", "Hello", self.send, self.history)


@pytest.fixture(autouse=True)
def _fresh():
    kl._NO_ANSWER.clear()


def test_one_that_arrived_without_an_answer_is_found_and_never_repeated():
    ch = Channel("arrives, no answer")
    ch.go()
    assert ch.sent == 1 and kl._NO_ANSWER == {}


def test_when_nothing_can_be_known_the_next_try_looks_first():
    ch = Channel("arrives, no answer")
    ch.deaf = True
    with pytest.raises(TimeoutError):
        ch.go()
    ch.deaf = False
    ch.go()
    assert ch.sent == 1 and len(ch.there) == 1


def test_one_that_was_lost_is_sent_again():
    ch = Channel("lost, no answer", "never left", "ok")
    for error in (TimeoutError, urllib.error.URLError):
        with pytest.raises(error):
            ch.go()
    ch.go()
    assert ch.sent == 3 and len(ch.there) == 1
    ch.go()                                         # the same words said on purpose, later: a message of its own
    assert len(ch.there) == 2


# ── words about a moment that come late ──────────────────────────────────────────────────────────

def test_an_old_moment_says_when_it_was():
    from aerys_v2.reach import said_since
    now = datetime(2026, 12, 24, 20, 0, tzinfo=timezone.utc)                 # 3 PM in the house

    def said(source, hours):
        return said_since(SimpleNamespace(source=source, created_at=now - timedelta(hours=hours)), now)
    assert said("storm_watch", 0.5) == "" and said("relay", 30) == "" and said("follow-up", 9) == ""
    assert said("room_climate", 3) == "From 12:00 PM: "
    assert said("storm_watch", 30) == "From yesterday, 9:00 AM: "
    assert said("room_climate", 60) == "From Tuesday, 3:00 AM: " and said("kael_note", 60) == ""      # news stays true


# ── one memory out of several ────────────────────────────────────────────────────────────────────

def test_a_correction_of_several_is_as_private_as_the_most_private():
    from test_readthrough_1224_d import A, B, HIM, Conn

    from aerys_v2.transports import discord_commands as cmds
    at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = [(A, "Coffee black", "preference.coffee", None, "public", at), (B, "Coffee at the clinic", "event.coffee", None, "private", at)]
    conn = Conn(("ILIKE", rows))
    cmds.correct(conn, HIM, "coffee", "Drinks tea now", lambda t: [0.1], which="all")
    assert [p["privacy_level"] for p in conn.did("INSERT INTO memories")] == ["private"]


# ── a kept fact's label ──────────────────────────────────────────────────────────────────────────

def test_the_move_is_dated_by_when_it_was_last_said():
    from aerys_v2 import factory
    assert "GREATEST(created_at, COALESCE(updated_at, created_at))" in factory.MOVING_ROW_SQL


def test_a_fact_for_the_household_waits_for_its_label_so_the_label_is_judged():
    from aerys_v2.services import household as hh
    from aerys_v2.tools import remember as keeper

    judged, wrote, moved = [], [], []
    real_allowed, real_shelf = hh.household_allowed, hh.household_shelf
    hh.household_allowed, hh.household_shelf = lambda label, text: judged.append(label) or True, lambda *a: object()
    try:
        tool = keeper.build_remember_tool(lambda r: wrote.append(r) or "insert", key_labeler=lambda f: "basic.cleaning_day",
                                          relabel=lambda r, label: moved.append(label) or "insert", household_shelf=True)
        who = {"configurable": {"identity": {"user_id": "11111111-1111-1111-1111-111111111111"}}}
        tool.invoke({"fact": "The cleaning day is Thursday", "household": True}, config=who)
        tool.invoke({"fact": "The bins go out on Monday"}, config=who)
        keeper._LABELS.submit(lambda: None).result(5)
    finally:
        hh.household_allowed, hh.household_shelf = real_allowed, real_shelf
    assert judged[0] == "basic.cleaning_day" and wrote[0]["key_label"] == "basic.cleaning_day"
    assert wrote[1]["key_label"].startswith("remember.") and moved == ["basic.cleaning_day"], "only the second was moved later"


def test_a_code_typed_in_a_group_stops_working():
    import asyncio

    from test_readthrough_1224_d import Conn

    from aerys_v2.transports import discord_link as dl, telegram_gateway as tg
    conn = Conn()
    client = tg.AerysTelegramClient(ask_fn=None, resolve_fn=None, link_fn=dl.link_door(lambda: conn, "telegram"))
    group = SimpleNamespace(chat=SimpleNamespace(type="group", id=9))
    said = asyncio.run(client._link_reply(group, SimpleNamespace(id=3, full_name="Sam", username="sam"), "abc234"))
    assert "no longer works" in said and conn.did("DELETE FROM pending_links") == [{"code": "ABC234"}]
    assert "private chat" in asyncio.run(client._link_reply(group, SimpleNamespace(id=3, full_name="Sam", username="sam"), ""))
