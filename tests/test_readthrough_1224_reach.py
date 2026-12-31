"""What the read-through of 12/24 found in what she starts herself."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from aerys_v2 import brief, service, storm_watch
from aerys_v2.brief import Facts
from aerys_v2.reach import MemoryReachStore, ReachEvent, unheard_for
from aerys_v2.speaker_redirect import SpeakerRedirect
from aerys_v2.wakeups import FAIL_LIMIT
from test_wakeups import NOW, Life
from tests_support_1224 import CHRIS, SENT, Loop, thread, wait_for

UTC = timezone.utc
DAILY = "0 14 * * *"                    # far from NOW's next minutes, once a day


def at_slot(life):
    return life.store.rows[1].next_run_at


# ---- wake-ups --------------------------------------------------------------------------------------------------

def test_a_daily_wake_up_that_fails_tries_again_and_he_hears_when_the_day_is_lost():
    life = Life(replies=["no line", "no line", "no line", "TELL: Time for the pills."])
    assert life.add(note="Remind him of the pills.", cron=DAILY).startswith("Set:")
    slot = at_slot(life)
    when = slot
    for n in range(1, FAIL_LIMIT + 1):
        assert life.tick_at(when)["failed"] == 1
        if n < FAIL_LIMIT:
            assert at_slot(life) == when + life.runner.rails.min_interval
            when = at_slot(life)
    assert at_slot(life) == slot + timedelta(days=1) and life.store.rows[1].status == "active"
    said = [r.headline for r in life.desk.store.rows.values()]
    assert len(said) == 1 and "didn't work" in said[0] and "tries again" in said[0]
    assert life.tick_at(at_slot(life))["told"] == 1


def test_a_daily_wake_up_twenty_minutes_late_runs_and_knows_it_is_late():
    life = Life(replies=["TELL: Time for the pills."])
    life.add(note="Remind him of the pills.", cron=DAILY)
    slot = at_slot(life)
    assert life.tick_at(slot + timedelta(minutes=20))["told"] == 1
    assert "This run is late" in life.seeds[0][1]
    assert at_slot(life) == slot + timedelta(days=1)


def test_a_slow_wake_up_never_makes_the_next_one_missed():
    life = Life(replies=["QUIET", "TELL: The oven."])
    life.add(note="A slow check.", at="2026-11-12T18:30")
    life.add(note="Check the oven.", at="2026-11-12T18:32")
    first = at_slot(life)
    life.runner.tick()

    def slow(w):
        if w.id == 1:
            life.clock["now"] += timedelta(minutes=25)
    life.during = slow
    life.tick_at(first)
    out = life.runner.tick()
    assert out["missed"] == 0 and out["ran"] == 1 and life.store.rows[2].status == "ended"


def test_run_it_now_keeps_tonights_run():
    life = Life(replies=["QUIET", "TELL: The flight is on time."])
    life.add(note="Check the flight.", at="2026-11-12T23:00")
    own = at_slot(life)
    life.store.update(1, next_run_at=NOW + timedelta(minutes=1))
    assert life.tick_at(NOW + timedelta(minutes=1))["ran"] == 1
    assert life.store.rows[1].status == "active" and at_slot(life) == own
    assert life.tick_at(own)["told"] == 1


def test_run_it_now_during_a_run_is_not_forgotten():
    life = Life(replies=["QUIET", "QUIET"])
    life.add(note="Price check.", cron="*/15 * * * *")
    asked = at_slot(life) + timedelta(seconds=30)
    life.during = lambda w: life.store.update(w.id, next_run_at=asked) if len(life.seeds) == 1 else None
    life.tick_at(at_slot(life))
    assert at_slot(life) == asked


def test_a_one_off_whose_end_is_its_own_minute_still_runs():
    life = Life(replies=["TELL: Seven o'clock."])
    life.add(note="Say it's seven.", at="2026-11-12T19:00")
    slot = at_slot(life)
    life.store.update(1, until=slot)
    assert life.tick_at(slot + timedelta(seconds=20))["told"] == 1


def test_the_last_run_knows_it_is_the_last():
    life = Life(replies=["QUIET"])
    life.add(note="Every evening.", cron=DAILY)
    slot = at_slot(life)
    life.store.update(1, until=slot + timedelta(hours=1))
    life.tick_at(slot)
    assert "This is its last run" in life.seeds[0][1]


# ---- the calendar that couldn't be read ------------------------------------------------------------------------

def test_an_unread_calendar_is_never_an_empty_day():
    gone = Facts(unread=1, complete=False)
    assert "couldn't be read" in brief.facts_text(gone) and "calendar: nothing" not in brief.facts_text(gone)
    assert "couldn't read your calendar" in brief.plain_brief(gone) and "Nothing on the calendar" not in brief.plain_brief(gone)
    assert "calendar: nothing" in brief.facts_text(Facts()) and "Nothing on the calendar" in brief.plain_brief(Facts())
    half = Facts(events=["10:00 AM: dentist"], unread=1)
    assert "may not be all" in brief.facts_text(half) and "couldn't be read" in brief.evening_facts_text(gone)


def test_the_brief_never_repeats_a_question_he_has_answered():
    from aerys_v2.reach import told_quietly

    def row(headline):
        return SimpleNamespace(headline=headline, text_only=False, source="wakeup", reason="", delivered_at=NOW)
    rows = [row("How does it look this morning?"), row("The dryer is done.")]
    assert [r.headline for r in told_quietly(rows, lambda when: True)] == ["The dryer is done."]
    assert len(told_quietly(rows, lambda when: False)) == 2 and len(told_quietly(rows)) == 2


# ---- the desk --------------------------------------------------------------------------------------------------

def test_mail_and_storms_dont_use_up_her_five():
    store = MemoryReachStore()
    for i, source in enumerate(("email_watch", "storm_watch", "relay", "follow-up")):
        row = store.add_new(ReachEvent(source=source, topic="x", headline="x", dedupe_key=str(i)), NOW, status="queued", reason="", not_before=NOW)
        store.mark(getattr(row, "id", row), NOW, status="sent", delivered_at=NOW)
    assert store.sent_since(NOW - timedelta(hours=1)) == 1


class Http:
    def __init__(self, fail_at):
        self.fail_at, self.posts = fail_at, []

    def post(self, url, **kw):
        self.posts.append(url)
        if self.fail_at in url:
            raise httpx.ConnectError("away")
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"url": "http://x/y.mp3", "played": True})


@pytest.mark.parametrize("fail_at,raises", [("tts_get_url", True), ("/play", True), ("never", False)])
def test_the_redirected_speaker_says_when_it_failed(fail_at, raises):
    r = SpeakerRedirect(ha_base_url="http://ha", ha_token="t", engine="e", voice="v", language="en", targets={"office": "http://desk"},
                        speaker_token="s", client=Http(fail_at))
    if raises:
        with pytest.raises(httpx.ConnectError):
            r.say("office", "hello", sure=True)
        r._async = False
        assert r.say("office", "hello") is None          # the hot path still never raises
    else:
        assert r.say("office", "hello", sure=True) is None


# ---- a spoken answer nobody heard ------------------------------------------------------------------------------

def test_an_answer_the_speaker_refused_goes_as_text_to_the_one_who_asked():
    desk, told = SimpleNamespace(store=MemoryReachStore()), []
    bring = unheard_for(SimpleNamespace(owner_person_id=CHRIS["user_id"]), desk, tell_member=lambda p, t, s: told.append((p, t)),
                        clock=lambda: NOW)
    assert bring(CHRIS, "Rain after six.") is True
    (row,) = desk.store.rows.values()
    assert row.owed and row.text_only and row.detail == "Rain after six." and row.status == "queued"
    assert bring({"user_id": "m1"}, "Your show is on.") is True and told[0][0] == "m1"
    assert bring({**CHRIS, "voice_owner_assumed": True}, "private") is False and len(desk.store.rows) == 1
    assert bring({}, "x") is False
    assert row.headline == "I couldn't say my answer where you asked me. Here it is:"
    assert bring({**CHRIS, "device_id": "pendant"}, "Rain after six.") is True
    assert list(desk.store.rows.values())[-1].headline == "You asked me on the pendant, and I couldn't reach it any more when I had your answer. Here it is:"


def test_her_thread_knows_it_wasnt_heard(monkeypatch):
    from aerys_v2.factory import build_graph
    from aerys_v2.router import RouteDecision
    from test_turns import fake_model

    brought = []
    monkeypatch.setattr(service, "UNHEARD", lambda who, words: brought.append(words) or True)
    graph = build_graph(fake_model("unused"), soul="s")

    def dead(text, device):
        raise httpx.ConnectError("away")
    service.ask(graph, "rain?", identity={**CHRIS, "voice": True, "device_id": "office"}, thread_id="v:9",
                router=lambda _t: RouteDecision(route="action", ack="Let me check"), action_graph=Loop([SENT, "Rain after six."]),
                followup_router=dead, activity_registry={}, confirm_writes=True)
    wait_for(lambda: len(thread(graph, "v:9")) > 1)
    assert brought == ["Rain after six."]
    last = thread(graph, "v:9")[-1].content
    assert last.startswith("Rain after six.") and "wasn't heard" in last and "message instead" in last


@pytest.mark.parametrize("sent,how", [(True, "it went to them as a message instead"), (False, "it went no other way")])
def test_a_pendant_that_is_off_is_no_broken_speaker(monkeypatch, sent, how):
    from aerys_v2.factory import build_graph
    from aerys_v2.router import RouteDecision
    from aerys_v2.state import PendantNotWorn
    from test_turns import fake_model

    monkeypatch.setattr(service, "UNHEARD", lambda who, words: sent)
    graph, rows = build_graph(fake_model("unused"), soul="s"), []

    def off(text, device):
        raise PendantNotWorn("off")
    service.ask(graph, "rain?", identity={**CHRIS, "voice": True, "device_id": "pendant"}, thread_id="v:10",
                router=lambda _t: RouteDecision(route="action", ack="Let me check"), action_graph=Loop([SENT, "Rain after six."]),
                followup_router=off, activity_registry={}, confirm_writes=True, record_turn=rows.append)
    wait_for(lambda: rows and len(thread(graph, "v:10")) > 1)
    assert f"(That wasn't heard: the pendant was off or out of reach" in thread(graph, "v:10")[-1].content and how in thread(graph, "v:10")[-1].content
    assert "followup_unsaid_unworn" in str(rows[-1]) and "followup_unsaid_failed" not in str(rows[-1])


# ---- storms ----------------------------------------------------------------------------------------------------

def test_the_warnings_are_read_every_minute_and_a_dark_feed_is_said_once():
    calls, notices = [], []

    def feed(url):
        calls.append(url)
        raise OSError("refused")
    w = storm_watch.StormWatcher(point="1,1", deliver=lambda *a: None, fetch_json=feed, fetch_text=lambda u: "",
                                 reach=lambda n: notices.append(n))
    for _ in range(storm_watch.DARK_AFTER_POLLS + 20):
        w.poll_alerts()
    assert storm_watch.ALERT_EVERY_TICKS == 1 and len(notices) == 1 and notices[0].kind == "dark"
    w._fetch_json = lambda url: {"features": []}
    w.poll_alerts()
    assert w._dark_polls == 0
    assert [n.kind for n in notices] == ["dark", "sees"]


def test_she_says_once_and_quietly_that_she_can_see_warnings_again():
    """12/28: the weather service was down from 11:29 to 12:09. She told him, never told him it was over, and had restarted
    in between."""
    class Store:
        kept = set()

        def load(self): return {"alerts": set(self.kept), "storms": set(), "outlook_hw": 0}
        def replace_alerts(self, now): type(self).kept = set(now)

    def watch(up):
        legs, notices = [], []

        def feed(url):
            if not up:
                raise OSError("503")
            return {"features": []}
        return storm_watch.StormWatcher(point="1,1", deliver=lambda *a: legs.append(a), fetch_json=feed, fetch_text=lambda u: "",
                                        store=Store(), reach=notices.append), legs, notices

    w, legs, notices = watch(False)
    for _ in range(storm_watch.DARK_AFTER_POLLS - 1):
        w.poll_alerts()
    w._fetch_json = lambda url: {"features": []}
    w.poll_alerts()
    assert notices == [] and Store.kept == set()                    # a short gap he never heard of needs no all-clear
    w, legs, notices = watch(False)
    for _ in range(storm_watch.DARK_AFTER_POLLS):
        w.poll_alerts()
    assert [n.kind for n in notices] == ["dark"] and len(legs) == 1
    w, legs, notices = watch(True)                                  # she restarted; the service is back
    for _ in range(3):
        w.poll_alerts()
    assert [(n.kind, n.spoken) for n in notices] == [("sees", "The weather service answers again, so I can see storm warnings again.")]
    assert legs == [] and Store.kept == set()                       # nothing on his phone for it

    sent = []
    desk = type("D", (), {"reach_out": lambda self, e: sent.append(e) or "sent"})()
    storm_watch.storm_reach_for(desk)(notices[0])
    assert sent[0].text_only and sent[0].detail == "" and sent[0].urgency == "timely"


def test_a_second_outage_the_same_day_is_told_and_a_warning_never_waits_behind_the_all_clear(monkeypatch):
    """Review 12/28: with one key a day the desk dropped the second "I can't see", and "I can again" stood there."""
    now = [1_000_000.0]
    monkeypatch.setattr(storm_watch.time, "time", lambda: now[0])
    notices, up = [], [False]
    tornado = {"features": [{"properties": {"id": "x1", "event": "Tornado Warning", "headline": "Tornado Warning"}}]}

    def feed(url):
        if not up[0]:
            raise OSError("503")
        return tornado if len(notices) >= 3 else {"features": []}
    w = storm_watch.StormWatcher(point="1,1", deliver=lambda *a: None, fetch_json=feed, fetch_text=lambda u: "", reach=notices.append)
    for _ in range(2):
        up[0] = False
        for _ in range(storm_watch.DARK_AFTER_POLLS + 5):
            now[0] += 60
            w.poll_alerts()
        up[0] = True
        now[0] += 60
        w.poll_alerts()
    assert [n.kind for n in notices] == ["dark", "sees", "dark", "warning", "sees"]
    assert len({n.key for n in notices}) == 5


def test_still_blind_after_a_restart_is_not_said_again():
    class Store:
        def load(self): return {"alerts": {storm_watch.BLIND}, "storms": set(), "outlook_hw": 0}
        def replace_alerts(self, now): self.kept = set(now)

    def down(url):
        raise OSError("503")
    notices = []
    w = storm_watch.StormWatcher(point="1,1", deliver=lambda *a: None, fetch_json=down, fetch_text=lambda u: "", store=Store(), reach=notices.append)
    for _ in range(storm_watch.DARK_AFTER_POLLS + 5):
        w.poll_alerts()
    assert notices == []
