"""The reach-out desk (board #176, Stage 2): every message she starts herself goes through
one desk with its checks in code. The owner's D4/D6/D7 and the meeting rule, 2026-11-08."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from aerys_v2.kael_line import kael_note_for, owner_notice_for, parse_room_devices, reach_desk_for, ticket_relay_for
from aerys_v2.reach import (
    MISSED_PREFIX,
    Decision,
    Deliverer,
    MemoryReachStore,
    PartlySent,
    Prefs,
    ReachDesk,
    ReachEvent,
    Where,
    decide,
    next_local,
)
from aerys_v2.tickets import Ticket
from aerys_v2.tools.reach_prefs import build_reach_prefs_tool

ET = timezone(timedelta(hours=-5))                      # EST on these dates
DAY = datetime(2026, 11, 9, 14, 0, tzinfo=ET)            # Monday 2 PM
NIGHT = datetime(2026, 11, 9, 23, 0, tzinfo=ET)          # Monday 11 PM


def ev(**kw):
    base = dict(source="kael_note", topic="kael", headline="Kael finished the backup check.")
    base.update(kw)
    return ReachEvent(**base)


def d(event, now=DAY, *, prefs=None, sent_today=0, duplicate=False, quiet=False, meeting_until=None):
    return decide(event, now, prefs=prefs or Prefs(), sent_today=sent_today, duplicate=duplicate,
                  quiet=quiet, meeting_until=meeting_until, morning_hour=9)


# --- the checks, in order ------------------------------------------------------------------

def test_a_repeat_is_dropped():
    assert d(ev(dedupe_key="k"), duplicate=True).action == "drop"


def test_safety_always_goes_even_at_night_in_a_meeting_over_budget_and_muted():
    out = d(ev(urgency="safety", topic="weather"), NIGHT, prefs=Prefs(budget=0, muted=["weather"]),
            sent_today=9, quiet=True, meeting_until=DAY)
    # At night: a text that buzzes (not silent), not out loud in the bedroom, by default.
    assert out.action == "send" and out.breaks_through and out.voice == "reroute" and not out.silent
    spoken = decide(ev(urgency="safety"), NIGHT, prefs=Prefs(), sent_today=0, duplicate=False, quiet=True,
                    meeting_until=None, morning_hour=9, safety_voice_at_night=True)
    assert spoken.action == "send" and spoken.voice == "ok"
    assert d(ev(urgency="safety"), DAY).voice == "ok"                          # by day: spoken


def test_a_muted_topic_is_dropped_but_an_answer_he_asked_for_never_is():
    assert d(ev(topic="Weather"), prefs=Prefs(muted=["weather"])).action == "drop"
    assert d(ev(topic="kael", owed=True), prefs=Prefs(muted=["kael"])).action == "send"


def test_at_night_routine_waits_for_the_morning_and_owed_or_timely_goes_as_quiet_text():
    routine = d(ev(), NIGHT, quiet=True)
    assert routine.action == "queue" and routine.not_before == datetime(2026, 11, 10, 9, 0, tzinfo=ET)
    for e in (ev(owed=True), ev(urgency="timely")):
        out = d(e, NIGHT, quiet=True)
        assert out.action == "send" and out.silent and out.voice == "reroute"


def test_in_a_meeting_everything_goes_as_quiet_text_and_nothing_is_spoken():
    """D66 (Chris 11/18 11:42): "she can message me in discord during meetings, i just dont want her
    voice coming through". 11:30 her MapTap result, a job he asked for, waited 40 minutes for the
    window because she would have said it in his room."""
    end = DAY + timedelta(minutes=40)
    for event in (ev(), ev(urgency="timely"), ev(owed=True)):
        got = d(event, meeting_until=end)
        assert got.action == "send" and got.voice == "reroute" and got.silent, event


def test_in_a_meeting_her_brief_still_waits_and_the_budget_still_holds():
    end = DAY + timedelta(minutes=40)
    brief = d(ev(brief=True), meeting_until=end)
    assert brief.action == "queue" and brief.not_before == end       # a brief is made to be said
    prefs = Prefs(budget=3)
    assert d(ev(), prefs=prefs, sent_today=3, meeting_until=end).action == "drop"
    assert d(ev(owed=True), prefs=prefs, sent_today=30, meeting_until=end).action == "send"


def test_over_budget_routine_is_dropped_timely_and_owed_still_go():
    prefs = Prefs(budget=3)
    assert d(ev(), prefs=prefs, sent_today=3).action == "drop"
    assert d(ev(urgency="timely"), prefs=prefs, sent_today=3).action == "send"
    assert d(ev(owed=True), prefs=prefs, sent_today=30).action == "send"
    assert d(ev(), prefs=prefs, sent_today=2).action == "send"


def test_the_next_morning_is_built_in_local_time():
    assert next_local(datetime(2026, 11, 9, 7, 0, tzinfo=ET), 9) == datetime(2026, 11, 9, 9, 0, tzinfo=ET)
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")      # 3/8/2026 springs forward: still 9 AM on the wall
    assert next_local(datetime(2026, 3, 7, 23, 0, tzinfo=ny), 9).astimezone(ny).hour == 9
    assert next_local(datetime(2026, 11, 1, 1, 30, tzinfo=ny), 9).astimezone(ny).hour == 9   # falls back


# --- the desk, end to end ------------------------------------------------------------------

class World:
    """Where he is and what reached him."""

    def __init__(self, where=Where("room", "dev-office", "office")):
        self.where, self.spoken, self.texts, self.busy, self.fail, self.said = where, [], [], False, 0, []
        self.replied = self.text_dead = False

    def deliverer(self):
        def speak(text, device):
            if self.fail:
                self.fail -= 1
                raise ConnectionError("satellite down")
            self.spoken.append((text, device))

        def text(surface, body, silent):
            if self.text_dead:
                raise ConnectionError("discord down")
            self.texts.append((surface, body, silent))

        return Deliverer(locate=lambda: self.where, speak=speak,
                         text=text,
                         busy=lambda device: self.busy)


def desk_for(world, *, now, quiet=False, meeting=None, store=None):
    clock = {"now": now}
    desk = ReachDesk(store or MemoryReachStore(), world.deliverer(), budget_default=3,
                     quiet=lambda t: quiet if not callable(quiet) else quiet(t), morning_hour=9,
                     meeting_hold=lambda: meeting["until"] if isinstance(meeting, dict) else meeting,
                     replied_since=lambda when: world.replied,
                     said=lambda row, body: world.said.append(body), clock=lambda: clock["now"])
    return desk, clock


def test_by_day_she_speaks_the_headline_where_he_is_and_texts_the_detail():
    world = World()
    desk, _ = desk_for(world, now=DAY)
    assert desk.reach_out(ev(headline="Backup's green.", detail="All three databases, 03:00 run.")) == "sent"
    assert world.spoken == [("Backup's green.", "dev-office")]
    assert world.texts == [("discord", "Backup's green.\n\nAll three databases, 03:00 run.", False)]
    row = desk.store.rows[1]
    assert row.status == "sent" and row.spoken_at and row.dm_at and row.surface == "room:office"
    assert world.said == ["Backup's green.\n\nAll three databases, 03:00 run."]


def test_at_night_an_owed_answer_never_speaks_into_a_room_it_goes_as_quiet_text():
    world = World()
    desk, _ = desk_for(world, now=NIGHT, quiet=True)
    assert desk.reach_out(ev(owed=True, headline="Kael says yes.")) == "sent"
    assert world.spoken == [] and world.texts == [("discord", "Kael says yes.", True)]


def test_a_routine_note_queued_at_night_goes_in_the_morning():
    world = World()
    desk, clock = desk_for(world, now=NIGHT, quiet=lambda t: t.astimezone(ET).hour >= 21 or t.astimezone(ET).hour < 9)
    assert desk.reach_out(ev()) == "queued"
    clock["now"] = datetime(2026, 11, 10, 8, 59, tzinfo=ET)
    assert desk.tick()["sent"] == 0
    clock["now"] = datetime(2026, 11, 10, 9, 1, tzinfo=ET)
    assert desk.tick()["sent"] == 1 and len(world.spoken) == 1


def test_an_owed_answer_in_a_meeting_is_texted_now_where_she_would_have_spoken_it():
    """D66: in his room, in a meeting, the answer he asked for goes to Discord as quiet text now,
    never aloud and never held for the window."""
    world, meeting = World(), {"until": DAY + timedelta(minutes=30)}
    desk, clock = desk_for(world, now=DAY, meeting=meeting)
    assert desk.reach_out(ev(owed=True)) == "sent" and world.spoken == []
    assert len(world.texts) == 1 and world.texts[0][2] is True       # quiet
    assert desk.reach_out(ev(dedupe_key="routine-1")) == "sent" and world.spoken == [] and len(world.texts) == 2


def test_an_owed_answer_in_a_meeting_goes_as_quiet_text_when_she_would_have_texted_anyway():
    world = World(where=Where("discord"))
    desk, _ = desk_for(world, now=DAY, meeting=DAY + timedelta(minutes=30))
    assert desk.reach_out(ev(owed=True)) == "sent" and world.texts[0][2] is True


def test_never_over_a_conversation_in_progress():
    world = World()
    world.busy = True
    desk, clock = desk_for(world, now=DAY)
    assert desk.reach_out(ev()) == "queued"
    world.busy = False
    clock["now"] = DAY + timedelta(minutes=1)
    assert desk.tick()["sent"] == 1


def test_a_failed_delivery_is_never_given_up_unless_it_has_its_own_expiry():
    world = World()
    world.fail = 100
    desk, clock = desk_for(world, now=DAY)
    world.text_dead = True                  # 12/24: a dead speaker alone goes as text at once
    desk.reach_out(ev(owed=True))
    desk.store.enqueue_relay(ev(source="relay", topic="messages", headline='Sam says: "call me"', dedupe_key="relay:s:1"), DAY)
    desk.reach_out(ev(headline="only for tonight", expires_at=DAY + timedelta(hours=4)))
    for _ in range(12):                                                      # six hours without Discord (12/24)
        clock["now"] += timedelta(minutes=31)
        desk.tick()
    rows = desk.store.rows
    assert [rows[n].status for n in (1, 2, 3)] == ["queued", "queued", "dropped"] and rows[2].attempts > 8
    assert rows[3].reason == "expired before its window"
    world.text_dead, world.fail = False, 0
    clock["now"] += timedelta(minutes=31)
    desk.tick()
    assert [rows[n].status for n in (1, 2)] == ["sent", "sent"]


def test_a_dead_speaker_never_holds_a_message_back():
    """12/24: only safety went as text when the speaker failed; the rest was tried on it for hours, then dropped."""
    world = World()
    world.fail = 100
    desk, _ = desk_for(world, now=DAY)
    assert desk.reach_out(ev(headline="Backup's green.")) == "sent"
    assert [t[1] for t in world.texts] == ["Backup's green."] and world.spoken == []


def test_a_spoken_message_he_doesnt_answer_gets_a_text_copy_and_one_he_answers_doesnt():
    world = World()
    desk, clock = desk_for(world, now=DAY)
    desk.reach_out(ev(headline="One"))
    clock["now"] += timedelta(minutes=4)
    assert desk.tick()["copied"] == 0
    clock["now"] += timedelta(minutes=2)
    assert desk.tick()["copied"] == 1
    assert world.texts[-1][1] == f"{MISSED_PREFIX} One"
    assert desk.tick()["copied"] == 0                     # once
    world.replied = True
    desk.reach_out(ev(headline="Two"))
    clock["now"] += timedelta(minutes=6)
    assert desk.tick() == {"sent": 0, "queued": 0, "dropped": 0, "duplicate": 0, "copied": 0, "heard": 1}


def test_the_budget_counts_only_what_she_started_herself():
    world = World(where=Where("discord"))
    desk, _ = desk_for(world, now=DAY)
    for i in range(3):
        assert desk.reach_out(ev(headline=f"note {i}")) == "sent"
    assert desk.reach_out(ev(owed=True, headline="answer")) == "sent"
    assert desk.reach_out(ev(headline="one too many")) == "dropped"
    assert "budget" in desk.store.rows[5].reason


def test_the_same_thing_twice_goes_once():
    world = World(where=Where("discord"))
    desk, _ = desk_for(world, now=DAY)
    assert desk.reach_out(ev(dedupe_key="ticket:1:x", owed=True)) == "sent"
    assert desk.reach_out(ev(dedupe_key="ticket:1:x", owed=True)) == "duplicate"   # heard, not resent


def test_a_reach_out_needs_words_and_a_known_urgency():
    desk, _ = desk_for(World(), now=DAY)
    with pytest.raises(ValueError):
        desk.reach_out(ev(headline="  "))
    with pytest.raises(ValueError):
        desk.reach_out(ev(urgency="whenever"))


# --- his words steer it --------------------------------------------------------------------

def test_he_steers_it_in_words_bounded_and_recorded():
    store = MemoryReachStore()
    tool = build_reach_prefs_tool(store, default_budget=3, clock=lambda: DAY)
    assert "up to 2" in tool.invoke({"action": "less", "his_words": "chill out"})
    for _ in range(10):
        tool.invoke({"action": "less"})
    assert "Already at the least" in tool.invoke({"action": "less"})
    assert store.prefs(3).budget == 0
    assert "won't bring up weather" in tool.invoke({"action": "mute", "topic": "Weather", "his_words": "stop with the weather"})
    assert "already muted" in tool.invoke({"action": "mute", "topic": "weather"})
    assert tool.invoke({"action": "mute", "topic": "storms"}).startswith("NOT DONE")
    assert "Muted: weather" in tool.invoke({"action": "show"})
    assert "again" in tool.invoke({"action": "unmute", "topic": "weather"})
    assert store.changes[0][1:] == ("budget 3 -> 2", "chill out")
    assert tool.invoke({"action": "louder"}).startswith("NOT DONE")


def test_a_desk_change_takes_effect_on_the_very_next_reach_out():
    world = World(where=Where("discord"))
    store = MemoryReachStore(prefs=Prefs(budget=3, muted=["kael"]))
    desk, _ = desk_for(world, now=DAY, store=store)
    assert desk.reach_out(ev(topic="kael")) == "dropped"


# --- the sources route through it ----------------------------------------------------------

class _Secret:
    def __init__(self, v):
        self.v = v

    def get_secret_value(self):
        return self.v


def owner_settings(**kw):
    base = dict(owner_person_id="6e6bcbed-0000-0000-0000-000000000000", database_url=None,
                memories_database_url=None, telegram_bot_token=None, discord_bot_token=_Secret("dc"),
                soul_file_path=__import__("pathlib").Path("/nonexistent/soul.md"))
    base.update(kw)
    return SimpleNamespace(**base)


class RecordingDesk:
    def __init__(self, outcome="queued"):
        self.events, self.outcome = [], outcome

    def reach_out(self, event):
        self.events.append(event)
        return self.outcome


def test_a_ticket_answer_goes_to_the_desk_as_owed_and_is_composed_once():
    calls = []

    class Model:
        def invoke(self, messages):
            calls.append(1)
            return AIMessage(content="Kael says the backup was green.")

    desk = RecordingDesk("queued")
    relay = ticket_relay_for(None, owner_settings(), model=Model(), desk=desk)
    answered = datetime(2026, 11, 9, 19, 0, tzinfo=timezone.utc)
    t = Ticket(id=4, thread_id="person:x", ask="backup?", for_owner=True, status="completed", answer="green",
               answered_at=answered)
    assert relay(t) is True and len(calls) == 1
    e = desk.events[0]
    assert e.owed and e.source == "ticket" and e.headline == "Kael says the backup was green."
    assert e.dedupe_key == f"ticket:4:{answered.isoformat()}"
    assert ticket_relay_for(None, owner_settings(), model=Model(), desk=RecordingDesk("dropped"))(t) is False


def test_the_short_spoken_note_of_an_answer_knows_who_is_speaking():
    """12/25: Kael's answer to her said "it's you, in 3D"; the long line was right, and the short one before "the full
    answer is on Discord", written by a step that was never told who she is, gave Chris "a 3D model of you"."""
    from aerys_v2.kael_line import TICKET_NOTE_PROMPT
    prompts = []

    class Model:
        def invoke(self, messages):
            prompts.append(messages[0].content)
            return AIMessage(content="Kael made a model of me. " * 40 if len(prompts) == 1 else "It's me, in 3D.")

    desk = RecordingDesk("queued")
    t = Ticket(id=45, thread_id="person:x", ask="what is the gift?", for_owner=True, status="completed",
               answer="It's you, in 3D.", asked_on="desk", answered_at=datetime(2026, 11, 9, 19, 0, tzinfo=timezone.utc))
    assert ticket_relay_for(None, owner_settings(), model=Model(), desk=desk)(t) is True
    assert len(prompts) == 2 and prompts[1].endswith(TICKET_NOTE_PROMPT)
    assert "You are Aerys" in TICKET_NOTE_PROMPT and 'say "I", "me" and "my"' in TICKET_NOTE_PROMPT
    assert len(prompts[1]) > len(TICKET_NOTE_PROMPT)            # her own self stands before it


def test_the_still_open_notice_goes_to_the_desk_as_owed():
    desk = RecordingDesk("sent")
    notice = owner_notice_for(None, owner_settings(), desk=desk)
    t = Ticket(id=5, thread_id="person:x", ask="is it raining?", for_owner=True,
               created_at=datetime(2026, 11, 8, 15, 0, tzinfo=timezone.utc),
               waiting_since=datetime(2026, 11, 8, 15, 0, tzinfo=timezone.utc))
    assert notice(t, True) is True
    assert desk.events[0].owed and desk.events[0].source == "ticket_notice" and "T-5" in desk.events[0].headline


def test_the_kael_note_turn_goes_through_the_desk():
    desk = RecordingDesk("sent")

    class Graph:
        def update_state(self, *a, **k):
            pass

    note = kael_note_for(Graph(), owner_settings(), proactive_model=SimpleNamespace(invoke=lambda m: AIMessage(content="News!")),
                         proactive_lookup_chat_id=lambda s: "id", proactive_lookup_surface=lambda s: ("discord", None),
                         proactive_sync=True, desk=desk)
    note("person:6e6bcbed-0000-0000-0000-000000000000", "family news", True)
    assert [(e.source, e.topic, e.headline, e.owed) for e in desk.events] == [("kael_note", "kael", "News!", False)]


def test_no_database_or_owner_means_no_desk_and_rooms_parse():
    assert reach_desk_for(owner_settings(), None) is None
    assert parse_room_devices(" Office=dev1 , bedroom=dev2,,=x,kitchen=") == {"office": "dev1", "bedroom": "dev2"}


# --- Codex review 11/08 -------------------------------------------------------------------

def test_a_slow_delivery_that_crosses_nine_pm_doesnt_let_the_next_one_speak():
    spoken = []
    clock = {"now": datetime(2026, 11, 9, 20, 59, 59, tzinfo=ET)}

    def speak(text, device):
        spoken.append(clock["now"])
        clock["now"] += timedelta(seconds=2)           # this delivery runs past 21:00

    store = MemoryReachStore()
    desk = ReachDesk(store, Deliverer(locate=lambda: Where("room", "dev"), speak=speak,
                                      text=lambda *a: None),
                     quiet=lambda t: t.astimezone(ET).hour >= 21, clock=lambda: clock["now"])
    for i in range(2):
        store.add(ev(headline=f"q{i}"), clock["now"], status="queued", reason="", not_before=None)
    desk.tick()
    assert len(spoken) == 1 and store.rows[2].status == "queued"    # the second waits for morning


def test_a_delivery_whose_record_fails_is_never_delivered_twice():
    class FlakyMark(MemoryReachStore):
        fail = True

        def mark(self, *args, **kw):
            if self.fail:
                self.fail = False
                raise ConnectionError("synthetic commit failure")
            return super().mark(*args, **kw)

    texts = []
    store = FlakyMark()
    desk = ReachDesk(store, Deliverer(locate=lambda: Where("discord"), speak=lambda *a: None,
                                      text=lambda *a: texts.append(a)), clock=lambda: DAY)
    assert desk.reach_out(ev()) == "sent"              # delivered; the record failed quietly
    desk.tick()
    assert len(texts) == 1 and store.rows[1].status == "sent" and desk.unrecorded == {}


def test_a_ticket_relay_retried_after_the_desk_has_it_counts_as_heard():
    world = World(where=Where("discord"))
    desk, _ = desk_for(world, now=DAY)
    e = ev(owed=True, dedupe_key="ticket:9:x")
    assert desk.reach_out(e) == "sent"
    assert desk.reach_out(e) == "duplicate"
    relay = ticket_relay_for(None, owner_settings(), model=SimpleNamespace(invoke=lambda m: AIMessage(content="hi")),
                             desk=RecordingDesk("duplicate"))
    t = Ticket(id=9, thread_id="person:x", ask="?", for_owner=True, status="completed", answer="y",
               answered_at=DAY)
    assert relay(t) is True


def test_the_night_beginning_during_a_slow_lookup_stops_the_speech():
    clock = {"now": datetime(2026, 11, 9, 20, 59, 59, tzinfo=ET)}
    spoken = []

    def locate():
        clock["now"] += timedelta(seconds=2)            # a slow lookup crosses 21:00
        return Where("room", "dev")

    store = MemoryReachStore()
    desk = ReachDesk(store, Deliverer(locate=locate, speak=lambda t, d: spoken.append(t), text=lambda *a: None),
                     quiet=lambda t: t.astimezone(ET).hour >= 21, clock=lambda: clock["now"])
    assert desk.reach_out(ev()) == "queued" and spoken == []
    assert store.rows[1].not_before.astimezone(ET).hour == 9            # waits for the morning


def test_a_failed_detail_text_never_repeats_the_speech_and_the_detail_still_arrives():
    spoken, texts = [], []
    fail = {"n": 1}

    def text(surface, body, silent):
        if fail["n"]:
            fail["n"] -= 1
            raise ConnectionError("discord down")
        texts.append(body)

    clock = {"now": DAY}
    store = MemoryReachStore()
    desk = ReachDesk(store, Deliverer(locate=lambda: Where("room", "dev"), speak=lambda t, d: spoken.append(t), text=text),
                     replied_since=lambda when: True, clock=lambda: clock["now"])
    assert desk.reach_out(ev(owed=True, headline="Head.", detail="The details.")) == "sent"
    clock["now"] += timedelta(minutes=6)
    desk.tick()
    desk.tick()
    assert spoken == ["Head."] and texts == ["The details."]


def test_a_follow_through_copy_whose_record_fails_is_sent_once():
    class FlakyCopyMark(MemoryReachStore):
        fail = True

        def mark(self, rid, now, **fields):
            if "dm_at" in fields and self.fail:
                self.fail = False
                raise ConnectionError("synthetic")
            return super().mark(rid, now, **fields)

    texts, clock = [], {"now": DAY}
    store = FlakyCopyMark()
    desk = ReachDesk(store, Deliverer(locate=lambda: Where("room", "dev"), speak=lambda *a: None,
                                      text=lambda s, b, q: texts.append(b)),
                     replied_since=lambda when: False, clock=lambda: clock["now"])
    desk.reach_out(ev(headline="Hi."))
    clock["now"] += timedelta(minutes=6)
    desk.tick()
    desk.tick()
    desk.tick()
    assert texts == [f"{MISSED_PREFIX} Hi."] and store.rows[1].dm_at is not None


@pytest.mark.parametrize("seen, copies", [(True, []), (False, ["In case you missed what I said: Delta 2130 landed."])])
def test_a_line_that_reached_him_another_way_gets_no_copy(seen, copies):
    # 11/15 20:25 "this follow up message is also silly": her Discord note had already reached him.
    texts, clock, asked = [], {"now": DAY}, []
    desk = ReachDesk(MemoryReachStore(), Deliverer(locate=lambda: Where("room", "dev"), speak=lambda *a: None,
                                                   text=lambda s, b, q: texts.append(b)),
                     replied_since=lambda when: False, seen_otherwise=lambda row: asked.append(row.source) or seen,
                     clock=lambda: clock["now"])
    desk.reach_out(ev(source="wakeup", headline="Delta 2130 landed."))
    clock["now"] += timedelta(minutes=6)
    desk.tick()
    desk.tick()
    assert texts == copies and asked and set(asked) == {"wakeup"}
    assert desk.store.rows[1].acked_at is not None if seen else desk.store.rows[1].dm_at is not None


def test_a_failed_seen_check_sends_no_copy_this_pass():
    texts, clock = [], {"now": DAY}
    def boom(row):
        raise ConnectionError("db down")
    desk = ReachDesk(MemoryReachStore(), Deliverer(locate=lambda: Where("room", "dev"), speak=lambda *a: None,
                                                   text=lambda s, b, q: texts.append(b)),
                     replied_since=lambda when: False, seen_otherwise=boom, clock=lambda: clock["now"])
    desk.reach_out(ev(source="wakeup", headline="Hi."))
    clock["now"] += timedelta(minutes=6)
    desk.tick()
    assert texts == [] and desk.store.rows[1].dm_at is None


def test_only_a_wake_up_line_asks_the_database():
    from aerys_v2.kael_line import owner_saw_otherwise
    for source, key in (("kael_note", "wake:7:3"), ("wakeup", "wake:7:lost:3"), ("wakeup", None)):
        row = SimpleNamespace(source=source, dedupe_key=key, created_at=DAY, spoken_at=DAY)
        assert owner_saw_otherwise(SimpleNamespace(database_url="postgresql://nowhere.invalid/x"), row) is False


def test_the_check_is_about_that_run_not_about_that_time(monkeypatch):
    """12/24: any message of hers in those twenty minutes counted, so a line said to an empty room lost its copy."""
    import psycopg

    from aerys_v2.kael_line import WAKE_RUN_SPAN, owner_saw_otherwise

    asked = []

    class Conn:
        read_only = False

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, args):
            asked.append((sql, args))
            return SimpleNamespace(fetchone=lambda: None)

    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: Conn())
    row = SimpleNamespace(source="wakeup", dedupe_key="wake:7:3", created_at=DAY, spoken_at=DAY + timedelta(hours=1))
    s = SimpleNamespace(database_url="postgresql://x/y", owner_person_id="him")
    assert owner_saw_otherwise(s, row, owner_discord=lambda: 42) is False
    (texted, t), (tapped, c) = asked
    assert t == ("him", DAY - WAKE_RUN_SPAN, DAY, 7, "3") and "run_log" in texted and "send_message" in texted
    assert c == ("42", "wake:7", DAY - WAKE_RUN_SPAN, DAY) and "g.thread_id" in tapped


def test_a_safety_warning_speaks_through_the_night_without_looping():
    spoken = []
    store = MemoryReachStore()
    desk = ReachDesk(store, Deliverer(locate=lambda: Where("room", "dev"), speak=lambda t, d: spoken.append(t),
                                      text=lambda *a: None),
                     quiet=lambda t: True, meeting_hold=lambda: DAY, clock=lambda: NIGHT,
                     safety_voice_at_night=True)
    assert desk.reach_out(ev(urgency="safety", headline="Tornado warning for Exampleville.")) == "sent"
    assert spoken == ["Tornado warning for Exampleville."]


def test_a_detail_that_keeps_failing_is_still_tried_after_an_hour():
    texts, clock, down = [], {"now": DAY}, {"on": True}

    def text(surface, body, silent):
        if down["on"]:
            raise ConnectionError("discord down")
        texts.append(body)

    store = MemoryReachStore()
    desk = ReachDesk(store, Deliverer(locate=lambda: Where("room", "dev"), speak=lambda *a: None, text=text),
                     replied_since=lambda when: True, clock=lambda: clock["now"])
    desk.reach_out(ev(owed=True, headline="Head.", detail="Details."))
    clock["now"] += timedelta(hours=2)
    desk.tick()
    down["on"] = False
    clock["now"] += timedelta(hours=1)
    desk.tick()
    assert texts == ["Details."]


# --- the nap hold (the owner picked it 11/08: "2 works") -----------------------------------

def test_a_nap_holds_her_like_a_meeting_and_ends_when_he_talks_to_her():
    world = World()                                         # he's settled in the bedroom: a room with a speaker
    store = MemoryReachStore()
    tool = build_reach_prefs_tool(store, clock=lambda: DAY)
    assert "Holding" in tool.invoke({"action": "nap", "his_words": "gonna take a nap"})
    replied = {"v": False}
    clock = {"now": DAY + timedelta(minutes=5)}
    desk = ReachDesk(store, world.deliverer(), replied_since=lambda when: replied["v"] and when >= DAY,
                     clock=lambda: clock["now"])
    assert desk.reach_out(ev(headline="news")) == "queued" and world.spoken == []
    assert "nap" in store.rows[1].reason
    assert desk.reach_out(ev(urgency="timely", headline="the oven timer")) == "sent"
    assert world.texts[-1] == ("discord", "the oven timer", True)        # silent text, never spoken
    replied["v"] = True                                                  # he's up and talking to her
    clock["now"] += timedelta(minutes=3)
    desk.tick()
    assert world.spoken == [("news", "dev-office")]                      # well before the hour


def test_a_nap_ends_on_its_own_after_the_hour():
    world, store = World(), MemoryReachStore()
    build_reach_prefs_tool(store, clock=lambda: DAY).invoke({"action": "nap"})
    clock = {"now": DAY + timedelta(minutes=10)}
    desk = ReachDesk(store, world.deliverer(), replied_since=lambda when: False, clock=lambda: clock["now"])
    assert desk.reach_out(ev()) == "queued"
    clock["now"] = DAY + timedelta(minutes=61)
    assert desk.tick()["sent"] == 1


def test_the_nap_asks_for_turns_that_started_after_it_began():
    world, store = World(), MemoryReachStore()
    build_reach_prefs_tool(store, clock=lambda: DAY).invoke({"action": "nap"})
    asked = []
    desk = ReachDesk(store, world.deliverer(), replied_since=lambda when: asked.append(when) or False,
                     clock=lambda: DAY + timedelta(minutes=3))
    assert desk.reach_out(ev()) == "queued"
    assert asked and all(DAY < w <= DAY + timedelta(seconds=10) for w in asked)   # skew grace only


def test_a_safety_warning_still_speaks_during_a_nap():
    world, store = World(), MemoryReachStore()
    build_reach_prefs_tool(store, clock=lambda: DAY).invoke({"action": "nap"})
    desk = ReachDesk(store, world.deliverer(), replied_since=lambda when: False, clock=lambda: DAY + timedelta(minutes=5))
    assert desk.reach_out(ev(urgency="safety", headline="Tornado warning.")) == "sent"
    assert world.spoken == [("Tornado warning.", "dev-office")]


def test_awake_clears_it_and_the_length_is_his():
    store = MemoryReachStore()
    tool = build_reach_prefs_tool(store, clock=lambda: DAY)
    assert "300 minutes" in tool.invoke({"action": "nap", "minutes": 300})    # "five hours" (12/24: it became three)
    assert store.prefs(3).hold_until == DAY + timedelta(hours=5)
    assert "off" in tool.invoke({"action": "awake", "his_words": "I'm up"})
    assert store.prefs(3).hold_until is None
    assert "no nap hold" in tool.invoke({"action": "awake"})
    tool.invoke({"action": "nap", "minutes": 30})
    tool.invoke({"action": "less"})                                      # other changes keep the hold
    assert store.prefs(3).hold_until == DAY + timedelta(minutes=30)


def test_a_speaker_call_that_outlives_its_timeout_is_said_once_and_texted(monkeypatch):
    # 11/15 10:10: HA's announce answers only once she's done talking; the call timed out mid-brief,
    # the desk counted it failed, and the brief was said three times. Through the REAL speak leg
    # (kael_line's wrapper around the follow-up router) with a real httpx.ReadTimeout.
    import httpx

    from aerys_v2.config import Settings

    settings = Settings(_env_file=None, anthropic_api_key="x", ha_token="t", ha_base_url="http://ha.example",
                        ha_satellite_map="dev=assist_satellite.example", discord_bot_token="dc",
                        owner_person_id="00000000-0000-0000-0000-000000000001",
                        database_url="postgresql://u:p@localhost:1/aerys_v2")
    speak = reach_desk_for(settings, None).deliverer.speak
    announced = []

    def post(url, **kw):
        if url.endswith("/announce"):
            announced.append(kw["json"]["message"])
        raise httpx.ReadTimeout("still talking", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(200, json={"state": "idle"},
                                                                      request=httpx.Request("GET", "http://x")))
    texts, clock = [], {"now": DAY}
    store = MemoryReachStore()
    desk = ReachDesk(store, Deliverer(locate=lambda: Where("room", "dev", "office"), speak=speak,
                                      text=lambda *a: texts.append(a)), clock=lambda: clock["now"])
    store.add(ev(headline="Morning. Here is a long brief."), DAY, status="queued", reason="", not_before=None)
    for minutes in (0, 1, 3, 8, 18, 48):                   # past every retry the old path would have made
        clock["now"] = DAY + timedelta(minutes=minutes)
        desk.tick()
    assert announced == ["Morning. Here is a long brief."]  # said once, never again
    assert store.rows[1].status == "sent" and store.rows[1].spoken_at is not None
    assert len(texts) == 1 and "Here is a long brief." in texts[0][1]   # the text copy, not instead of


# --- Codex review of D66 (11/18): a nap keeps its rule under a longer meeting; a room-pinned item texts ---

@pytest.mark.parametrize("nap_min,meeting_min", [(20, 60), (60, 20)])
def test_a_nap_keeps_its_own_rule_whichever_hold_ends_later(nap_min, meeting_min):
    world = World()
    desk, _ = desk_for(world, now=DAY, meeting=DAY + timedelta(minutes=meeting_min))
    desk.store._prefs = Prefs(hold_until=DAY + timedelta(minutes=nap_min))
    assert desk.reach_out(ev()) == "queued" and world.texts == [] and world.spoken == []


def test_in_a_meeting_an_item_pinned_to_another_room_is_texted_now():
    world = World()                                                     # he's in the office
    desk, _ = desk_for(world, now=DAY, meeting=DAY + timedelta(minutes=30))
    assert desk.reach_out(ev(room="bedroom", owed=True)) == "sent"
    assert world.spoken == [] and len(world.texts) == 1 and world.texts[0][2] is True


# --- #325 (Chris 12/15 19:51): a safety warning is said on every working speaker, and a muted one buzzes his phone ---

def _house_rig(*, where=None, busy=(), fail=(), muted=(), house=("office", "bedroom", "kitchen"), night=False):
    from types import SimpleNamespace as NS

    from aerys_v2.reach import AmbiguousDelivery, Deliverer, Where
    log = NS(spoken=[], texts=[], notified=[], tried=[])

    def speak(text, device):
        log.tried.append(device)
        if device in fail:
            raise (AmbiguousDelivery("slow") if fail[device] == "slow" else RuntimeError("unavailable"))
        log.spoken.append(device)

    d = Deliverer(locate=lambda: where or Where("room", "office", "office"), speak=speak,
                  text=lambda surface, body, silent: log.texts.append((surface, body)),
                  busy=lambda device: device in busy, notify=lambda headline, body: log.notified.append(headline))
    d.house = lambda: list(house)
    d.muted = lambda device: device in muted
    d.safety_voice = lambda row: not night
    real = d.deliver

    def deliver_and_wait(row, decision):         # the rest of the house is told on a thread: wait for it
        out = real(row, decision)
        for t in list(d._house_threads):
            t.join(5)
        return out
    d.deliver = deliver_and_wait
    row = NS(id=1, headline="Tornado warning for the county. Take cover now.", detail="", text_only=False, text_to=None, room=None)
    return d, row, log


def _safety():
    from aerys_v2.reach import Decision
    return Decision("send", breaks_through=True)


def test_325_a_safety_warning_is_said_in_his_room_and_on_every_other_speaker_once():
    d, row, log = _house_rig()
    out = d.deliver(row, _safety())
    assert out.status == "sent" and log.spoken == ["office", "bedroom", "kitchen"] and log.notified == []


def test_325_anything_that_is_not_safety_stays_in_the_one_room():
    from aerys_v2.reach import Decision
    d, row, log = _house_rig()
    assert d.deliver(row, Decision("send")).status == "sent" and log.spoken == ["office"]


def test_325_a_busy_or_broken_speaker_elsewhere_stops_nothing_and_a_slow_one_is_never_repeated():
    d, row, log = _house_rig(busy={"bedroom"}, fail={"kitchen": "down"}, house=("office", "kitchen", "bedroom", "den"))
    assert d.deliver(row, _safety()).status == "sent"
    assert log.spoken == ["office", "den"] and log.tried == ["office", "kitchen", "den"]     # the broken one stops nothing
    d, row, log = _house_rig(fail={"kitchen": "slow"})
    assert d.deliver(row, _safety()).status == "sent" and log.spoken == ["office", "bedroom"]


def test_325_his_own_room_mid_conversation_gets_the_text_and_the_other_rooms_still_hear_it():
    d, row, log = _house_rig(busy={"office"})
    out = d.deliver(row, _safety())
    assert out.status == "sent" and log.spoken == ["bedroom", "kitchen"] and len(log.texts) == 1


def test_325_the_night_rule_is_untouched_no_voice_anywhere():
    d, row, log = _house_rig(night=True)
    out = d.deliver(row, _safety())
    assert out.status == "sent" and log.spoken == [] and len(log.texts) == 1


def test_325_when_he_is_away_the_house_still_hears_it_and_he_is_notified():
    from aerys_v2.reach import Where
    d, row, log = _house_rig(where=Where("notify"))
    out = d.deliver(row, _safety())
    assert out.status == "sent" and log.spoken == ["office", "bedroom", "kitchen"] and log.notified == [row.headline]
    d, row, log = _house_rig(where=Where("notify"), night=True)
    d.deliver(row, _safety())
    assert log.spoken == []                                    # at night nothing is said, away or home


def test_325_a_muted_speaker_in_his_room_also_buzzes_his_phone_at_once():
    d, row, log = _house_rig(muted={"office"})
    assert d.deliver(row, _safety()).status == "sent"
    assert log.spoken == ["office", "bedroom", "kitchen"] and log.notified == [row.headline]
    d, row, log = _house_rig(muted={"bedroom"})                # another room's speaker being down is not his
    d.deliver(row, _safety())
    assert log.notified == []


def test_325_with_no_house_list_it_is_exactly_as_before():
    d, row, log = _house_rig(house=())
    assert d.deliver(row, _safety()).status == "sent" and log.spoken == ["office"]


def test_325_a_speaker_is_silent_only_when_its_player_says_muted_or_zero():
    from types import SimpleNamespace as NS

    from aerys_v2.kael_line import speaker_is_silent

    class Secret:
        def get_secret_value(self): return "t"
    settings = NS(ha_music_players="dev-a=media_player.room_a,dev-b=media_player.room_b", ha_token=Secret(),
                  ha_base_url="http://ha.test")

    def answering(attrs, code=200):
        return lambda url, headers, timeout: NS(status_code=code, json=lambda: {"attributes": attrs})

    assert speaker_is_silent(settings, "dev-a", get=answering({"volume_level": 0.0})) is True
    assert speaker_is_silent(settings, "dev-a", get=answering({"volume_level": 0.4, "is_volume_muted": True})) is True
    assert speaker_is_silent(settings, "dev-a", get=answering({"volume_level": 0.4})) is False
    assert speaker_is_silent(settings, "dev-a", get=answering({})) is False                   # not known: no guess
    assert speaker_is_silent(settings, "dev-a", get=answering({"volume_level": 0.0}, code=503)) is False
    assert speaker_is_silent(settings, "dev-unlisted", get=answering({"volume_level": 0.0})) is False

    def down(url, headers, timeout):
        raise RuntimeError("ha down")
    assert speaker_is_silent(settings, "dev-a", get=down) is False


def test_325_the_setting_is_on_by_his_word_and_the_night_rule_is_unchanged():
    from aerys_v2.config import Settings
    assert Settings.model_fields["reach_safety_house_wide"].default is True
    assert Settings.model_fields["reach_safety_voice_at_night"].default is False


def test_325_review1_his_own_delivery_is_whole_before_any_other_speaker_is_tried():
    import threading
    from types import SimpleNamespace as NS

    from aerys_v2.reach import Decision, Deliverer, Where
    order, gate = [], threading.Event()

    def speak(text, device):
        if device != "office":
            gate.wait(5)                          # another room's speaker is slow (the speech itself)
        order.append("speak:" + device)

    d = Deliverer(locate=lambda: Where("room", "office", "office"), speak=speak,
                  text=lambda surface, body, silent: order.append("text"), notify=lambda h, b: order.append("notify"))
    d.house = lambda: ["office", "bedroom"]
    row = NS(id=7, headline="Tornado warning.", detail="Details.", text_only=False, text_to=None, room=None)
    out = d.deliver(row, Decision("send", breaks_through=True))
    assert out.status == "sent" and order == ["speak:office", "text"]      # he has everything; the bedroom is still waiting
    gate.set()
    for t in list(d._house_threads):
        t.join(5)
    assert order == ["speak:office", "text", "speak:bedroom"]


def test_325_review1_a_retry_of_the_same_message_never_speaks_the_house_again():
    d, row, log = _house_rig()
    d.deliver(row, _safety()); d.deliver(row, _safety())
    assert log.spoken.count("bedroom") == 1 and log.spoken.count("kitchen") == 1


def test_325_review1_the_night_beginning_between_two_speakers_stops_the_rest():
    d, row, log = _house_rig()
    calls = {"n": 0}

    def voice(row):
        calls["n"] += 1
        return calls["n"] <= 2                    # allowed for his own room and the first other one, then night
    d.safety_voice = voice
    d.deliver(row, _safety())
    assert log.spoken == ["office", "bedroom"]


def test_325_review1_a_safety_text_to_him_still_reaches_the_house_and_an_off_network_speaker_is_not_muted():
    from types import SimpleNamespace as NS

    from aerys_v2.kael_line import speaker_is_silent
    from aerys_v2.reach import Where
    d, row, log = _house_rig(where=Where("discord"))                 # he can only be texted right now
    assert d.deliver(row, _safety()).status == "sent" and log.spoken == ["office", "bedroom", "kitchen"]

    class Secret:
        def get_secret_value(self): return "t"
    settings = NS(ha_music_players="dev-a=media_player.room_a", ha_token=Secret(), ha_base_url="http://ha.test")
    off = lambda url, headers, timeout: NS(status_code=200, json=lambda: {"state": "unavailable", "attributes": {"volume_level": 0.0}})
    assert speaker_is_silent(settings, "dev-a", get=off) is False


def test_325_review2_two_warnings_at_once_take_turns_on_the_other_speakers_and_neither_is_dropped():
    import threading
    import time
    from types import SimpleNamespace as NS

    from aerys_v2.reach import Decision, Deliverer, Where
    speaking, overlap, said = set(), [], []
    guard = threading.Lock()

    def speak(text, device):
        with guard:
            if device in speaking:
                overlap.append(device)
            speaking.add(device)
        time.sleep(0.05)                           # the speech itself
        with guard:
            speaking.discard(device); said.append((text, device))

    d = Deliverer(locate=lambda: Where("discord"), speak=speak, text=lambda *a: None,
                  busy=lambda device: device in speaking)         # "busy" is true while she herself is speaking there
    d.house = lambda: ["bedroom", "kitchen"]
    one = NS(id=1, headline="Severe thunderstorm warning.", detail="", text_only=False, text_to=None, room=None)
    two = NS(id=2, headline="Tornado warning.", detail="", text_only=False, text_to=None, room=None)
    d.deliver(one, Decision("send", breaks_through=True)); d.deliver(two, Decision("send", breaks_through=True))
    for t in list(d._house_threads):
        t.join(5)
    assert overlap == []
    assert sorted(said) == sorted([(m.headline, r) for m in (one, two) for r in ("bedroom", "kitchen")])


def test_325_review2_the_muted_buzz_goes_beside_his_speech_not_after_it_and_a_house_nobody_heard_may_be_retried():
    import threading
    from types import SimpleNamespace as NS

    from aerys_v2.reach import Decision, Deliverer, Where
    buzzed = threading.Event()

    def speak(text, device):
        if device == "office":
            assert buzzed.wait(5), "the buzz did not come while she was still speaking"
        else:
            raise RuntimeError("down")

    d = Deliverer(locate=lambda: Where("room", "office", "office"), speak=speak, text=lambda *a: None,
                  notify=lambda h, b: buzzed.set())
    d.house = lambda: ["office", "bedroom"]
    d.muted = lambda device: device == "office"
    row = NS(id=3, headline="Tornado warning.", detail="", text_only=False, text_to=None, room=None)
    assert d.deliver(row, Decision("send", breaks_through=True)).status == "sent" and buzzed.is_set()
    for t in list(d._house_threads):
        t.join(5)
    assert 3 not in d._house_said                  # the bedroom never heard it: a retry may try the house again



# --- #355 (12/26, an outside check): the second half of a long text came only when he asked for it ----------------------


class Parts:
    """Discord as kael_line sees it: a long text goes in parts, and some don't go."""

    def __init__(self, world, fail=()):
        self.world, self.fail, self.got = world, list(fail), []

    def __call__(self, surface, body, silent):
        from aerys_v2.channels.splitter import split_message
        from aerys_v2.kael_line import _send_parts

        def post(part):
            if self.fail and self.fail.pop(0):
                raise ConnectionError("discord down")
            self.got.append((surface, part))
        _send_parts(split_message(body, 1990), post, sleep=lambda s: None, whole=body)


def long_text(n=5000):
    lines = [f"- word{i} is the word of line {i}." for i in range(n // 32)]
    return "It begins.\n\n" + "\n".join(lines[:70]) + "\n\n" + "\n".join(lines[70:]) + "\nThe last word is heron."


def test_the_rest_of_a_long_text_comes_by_itself_and_the_start_never_twice():
    world = World()
    desk, clock = desk_for(world, now=DAY)
    said = []
    desk.said = lambda row, text: said.append(text)
    parts = Parts(world, fail=[False, True])                     # the first part goes, the second doesn't
    desk.deliverer._text = parts
    body = long_text()
    assert desk.reach_out(ev(headline=body, owed=True, text_only=True, text_to="telegram")) == "sent"
    assert len(parts.got) == 1 and "heron" not in parts.got[0][1]
    (rest,) = [r for r in desk.store.rows.values() if r.source == "rest"]
    assert rest.status == "queued" and rest.owed and rest.text_only and rest.text_to == "telegram" and rest.dedupe_key == "rest:1"
    assert desk.tick()["sent"] == 0                              # not in the same second
    clock["now"] = DAY + timedelta(minutes=2)
    assert desk.tick()["sent"] == 1
    whole = "\n".join(p for _, p in parts.got)
    assert whole.count("It begins.") == 1 and whole.rstrip().endswith("The last word is heron.")
    assert all(whole.split().count(f"word{i}") == 1 for i in range(156))
    assert [x for x in whole.splitlines() if x.startswith("- ")] == [x for x in body.splitlines() if x.startswith("- ")]
    assert "(The rest of my message from " in parts.got[1][1] and {s for s, _ in parts.got} == {"telegram"}
    assert said == [body]                                        # her thread took it whole, once


def test_the_rest_survives_a_restart_of_hers():
    world = World()
    desk, clock = desk_for(world, now=DAY)
    first = Parts(world, fail=[False, True])
    desk.deliverer._text = first
    desk.reach_out(ev(headline=long_text(), owed=True, text_only=True))
    again, later = desk_for(world, now=DAY + timedelta(minutes=10), store=desk.store)     # a new desk, the same record
    second = Parts(world)
    again.deliverer._text = second
    assert again.tick()["sent"] == 1
    whole = "\n".join(p for _, p in first.got + second.got)
    assert "It begins." not in "".join(p for _, p in second.got) and all(whole.split().count(f"word{i}") == 1 for i in range(156))


def test_the_rest_is_tried_until_it_lands_even_in_pieces():
    world = World()
    desk, clock = desk_for(world, now=DAY)
    parts = Parts(world, fail=[False, True, True, False, True, False, False])
    desk.deliverer._text = parts
    desk.reach_out(ev(headline=long_text(7000), owed=True, text_only=True))
    for _ in range(40):
        clock["now"] += timedelta(minutes=30)
        desk.tick()
    whole = "\n".join(p for _, p in parts.got)
    assert all(whole.split().count(f"word{i}") == 1 for i in range(218)) and "heron." in whole
    assert all(r.status == "sent" for r in desk.store.rows.values())


def test_the_rest_goes_even_when_her_number_for_the_day_is_used_and_he_muted_the_topic():
    world = World()
    desk, clock = desk_for(world, now=DAY)
    parts = Parts(world, fail=[False, True])
    desk.deliverer._text = parts
    desk.reach_out(ev(headline=long_text(), topic="weather", text_only=True))
    desk.store.set_prefs(Prefs(budget=0, muted=["weather"]), DAY, "less", "less")
    clock["now"] = DAY + timedelta(minutes=2)
    desk.tick()
    assert "heron." in parts.got[-1][1]                          # he has the start of it: the end is no new message


def test_with_the_database_away_the_rest_waits_with_the_record_and_still_comes():
    """Codex 12/26: the rest and "the start went" were two writes; a crash between them sent the beginning twice."""
    world = World()
    desk, clock = desk_for(world, now=DAY)
    parts = Parts(world, fail=[False, True])
    desk.deliverer._text = parts
    settle, away = desk.store.settle, [True]

    def flaky(rid, now, **kw):
        if away[0]:
            raise OSError("the database is away")
        return settle(rid, now, **kw)
    desk.store.settle = flaky
    assert desk.reach_out(ev(headline=long_text(), owed=True, text_only=True)) == "sent"
    assert [r.status for r in desk.store.rows.values()] == ["queued"]                                  # neither is written yet
    clock["now"] = DAY + timedelta(minutes=5)
    desk.tick()
    assert len(parts.got) == 1                                   # the start isn't said again meanwhile
    away[0] = False
    for _ in range(2):
        clock["now"] += timedelta(minutes=5)
        desk.tick()
    whole = "\n".join(p for _, p in parts.got)
    assert whole.count("It begins.") == 1 and all(whole.split().count(f"word{i}") == 1 for i in range(156)) and "heron." in whole
    assert {r.status for r in desk.store.rows.values()} == {"sent"} and len(desk.store.rows) == 2


def test_a_record_written_twice_queues_the_rest_once():
    world = World()
    desk, _ = desk_for(world, now=DAY)
    parts = Parts(world, fail=[False, True])
    desk.deliverer._text = parts
    settle = desk.store.settle

    def answer_lost(rid, now, **kw):
        settle(rid, now, **kw)
        raise OSError("committed, but the answer never came")
    desk.store.settle = answer_lost
    desk.reach_out(ev(headline=long_text(), owed=True, text_only=True))
    desk.store.settle = settle
    desk.tick()
    assert [r.source for r in desk.store.rows.values()].count("rest") == 1


def test_postgres_writes_the_rest_and_the_record_in_one_transaction(monkeypatch):
    from contextlib import contextmanager

    from aerys_v2.reach import PostgresReachStore, ReachEvent
    for there in (False, True):
        ran, opened = [], []

        class Conn:
            def execute(self, sql, params=()):
                ran.append(" ".join(sql.split())[:40])
                row = ((1,) if there else None) if sql.startswith("SELECT 1") else tuple([7] + [None] * 24)
                return type("C", (), {"fetchone": lambda _: row})()

        @contextmanager
        def connect(self):
            opened.append(1)
            yield Conn()
        monkeypatch.setattr(PostgresReachStore, "_connect", connect)
        PostgresReachStore("unused").settle(7, DAY, status="sent", rest=(ReachEvent(
            source="rest", topic="t", headline="B", dedupe_key="rest:7"), "the rest", DAY))
        assert len(opened) == 1, "one connection, one transaction"
        assert [r.split()[0] for r in ran] == (["SELECT", "UPDATE"] if there else ["SELECT", "INSERT", "UPDATE"])


def test_nobody_but_the_desk_gets_the_rest_handed_back():
    from aerys_v2.kael_line import REST_DIDNT_SEND, _send_parts

    sent = []

    def post(part):
        if part == "B":
            raise ConnectionError("down")
        sent.append(part)
    _send_parts(["A", "B", "C"], post, sleep=lambda s: None)
    assert sent == ["A", REST_DIDNT_SEND]
    with pytest.raises(PartlySent) as e:
        _send_parts(["A", "B", "C"], post, sleep=lambda s: None, whole="A\n\nB\n\nC")
    assert e.value.rest == "B\n\nC"


def test_a_long_glance_of_hers_that_breaks_off_comes_whole_counts_once_and_makes_no_noise_at_night():
    """#355 and #356 meet here (the lifeboat's question, 12/26 16:28)."""
    from aerys_v2.looks_around import SOURCE, TOPIC

    world = World()
    desk, clock = desk_for(world, now=DAY)
    parts = Parts(world, fail=[False, True])
    silent, send = [], parts

    def text(surface, body, quiet):
        silent.append(quiet)
        send(surface, body, quiet)
    desk.deliverer._text = text
    before = desk.store.sent_since(DAY - timedelta(hours=1))
    assert desk.reach_out(ev(source=SOURCE, topic=TOPIC, headline=long_text(), text_only=True, dedupe_key="glance:1")) == "sent"
    desk.quiet = lambda t: True                                  # night has come before the rest goes
    clock["now"] = DAY + timedelta(hours=8)
    assert desk.tick()["sent"] == 1
    whole = "\n".join(p for _, p in parts.got)
    assert whole.count("It begins.") == 1 and all(whole.split().count(f"word{i}") == 1 for i in range(156)) and "heron." in whole
    assert silent == [False, True] and world.spoken == []
    assert desk.store.sent_since(DAY - timedelta(hours=1)) == before + 1       # her number for the day: one message
