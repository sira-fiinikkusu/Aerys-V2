"""#322 (the owner, 12/13: "told Aerys yes she can"): a check of hers says how hard its result reaches him.
TELL (or END) may carry one of the desk's own levels; it is passed to the desk as written and the desk's
rules decide the rest. Nothing is added on top: no extra limit, no rule about what she read first."""

from __future__ import annotations

from datetime import timedelta

import pytest

from aerys_v2.wakeups import CONTRACT, TurnResult, build_wake_me_tool, parse_answer, MemoryWakeupStore
from test_wakeups import NOW, Life


@pytest.mark.parametrize("reply,kind,text,urgency", [
    ("TELL: It landed.", "tell", "It landed.", "routine"),
    ("TELL ROUTINE: It landed.", "tell", "It landed.", "routine"),
    ("TELL TIMELY: Boarding moved up.", "tell", "Boarding moved up.", "timely"),
    ("TELL SAFETY: A tornado warning covers the house.", "tell", "A tornado warning covers the house.", "safety"),
    ("Checked the radar.\n**TELL SAFETY:** Take cover now.", "tell", "Take cover now.", "safety"),
    ("TELL (safety): Take cover now.", "tell", "Take cover now.", "safety"),
    ("TELL [Safety]: Take cover now.", "tell", "Take cover now.", "safety"),
    ("TELL safety: Take cover now.", "tell", "Take cover now.", "safety"),
    ("TELL SAFETY: Take cover.\nThe warning runs to 9:15.", "tell", "Take cover.\nThe warning runs to 9:15.", "safety"),
    # A word that is not a level is not dropped and is not a failed run: told as routine, her word kept.
    ("TELL URGENT: A storm is close.", "tell", "URGENT: A storm is close.", "routine"),
    # The level is read only between the word and its colon: after the colon it is her sentence.
    ("TELL: Safety: the recall covers his car seat.", "tell", "Safety: the recall covers his car seat.", "routine"),
    ("TELL SAFETY:", "fail", "", "routine"),
    ("TELL SAFETY: .", "fail", "", "routine"),
    ("TELL SAFETY it is bad", "fail", "", "routine"),
    ("TELL him it landed", "fail", "", "routine"),
    ("END SAFETY: The storm has passed; I'm done watching.", "end", "The storm has passed; I'm done watching.", "safety"),
    ("END TIMELY: Landed.", "end", "Landed.", "timely"),
    ("END: It's delivered.", "end", "It's delivered.", "routine"),
    ("END done: nothing more to do", "end", "done: nothing more to do", "routine"),
    ("END It landed.", "end", "It landed.", "routine"),
    ("END", "end", "", "routine"),
    ("END SAFETY:", "end", "", "routine"),
    ("QUIET", "quiet", "", "routine"),
    ("TELL SAFETY: one\nEND: two", "fail", "", "routine"),
    # Review 1: "routine" written out is a level too, on END as on TELL: never read aloud as a word.
    ("END ROUTINE: The package arrived.", "end", "The package arrived.", "routine"),
    ("END (routine): The package arrived.", "end", "The package arrived.", "routine"),
    ("END ROUTINE:", "end", "", "routine"),
    # Review 1: a level is read on the marker's own line only. The next line is her sentence.
    ("END\nSafety: the recall doesn't cover his model.", "end", "Safety: the recall doesn't cover his model.", "routine"),
    ("TELL\nSafety: the recall covers his car seat.", "fail", "", "routine"),
    ("TELL SAFETY:\nTake cover now.", "tell", "Take cover now.", "safety"),
    # Review 1: markdown inside the brackets.
    ("TELL (**SAFETY**): Take cover now.", "tell", "Take cover now.", "safety"),
    ("TELL [*safety*]: Take cover now.", "tell", "Take cover now.", "safety"),
    ("**TELL** `TIMELY`: Boarding moved up.", "tell", "Boarding moved up.", "timely"),
    # Review 2: a word that is not a level with nothing after it is nothing to tell, as "TELL:" is.
    ("TELL URGENT:", "fail", "", "routine"),
    ("TELL TIMLEY:", "fail", "", "routine"),
    ("TELL URGENT: .", "fail", "", "routine"),
    ("TELL URGENT: __", "fail", "", "routine"),            # review 3: marks alone are not words
    ("TELL URGENT:\n__", "fail", "", "routine"),
    ("TELL URGENT: __now__", "tell", "URGENT: now", "routine"),
    ("TELL URGENT:\nA storm is close.", "tell", "URGENT: A storm is close.", "routine"),
    # Review 4: the same rule on every form. A body of punctuation or marks only is no body; "_" is a mark.
    ("END URGENT:", "end", "", "routine"),
    ("END URGENT: .", "end", "", "routine"),
    ("END URGENT: __", "end", "", "routine"),
    ("TELL URGENT: ** __ **", "fail", "", "routine"),
    ("TELL SAFETY: _ _ _", "fail", "", "routine"),
    ("TELL: .__.", "fail", "", "routine"),
    ("END SAFETY: ** __ **", "end", "", "routine"),
    ("END: snake_case is fine", "end", "snake_case is fine", "routine"),
    ("TELL SAFETY: 911", "tell", "911", "safety"),
])
def test_a_level_is_read_between_the_word_and_its_colon(reply, kind, text, urgency):
    answer = parse_answer(reply)
    assert (answer.kind, answer.text, answer.urgency) == (kind, text, urgency)


def told(reply, when, **life_kw):
    life = Life(when - timedelta(minutes=30), replies=[reply], **life_kw)
    assert life.add(note="Watch the weather.", cron="*/30 * * * *").startswith("Set:")
    life.tick_at(when)
    return life


DAY, NIGHT = NOW + timedelta(minutes=30), NOW.replace(hour=22, minute=30)


@pytest.mark.parametrize("level", ["routine", "timely", "safety"])
def test_the_level_reaches_the_desk_as_she_wrote_it(level):
    life = told(f"TELL {level.upper()}: Hail is ten minutes out.", DAY)
    row = life.desk.store.rows[1]
    assert (row.source, row.owed, row.urgency, row.status) == ("wakeup", True, level, "sent")
    assert row.headline == "Hail is ten minutes out."
    log = life.store.rows[1].run_log[-1]
    assert log["outcome"] == "told" and log.get("urgency") == (None if level == "routine" else level)


def test_by_day_every_level_is_said_in_his_room():
    for level in ("ROUTINE", "TIMELY", "SAFETY"):
        life = told(f"TELL {level}: Hail is ten minutes out.", DAY)
        assert [words for words, *_ in life.world.spoken] == ["Hail is ten minutes out."], level


def test_at_night_routine_and_timely_are_silent_texts_and_safety_buzzes():
    for level in ("ROUTINE", "TIMELY"):
        life = told(f"TELL {level}: It landed.", NIGHT)
        assert life.world.spoken == [] and life.world.texts == [("discord", "It landed.", True)], level
    life = told("TELL SAFETY: A tornado warning covers the house.", NIGHT)
    # The desk's own night rule for a warning: never aloud in the bedroom, a text that DOES buzz.
    assert life.world.spoken == []
    assert life.world.texts == [("discord", "A tornado warning covers the house.", False)]


def test_an_end_with_a_level_tells_him_at_that_level_then_ends():
    life = told("END SAFETY: The warning is over.", NIGHT)
    assert life.desk.store.rows[1].urgency == "safety" and life.store.rows[1].status == "ended"
    assert life.world.texts == [("discord", "The warning is over.", False)]


def test_what_it_did_in_the_house_rides_along_at_her_level():
    life = Life(NOW, replies=[])
    life.turn = lambda w, seed: TurnResult("TELL SAFETY: Smoke in the kitchen.", ["home_control"], ["kitchen light turned on."])
    life.runner.run_turn = life.turn
    assert life.add(note="Watch the kitchen.", cron="*/30 * * * *").startswith("Set:")
    life.tick_at(DAY)
    row = life.desk.store.rows[1]
    assert row.urgency == "safety"
    assert row.headline == "Smoke in the kitchen. From the wake-up, in the house: kitchen light turned on."


def test_a_quiet_run_that_changed_the_house_stays_routine():
    life = Life(NOW, replies=[])
    life.turn = lambda w, seed: TurnResult("Done.\nQUIET", ["home_control"], ["office light turned off."])
    life.runner.run_turn = life.turn
    assert life.add(note="Light off at 7.", cron="*/30 * * * *").startswith("Set:")
    life.tick_at(DAY)
    assert life.desk.store.rows[1].urgency == "routine"


def test_she_is_told_the_levels_where_she_reads_them():
    for word in ("TELL TIMELY:", "TELL SAFETY:", "your call", "can wake him"):
        assert word in CONTRACT, word
    doc = build_wake_me_tool(MemoryWakeupStore()).description
    assert "routine, timely, or safety" in doc and "can wake him at night" in doc


def test_no_limit_of_ours_sits_between_her_level_and_the_desk():
    # A run that read outside text first, at night, marked safety: it goes exactly as the desk decides.
    life = Life(NIGHT - timedelta(minutes=30), replies=[])
    life.turn = lambda w, seed: TurnResult("TELL SAFETY: The river gauge passed flood stage.", ["search_web", "read_page"])
    life.runner.run_turn = life.turn
    assert life.add(note="Watch the river.", cron="*/30 * * * *").startswith("Set:")
    for i in range(1, 5):                                   # and again every run: no count, no ceiling
        life.replies = []
        life.tick_at(NIGHT + timedelta(minutes=30 * (i - 1)))
    rows = [r for r in life.desk.store.rows.values()]
    assert len(rows) == 4 and all(r.urgency == "safety" and r.status == "sent" for r in rows)
    assert all(not silent for _, _, silent in life.world.texts) and len(life.world.texts) == 4


# --- review 1: what each level does, pinned through the desk's own decide() and the real runner ------------------


def _decided(level, **kw):
    from datetime import datetime, timezone

    from aerys_v2.reach import Prefs, ReachEvent, decide
    now = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    base = dict(prefs=Prefs(), sent_today=0, duplicate=False, quiet=False, meeting_until=None, morning_hour=9)
    for k, v in kw.items():
        base[k] = now + timedelta(hours=1) if v == "LATER" else v
    d = decide(ReachEvent(source="wakeup", topic="wake-ups", headline="x", owed=True, urgency=level), now, **base)
    return (d.action, d.voice, d.silent, d.breaks_through)


SAID, QUIET_TEXT = ("send", "ok", False, False), ("send", "reroute", True, False)
THROUGH = ("send", "ok", False, True)


@pytest.mark.parametrize("where,kw,routine,timely,safety", [
    ("by day", {}, SAID, SAID, THROUGH),
    ("at night", {"quiet": True}, QUIET_TEXT, QUIET_TEXT, ("send", "reroute", False, True)),
    ("in a meeting", {"meeting_until": "LATER", "hold": "meeting"}, QUIET_TEXT, QUIET_TEXT, THROUGH),
    ("a nap he announced", {"meeting_until": "LATER", "hold": "nap"}, ("send", "wait", True, False), QUIET_TEXT, THROUGH),
    ("a nap his phone saw", {"meeting_until": "LATER", "hold": "asleep"}, QUIET_TEXT, QUIET_TEXT, THROUGH),
    ("people over", {"company": True}, ("send", "notify", False, False), ("send", "notify", False, False), THROUGH),
    ("over the day's budget", {"sent_today": 99}, SAID, SAID, THROUGH),
])
def test_what_the_contract_tells_her_is_what_the_desk_does(where, kw, routine, timely, safety):
    assert (_decided("routine", **kw), _decided("timely", **kw), _decided("safety", **kw)) == (routine, timely, safety), where


def test_the_contract_names_each_difference_the_desk_makes():
    for words in ("said in the room he's in by day", "a silent text at night, in a meeting, or while he naps",
                  "wait until he's up", "it never waits", "said aloud over a meeting or a nap",
                  "a text that buzzes his phone and can wake him"):
        assert words in CONTRACT, words


def test_an_end_that_changed_the_house_keeps_her_level():
    life = Life(NOW, replies=[])
    life.turn = lambda w, seed: TurnResult("END SAFETY: The stove is off now.", ["home_control"], ["stove switch turned off."])
    life.runner.run_turn = life.turn
    assert life.add(note="Watch the stove.", cron="*/30 * * * *").startswith("Set:")
    life.tick_at(DAY)
    row = life.desk.store.rows[1]
    assert row.urgency == "safety" and row.headline.endswith("From the wake-up, in the house: stove switch turned off.")
    assert life.store.rows[1].status == "ended"


def test_a_failed_run_that_changed_the_house_and_the_paused_line_stay_routine():
    life = Life(NOW, replies=[])
    life.turn = lambda w, seed: TurnResult("I forgot the answer line.", ["home_control"], ["office light turned off."])
    life.runner.run_turn = life.turn
    assert life.add(note="Light off.", cron="*/30 * * * *").startswith("Set:")
    for i in range(1, 4):                                   # three failures in a row pause it, and he is told
        life.tick_at(NOW + timedelta(minutes=30 * i))
    rows = list(life.desk.store.rows.values())
    assert life.store.rows[1].status == "paused" and len(rows) == 4      # three house lines and the paused line
    assert all(r.urgency == "routine" for r in rows)


def test_a_run_the_desk_did_not_take_records_no_level():
    life = told("QUIET", DAY)
    life.replies = ["TELL SAFETY: Take cover."]
    life.desk.reach_out = lambda event: (_ for _ in ()).throw(RuntimeError("desk down"))
    life.tick_at(DAY + timedelta(minutes=30))
    log = life.store.rows[1].run_log[-1]
    assert log["outcome"] == "failed (the desk didn't take it)" and "urgency" not in log



def test_a_long_line_with_no_colon_is_read_in_linear_time():
    import time
    for line in ("TELL a" + " " * 40000, "END a" + "*" * 40000, "TELL (a" + "_ " * 20000):
        t = time.monotonic()
        parse_answer(line)
        assert time.monotonic() - t < 0.5, line[:8]
