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
