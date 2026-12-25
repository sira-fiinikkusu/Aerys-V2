"""#324, 12/25: three clean-up filters that threw away real facts with the noise. Each now judges the fact itself: an
errand is not a surgery, a test at work is not a test of her, and "I couldn't confirm the hours" is not "I can't".
Every test holds both sides. Made-up people (the repo is public)."""

from __future__ import annotations

import json

import pytest

from aerys_v2.workers import extraction as ex
from aerys_v2.workers.extraction import errand_shaped, parse_observations, quoted_observations
from test_d97_her_words import _triage, group, msg, obs
from test_extraction import FakeConn


def kept(*items):
    """The values the parser keeps, and what it counted as refused."""
    rejected = {}
    got = parse_observations(json.dumps([obs(*i) for i in items]), rejected)
    return [o["value_text"] for o in got], rejected


# ---- item 28: an errand is the fact, not the line it was said in ---------------------------------------------------

BESIDE_AN_ERRAND = [
    ("event.surgery", "Mom has surgery on Jan 6", "set a reminder for Mom's surgery on Jan 6"),
    ("event.surgery", "Mom has surgery on Jan 6", "Mom has surgery Jan 6, set a reminder for it"),
    ("event.surgery", "Mom has surgery on Jan 6", "set a reminder for mom's surgery on jan 6"),
    ("event.appointment", "Has a dentist appointment Tuesday at 3", "set a reminder for my dentist appointment tuesday at 3"),
    ("event.flight", "Flies to Denver on Friday", "set an alarm for my flight to denver friday"),
    ("event.visit", "Jenna's parents are visiting Sunday", "put wine on the shopping list jenna's parents are visiting sunday"),
    ("event.dinner", "Dinner with Sam on Friday", "set a reminder for dinner with Sam on Friday"),
    ("event.surgery", "Has surgery on Jan 6, set a reminder for it", "I have surgery on Jan 6, set a reminder for it"),
    ("basic.allergy.dairy", "Is allergic to dairy", "put oat milk on the shopping list, allergic to dairy"),
    ("event.baby_shower", "Jenna's baby shower is on Saturday",
     "add a cake to the shopping list for Jenna's baby shower Saturday"),
    ("event.transplant", "Mom was put on the list for a kidney transplant", "Mom was put on the list for a kidney transplant"),
]
ERRANDS = [
    ("event.shopping", "Put milk on the list", "put milk on the list"),
    ("event.shopping", "Milk was put on the list", "please put milk on the list"),
    ("user.needs", "Needs milk", "add milk to the shopping list"),
    ("user.needs", "Is out of milk", "Aerys, please add milk to my shopping list"),
    ("event.shopping", "Creamer was added to the shopping list", "put creamer on the grocery list"),
    ("event.reminder", "Needs to call the vet", "set a reminder to call the vet"),
    ("event.reminder", "Has a call with the vet on Jan 6", "set a reminder to call the vet on Jan 6"),
    ("event.meds", "Taking his meds at 9 pm", "set a reminder to take my meds at 9"),
    ("event.car", "Moving the car tonight", "set a reminder tonight to move the car"),
    ("event.errand", "Getting milk tomorrow", "set a reminder to get milk tomorrow"),
    ("event.errand", "Bought milk", "set a reminder to buy milk tomorrow"),
    ("event.cooking", "Putting the chicken in at 5", "set an alarm to put the chicken in at 5"),
    ("event.report", "Writing the report", "set a reminder to write the report"),
    ("event.bill", "Electric bill is due Friday", "set a reminder to pay the electric bill friday"),
    ("event.vet", "Vet appointment tomorrow", "set a reminder tomorrow to call the vet"),
    ("event.laundry", "Doing laundry at 5 pm", "set a reminder for laundry at 5"),
    ("event.trash", "Trash goes out at 7", "set a reminder for the trash at 7"),
    ("event.meds", "Takes his meds at 9", "set an alarm for my meds at 9"),
    ("event.wake", "Getting up at 6 am for work", "set an alarm for 6 to get up for work"),
    ("event.movie", "Watching a movie in the living room", "turn off the living room lights for the movie"),
    ("user.diet", "Has oat milk in his coffee", "put oat milk on the shopping list for coffee"),
    ("event.cooking", "Is cooking pasta", "set a 10 minute timer for the pasta"),
    ("user.mornings", "Wakes up at 6 am", "set an alarm for 6 am"),
    ("user.office", "Has office lights", "turn off the office lights"),
    # habits guessed from a request: the quote alone decides, as it always did
    ("basic.item_preference", "Goes through creamer regularly", "add creamer to the shopping list"),
    ("preference.food.milk", "Drinks oat milk with his coffee", "put oat milk on the shopping list for coffee"),
    ("interest.baking", "Bakes cakes", "add a cake pan to the shopping list for baking cakes"),
]


def test_a_fact_said_in_an_errand_is_kept_and_the_errand_itself_never_is():
    assert [i for i in BESIDE_AN_ERRAND if errand_shaped(*i)] == []
    assert [i for i in ERRANDS if not errand_shaped(*i)] == []
    values, rejected = kept(*BESIDE_AN_ERRAND, *ERRANDS)
    assert values == [i[1] for i in BESIDE_AN_ERRAND] and rejected == {"errand": len(ERRANDS)}


# ---- item 30: she has to be what is tested --------------------------------------------------------------------------

HIS_WORLD = [
    ("work.task", "Is running UAT on the billing system this month"),
    ("technical.uat", "Is running UAT on the billing system this month"),
    ("work.project", "Is testing a new chatbot for the claims team"),
    ("technical.project", "Is testing a new assistant for the claims team"),
    ("event.interview", "Has a system design test for a new job Friday"),
    ("event.health", "Mom failed a memory test at the neurologist"),
    ("decision.health", "Mom failed a memory test at the neurologist"),
    ("preference.mattress", "Loves testing the memory foam mattress"),
    ("event.school", "Has a test with the assistant principal Friday"),
    ("event.health", "Asked Aerys about his blood test"),
    ("work.task", "Is testing the system the claims team uses"),
]
TESTS_OF_HER = [
    ("work.task", "Testing assistant memory"),
    ("work.task", "Running live verification of action graph"),
    ("event.uat", "Is running UAT with the assistant this week"),
    ("event.evaluation", "Tested how well Aerys remembers his birthday"),
    ("technical.recall", "Testing Aerys's recall"),
    ("interest.memory", "Runs an Aerys memory test every week"),
    ("decision.phase", "Completed memory testing phase"),
    ("event.test", "Completed memory testing phase"),
    ("event.test", "Ran a test of the memory system"),
    ("event.test", "Tested the chatbot's memory"),
    ("event.test", "Did a recall test"),
    ("event.uat", "Conducted UAT on the system"),
    ("work.test", "Testing the new voice feature on the assistant"),
    ("technical.probing", "Probing the system"),
    ("technical.uat", "Conducting UAT with Claude"),
]


def test_only_a_test_of_her_is_dropped():
    values, rejected = kept(*((k, v, v) for k, v in HIS_WORLD + TESTS_OF_HER))
    assert values == [v for _, v in HIS_WORLD] and rejected == {"test": len(TESTS_OF_HER)}


def test_the_writer_judges_the_saved_sentence_not_how_it_came_up():
    def write(key, value, context):
        return ex.triage_memory(
            FakeConn([("RETURNING id", [("n1",)])]), person_id="p", key_label=key, value_text=value,
            content=f"{key}: {value} -- {context}", context=context, event_date=None, embedding="[0.1]",
            source_platform="desk", privacy_level="private", created_at="2026-12-25", mined_from_turn=True, source_text=value)
    assert write("work.project", "Works on the billing system", "came up while testing the assistant") == "insert"
    assert write("work.project", "Testing the assistant", "came up at work") == "skipped"
    assert _triage(FakeConn([("RETURNING id", [("n1",)])]), "work.task", "Is running UAT on the billing system") == "insert"


# ---- item 31: her abilities, read off the saved sentence ------------------------------------------------------------

HOURS = "It closes at 9 on Sundays, but I couldn't confirm the holiday hours."
STILL_HERS = [
    ("Aerys told him it closes at 9 on Sundays, but she couldn't confirm the holiday hours", HOURS),
    ("Aerys told him it closes at 9 on Sundays", "It closes at 9 on Sundays, but I can't see the holiday hours."),
    ("Aerys can't wait to hear about the trip", "I can't wait to hear about the trip."),
    ("Aerys told him she can't confirm the holiday hours", "I can't confirm the holiday hours."),
    ("Aerys told him he can't return it after 30 days", "You can't return it after 30 days."),
    ("Aerys told him Sam said she can't come Friday", "Sam said she can't come Friday."),
    ("Aerys told him the store can't ship before Monday", "The store can't ship before Monday."),
]
STALE_BELIEFS = [
    ("Aerys told him she can't open that site", "I can't open that site."),
    ("Aerys can't set a specific brightness", "I can't set a specific brightness."),
    ("Aerys said that she doesn't have access to his calendar", "I don't have access to your calendar."),
    ("Aerys told him she is unable to play video", "I'm unable to play video."),
    ("Aerys has no way to call people", "I have no way to call people."),
    ("I'm not able to open that site", "I'm not able to open that site."),
    ("Aerys told him plainly she can't see the camera", "Plainly: I can't see the camera."),
    ("Aerys told him honestly that she can't see video", "Honestly, I can't see video."),
    ("Aerys suggested he ask Kael because she can't send texts", "Ask Kael, because I can't send texts."),
    ("Aerys told him she can't tell if the door is locked", "I can't tell if the door is locked."),
]


def test_an_honest_hedge_is_kept_and_a_stale_cant_is_not():
    stats, values = {}, []
    for value, line in STILL_HERS + STALE_BELIEFS:
        got = quoted_observations([obs("aerys.told.x", value, line)], group(msg("ok", reply=line)), stats)
        values += [o["value_text"] for o in got]
    assert values == [v for v, _ in STILL_HERS] and stats["her_cant"] == len(STALE_BELIEFS)


@pytest.mark.parametrize("value", ["Aerys told him she can\u2019t open that site", "Aerys: I still can\u2019t see the garage camera"])
def test_a_curly_apostrophe_hides_nothing_and_somebody_elses_cant_is_no_belief_of_hers(value):
    assert ex._SHE_CANT.search(value)
    assert not ex._SHE_CANT.search("Aerys told him Sam said she can\u2019t come Friday")
