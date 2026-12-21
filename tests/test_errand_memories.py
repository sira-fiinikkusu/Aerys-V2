"""Errands are not memories (Chris 12/21, "its worth doing").

A memory row was a one-off shopping-list add, filed as a lasting habit (the case below keeps its shape: a habit
inferred from a list-add request). A list add, a timer, a reminder set or a device switched is done the moment it
happens. The prompt says so (two new REJECT lines), and parse_observations drops the clear shape in code
(errand_shaped), counted as 'errand', only when the words are the errand and nothing more. A taste stated as lasting
("I always buy oat creamer"), a standing want, or another fact said beside the request is still kept, and the
remember tool's labeler still labels a fact kept on purpose. Placeholder text only."""

from __future__ import annotations

import json

import pytest

from aerys_v2.workers import extraction as ex
from aerys_v2.workers.extraction import EXTRACTION_SYSTEM_PROMPT as PROMPT, errand_shaped, parse_observations
from test_extraction import FakeLlm


def obs(key, value, source, context=""):
    return {"key_label": key, "value_text": value, "source_text": source, "context": context, "event_date": "",
            "privacy_level": "public", "asserted_by": "self", "confidence": 0.9, "replaces": ""}


def parsed(*items):
    rejected = {}
    return parse_observations(json.dumps(list(items)), rejected), rejected


def reject_section():
    return PROMPT.split("## What to REJECT")[1].split("## Places")[0]


# ---- the prompt ---------------------------------------------------------------------------------------------------

def test_the_prompt_rejects_errands_and_action_receipts():
    rule = next(l for l in reject_section().splitlines() if l.startswith("- Errands and action receipts"))
    for phrase in ("shopping, grocery or to-do list", "a timer, alarm or reminder set", "a device command",
                   "anything Aerys just did or was asked to do", '"added creamer to the shopping list"',
                   '"set a 10-minute timer"', '"turned off the office lights"'):
        assert phrase in rule


def test_the_prompt_never_infers_a_habit_from_a_request_but_keeps_a_lasting_taste():
    rule = next(l for l in reject_section().splitlines() if l.startswith("- A request to add, buy, set"))
    assert "never evidence of a taste, need or habit" in rule
    assert '"uses creamer regularly"' in rule and '"keeps a shopping list"' in rule
    assert '("I always buy oat creamer")' in rule


def test_the_old_rules_stand_beside_it():
    assert "- Transient actions:" in reject_section()
    assert "A taste said in the same message as a request is still a statement worth keeping" in PROMPT


# ---- the code backstop: dropped -----------------------------------------------------------------------------------

DROPPED = [
    # the row Chris found: an inferred habit, quoted from a list-add request
    obs("basic.item_preference", "Goes through creamer regularly", "add creamer to the shopping list",
        "Asked for creamer on the shopping list"),
    # a plain receipt in the value
    obs("event.shopping", "Creamer was added to the shopping list", "put creamer on the grocery list"),
    obs("preference.shopping", "Asked to add eggs to their grocery list", "please add eggs to my grocery list"),
    obs("event.timer", "Set a 10-minute timer for the pasta", "set a 10 minute timer for the pasta"),
    obs("event.alarm", "Started an alarm for 6 am", "start an alarm for 6 am"),
    obs("event.reminder", "Set a reminder to call the vet", "set a reminder to call the vet"),
    obs("home.office.lights", "Turned off the office lights", "turn off the office lights"),
    obs("event.device", "Switched the kitchen fan on", "switch the kitchen fan on"),
    obs("event.device", "Requested the office lights be turned on", "the office lights were turned on."),
    # said in the first person, it is still only the receipt
    obs("event.shopping", "Added creamer to the shopping list", "I added creamer to the shopping list"),
    obs("aerys.told.list", "Aerys added milk to the shopping list", "Added milk to the shopping list."),
]


@pytest.mark.parametrize("item", DROPPED, ids=[o["key_label"] + ":" + o["value_text"][:24] for o in DROPPED])
def test_an_errand_or_action_receipt_is_dropped_and_counted(item):
    kept, rejected = parsed(item)
    assert kept == [] and rejected == {"errand": 1}


def test_an_inferred_habit_is_dropped_by_its_quote_even_when_the_value_says_regularly():
    # "regularly" in the model's value is the model's inference; the quote is his request, which has no lasting word
    assert errand_shaped("basic.item_preference", "Goes through creamer regularly",
                         "add creamer to the shopping list")


# ---- the code backstop: kept --------------------------------------------------------------------------------------

KEPT = [
    # a lasting taste, said in his own words
    obs("preference.food.creamer", "Always buys oat creamer", "I always buy oat creamer"),
    # a taste said in the same message as the list add: the quote carries the lasting word
    obs("preference.food.creamer", "Always buys oat creamer",
        "add oat creamer to the shopping list, I always buy that kind",
        "came up while adding creamer to the shopping list"),
    # the context narrates a list add; the quoted words are a stated taste
    obs("preference.food.creamer", "Likes hazelnut creamer in his coffee", "I like hazelnut creamer in my coffee",
        "came up while he asked to add creamer to the shopping list"),
    # a routine that lasts
    obs("home.lights.routine", "Turns off the porch lights every night at 11", "I turn off the porch lights every night at 11"),
    obs("preference.reminders", "Prefers a reminder set the night before appointments",
        "I prefer a reminder set the night before appointments"),
    # another fact said beside the request: a drop is for good, so it stays (the model keys the fact itself)
    obs("basic.allergy.dairy", "Allergic to dairy", "add oat milk to the shopping list, I'm allergic to dairy"),
    obs("event.puppy", "Adopted a puppy on Dec 2", "put puppy food on the grocery list, we adopted a puppy today"),
    # a standing want or routine, not a receipt
    obs("home.porch.lights", "Wants the porch lights turned off at 11 pm", "Wants the porch lights turned off at 11 pm"),
    obs("preference.laundry", "Wants Aerys to set a timer when he starts the laundry",
        "I want you to set a timer when I start the laundry"),
    # her promise is hers to keep
    obs("aerys.promised.vet_call", "Aerys promised to set a reminder to call the vet on Dec 3",
        "I'll set a reminder to call the vet on Dec 3."),
    # ordinary facts never touched
    obs("vehicle.truck", "Drives a Dodge Ram", "I drive a Dodge Ram"),
    obs("home.thermostat.schedule", "The thermostat is set to 68 at night", "the thermostat is set to 68 at night"),
    obs("event.purchase", "Bought a new standing desk on Dec 2", "I bought a new standing desk on Dec 2"),
]


@pytest.mark.parametrize("item", KEPT, ids=[o["key_label"] + ":" + o["value_text"][:24] for o in KEPT])
def test_a_lasting_taste_or_ordinary_fact_is_kept(item):
    kept, rejected = parsed(item)
    assert [o["value_text"] for o in kept] == [item["value_text"]] and rejected == {}


def test_an_explicit_remember_that_is_never_dropped():
    item = obs("event.shopping", "Added creamer to the shopping list",
               "remember that I added creamer to the shopping list")
    kept, rejected = parsed(item)
    assert len(kept) == 1 and rejected == {}


def test_a_mixed_batch_drops_only_the_errand():
    kept, rejected = parsed(DROPPED[0], KEPT[0], DROPPED[6])
    assert [o["value_text"] for o in kept] == ["Always buys oat creamer"] and rejected == {"errand": 2}


# ---- through the extractor's group call ---------------------------------------------------------------------------

def test_the_group_pass_drops_the_errand_and_counts_it():
    text = "add creamer to the shopping list"
    group = {"messages": [{"id": "1", "content": text, "reply": None}]}
    llm = FakeLlm([json.dumps([obs("basic.item_preference", "Goes through creamer regularly", text)])])
    stats = {}
    observations, _ = ex._extract_group(llm, group, stats)
    assert observations == [] and stats["rejected"] == {"errand": 1} and len(llm.calls) == 1


# ---- the remember tool's labeler ----------------------------------------------------------------------------------

def test_the_remember_labeler_still_labels_a_fact_kept_on_purpose():
    # The tool keeps what she or he chose; the labeler only names it, so the backstop is not run there.
    fact = "Creamer was added to the shopping list"
    reply = ex.LlmReply(json.dumps([obs("event.shopping", fact, fact)]), False)
    assert ex.key_label_for(fact, llm=lambda *a: reply) == "event.shopping"


def test_the_remember_labeler_keeps_its_canonical_key_for_an_ordinary_fact():
    fact = "I always buy oat creamer"
    reply = ex.LlmReply(json.dumps([obs("preference.food.creamer", "Always buys oat creamer", fact)]), False)
    assert ex.key_label_for(fact, llm=lambda *a: reply) == "preference.food.creamer"


def test_the_remember_tool_tells_her_errands_are_not_facts():
    from aerys_v2.tools.remember import build_remember_tool

    doc = build_remember_tool(lambda record: "insert").description
    assert "Errands are not facts" in doc and '"always buys oat creamer"' in doc
