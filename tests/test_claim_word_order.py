"""Her "did I really do it" check, the other word order (Chris 12/13 17:16: "yes widen her check").

"I've turned the office light off" was caught; "I've turned off the office light" was not. Both are the same
claim. Each sentence here is checked both ways: claims must be caught, plain talk must not be."""

import pytest

from aerys_v2.service import claims_effect_done

CLAIMS = [
    "I've turned off the office light.",
    "I turned off the office light.",
    "I have turned on the kitchen lights.",
    "I’ve turned off the fan.",                     # a curly apostrophe
    "I just turned off all the lights.",
    "I've already turned off both lamps.",
    "I switched on the porch light for you.",
    "I've switched off every light downstairs.",
    "I turned up the thermostat.",
    "I've turned down the music a little.",
    "I shut off the office fan.",
    "Sure thing. I've turned off those two lights.",
    "I've already turned the office light off.",      # 'already' before the old word order was missed too
    "I've now set the thermostat to 74.",
    # the word order that already worked still works
    "I went ahead and turned off the office light.",
    "I've gone ahead and turned off the fan.",
    "I just now turned off the office light.",
    "I've turned off this light.",
    "I've turned off our bedroom light.",
    "I've turned back on the office light.",
    "I turned down the living room thermostat.",
    "I've turned up the kitchen speaker volume.",
    "I've turned the office light off.",
    "I turned it off.",
    "I set your alarm for seven.",
]

TALK = [
    "Should I turn off the office light?",            # an offer, not a claim
    "I can turn off the office light if you like.",
    "I'll turn off the lights when you head to bed.",
    "I haven't turned off the office light yet.",     # a denial
    "I couldn't turn off the fan; it didn't answer.",
    "I didn't turn off the porch light.",
    "You turned off the lights before you left.",     # not her
    "The lights turned off on their own at ten.",
    "Someone else switched off the lamp.",
    "Turning off the lights saves a little power.",
    "I turned off my worries for an evening.",        # her own, not a thing in the house
    "I like it when the house settles down at night.",
    "I shut down early last night.",                  # no thing after it
    # two review passes, 12/13: idioms, what-ifs and thoughts are talk
    "I turned down the offer.",
    "I turned down that suggestion because it didn't feel right.",
    "I turned up a couple of old notes from last week.",
    "I switched up the wording so it sounds a little warmer.",
    "I shut down that line of thought before it could spiral.",
    "I turned off the highway too early once.",
    "I turned on them right away.",
    "If I turned off the porch light, the steps would be pitch black.",
    "Would you mind if I turned off the office light?",
    "What if I turned on the fan for a bit?",
    "I thought I turned off the fan.",
    "When I turned off the lights last night, the house went quiet.",
]


@pytest.mark.parametrize("text", CLAIMS)
def test_a_claim_is_caught_in_either_word_order(text):
    assert claims_effect_done(text), text


@pytest.mark.parametrize("text", TALK)
def test_plain_talk_is_not_taken_for_a_claim(text):
    assert not claims_effect_done(text), text


def test_the_sentence_from_the_finding_is_caught_and_its_denial_is_not():
    assert claims_effect_done("I've turned off the office light.")
    assert not claims_effect_done("I have not turned off the office light.")
    # the negation run-up, really used: the pattern matches, and only the "not" before it stops it
    assert not claims_effect_done("It is not true that I turned off the office light")
    assert claims_effect_done("It is true that I turned off the office light")


POLITE = [
    "No worries, I've turned off the office light.",
    "No problem! I turned off the kitchen lights.",
    "Not a problem \u2014 I've switched off the porch light.",
    "No problem, I sent it.",
    "No trouble at all, I sent it over.",
    "No problem at all, I've logged that.",
    "No big deal: I sent it over to him already.",
]

STILL_DENIED = [
    "I haven't sent it.",
    "I have not yet turned off the office light",
    "No, I haven't turned off the office light.",
    "It is not true that I turned off the office light",
    "I never said I turned off the fan",
    # two review passes, 12/13: none of these may become a claim
    "No, I sent nothing.",
    "No. I sent nothing.",
    "No, I thought I sent it.",
    "Wait, no, I thought I sent it.",
    "I have not - despite trying - sent it",
    "I haven't \u2014 sorry \u2014 forwarded it.",
    "I haven't... sent it.",
    "I'm not sure, but I think I sent it.",
    "I'm not sure \u2014 is the alarm set?",
    "I couldn't reach the lamp, but I turned off the office light.",   # mixed: stays as the live check has it
    "No worries, I never said I turned off the fan.",                   # polite AND a real denial, both seen
    "No worries, I'm not sure I sent it.",
    # final review 12/13: where the polite words ARE the denial, they stay
    "I'm not at all sure I sent it.",
    "It is not at all true that I turned off the office light.",
    "Not at all, I sent nothing.",
    "That's not a problem I logged.",
    "There is no problem I logged.",
    "No trouble at all. Sent it over.",     # known and left: a bare claim after a polite SENTENCE stays as live has it
]


@pytest.mark.parametrize("text", POLITE)
def test_a_polite_opener_does_not_hide_a_claim(text):
    """Chris 12/13 17:34 "sure"."""
    assert claims_effect_done(text), text


@pytest.mark.parametrize("text", STILL_DENIED)
def test_a_real_denial_still_is_not_a_claim(text):
    assert not claims_effect_done(text), text


def test_an_odd_long_input_is_answered_at_once():
    """The first version of the lead could be read two ways per "just now" and never finished (review 12/13)."""
    import time

    t = time.monotonic()
    assert not claims_effect_done("I " + "just now " * 40 + "walked past the office light.")
    assert time.monotonic() - t < 0.5
