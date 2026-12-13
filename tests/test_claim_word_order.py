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
    "They were kind until I turned on them.",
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
    assert not claims_effect_done("I tried, but I never turned off the office light.")      # the negation window, used


@pytest.mark.xfail(strict=True, reason="her existing negation window (45 characters back) lets a polite opener veto a "
                                       "real claim; found by review 12/13, Chris's call, not changed here")
def test_a_polite_no_before_a_claim_does_not_hide_it():
    assert claims_effect_done("No worries, I've turned off the office light.")
