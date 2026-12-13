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
]


@pytest.mark.parametrize("text", CLAIMS)
def test_a_claim_is_caught_in_either_word_order(text):
    assert claims_effect_done(text), text


@pytest.mark.parametrize("text", TALK)
def test_plain_talk_is_not_taken_for_a_claim(text):
    assert not claims_effect_done(text), text


def test_the_gap_this_closes_was_real():
    """Pin the exact sentence from the finding, and that only the new line catches it."""
    from aerys_v2 import service

    old = [p for p in service._CLAIM_PATTERNS if "(?:off|on|up|down)" not in p.pattern]
    said = "I've turned off the office light."
    assert not any(p.search(said) for p in (*old, service._STARTED_CLAIM_RE)), "the old lines alone still miss it"
    assert claims_effect_done(said)
