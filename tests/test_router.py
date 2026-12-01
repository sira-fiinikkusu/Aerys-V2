"""Offline tests for the route classifier — fake models, no network.

What these prove: strict JSON parsing, ack passthrough (generated, not templated),
and the locked failure direction — an unusable router answer falls back to the
keyword heuristic, which on device-shaped text fails TOWARD the audited action
path (never toward chat, where a hallucinated "done!" can't be caught).
"""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from aerys_v2.router import (
    FALLBACK_ACK,
    RouteDecision,
    build_router,
    fallback_decision,
    parse_route_reply,
    plausibly_commands_device,
)


def fake_model(*replies: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=r) for r in replies]))


class ExplodingModel(GenericFakeChatModel):
    """Fake whose call always raises — the router-is-down scenario."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("router down")


# ---- happy path: strict JSON in, decision out ---------------------------------

def test_chat_route_parsed():
    router = build_router(fake_model('{"route": "chat", "ack": ""}'), soul="s")
    assert router("how was your day?") == RouteDecision(route="chat", ack="")


def test_action_route_passes_generated_ack_through():
    # the ack is the router's own words — it must survive verbatim to the caller
    router = build_router(
        fake_model('{"route": "action", "ack": "[warmly] Dousing the office light now"}'),
        soul="s",
    )
    decision = router("kill the office light")
    assert decision.route == "action"
    assert decision.ack == "[warmly] Dousing the office light now"


def test_an_ack_is_never_spoken_as_a_whisper():
    """The owner, 11/30: she "whispers at so many random times". Every [softly] she spoke in the week before was
    on this first line, copied from the two examples that taught it. The examples no longer carry it, and one that
    still comes back from the model is dropped before it is spoken: her words stay, only the tag goes."""
    from pathlib import Path

    def ack_for(reply_ack):
        return build_router(fake_model('{"route": "action", "ack": "%s"}' % reply_ack), soul="s")("kill the office light").ack

    assert ack_for("[softly] Let me get the office light") == "Let me get the office light"
    assert ack_for("[quietly] One second") == "One second"
    assert ack_for("[whispers] One second [Softly] please") == "One second please"
    assert ack_for("[warmly] Let me check [thoughtfully] that") == "[warmly] Let me check [thoughtfully] that"     # other tags stay
    assert ack_for("[softly]") == "On it."                 # nothing left to say: the fallback, never silence
    # the prompt that taught it (the snapshot test holds this file to the real prompt)
    prompt = Path(__file__).with_name("fixtures").joinpath("router_default_prompt.txt").read_text()
    assert '"[softly]' not in prompt and '"[quietly]' not in prompt
    assert "Never open with [softly] or [quietly]: the speech engine says those as a whisper." in prompt


def test_code_fenced_json_still_parses():
    # temp-0 models still occasionally wrap JSON; the slice-to-braces tolerates it
    raw = '```json\n{"route": "action", "ack": "Flipping it now"}\n```'
    assert parse_route_reply(raw, "toggle the fan").route == "action"


# ---- failure direction: unusable answer -> heuristic, biased toward action ----

def test_garbage_reply_with_devicey_text_fails_toward_action():
    decision = parse_route_reply("I think you want the lights on!", "turn on the lamp")
    assert decision.route == "action"
    assert decision.ack == FALLBACK_ACK  # the ONLY templated ack: degraded path only


def test_garbage_reply_with_chatty_text_falls_to_chat():
    assert parse_route_reply("not json at all", "tell me a story").route == "chat"


def test_invalid_route_value_rejected_strictly():
    # An unknown route degrades through the action-biased heuristic.
    decision = parse_route_reply('{"route": "maybe", "ack": "hm"}', "toggle the desk lamp")
    assert decision.route == "action"


def test_action_route_with_empty_ack_gets_fallback_ack():
    # route survives (the model classified fine); only the ack degraded
    decision = parse_route_reply('{"route": "action", "ack": ""}', "lights off")
    assert decision == RouteDecision(route="action", ack=FALLBACK_ACK)


def test_router_model_exception_falls_to_heuristic():
    router = build_router(ExplodingModel(messages=iter([])), soul="s")
    assert router("turn off the bedroom light").route == "action"  # device-shaped
    assert router("what's for dinner?").route == "chat"            # not device-shaped


def test_device_heuristic_shapes():
    assert plausibly_commands_device("please TURN ON the porch light")
    assert plausibly_commands_device("toggle the fan")
    assert not plausibly_commands_device("how are you feeling today?")


# ---- state questions route ACTION regardless of opinion phrasing --------------
# Regression for the 2026-07-02 live miss: "Do you think Jolteon has enough
# charge to get to Tampa and back?" routed chat (opinion-phrased), so the
# tool-less chat path answered "no charge level on file" while the action path
# had read 96% minutes earlier. Questions needing CURRENT device/sensor state
# must be action, however they're phrased.

def test_opinion_phrased_charge_question_heuristic_fails_toward_action():
    # even the degraded-path heuristic must catch state words, not just commands
    decision = fallback_decision(
        "do you think Jolteon has enough charge to get to Tampa and back?"
    )
    assert decision.route == "action"


def test_state_question_shapes_hit_heuristic():
    assert plausibly_commands_device("I wonder if the car's battery is topped off")
    assert plausibly_commands_device("would the house be too warm? check the temperature")
    assert plausibly_commands_device("is the front door locked?")


def test_genuine_opinion_chat_stays_chat():
    assert fallback_decision("do you think cats love us?").route == "chat"
    assert fallback_decision("I wonder if we'll ever visit Japan").route == "chat"


# ---- web-lookup questions route ACTION on the degraded path --------------------
# The search_web tool lives on the action path; a chat answer to "what's the
# weather this weekend?" is stale training data dressed as fact — same
# hallucinated-answer failure the media/state guards prevent.

def test_web_lookup_shapes_hit_heuristic():
    from aerys_v2.router import plausibly_wants_web_search

    assert plausibly_wants_web_search("search for the latest on the merger")
    assert plausibly_wants_web_search("what's the weather this weekend?")
    assert plausibly_wants_web_search("look up who won last night")
    assert plausibly_wants_web_search("what's the current price of bitcoin")
    # timeless opinion/knowledge stays OUT of the search heuristic
    assert not plausibly_wants_web_search("do you think cats love us?")


def test_web_lookup_fails_toward_action():
    assert fallback_decision("search for tornado warnings near me").route == "action"
    assert fallback_decision("what's the weather this weekend?").route == "action"
    assert fallback_decision("what's the latest news on the election").route == "action"


def test_router_prompt_teaches_web_lookup_is_action():
    # prompt-level regression guard: the search-routing rule must stay in the
    # instructions verbatim enough to keep firing, and the tool name must match
    # tools/web_search.py's @tool (the V1 name-mismatch bug).
    from aerys_v2.router import _ROUTER_INSTRUCTIONS

    text = _ROUTER_INSTRUCTIONS.lower()
    assert "live web lookup" in text
    assert "current events" in text
    assert "search for" in text
    assert "training cutoff" in text


def test_router_prompt_teaches_state_questions_are_action():
    # prompt-level regression guard: the routing rule that fixed the Jolteon
    # miss must stay in the instructions — opinion phrasing never makes a
    # live-state question "chat", and uncertainty fails toward action.
    from aerys_v2.router import _ROUTER_INSTRUCTIONS

    text = _ROUTER_INSTRUCTIONS.lower()
    assert "current state" in text
    assert "charge" in text
    assert "opinion or speculation wording is still" in text
    assert 'unsure whether live state is needed, choose "action"' in text


def test_action_overlay_permits_read_plus_reasoning():
    # the action graph must be allowed to COMBINE a sensor read with general
    # reasoning (EV range math) instead of stopping at the raw number
    from aerys_v2.factory import ACTION_OVERLAY

    lowered = ACTION_OVERLAY.lower()
    assert "read-only questions" in lowered
    assert "combine" in lowered


def test_action_overlay_forbids_narrating_the_plumbing():
    # Owner ask 2026-07-21: after a chat->action handoff she confessed the
    # misroute conversationally. Routing is invisible; confirm the result only.
    from aerys_v2.factory import ACTION_OVERLAY

    lowered = ACTION_OVERLAY.lower()
    assert "invisible" in lowered
    assert "never apologize" in lowered
    assert "never say you failed to do this before" in lowered


def test_garbled_state_reply_fails_toward_action():
    # unusable router JSON + state-shaped text -> heuristic sends it to action
    decision = parse_route_reply(
        "she probably has plenty!",
        "do you think jolteon has enough charge to reach tampa?",
    )
    assert decision.route == "action"
    assert decision.ack == FALLBACK_ACK


# ---- 2026-07-11: email + gap-logging routes (the invisible-tool lesson) --------
# A tool the router can't route to does not exist. Both tool sets shipped today
# armed correctly on the action graph and were unreachable until the router's
# vocabulary learned them — pinned here so the next tool family fails this test
# instead of failing live.

from aerys_v2.router import plausibly_logs_a_gap, plausibly_wants_email


def test_email_asks_route_action_on_the_degraded_path():
    assert plausibly_wants_email("did the confirmation email come in?")
    assert plausibly_wants_email("anything new in your inbox?")
    assert not plausibly_wants_email("do you think cats love us?")


def test_gap_logging_routes_action_on_the_degraded_path():
    assert plausibly_logs_a_gap("can you log a gap about the lens cutoff")
    assert plausibly_logs_a_gap("file a complaint for me")
    assert plausibly_logs_a_gap("note that for the coding agent")
    assert not plausibly_logs_a_gap("mind the gap when boarding")


def test_router_instructions_name_the_new_action_families():
    from aerys_v2.router import _ROUTER_INSTRUCTIONS
    low = _ROUTER_INSTRUCTIONS.lower()
    assert "email" in low
    assert "logging a gap" in low
    assert "log_gap" in low


# --- shopping/availability routes to action (the 2026-08-01 mimosa miss) -----
# Chris asked "Is there a canned version that I can get from Publix or something
# like that that is basically a strawberry mimosa?" It routed to chat, which has
# no tools, and she answered with invented brand names — then walked them back,
# then invented more. Retail stock is a live fact wearing small-talk clothes.

def test_shopping_shapes_hit_search_heuristic():
    from aerys_v2.router import plausibly_wants_web_search

    # the verbatim turn that missed (v2_turns #302)
    assert plausibly_wants_web_search(
        "Is there a canned version that I can get from Publix or something "
        "like that that is basically a strawberry mimosa or something "
        "comparable to that?"
    )
    assert plausibly_wants_web_search("where can i buy a decent chef's knife")
    assert plausibly_wants_web_search("do they sell oat milk at the store")
    assert plausibly_wants_web_search("how much does a switch 2 cost")
    assert plausibly_wants_web_search("what brands of canned mojito are there")
    assert plausibly_wants_web_search("is that place open today")


def test_shopping_routes_to_action_on_the_degraded_path():
    assert fallback_decision(
        "Is there a canned version that I can get from Publix that is "
        "basically a strawberry mimosa?"
    ).route == "action"
    assert fallback_decision("where can i buy a good cast iron pan").route == "action"


def test_recipes_and_opinions_stay_on_chat():
    """The aggressive widening must not swallow timeless knowledge. Chris took
    the latency tradeoff knowingly, but 'how is a mojito made' is still hers —
    the line is the PRESENT world, not the topic being food or drink."""
    from aerys_v2.router import plausibly_wants_web_search

    assert not plausibly_wants_web_search("how do you make a strawberry mojito?")
    assert not plausibly_wants_web_search("what's the difference between a mimosa and a bellini?")
    assert not plausibly_wants_web_search("do you think cats love us?")
    assert not plausibly_wants_web_search("what's your favorite cocktail")


def test_router_prompt_teaches_shopping_is_action():
    """Prompt-level regression guard, same shape as the web-lookup one: the
    router's vocabulary IS the tool's wiring — a tool the router won't route to
    does not exist, however well-armed the action graph is."""
    from aerys_v2.router import _ROUTER_INSTRUCTIONS

    lowered = _ROUTER_INSTRUCTIONS.lower()
    assert "shopping and availability" in lowered
    assert "stocks" in lowered or "sells" in lowered
    assert "publix" in lowered  # the concrete example carries the rule


def test_the_router_budget_leaves_room_for_haiku_55_to_think_first(monkeypatch):
    """Aerys-V2 #3 (2026-10-12): Haiku 5.5 thinks before it answers. At max_tokens=200
    the thinking ran out the budget on 75 of 150 real turns (replayed through the live
    router): reply '', so half her routing was the keyword heuristic. At 1024 the same
    150 turns fell back 6 times, median latency unchanged (1.65 s vs 1.68 s)."""
    import aerys_v2.anthropic_model as transport
    from aerys_v2.config import Settings
    from aerys_v2.router import router_for

    seen, original = {}, transport.build_metered_model

    def record(settings, **kwargs):
        seen.update(kwargs)
        return original(settings, **kwargs)

    monkeypatch.setattr(transport, "build_metered_model", record)
    router_for(Settings(_env_file=None, anthropic_api_key="sk-test"), "soul")
    assert seen["max_tokens"] >= 1024
    assert seen["timeout"] == 10.0, "the voice race budget is unchanged"


import pytest  # noqa: E402  (only the D33 tests below are parametrized)


# D33 (2026-11-12): "please tell Chris I love him" from a listed contact routed to chat, and the
# toolless chat side told her it couldn't pass messages on. A tool the router can't route to
# does not exist: the prompt names the shape, and the degraded path routes it to action too.
@pytest.mark.parametrize("text", [
    "Please tell Chris I love him",
    "let him know dinner's ready",
    "Could you pass this on to Chris: the plumber comes at 9",
    "can you let Chris know the dog got out",
    "tell him I said goodnight",
])
def test_passing_words_on_routes_to_action_when_the_router_is_down(text):
    from aerys_v2.router import fallback_decision, plausibly_passes_words_on
    assert plausibly_passes_words_on(text)
    assert fallback_decision(text).route == "action"


def test_a_question_about_him_is_not_a_pass_on():
    from aerys_v2.router import plausibly_passes_words_on
    assert not plausibly_passes_words_on("what did Chris have for lunch?")


def test_the_router_prompt_and_the_chat_side_both_know_passing_words_on():
    import inspect
    from aerys_v2 import factory, router
    assert 'PASSING WORDS ON is "action"' in router._ROUTER_INSTRUCTIONS
    assert "tell Chris I love him" in " ".join(router._ROUTER_INSTRUCTIONS.split())
    source = inspect.getsource(factory)
    assert "no sending or passing on messages" in source and "a message to send or to" in source


# Codex review (11/12): only ASKS count. A first-person plan or someone else's quoted words is not one,
# and must neither route to action nor feed the claim gate.
@pytest.mark.parametrize("text", [
    "I'll tell him later",
    "I'll tell Chris myself later",
    "I'll pass it on when I see her",
    'She said "tell him I said hi".',
    "we'll let him know after dinner",
])
def test_plans_and_quotes_are_not_pass_on_asks(text):
    from aerys_v2.router import plausibly_asks_for_action, plausibly_passes_words_on
    assert not plausibly_passes_words_on(text)
    assert not plausibly_asks_for_action(text)


def test_a_pass_on_ask_never_overrides_an_unaddressed_verdict():
    from aerys_v2.router import parse_route_reply
    raw = '{"route":"action","ack":"Okay","unaddressed":true}'
    assert parse_route_reply(raw, "can you tell him I'm on my way").unaddressed is True
    assert parse_route_reply(raw, "turn off the lights").unaddressed is False   # device shapes still do


def test_the_ack_is_taught_as_an_attempt_never_an_outcome():
    """Her own gap report (11/27): on voice she said "Playing that on your phone" before the
    tool answered, and nothing had played. The ack is spoken BEFORE anything is tried, so the
    router is told to say she is about to try, and its examples must not model a claim."""
    from aerys_v2 import router as r

    prompt = next(v for k, v in vars(r).items()
                  if isinstance(v, str) and "The ack is what Aerys says OUT LOUD" in v)
    rule = prompt[prompt.index("The ack is what Aerys says OUT LOUD"):]
    assert "BEFORE anything has been tried" in rule
    assert "about to TRY" in rule
    assert "never says the thing is happening, started or done" in rule
    assert "misheard" in rule and "One second" in rule
    # every example ack the prompt shows is an attempt or a check-in
    import re
    examples = re.findall(r'"\[[a-z]+\] ([^"]+)"', rule)
    assert len(examples) >= 3 and '"One second"' in rule      # the plain beat carries no tag since 11/30 (it was [softly])
    assert not re.search(r'"\[(?:softly|quietly)\]', rule)     # no example teaches a whisper
    for e in examples:
        assert e.startswith(("Let me ", "One second")), e
    assert "Dousing" not in prompt and "Getting the office light for you" not in (r.__doc__ or "")
