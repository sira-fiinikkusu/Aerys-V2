"""remember tool: trust is mechanical, writes go through the writer, replies are honest."""
from unittest.mock import Mock

import pytest

from aerys_v2 import router
from aerys_v2.tools import remember as mod
from aerys_v2.tools.remember import (ALREADY_PREFIX, CURRENT_TURN_TEXT, EMPTY, KEPT_PREFIX, NOT_KEPT,
                                     NOT_LINKED, build_remember_tool, key_label_for, trust_for)

PERSON = "6e6bcbed-03ef-4d17-95d2-89c467414335"


def cfg(user_id=PERSON, privacy="private", platform="discord", channel_id="123"):
    return {"configurable": {"identity": {"user_id": user_id, "privacy_context": privacy,
                                           "platform": platform, "channel_id": channel_id}}}


def test_trust_is_owner_only_when_the_fact_quotes_the_turn():
    turn = "hey, remember that the pool guy comes on Tuesdays"
    assert trust_for("the pool guy comes on Tuesdays", turn) == "owner"
    assert trust_for("Pool maintenance is scheduled weekly", turn) == "assistant"
    assert trust_for("the pool guy comes on Tuesdays", "") == "assistant"
    assert trust_for("", turn) == "assistant"
    # Unicode quotes are the owner's word too (tokens are not ASCII-only).
    assert trust_for("犬の名前はポチ", "覚えておいて、犬の名前はポチ") == "owner"
    assert trust_for("Le chien s'appelle Émile", "retiens que le chien s'appelle Émile") == "owner"


def test_key_label_tracks_attribute_across_corrections():
    from aerys_v2.workers.extraction import LlmReply, key_label_for
    llm = Mock(return_value=LlmReply('[{"key_label":"event.pool_service","value_text":"Pool service is Tuesday"}]', False))
    assert key_label_for("Pool service is Tuesday", llm=llm) == key_label_for("Pool service is Wednesday", llm=llm)


def test_kept_only_when_the_writer_confirms():
    writer = Mock(return_value="insert")
    tool = build_remember_tool(writer, key_labeler=lambda fact: "event.pool_service")
    CURRENT_TURN_TEXT.set("remember that the pool guy comes on Tuesdays")
    reply = tool.invoke({"fact": "the pool guy comes on Tuesdays"}, config=cfg())
    assert reply.startswith(KEPT_PREFIX)
    record = writer.call_args.args[0]
    assert record["person_id"] == PERSON and record["trust"] == "owner"
    assert record["privacy_level"] == "private" and record["source_platform"] == "discord"
    assert record["key_label"] == "event.pool_service"
    writer.return_value = "duplicate"
    assert tool.invoke({"fact": "the pool guy comes on Tuesdays"}, config=cfg()).startswith(ALREADY_PREFIX)


def test_inference_is_assistant_trust_and_public_rooms_stay_public():
    writer = Mock(return_value="update")
    tool = build_remember_tool(writer, key_labeler=lambda fact: "event.pool_service")
    CURRENT_TURN_TEXT.set("the pool is cleaned weekly I think")
    reply = tool.invoke({"fact": "Owner prefers the pool cleaned on Tuesdays"}, config=cfg(privacy="public"))
    assert reply.startswith(KEPT_PREFIX)
    record = writer.call_args.args[0]
    assert record["trust"] == "assistant" and record["privacy_level"] == "public"


@pytest.mark.parametrize("failure", [Exception("db down"), None])
def test_failure_and_unknown_actions_never_claim_kept(failure):
    writer = Mock(side_effect=failure) if failure else Mock(return_value="weird")
    tool = build_remember_tool(writer, key_labeler=lambda fact: "event.pool_service")
    assert tool.invoke({"fact": "anything"}, config=cfg()) == NOT_KEPT


def test_gates_empty_fact_and_unlinked_caller():
    writer = Mock(return_value="insert")
    tool = build_remember_tool(writer, key_labeler=lambda fact: "event.pool_service")
    assert tool.invoke({"fact": "   "}, config=cfg()) == EMPTY
    assert tool.invoke({"fact": "x"}, config=cfg(user_id="http-caller")) == NOT_LINKED
    assert tool.invoke({"fact": "x"}, config=None) == NOT_LINKED
    writer.assert_not_called()


def test_long_facts_are_refused_not_truncated():
    """Reversed 2026-09-13, on live evidence.

    This tool originally sliced an over-long fact at FACT_LIMIT and kept the front
    half. That was not a considered choice — it is simply how I wrote it, and the
    original Gemini review never raised it. What it produced in practice was a
    memory of exactly 500 characters ending mid-word at "poisoned by ba", stored as
    if whole, with its embedding built from the surviving half. Chris saw it come
    through the door flagged unclear and said he was not pleased it had been cut.

    The content was four separate facts run together, which is what an over-long
    "fact" almost always is. Refusing says so, costs nothing (she still has the text
    and can call once per fact), and stores better: each fact gets its own key and
    its own embedding. A silent half is worse than a visible nothing.
    """
    writer = Mock(return_value="insert")
    tool = build_remember_tool(writer, key_labeler=lambda fact: "event.pool_service")
    reply = tool.invoke({"fact": "word " * 400}, config=cfg())
    assert reply == mod.TOO_LONG
    writer.assert_not_called()


def test_tool_schema_has_no_trust_or_confirmation_parameter():
    tool = build_remember_tool(Mock())
    params = set(tool.args_schema.model_json_schema()["properties"])
    assert params == {"fact"}  # config is injected, never model-visible


@pytest.mark.parametrize("text", [
    "remember that the pool guy comes Tuesdays", "Keep in mind I hate cilantro",
    "make a note that the gate code changed", "don't forget the vet is Friday",
    "for next time, Robin takes oat milk", "note that for later", "remind me the gate code is 4411",
    "remind me to call the vet on Friday",
    "remind me about the dentist at 3",  # Chris 10/23: a real reminder, so keep it
])
def test_router_fallback_routes_keep_requests_to_action(text):
    assert router.plausibly_wants_remember(text)
    assert router.fallback_decision(text).route == "action"


@pytest.mark.parametrize("text", [
    "remember when we drove to Tampa?", "do you remember my birthday?",
    "I can't remember the movie name", "what do you remember about the wedding",
    "remember that time we drove to Tampa?", "do you remember that I hate cilantro?",
])
def test_router_fallback_keeps_recall_and_reminiscing_in_chat(text):
    assert not router.plausibly_wants_remember(text)
    assert router.fallback_decision(text).route == "chat"


@pytest.mark.parametrize("text", [
    "Remind me what my favourite games are", "remind me who Sam is", "remind me where we parked",
    "remind me when the wedding was", "remind me which movie we watched",
    "remind me why we picked Proxmox", "remind me how the garage code works",
    "remind me of my favourite games",     # Chris 10/23: "you remind me of someone" is no request
    "remind me what to buy at the store",  # Chris 10/23: answered, not kept
])
def test_remind_me_with_a_question_word_is_recall_not_a_keep(text):
    """Issue #5, fixed by Chris by hand (lesson 1): she said "Kept." to a recall question."""
    assert not router.plausibly_wants_remember(text)


def test_router_prompt_advertises_the_distinction():
    assert "REMEMBERING" in router._ROUTER_INSTRUCTIONS
    assert "remember when" in router._ROUTER_INSTRUCTIONS


def test_armed_only_with_memories_and_embeddings_and_never_for_guests():
    from aerys_v2.config import Settings
    import re
    from aerys_v2.factory import _action_tools_armed, action_overlay_for, remember_writer_for

    # 12/14 trim: the REMEMBER_OVERLAY paragraph restated the tool's description and is gone; the tool itself
    # carries it, so the overlay never names it, armed or not
    def named(text):
        return re.search(r"\bremember\b", text) is not None

    bare = Settings(_env_file=None, anthropic_api_key="k")
    assert remember_writer_for(bare) is None
    assert not named(action_overlay_for(bare))
    assert "remember" not in [t.name for t in _action_tools_armed(bare)]
    half = Settings(_env_file=None, anthropic_api_key="k", memories_database_url="postgresql://x/aerys")
    assert remember_writer_for(half) is None and not named(action_overlay_for(half))
    armed = Settings(_env_file=None, anthropic_api_key="k", memories_database_url="postgresql://x/aerys",
                     embeddings_api_key="e")
    assert callable(remember_writer_for(armed))
    assert not named(action_overlay_for(armed))
    assert "remember" in [t.name for t in _action_tools_armed(armed)]
    assert "remember" not in [t.name for t in _action_tools_armed(armed, guest=True)]
    assert not named(action_overlay_for(armed, guest=True))
    # what only the paragraph said moved into the description: keep his phrasing, complete an "it" or "my"
    tool = next(t for t in _action_tools_armed(armed) if t.name == "remember")
    described = " ".join(tool.description.split())
    assert 'complete an "it" or "my" from the line before, but keep their phrasing' in described
    assert 'Say it was kept ONLY if this tool replied "Kept:"; if it did not, say so plainly.' in described


def test_previous_human_turn_completes_the_owner_quote():
    from langchain_core.messages import AIMessage, HumanMessage
    from aerys_v2.service import _remember_window
    seed = [HumanMessage("do you remember when my birthday is?"), AIMessage("I don't have it."),
            HumanMessage("can you remember its on August 24th, 1987")]
    window = _remember_window(seed, "can you remember its on August 24th, 1987")
    assert trust_for("my birthday is on August 24th, 1987", window) == "owner"
    assert trust_for("Chris was born in the eighties", window) == "assistant"
    assert _remember_window([HumanMessage("only this")], "only this") == "only this"
    from aerys_v2.service import _remember_window_for
    private = {"configurable": {"identity": {"privacy_context": "private"}}}
    public = {"configurable": {"identity": {"privacy_context": "public"}}}
    assert "birthday" in _remember_window_for(seed, "the date line", private)
    assert _remember_window_for(seed, "the date line", public) == "the date line"


def test_emotion_tags_are_stripped_for_text_surfaces_only():
    from aerys_v2.service import _for_surface, strip_emotion_tags
    tagged = "[thoughtfully] I don't have your birthday on record.\n\n[warmly] When is it?"
    assert strip_emotion_tags(tagged) == "I don't have your birthday on record.\n\nWhen is it?"
    assert strip_emotion_tags("[the office] is a room, [laughs] fine") == "[the office] is a room, fine"
    assert strip_emotion_tags("no brackets here") == "no brackets here"
    assert strip_emotion_tags("see my [reply] in [July], [only] once") == "see my [reply] in [July], [only] once"
    assert strip_emotion_tags("Hello [warmly]. Then [softly] , yes") == "Hello. Then, yes"
    text_cfg = {"configurable": {"thread_id": "person:x", "identity": {"user_id": "u", "platform": "discord"}}}
    voice_cfg = {"configurable": {"thread_id": "person:x", "identity": {"user_id": "u", "voice": True}}}
    assert _for_surface(tagged, text_cfg).startswith("I don't")
    assert _for_surface(tagged, voice_cfg) == tagged
