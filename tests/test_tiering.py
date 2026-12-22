"""Offline tests for tier routing + boot assertions + media-tool registration.

Fake models and stub routers all the way down — no API key spent, no network.
What these prove: the router's tier field parses as a HINT (unknown -> standard,
never a rejected turn), the chat node picks the model the tier names, the deep
daily cap downgrades to standard instead of erroring, voice threads stay PINNED
to standard regardless of what the router said (ChannelPolicy, locked), the boot
assertions refuse a wrong-database DATABASE_URL with a sentence instead of a
stack trace, and the media tools actually register into the action stack.
"""

import logging
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from aerys_v2.config import (
    BootConfigError,
    Settings,
    database_name,
    duplicate_env_keys,
    run_boot_assertions,
)
from aerys_v2.factory import (
    MEDIA_OVERLAY,
    action_overlay_for,
    action_stack_for,
    action_tools_for,
    build_graph,
    tier_models_for,
)
from aerys_v2.router import (
    DEFAULT_TIER,
    TIERS,
    RouteDecision,
    fallback_decision,
    normalize_tier,
    parse_route_reply,
)
from aerys_v2.service import ask

CHRIS = {"user_id": "person-1", "display_name": "Chris"}


def fake_model(*replies: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=r) for r in replies]))


def settings_with(**overrides) -> Settings:
    """A Settings that never reads a .env file — offline, explicit config only."""
    return Settings(_env_file=None, anthropic_api_key="sk-test", **overrides)


def chat_router_with_tier(tier: str):
    return lambda _text: RouteDecision(route="chat", ack="", tier=tier)


class StubActionGraph:
    def __init__(self, final: str = "acted"):
        self.final = final

    def invoke(self, inp, config):
        return {"messages": [AIMessage(content=self.final)]}


# ---- tier parsing: a hint, normalized — never a rejected turn ---------------------

def test_tier_parsed_from_router_json():
    decision = parse_route_reply(
        '{"route": "chat", "ack": "", "tier": "deep"}', "audit this plan"
    )
    assert decision == RouteDecision(route="chat", ack="", tier="deep")


def test_missing_tier_defaults_standard():
    # pre-tier router replies (no tier key) must keep working unchanged
    decision = parse_route_reply('{"route": "chat", "ack": ""}', "hello")
    assert decision.tier == DEFAULT_TIER


def test_unknown_tier_normalizes_to_standard_without_losing_the_route():
    # tier is a hint, not a correctness input — garbage tier must NOT throw
    # away a perfectly good route (contrast route, which validates strictly)
    decision = parse_route_reply(
        '{"route": "action", "ack": "On it now", "tier": "opus"}', "lights off"
    )
    assert decision.route == "action"
    assert decision.ack == "On it now"
    assert decision.tier == DEFAULT_TIER


def test_normalize_tier_vocabulary():
    for t in TIERS:
        assert normalize_tier(t) == t
    assert normalize_tier("haiku") == DEFAULT_TIER   # the V1 dead-name lesson
    assert normalize_tier(None) == DEFAULT_TIER
    assert normalize_tier(3) == DEFAULT_TIER


def test_fallback_decision_never_spends_deep():
    # the degraded path must fail CHEAP — heuristics never earn the rationed tier
    assert fallback_decision("turn on the lamp").tier == DEFAULT_TIER
    assert fallback_decision("tell me a story").tier == DEFAULT_TIER


# ---- media routing: attachments fail toward the action path ----------------------

def test_an_image_goes_to_chat_but_other_attachments_fail_toward_action():
    """2026-09-28: an attached image rides to the chat model, which sees it (images.py);
    documents and other attachments still need the media tools."""
    assert fallback_decision("https://cdn.discordapp.com/attachments/1/2/photo.png?ex=a&is=b&hm=c").route == "chat"
    assert fallback_decision("Selyra's reply\nhttps://cdn.discordapp.com/attachments/1/2/image.png?ex=a").route == "chat"
    assert fallback_decision("https://cdn.discordapp.com/attachments/1/2/report.pdf?ex=a&is=b&hm=c").route == "action"
    assert fallback_decision("https://cdn.discordapp.com/attachments/1/2/p.png what's in this pdf?").route == "action"


def test_media_phrases_fail_toward_action():
    assert fallback_decision("can you look at this image for me?").route == "action"
    assert fallback_decision("summarize https://youtu.be/dQw4w9WgXcQ").route == "action"
    assert fallback_decision("read this file: report.pdf").route == "action"


def test_router_prompt_teaches_media_and_tiers():
    # prompt-level regression guard, same style as the Jolteon state-question
    # guard in test_router.py: the media triggers and the tier vocabulary must
    # stay in the instructions verbatim enough to keep firing.
    from aerys_v2.router import _ROUTER_INSTRUCTIONS

    text = _ROUTER_INSTRUCTIONS.lower()
    assert "discord cdn link" in text and "you can see it" in text          # images: chat (2026-09-28)
    assert "quoted words are not requests" in text                          # the 22:15 misroute
    assert "youtu" in text
    assert ".pdf" in text
    assert '"tier"' in text
    for tier in TIERS:
        assert f'"{tier}"' in text


def test_media_overlay_names_the_real_tools_and_url_sanctity():
    lowered = MEDIA_OVERLAY.lower()
    # tool names MUST match tools/media.py @tool functions (the V1 toolWorkflow
    # name-mismatch bug: prompt says "media", engine registers garbage, model
    # hallucinates having called it)
    assert "analyze_image" in lowered
    # 12/14 trim: when to call read_document and youtube_summary, and the whole-link rule, are their own
    # descriptions now (the overlay no longer names them, so it can't name them wrong)
    assert "read_document" not in lowered and "youtube_summary" not in lowered
    from aerys_v2.tools.media import build_analyze_image_tool, build_read_document_tool, build_youtube_summary_tool
    analyze = " ".join(build_analyze_image_tool(api_key="or-key").description.split()).lower()
    document = " ".join(build_read_document_tool().description.split()).lower()
    youtube = " ".join(build_youtube_summary_tool(api_key="or-key").description.split()).lower()
    assert ".pdf" in document and "query parameter" in document       # a link she can read is passed whole
    assert "youtu.be" in youtube
    assert "every query parameter kept" in analyze
    # #311: a sent photo is never a link she can see: the overlay names the markers she does see, and the
    # tool's description says to leave the url empty for one
    from aerys_v2.images import ATTACHED, EARLIER
    assert ATTACHED.lower() in lowered and EARLIER.lower() in lowered
    assert ATTACHED.lower() in analyze and "leave url empty" in analyze
    # his 12/09 12:37 "its worth updating the prompt to be honest about what she has": photos in the current message
    # are attached to her turn (since 9/28), so the overlay never claims she can't see; the honesty core stays
    assert "zero ability" not in lowered and "you see them yourself" in lowered
    assert "never describe media you did not actually see, read or watch" in lowered


# ---- ask() tier plumbing: the chat node answers on the tier's model ---------------

def tiered_graph():
    """A graph whose three tier models give themselves away by their reply text."""
    return build_graph(
        fake_model("base reply"),
        soul="s",
        tier_models={
            "fast": fake_model("fast reply"),
            "standard": fake_model("standard reply"),
            "deep": fake_model("deep reply"),
        },
    )


def test_chat_turn_runs_on_the_routed_tier():
    graph = tiered_graph()
    out = ask(graph, "hi", identity=CHRIS, thread_id="t1",
              router=chat_router_with_tier("fast"), action_graph=StubActionGraph())
    assert out == "fast reply"


def test_deep_tier_runs_deep_when_gate_allows():
    graph = tiered_graph()
    out = ask(graph, "audit the plan", identity=CHRIS, thread_id="t1",
              router=chat_router_with_tier("deep"), action_graph=StubActionGraph(),
              deep_allowed=lambda: True)
    assert out == "deep reply"


def test_deep_tier_without_gate_is_unenforced():
    # no DATABASE_URL -> deep_gate_for returns None -> deep runs uncapped
    graph = tiered_graph()
    out = ask(graph, "audit the plan", identity=CHRIS, thread_id="t1",
              router=chat_router_with_tier("deep"), action_graph=StubActionGraph())
    assert out == "deep reply"


def test_cap_exceeded_downgrades_to_standard_and_logs(caplog):
    graph = tiered_graph()
    with caplog.at_level(logging.INFO, logger="aerys_v2.service"):
        out = ask(graph, "audit the plan", identity=CHRIS, thread_id="t1",
                  router=chat_router_with_tier("deep"), action_graph=StubActionGraph(),
                  deep_allowed=lambda: False)
    assert out == "standard reply"  # quietly cheaper, never an error
    assert any("downgrading to standard" in r.message for r in caplog.records)


def test_tier_decision_lands_in_router_logs(caplog):
    # the router log IS the tier persistence until the v2_turns writer lands
    graph = tiered_graph()
    with caplog.at_level(logging.INFO, logger="aerys_v2.service"):
        ask(graph, "hey", identity=CHRIS, thread_id="t9",
            router=chat_router_with_tier("fast"), action_graph=StubActionGraph())
    assert any("route=chat tier=fast" in r.message for r in caplog.records)


def test_voice_ignores_tier_verdicts_entirely():
    # voice-always-action: a voice turn never touches the tier models at all —
    # even a deep verdict can't summon opus; the action graph is the only model.
    graph = tiered_graph()
    out = ask(graph, "audit the plan", identity=CHRIS, thread_id="voice:beta",
              router=chat_router_with_tier("deep"),
              action_graph=StubActionGraph("action-side reply"),
              deep_allowed=lambda: True)
    assert out == "action-side reply"


def test_no_tier_models_keeps_old_behavior():
    # pre-tier callers (no tier_models) run the base model, byte-for-byte
    graph = build_graph(fake_model("base reply"), soul="s")
    out = ask(graph, "hi", identity=CHRIS, thread_id="t1",
              router=chat_router_with_tier("deep"), action_graph=StubActionGraph())
    assert out == "base reply"


def test_tier_models_for_api_backend_maps_the_settings_knobs():
    models = tier_models_for(settings_with())
    assert set(models) == set(TIERS)
    assert models["fast"].model == "claude-haiku-5-5"
    assert models["standard"].model == "claude-sonnet-5-5"
    assert models["deep"].model == "claude-opus-5-5"


def test_tier_models_for_oauth_backend_keeps_standard_on_the_pool():
    # standard = the daily driver (subscription, single-model); fast and deep
    # are ALWAYS metered ChatAnthropic — the SDK client can't switch models
    from langchain_anthropic import ChatAnthropic

    from aerys_v2.oauth_model import ClaudeOAuthChatModel

    models = tier_models_for(settings_with(model_backend="oauth"))
    assert isinstance(models["standard"], ClaudeOAuthChatModel)
    assert isinstance(models["fast"], ChatAnthropic)
    assert isinstance(models["deep"], ChatAnthropic)


# ---- boot assertions: the env-scare prevention ------------------------------------

V2_URL = "postgresql://user:pw@localhost:5432/aerys_v2"
PROD_URL = "postgresql://user:pw@localhost:5432/aerys"


def test_database_name_parses_url_shapes():
    assert database_name(V2_URL) == "aerys_v2"
    assert database_name(PROD_URL + "?sslmode=disable") == "aerys"
    assert database_name("postgresql://h") == ""


def test_boot_accepts_correct_databases():
    run_boot_assertions(
        settings_with(database_url=V2_URL, memories_database_url=PROD_URL),
        env_file=None,
    )  # no raise = pass


def test_boot_accepts_no_databases_at_all():
    run_boot_assertions(settings_with(), env_file=None)  # DB-less dev box boots


def test_boot_refuses_prod_database_as_brain_db():
    # DATABASE_URL at prod `aerys` would checkpoint V2 threads INTO production
    with pytest.raises(BootConfigError, match="aerys_v2"):
        run_boot_assertions(settings_with(database_url=PROD_URL), env_file=None)


def test_boot_refuses_n8n_engine_database():
    with pytest.raises(BootConfigError):
        run_boot_assertions(
            settings_with(database_url="postgresql://sira:pw@nas:5432/n8n"),
            env_file=None,
        )


def test_boot_warns_on_backwards_memories_url(caplog):
    # survivable (read-only surface) -> loud warning, not a refusal
    with caplog.at_level(logging.WARNING, logger="aerys_v2.config"):
        run_boot_assertions(
            settings_with(memories_database_url=V2_URL), env_file=None
        )
    assert any("swapped" in r.message for r in caplog.records)


def test_boot_warns_on_duplicate_env_keys(tmp_path, caplog):
    env = tmp_path / ".env"
    env.write_text(
        "ANTHROPIC_API_KEY=sk-new\n"
        "# comment lines never count\n"
        "MODEL=claude-sonnet-5\n"
        "export API_PORT=8300\n"
        "ANTHROPIC_API_KEY=sk-stale-line-that-wins\n"
    )
    with caplog.at_level(logging.WARNING, logger="aerys_v2.config"):
        run_boot_assertions(settings_with(), env_file=env)
    warned = [r.message for r in caplog.records if "more than once" in r.message]
    assert warned and "ANTHROPIC_API_KEY" in warned[0]


def test_clean_env_file_warns_nothing(tmp_path, caplog):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=sk-one\nMODEL=claude-sonnet-5\n")
    with caplog.at_level(logging.WARNING, logger="aerys_v2.config"):
        run_boot_assertions(settings_with(), env_file=env)
    assert not caplog.records


def test_duplicate_env_keys_handles_missing_file(tmp_path):
    assert duplicate_env_keys(tmp_path / "nope.env") == []


# ---- media tools registered into the action stack ---------------------------------

def tool_names(tools: list) -> set:
    return {t.name for t in tools}


def test_media_half_arms_from_embeddings_key_alone():
    tools = action_tools_for(settings_with(embeddings_api_key="or-key"))
    assert tool_names(tools) == {"no_action", "analyze_image", "read_document", "youtube_summary"}


def test_home_half_arms_from_ha_token_alone():
    tools = action_tools_for(settings_with(ha_token="ha-token"))
    # the timer tool rides the same HA door as home_control/search_entities
    assert tool_names(tools) == {"no_action", "home_control", "house_routines", "search_entities", "timer", "keep_listening", "get_weather", "get_weather"}


def test_both_halves_arm_together():
    tools = action_tools_for(
        settings_with(ha_token="ha-token", embeddings_api_key="or-key")
    )
    assert tool_names(tools) == {"no_action", 
        "home_control", "house_routines", "search_entities", "timer", "keep_listening", "get_weather",
        "analyze_image", "read_document", "youtube_summary",
    }


def test_nothing_armed_keeps_ask_chat_only():
    assert action_tools_for(settings_with()) == []
    assert action_stack_for(settings_with(), soul="s") is None


def test_action_stack_arms_with_media_only():
    # embeddings key alone is enough for the action path to exist — image
    # questions route to tools even on a box with no Home Assistant
    stack = action_stack_for(settings_with(embeddings_api_key="or-key"), soul="s")
    assert stack is not None
    router, action_graph = stack
    assert callable(router) and hasattr(action_graph, "invoke")


def test_overlay_only_mentions_armed_tools():
    # the prompt must never tell the model to use a tool that doesn't exist
    media_only = action_overlay_for(settings_with(embeddings_api_key="or-key"))
    assert "analyze_image" in media_only and "home_control" not in media_only
    assert "timer" not in media_only  # timer rides the HA half, not media
    home_only = action_overlay_for(settings_with(ha_token="ha-token"))
    assert "home_control" in home_only and "analyze_image" not in home_only
    # 12/14 trim: the timer teaches itself (its own description, which keeps "NEVER ask which device" for the
    # one-way satellite); the overlay no longer names it, and the timer is still armed with ha_token
    assert "timer" not in home_only
    armed = {t.name: t for t in action_tools_for(settings_with(ha_token="ha-token"))}
    assert "timer" in armed
    # the rule the overlay used to carry now has to be in the tool she reads (a one-way satellite can't answer)
    assert "ask which device" in " ".join(armed["timer"].description.split())
    both = action_overlay_for(
        settings_with(ha_token="ha-token", embeddings_api_key="or-key")
    )
    assert "home_control" in both and "analyze_image" in both


# ---- web-search tool registered into the action stack -----------------------------

def test_search_half_arms_from_tavily_key_alone():
    tools = action_tools_for(settings_with(tavily_api_key="tvly-key"))
    # add_to_cart_link (D39) rides with the web tools it needs to find a product.
    assert tool_names(tools) == {"no_action", "search_web", "add_to_cart_link"}


def test_search_absent_when_tavily_key_is_none():
    # the default Settings (no tavily key) must NOT carry search_web — the whole
    # arming pattern is "no key, no tool"
    assert "search_web" not in tool_names(action_tools_for(settings_with()))
    assert "search_web" not in tool_names(
        action_tools_for(settings_with(ha_token="ha-token", embeddings_api_key="or-key"))
    )


def test_all_three_halves_arm_together():
    tools = action_tools_for(
        settings_with(
            ha_token="ha-token", embeddings_api_key="or-key", tavily_api_key="tvly-key"
        )
    )
    assert tool_names(tools) == {"no_action", 
        "home_control", "house_routines", "search_entities", "timer", "keep_listening", "get_weather",
        "analyze_image", "read_document", "youtube_summary",
        "search_web", "add_to_cart_link",
    }


def test_action_stack_arms_with_search_only():
    # the tavily key alone is enough for the action path to exist — current-events
    # questions route to tools even on a box with no HA and no media
    stack = action_stack_for(settings_with(tavily_api_key="tvly-key"), soul="s")
    assert stack is not None
    router, action_graph = stack
    assert callable(router) and hasattr(action_graph, "invoke")


def test_search_overlay_names_search_web_and_only_when_armed():
    from aerys_v2.factory import SEARCH_OVERLAY

    # the overlay names the real @tool function (V1 name-mismatch guard) and the
    # concrete triggers (specificity beats generality)
    lowered = SEARCH_OVERLAY.lower()
    assert "search_web" in lowered
    assert "not memory" in lowered and "if it fails or finds nothing, say so plainly" in lowered
    # review 12/15: the two halves the 12/14 trim dropped are back
    assert "rather than inventing an answer" in lowered and "only the provider's own app has the live number" in lowered
    # gap #11 (2026-07-22): a sourced ballpark beats refusing an estimate ask
    assert "clearly-labeled estimate" in lowered
    assert "rather than a refusal" in lowered
    # 12/14 trim: the triggers, "never fabricate" and the link rule live in search_web's own description
    from aerys_v2.tools.web_search import build_web_search_tool
    described = " ".join(build_web_search_tool(api_key="tvly-test").description.split()).lower()
    assert "current events" in described and "search for" in described
    assert "never fabricate" in described
    # board #51 (2026-10-06): asked for a Newegg link in the guild, she named the
    # card and said "just search Newegg" -- the URL was in her results
    assert "give the exact url from these results" in described
    assert "never tell them to go search for it themselves" in described

    # armed -> the search clause appears; unarmed -> it must not
    search_only = action_overlay_for(settings_with(tavily_api_key="tvly-key"))
    assert "search_web" in search_only and "home_control" not in search_only
    home_only = action_overlay_for(settings_with(ha_token="ha-token"))
    assert "search_web" not in home_only


def test_the_deep_tier_rides_the_plan_only_when_asked():
    """Chris 2026-09-28: deep (Opus) on the plan, still capped by the deep gate. Fast
    stays metered; the default stays metered too."""
    from langchain_anthropic import ChatAnthropic

    from aerys_v2.oauth_model import ClaudeOAuthChatModel

    models = tier_models_for(settings_with(model_backend="oauth", oauth_deep_backend="oauth"))
    assert isinstance(models["deep"], ClaudeOAuthChatModel) and models["deep"].model == "claude-opus-5-5"
    assert isinstance(models["standard"], ClaudeOAuthChatModel) and isinstance(models["fast"], ChatAnthropic)
    assert isinstance(tier_models_for(settings_with(oauth_deep_backend="oauth"))["deep"], ChatAnthropic), \
        "the api backend never puts deep on the plan"


def test_a_message_that_is_only_an_image_goes_to_chat_without_asking_the_model():
    """2026-09-28 replay: the model router still sent a bare image to the action path."""
    from aerys_v2.router import build_router

    class Boom:
        def invoke(self, messages):
            raise AssertionError("the model router must not be asked")

    route = build_router(Boom(), "soul")
    url = "https://cdn.discordapp.com/attachments/1/2/image.png?ex=6abc703e&is=6abb1ebe&hm=78cb93"
    assert route(url).route == "chat" and route(f"{url}\n{url}").route == "chat"


def test_a_telegram_photo_goes_to_chat_like_a_discord_image():
    from aerys_v2.images import PHOTO_MARKER
    from aerys_v2.router import build_router, plausibly_references_media

    class Boom:
        def invoke(self, messages):
            raise AssertionError("the model router must not be asked")

    assert build_router(Boom(), "soul")(PHOTO_MARKER).route == "chat"
    assert not plausibly_references_media(f"{PHOTO_MARKER} haha look")


# 12/14 (his #324 answer 22): no deep cap. 0 = count only; a count that can't be written never costs her the turn.
def test_no_deep_cap_counts_and_always_allows_even_when_the_count_cannot_be_written(monkeypatch):
    from types import SimpleNamespace

    import psycopg

    from aerys_v2 import factory

    ran = []

    class Cur:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=None): ran.append((" ".join(sql.split()), params))
        def fetchone(self): return None           # what "the cap held" looks like on the capped path

    class Conn(Cur):
        def cursor(self): return Cur()

    monkeypatch.setattr(psycopg, "connect", lambda url: Conn())
    allow = factory.deep_gate_for(SimpleNamespace(database_url="postgresql://x/y", deep_daily_cap=0))
    assert allow() is True and "call_count <" not in ran[-1][0] and ran[-1][1] is None
    capped = factory.deep_gate_for(SimpleNamespace(database_url="postgresql://x/y", deep_daily_cap=10))
    assert capped() is False and "call_count < %s" in ran[-1][0] and ran[-1][1] == (10,)

    def down(url):
        raise OSError("db down")

    monkeypatch.setattr(psycopg, "connect", down)
    assert allow() is True and capped() is False
