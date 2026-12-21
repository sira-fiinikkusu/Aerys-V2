"""Metered transport policy when an offline lifeboat is armed."""

import re
from copy import deepcopy
from functools import cached_property
from typing import Any

import anthropic
import httpx
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.chat_models import (
    _apply_cache_control_to_last_eligible_block,
    _collect_code_execution_tool_ids,
)

from aerys_v2.config import Settings


EPHEMERAL = {"type": "ephemeral"}


def mark_cached_prefix(payload: dict) -> dict:
    """Cache tools + static system, then history through the last assistant.

    Measured 2026-09-19: the minute clock before history caused a cache write
    every turn, even 75s apart. Live context now trails history in the current
    human message; never mark that message. Keep the system breakpoint too:
    the action loop's forced→auto tool_choice switch invalidates message cache,
    but tools + system survive it. This policy owns at most two breakpoints.
    """
    payload.pop("cache_control", None)
    # Normalize incoming explicit markers so replayed blocks cannot accumulate
    # past Anthropic's four-breakpoint ceiling. Copy before touching any blocks.
    for key in ("system", "tools"):
        if isinstance(payload.get(key), list):
            payload[key] = [{k: v for k, v in block.items() if k != "cache_control"}
                            if isinstance(block, dict) else block for block in payload[key]]
    messages = [deepcopy(message) for message in payload.get("messages", [])]
    for message in messages:
        if isinstance(message.get("content"), list):
            message["content"] = [
                {k: v for k, v in block.items() if k != "cache_control"}
                if isinstance(block, dict) else block for block in message["content"]
            ]
    if "messages" in payload:
        payload["messages"] = messages
    system = payload.get("system")
    if isinstance(system, str) and system:
        payload["system"] = [{"type": "text", "text": system, "cache_control": EPHEMERAL}]
    elif isinstance(system, list) and system and isinstance(system[-1], dict):
        payload["system"] = [*system[:-1], {**system[-1], "cache_control": EPHEMERAL}]
    elif payload.get("tools"):
        payload["tools"] = [*payload["tools"][:-1], {**payload["tools"][-1], "cache_control": EPHEMERAL}]
    last_assistant = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
    if last_assistant is not None:
        # 1.4.6's helper skips tool calls made by code_execution and their results.
        # Server-side execution blocks need the same exclusion, and so do thinking
        # blocks: the API refuses a breakpoint on one (400 "thinking.cache_control"),
        # and a thinking-only reply is what the action-honesty gate replays (#3).
        candidate = dict(last_assistant)
        if isinstance(candidate.get("content"), list):
            candidate["content"] = [
                block for block in candidate["content"]
                if not isinstance(block, dict) or not (
                    "code_execution" in block.get("type", "")
                    or block.get("type") in ("thinking", "redacted_thinking")
                    or (block.get("type") == "server_tool_use"
                        and "code_execution" in block.get("name", ""))
                )
            ]
        _apply_cache_control_to_last_eligible_block(
            [candidate], EPHEMERAL, _collect_code_execution_tool_ids(messages),
        )
        # List blocks are shared with our payload copy; string promotion isn't.
        if isinstance(last_assistant.get("content"), str):
            last_assistant["content"] = candidate["content"]
    return payload


_MARKABLE = ("text", "image", "tool_use", "tool_result", "document")


def _mark_before_background(payload: dict) -> dict:
    """PROMPT_CONTEXT_TRAILING: the history breakpoint goes on the block right before the turn's background
    (it rides ahead of his previous exchange, history.prompt_with_context), not on the last assistant
    message, which now sits after the background. Without a background: unchanged."""
    from aerys_v2.history import BACKGROUND_OPEN

    messages = payload.get("messages") or []
    found = next(((mi, bi) for mi, m in enumerate(messages) if isinstance(m.get("content"), list)
                  for bi, b in enumerate(m["content"]) if isinstance(b, dict) and b.get("type") == "text"
                  and str(b.get("text", "")).startswith(BACKGROUND_OPEN)), None)
    if found is None:
        return payload
    for m in messages:   # mark_cached_prefix's last-assistant mark: the background is before it now
        if isinstance(m.get("content"), list):
            m["content"] = [{k: v for k, v in b.items() if k != "cache_control"} if isinstance(b, dict) else b
                            for b in m["content"]]
    mi, bi = found
    for j in range(mi, -1, -1):
        content = messages[j].get("content")
        if isinstance(content, str):
            if content and j < mi:
                messages[j]["content"] = [{"type": "text", "text": content, "cache_control": EPHEMERAL}]
                break
            continue
        for k in range((bi if j == mi else len(content)) - 1, -1, -1):
            block = content[k]
            if isinstance(block, dict) and block.get("type") in _MARKABLE:
                block["cache_control"] = EPHEMERAL
                return payload
    return payload


class _PrefixCached(ChatAnthropic):
    """ChatAnthropic with system and last-assistant prompt-cache breakpoints.

    cache_prefix changes only the payload markers; transport, retries and
    timeouts are untouched.
    """

    cache_prefix: bool = False

    def _get_request_payload(self, input_, *, stop=None, **kwargs):  # type: ignore[override]
        from aerys_v2.history import lift_turn_blocks

        # PROMPT_CONTEXT_TRAILING: this turn's instructions (spoken ack, introduction, shared-surface note) are
        # system words. They go in a second system block AFTER the cached one, never in his turn; the
        # background stays a block of his turn, ahead of his words. Without them the request is unchanged.
        messages, instructions, _ = lift_turn_blocks(self._convert_input(input_).to_messages(), ("instructions",))
        if not instructions:
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            return _mark_before_background(mark_cached_prefix(payload)) if self.cache_prefix else payload
        payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        if self.cache_prefix:
            payload = _mark_before_background(mark_cached_prefix(payload))
        system = payload.get("system")
        blocks = [{"type": "text", "text": system}] if isinstance(system, str) and system else list(system or [])
        payload["system"] = [*blocks, {"type": "text", "text": instructions}]
        return payload


class _LifeboatPrimary(_PrefixCached):
    """Keep generation budgets but abandon a black-holed connection in 5s.

    langchain-anthropic 1.4.6 only accepts float|None for `timeout`, and its
    _client_params compares that value with zero. Its HTTP-client factories also
    hash the timeout via lru_cache; httpx.Timeout (also anthropic.Timeout) is
    unhashable. Build the parent clients with the original scalar, then use the
    SDK's with_options to apply the split timeout to every request. This keeps
    the shared HTTP transports, headers, base URL and proxy behavior intact,
    without mutating another model's transport or passing Timeout to the cache.
    """

    @cached_property
    def _client(self) -> anthropic.Client:
        client = super()._client
        return client.with_options(timeout=httpx.Timeout(client.timeout, connect=5.0))

    @cached_property
    def _async_client(self) -> anthropic.AsyncClient:
        client = super()._async_client
        return client.with_options(timeout=httpx.Timeout(client.timeout, connect=5.0))


#: Measured against the live API on 2026-10-07, the night the 5.5 upgrade broke her voice
#: path. Only Haiku 4.5 (and older) still accepts `temperature`; every 5.x model and
#: Opus 4.8 answer 400 "`temperature` is deprecated for this model".
def accepts_temperature(model: str) -> bool:
    return str(model or "").startswith(("claude-haiku-4", "claude-3"))


#: Same night: a forced tool call (tool_choice "any" or a named tool) is refused by
#: Sonnet 5.5, Opus 5.5 and Fable 5.1 ('type "tool" and "any" are not supported for this
#: model'). Haiku 4.5, Haiku 5.5, Sonnet 5, Opus 5 and Opus 4.8 still take it.
#: So forcing is an ALLOW-list of the models measured to take it: a deny-list broke the
#: API path on every new release that refuses, until someone added it. A model not named
#: here, including the next release, runs its first pass on auto; the honesty gate still
#: bounces a reply that skipped the tool.
_FORCED_TOOL_CHOICE_OK = ("claude-haiku-4-5", "claude-haiku-5-5", "claude-sonnet-5",
                          "claude-opus-4-8", "claude-opus-5")


def supports_forced_tool_choice(model: str) -> bool:
    """Whole ids only, or a dated snapshot of one: 'claude-sonnet-5' never admits 'claude-sonnet-5-5'."""
    model = str(model or "")
    return any(model == name or re.fullmatch(re.escape(name) + r"-\d{8}", model)
               for name in _FORCED_TOOL_CHOICE_OK)


def build_metered_model(settings: Settings, **kwargs: Any) -> ChatAnthropic:
    """Preserve unarmed clients exactly; the lifeboat replaces SDK retries.

    cache_prefix=True asks for system and history prompt-cache breakpoints
    (see mark_cached_prefix); without it the plain ChatAnthropic is returned.
    """
    if "temperature" in kwargs and not accepts_temperature(kwargs.get("model", "")):
        kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
    if getattr(settings, "local_fallback_url", None) is None:
        if kwargs.get("cache_prefix"):
            return _PrefixCached(**kwargs)
        return ChatAnthropic(**kwargs)
    return _LifeboatPrimary(**{**kwargs, "max_retries": 0})
