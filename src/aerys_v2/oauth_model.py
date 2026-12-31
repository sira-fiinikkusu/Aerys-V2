"""OAuth-backed chat model — her daily words on the Max pool, not API tokens.

n8n mapping: this is swapping which credential the AI Agent node uses, except the
"credential" here is Chris's Claude subscription (the same auth Kael runs on). The
Claude Agent SDK runs the bundled Claude Code CLI under the hood; we use it as a
PURE chat backend. LangGraph never knows the difference — build_model() returns
"a chat model" either way.

Spare-client design (v3 of this module, 2026-09-20 — Codex review of f7edf77,
reproduced live): a connected ClaudeSDKClient is ONE conversation for the life of
its process. The `session_id` passed to query() is only a field on the message; the
bundled CLI keeps appending to the same conversation, so the v2 claim "warm process,
cold context" was false — turn B could recall turn A. Real isolation is a NEW PROCESS
per turn. To keep the latency of a warm client anyway:
  - Each turn TAKES a pre-connected spare client, uses it for exactly one turn, and
    discards it (disconnect in the background).
  - The moment a turn starts, the NEXT spare begins connecting in the background, so
    the following turn usually finds one ready (~2 s connect hidden behind the reply).
  - Every process gets its own empty temp cwd: no project transcript, no auto-memory,
    no CLAUDE.md can carry between turns (setting_sources=[] alone does not stop
    memory — Codex #1).
  - The full system prompt rides the head of each turn's prompt.
  - A turn is bounded by turn_timeout_s; on timeout the in-flight task is CANCELLED
    and its client dropped (Codex #2 — a timed-out reader must not survive).
"""

import asyncio
import atexit
import concurrent.futures
import contextlib
import logging
import hashlib
import json
import re
import sys
import threading
import time
import uuid
from typing import Any

import anthropic
import httpx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool


log = logging.getLogger(__name__)


class OAuthBackendError(RuntimeError):
    """The subscription client failed (transport, CLI death, timeout, SDK error).

    One class so the failover wrappers can treat it like a connection failure:
    it is never a programming error and never a refusal.
    """


class CacheMarkRefused(OAuthBackendError):
    """The API refused a cache_control breakpoint (a 400 naming it). Deterministic: a
    fresh process would be refused the same way, so ask() never retries it; the model
    asks once more without our mark instead (_query_blocks). Codex review 2026-09-29."""


class PlanRefused(OAuthBackendError):
    """The plan itself said no: its usage limit is reached or its sign-in failed (plan_key.refusal_kind). Nothing
    ran. Same class of failure as before for every caller; the kind lets the API key answer instead."""

    def __init__(self, message: str, *, kind: str, resets_at: Any = None):
        super().__init__(message)
        self.kind, self.resets_at = kind, resets_at


# Tools are exposed to the CLI as an in-process MCP server under this prefix; the
# model calls them as mcp__lc__<name>. We NEVER let the SDK run one: the
# PreToolUse hook defers every call, the run ends with stop_reason
# "tool_deferred", and LangGraph's ToolNode executes it. Results come back in
# the next turn's prompt text (measured 2026-09-20: 2.6 s, no re-fire; the
# alternative — delivering results by letting the CLI re-fire the tool —
# stalled 78 s on a warm client).
MCP_SERVER = "lc"
MCP_PREFIX = f"mcp__{MCP_SERVER}__"
REFRESH_LIMIT_S = 20.0          # a warm-up (warm_heads.py) that takes longer than this is stopped
#: Every pool keeps a process ready, 120-140 MB each, and a tool set asked once kept its own for good (12/26: eight, 1.1 GB,
#: one unused for 18 hours, on a host that froze from low memory on 12/23). While memory is short, one that nobody used for
#: this long is let go; its next turn starts a new one. The pools used last always keep theirs.
REST_AFTER_S = 6 * 3600.0
REST_KEEP = 4
REST_BELOW_MB = 2000
REST_LOOK_S = 600.0
_FORCE_TOOL_LINE = "[System instructions] You MUST call one of the provided tools before answering."
_RESULTS_FINAL_LINE = ("[System instructions] The tool results above are final: those exact calls already ran, "
                       "do not repeat an identical call. If the request needs a further, different tool call "
                       "(for example reading a state before setting it), make it; otherwise answer the user now.")
_FORCED_REFUSED_LINE = "I couldn't get the tool to run for that, so nothing was changed. Ask me again and I'll try once more."
_MALFORMED_CALL_LINE = "The tool call came back malformed, so I didn't run it and nothing was changed. Ask me again and I'll try once more."


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            (b.get("text", "") if isinstance(b, dict) else str(b)) for b in content
            if not (isinstance(b, dict) and b.get("type") in ("tool_use", "thinking"))
        ).strip()
    return str(content)


def _system_text(content: Any) -> str:
    """Her soul and rules as TEXT. The skills layer (LangChain's middleware) hands a system message on as a LIST of text
    blocks; str() of that sent the model one line of raw Python, every line break a written-out \\n, on every turn on the
    plan from 11/14 to 12/24 (found by the read-through). The blocks bring their own blank lines, so they join as is."""
    if isinstance(content, str):
        return content
    return "".join(b if isinstance(b, str) else str(b.get("text") or "") for b in content
                   if isinstance(b, str) or (isinstance(b, dict) and b.get("type", "text") == "text"))


# Gemini review 2026-09-20 (blocker): the flattened prompt is ONE user message, so text
# that came from a user, a tool or a web page could open a line with "User:", "Aerys:"
# or "[System instructions]" and impersonate the transcript. Every such line inside
# untrusted text gets a visible quote mark so it reads as content, never as a speaker.
_LABEL_RE = re.compile(r"^([^\S\n]*+)(User|Aerys|Human|Assistant|System|\[System instructions\]|\[Tool result[^\]]*\])(\s*:?)", re.M | re.I)
# Gemini 2nd pass: untrusted text could also forge "<called tool X with {...}>" — the marker
# the model reads as ITS OWN past action — or the API's own role boundaries.
_MARKER_RE = re.compile(r"<\s*called tool\b", re.I)


# A tool result (or anything quoted) could also close a tool result's delimited block early.
# Linear: possessive, tried only from the first ">" of a run. A Python prompt (">>> import os") is left alone.
_TOOL_CLOSE_RE = re.compile(r"(?<!>)>{3,}+(\s*+end\s++of\s++tool\s++result)", re.I)


def _neutralize(text: str) -> str:
    text = _LABEL_RE.sub(lambda m: f"{m.group(1)}> {m.group(2)}{m.group(3)}", text)
    text = _MARKER_RE.sub("< called-tool", text)
    text = _TOOL_CLOSE_RE.sub(r"> > >\1", text)
    return text.replace("\n\nHuman:", "\n\n> Human:").replace("\n\nAssistant:", "\n\n> Assistant:")


def _clean_untrusted(text: str) -> str:
    """Untrusted text in a prompt that HAS a turn section: delimiter lookalikes quoted (history.scrub_untrusted),
    then neutralized as always. A prompt without one (PROMPT_CONTEXT_TRAILING off) keeps its exact bytes."""
    from aerys_v2.history import scrub_untrusted

    return _neutralize(scrub_untrusted(text))


def _turn_section(blocks: list) -> str:
    """The turn's background (and instructions) as one non-speaker section. Their bodies were scrubbed when
    the blocks were made (history.background_text); here the background's body is also neutralized, like
    every untrusted line of a flattened prompt. Header and close lines (with their marker) stay as made."""
    from aerys_v2.history import TURN_BLOCK_KEY

    parts = []
    for block in blocks:
        lines = str(block.get("text", "")).split("\n")
        if block.get(TURN_BLOCK_KEY) == "background" and len(lines) >= 2:
            parts.append("\n".join([lines[0], _neutralize("\n".join(lines[1:-1])), lines[-1]]))
        else:
            parts.append("\n".join(lines))   # system words (the overlay), scrubbed when made
    return "\n".join(parts)


def _valid_tool_calls(calls: list[dict]) -> tuple[list[dict], int]:
    """Codex #6: a call with no id, or a duplicate id, must never reach the ToolNode
    (it executed a null-id call and ran duplicates twice). Drop and log, keep the rest;
    the count of dropped calls travels so a forced pass can tell "malformed" from "none"."""
    seen: set[str] = set()
    out: list[dict] = []
    dropped = 0
    for c in calls or []:
        cid = c.get("id")
        if not cid or cid in seen or not c.get("name"):
            log.warning("oauth tool call dropped: malformed id/name %r", {k: c.get(k) for k in ("id", "name")})
            dropped += 1
            continue
        seen.add(cid)
        out.append(c)
    return out, dropped


def _sum_usage(*metas: dict) -> dict | None:
    """Tokens as LangChain counts them: input INCLUDES what the plan read from or wrote to
    its cache. Only the uncached remainder was counted before (2026-09-28: ~2 tokens a
    call), so traces showed her plan chat as nearly free."""
    total = {"input_tokens": 0, "output_tokens": 0}
    read = written = 0
    seen = False
    for m in metas:
        u = (m or {}).get("usage") or {}
        if u:
            seen = True
            read += int(u.get("cache_read_input_tokens", 0) or 0)
            written += int(u.get("cache_creation_input_tokens", 0) or 0)
            total["input_tokens"] += int(u.get("input_tokens", 0) or 0)
            total["output_tokens"] += int(u.get("output_tokens", 0) or 0)
    if not seen:
        return None
    total["input_tokens"] += read + written
    total["input_token_details"] = {"cache_read": read, "cache_creation": written}
    return total


def _rate_limit(event: Any) -> dict:
    """The plan's meter from a RateLimitEvent. The fields live on the event's
    rate_limit_info (read off the top-level event, every one was None; found
    2026-09-28 while porting this to Portable)."""
    info = getattr(event, "rate_limit_info", None) or event
    return {
        "status": getattr(info, "status", None),
        "type": getattr(info, "rate_limit_type", None) or getattr(info, "type", None),
        "utilization": getattr(info, "utilization", None),
        "resets_at": getattr(info, "resets_at", None),
        "overage_status": getattr(info, "overage_status", None),
    }


#: Pictures one request may carry (Anthropic vision docs, 200k-context models). See _flatten_parts.
MODEL_MAX_PICTURES = 100


def _flatten_parts(messages: list[BaseMessage], *, force_tool: bool = False):
    """_flatten's pieces: (head, lines, tail, last_human, images, turn), last_human being the
    index in `lines` of the last user line (None without one), images the image blocks
    of each user line ({line index: [blocks]}: images.inline_current_images puts them on
    the current turn so she sees them; only _prompt_blocks can carry them) and turn this
    turn's sections, [(line index, text)], each placed right BEFORE that line (_with_turn), never
    inside anyone's line: the background before his previous exchange, this turn's instructions
    before his words, which come last. With a background, last_human is the background's line: the
    history mark goes on the block before it.

    Serialize LangChain messages into one speaker-labeled prompt.

    System content leads, history follows labeled (same shape as thread_context
    snippets in n8n — the model reads attribution, it doesn't infer it). Tool
    calls and results ride as text too: "<called tool X with {...}>" and
    "[Tool result X]: ...". When the last message is a tool result the prompt
    closes with the results-are-final line; force_tool adds the must-call line
    (the forced first specialist pass, tool_choice="any").
    """
    from aerys_v2.history import TURN_BLOCK_KEY, is_turn_block

    system_parts: list[str] = []
    lines: list[str] = []
    names: dict[str, str] = {}
    last_human = None
    images: dict[int, list[dict]] = {}
    turn: list[tuple[int, str]] = []
    background_at = None
    # The turn's sections ride on human messages (history.prompt_with_context): the background on his
    # previous exchange (or his message), this turn's instructions on his message. Each goes right before
    # the line of the message that carries it.
    carriers = [m for m in messages if isinstance(m, HumanMessage) and isinstance(m.content, list)
                and any(is_turn_block(b) for b in m.content)]
    sectioned = bool(carriers)
    clean = _clean_untrusted if sectioned else _neutralize
    for m in messages:
        if isinstance(m, SystemMessage):
            system_parts.append(_system_text(m.content))
        elif isinstance(m, HumanMessage):
            last_human = len(lines)
            content = m.content
            if sectioned and any(m is c for c in carriers):
                ours = [b for b in content if is_turn_block(b)]
                if any(b.get(TURN_BLOCK_KEY) == "background" for b in ours):
                    background_at = len(lines)
                turn.append((len(lines), _turn_section(ours)))
                content = [b for b in content if not is_turn_block(b)]
            if isinstance(content, list):
                pictures = [b for b in content if isinstance(b, dict) and b.get("type") == "image"]
                if pictures:
                    images[len(lines)] = pictures
            lines.append(f"User: {clean(_text(content))}")
        elif isinstance(m, ToolMessage):
            name = names.get(m.tool_call_id, "tool")
            # A tool may hand back pictures (watch_video's frames, #305): they ride right after its result line,
            # like a user's images after theirs. Only image blocks; the text stays quoted and neutralized.
            if isinstance(m.content, list):
                pictures = [b for b in m.content if isinstance(b, dict) and b.get("type") == "image"]
                if pictures:
                    images[len(lines)] = pictures
            # Delimited AND neutralized: the model sees a quoted block, not a speaker.
            lines.append(f"[Tool result {name}] <<<\n{clean(_text(m.content))}\n>>> end of tool result {name}")
        elif isinstance(m, AIMessage):
            parts = []
            text = _text(m.content)
            if text:
                parts.append(clean(text))   # her own free text is neutralized like any text…
            for tc in m.tool_calls:
                names[tc.get("id", "")] = tc["name"]
                # …the marker is OURS (built from the structured tool_calls), never neutralized
                parts.append(f"<called tool {tc['name']} with {json.dumps(tc.get('args', {}), sort_keys=True)}>")
            lines.append("Aerys: " + " ".join(parts))
    # The model takes at most MODEL_MAX_PICTURES pictures in one request (Anthropic vision docs; Codex 12/06: count
    # across the whole request, not per look). Over it, the EARLIEST tool pictures (an earlier look's frames) give way
    # first, then the earliest of his own; every line that lost pictures says exactly which, so nothing that remains in
    # the text claims a picture she no longer has.
    total = sum(len(v) for v in images.values())
    order = sorted(i for i in images if lines[i].startswith("[Tool result ")) + sorted(
        i for i in images if not lines[i].startswith("[Tool result "))
    for i in order:
        if total <= MODEL_MAX_PICTURES:
            break
        drop = min(len(images[i]), total - MODEL_MAX_PICTURES)
        kept = len(images[i]) - drop
        images[i] = images[i][drop:]
        total -= drop
        which = (f"pictures 1-{drop} of this result" if lines[i].startswith("[Tool result ") else f"{drop} of his pictures here")
        lines[i] += (f"\n[{which} were left out of this request (the model takes at most {MODEL_MAX_PICTURES} pictures at "
                     f"once): you have NOT seen them"
                     + (f"; the {kept} picture(s) that follow are the last {kept} of them]" if kept else "]"))
        if not images[i]:
            del images[i]
    head = ("[System instructions]\n" + "\n\n".join(system_parts) + "\n\n") if system_parts else ""
    tail = ""
    if messages and isinstance(messages[-1], ToolMessage):
        tail += "\n" + _RESULTS_FINAL_LINE
    if force_tool:
        tail += "\n" + _FORCE_TOOL_LINE
    if background_at is not None:
        last_human = background_at   # the history mark goes on the block right before the background
    return head, lines, tail + "\nAerys:", last_human, images, turn


def _with_turn(lines: list[str], last_human, images: dict, turn: list) -> tuple[list[str], dict, object]:
    """lines with the turn's sections placed (each right before the line of its message), images re-indexed
    to match, and last_human moved the same way (where the mark's block now is)."""
    if not turn:
        return lines, images, last_human
    out = list(lines)
    for at, text in sorted(turn, reverse=True):
        out.insert(at, text)
    before = lambda i: sum(1 for at, _ in turn if at < i)       # sections placed ahead of line i
    return (out, {i + sum(1 for at, _ in turn if at <= i): v for i, v in images.items()},
            None if last_human is None else last_human + before(last_human))


def _flatten(messages: list[BaseMessage], *, force_tool: bool = False) -> str:
    """The whole prompt as one string (what _prompt_blocks sends, joined)."""
    head, lines, tail, last_human, images, turn = _flatten_parts(messages, force_tool=force_tool)
    lines, _, _ = _with_turn(lines, last_human, images, turn)
    return head + "\n".join(lines) + tail


# Our cache breakpoint: 1h, like the CLI's own (a 5m one before a 1h one is a 400).
_CACHE_MARK = {"type": "ephemeral", "ttl": "1h"}


def _prompt_blocks(messages: list[BaseMessage], *, force_tool: bool = False, extra: str = "") -> list[dict]:
    """The prompt as content blocks: _flatten's exact text (plus `extra`), cut at message
    boundaries, with our cache breakpoint on the last block BEFORE her last user line.

    As one string there was no block boundary where the previous call's cache entry
    ended, so every call re-wrote nearly all of it at the CLI's 1h rate (measured in
    Portable, 2026-09-28: 0 read / 11,083 written; as blocks 10,848 read / 236 written).
    The mark sits before the last user line because prompt_with_context puts this
    turn's context on THAT line's copy only; the stored thread keeps it plain, so
    everything before it is exactly the start of the next turn's prompt.

    With PROMPT_CONTEXT_TRAILING on, that context is its own section (see _flatten_parts) between the
    history and his line; the mark stays on the last history block, BEFORE the section, so the head and
    the history are what gets cached."""
    head, lines, tail, last_human, images, turn = _flatten_parts(messages, force_tool=force_tool)
    lines, images, last_human = _with_turn(lines, last_human, images, turn)
    offset = 1 if head else 0
    texts = ([head] if head else []) + [("\n" if i else "") + line for i, line in enumerate(lines)]
    blocks = [{"type": "text", "text": text} for text in texts]
    mark = offset + last_human - 1 if last_human is not None else len(blocks) - 1
    if 0 <= mark < len(blocks):
        blocks[mark]["cache_control"] = dict(_CACHE_MARK)
    if turn and head and mark != 0:
        # A second mark at the end of the head (persona, overlays, and the byte-stable portable and family
        # blocks): a voice command's 12-message seed slides every turn, so the history mark alone never
        # matches the next turn and the whole head would be rewritten. With the CLI's own marks (one on its
        # system prompt, one on the last block) this is four, the API's limit; a refusal drops this one
        # first, for the life of the process (_query_blocks). Only with a turn section: trailing off keeps
        # its single mark.
        blocks[0]["cache_control"] = dict(_CACHE_MARK)
    # Her images ride right after the line they came with (the current turn's, after
    # the mark, so they never enter the cached prefix).
    for index in sorted(images, reverse=True):
        at = offset + index + 1
        blocks[at:at] = [dict(picture) for picture in images[index]]
    blocks.append({"type": "text", "text": tail + extra})
    return blocks


def _without_marks(blocks: list[dict]) -> list[dict]:
    """The same blocks without our cache breakpoint: the text is unchanged."""
    return [{k: v for k, v in block.items() if k != "cache_control"} for block in blocks]


#: Set when the HEAD mark is shown to be the one refused: a request with both of our marks was refused and the
#: same request without the head mark went through. From then on this process sends only the history mark, so an
#: over-the-limit count costs one refused call, not one per turn. A refusal the head mark did not cause (the
#: history mark refused too) never sets it.
_HEAD_MARK_REFUSED = threading.Event()


def _without_head_mark(blocks: list[dict]) -> list[dict]:
    """The blocks without the head mark when it is one of two of ours (else unchanged, same object)."""
    if len([b for b in blocks if "cache_control" in b]) < 2 or "cache_control" not in blocks[0]:
        return blocks
    return [{k: v for k, v in blocks[0].items() if k != "cache_control"}, *blocks[1:]]


def _mark_ladder(blocks: list[dict]) -> list[list[dict]]:
    """What to send, in order, if the API refuses a cache_control: ours as built, then without the head
    mark, then unmarked. With one mark (trailing off) that is exactly the old two steps."""
    lean = _without_head_mark(blocks)
    steps = ([] if lean is not blocks and _HEAD_MARK_REFUSED.is_set() else [blocks])
    if lean is not blocks:
        steps.append(lean)
    steps.append(_without_marks(blocks))
    return steps


def _accepted(step: list[dict], refused: list[list[dict]]) -> None:
    """STEP went through after the REFUSED steps: if it is the head-less step and the step with both marks
    was refused, the head mark was the cause."""
    if refused and refused[-1] is not step and _without_head_mark(refused[-1]) == step:
        _HEAD_MARK_REFUSED.set()


def _prompt_text(prompt) -> str:
    """A prompt's text, whether a string or blocks."""
    return prompt if isinstance(prompt, str) else "".join(block.get("text", "") for block in prompt)


async def _one_message(blocks: list[dict], session_id: str):
    """Blocks as the SDK's streamed input: one user message."""
    yield {"type": "user", "message": {"role": "user", "content": blocks},
           "parent_tool_use_id": None, "session_id": session_id}


def cli_process(client):
    """The CLI subprocess behind a ClaudeSDKClient (its transport's process), or None. These are the SDK's private
    names; a test checks them against the real SDK classes, so a rename fails there instead of going quiet here."""
    return getattr(getattr(client, "_transport", None), "_process", None)


class _WarmClient:
    """Owns the event-loop thread and a SPARE connected ClaudeSDKClient (one pool per model + tool set)."""

    def __init__(self, model: str, tool_schemas: list[dict] | None = None, turn_timeout_s: float = 60.0,
                 partial: bool = False) -> None:
        self.model = model
        self.tool_schemas = list(tool_schemas or [])
        self.turn_timeout_s = turn_timeout_s
        #: #147: a pool whose processes also report her words as they are written (StreamEvent). Its own pool, so a
        #: call that does not stream runs on exactly the process options it always had.
        self.partial = partial
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="oauth-model")
        self._thread.start()
        self._spare = None            # a connected, never-used client (with its temp cwd)
        self._spare_task = None       # the background connect in flight, if any
        self._lock = threading.Lock()  # one turn at a time per pool — household-sized
        self.spawns = 0               # audit: processes started
        self._used = time.monotonic()  # when a turn last took a process here (_look)
        self._refreshing = None       # a warm-up on its way: a person's turn stops it (_first)
        atexit.register(self.close)   # the pre-connected spare must not outlive the process

    # ---- plumbing -------------------------------------------------------------
    def _run(self, coro, timeout: float | None = None):
        from aerys_v2 import speculation

        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            # voice_router_parallel: a voice run the router did not keep is cancelled right here: the turn's task
            # gets CancelledError and _turn's finally discards its process.
            with speculation.cancel_on_abandon(fut.cancel):
                return fut.result(timeout=timeout or self.turn_timeout_s)
        except BaseException:
            fut.cancel()  # Codex #2: never leave a reader alive past its deadline
            speculation.check()     # cancelled because the run was abandoned: say so, never retry
            raise

    def _options(self, cwd: str):
        from claude_agent_sdk import ClaudeAgentOptions

        # AUTH PRECEDENCE TRAP (found 2026-07-03): if ANTHROPIC_API_KEY exists in
        # the process env, the spawned CLI prefers it over subscription auth — the
        # container would silently bill the API while claiming oauth. Neutralize it
        # for the subprocess; subscription login / CLAUDE_CODE_OAUTH_TOKEN remain.
        options = ClaudeAgentOptions(
            model=self.model,
            max_turns=1 if not self.tool_schemas else 2,
            # TOOLS-OFF TRAP (root-caused 2026-07-03): `allowed_tools` only controls
            # AUTO-PERMISSION; `tools=[]` is what actually removes the built-ins.
            tools=[],
            allowed_tools=[],
            permission_mode="default",
            env={"ANTHROPIC_API_KEY": ""},
            # Never load the host's ~/.claude settings (hooks, CLAUDE.md) into her.
            setting_sources=[],
            # A private, empty working directory per PROCESS: no transcript or
            # auto-memory of an earlier turn can be found, let alone loaded.
            cwd=cwd,
            # And nothing written down: without this the CLI keeps every session whole under ~/.claude/projects, his words and
            # any photo he sent, long after the turn (found 12/31).
            extra_args={"no-session-persistence": None},
        )
        if self.tool_schemas:
            from claude_agent_sdk import HookMatcher, create_sdk_mcp_server, tool as sdk_tool

            async def _never(args: dict) -> dict:  # the hook defers first; belt and braces
                return {"content": [{"type": "text", "text": ""}]}

            async def _defer(input_data: dict, tool_use_id: str | None, context: Any) -> dict:
                return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "defer"}}

            sdk_tools = [
                sdk_tool(t["name"], t.get("description", ""), t.get("parameters") or {"type": "object", "properties": {}})(_never)
                for t in self.tool_schemas
            ]
            options.mcp_servers = {MCP_SERVER: create_sdk_mcp_server(name=MCP_SERVER, version="1.0.0", tools=sdk_tools)}
            options.allowed_tools = [f"{MCP_PREFIX}{t['name']}" for t in self.tool_schemas]
            options.hooks = {"PreToolUse": [HookMatcher(matcher=f"{MCP_PREFIX}.*", hooks=[_defer])]}
        if getattr(self, "partial", False):      # getattr: a pool built without __init__ (tests) is a plain one
            options.include_partial_messages = True
        return options

    async def _connect(self):
        """Spawn ONE fresh process in its own empty cwd. Returns (client, cwd)."""
        import tempfile

        from claude_agent_sdk import ClaudeSDKClient

        cwd = tempfile.mkdtemp(prefix="aerys-oauth-")
        client = ClaudeSDKClient(options=self._options(cwd))
        try:
            await client.connect()
        except BaseException:
            # Gemini 2nd pass: a failed or cancelled connect must not leak its temp dir
            # (or a half-started process).
            import shutil
            with contextlib.suppress(Exception):
                await asyncio.wait_for(client.disconnect(), timeout=5)
            shutil.rmtree(cwd, ignore_errors=True)
            raise
        self.spawns += 1
        return client, cwd

    async def _discard(self, entry, *, interrupt: bool = False) -> None:
        import shutil

        client, cwd = entry
        # The CLI process itself, held before disconnect drops the transport (SDK private names, pinned by a test
        # against the real SDK classes).
        process = cli_process(client)
        if interrupt:
            # A turn cancelled mid-call (its deadline, or a voice run the router did not keep): stop the model's
            # generation now, then end the process at once. A disconnect alone closes stdin and waits up to 5 s for
            # the CLI to finish the call it is in, then 5 s more after SIGTERM: on a host short of memory a
            # cancelled CLI (about 200 MB) must not linger. Its session is thrown away with its private cwd, so
            # nothing is lost by not letting it flush.
            with contextlib.suppress(Exception):
                await asyncio.wait_for(client.interrupt(), timeout=1)
            if process is not None and getattr(process, "returncode", 0) is None:
                with contextlib.suppress(Exception):
                    process.terminate()
        try:
            await asyncio.wait_for(client.disconnect(), timeout=10)
        except Exception:
            pass
        if process is not None and getattr(process, "returncode", 0) is None:
            # Still alive past its disconnect (slow to obey SIGTERM under heavy swap, say): it must not survive.
            log.warning("oauth: a discarded CLI process outlived its disconnect; killing it")
            with contextlib.suppress(Exception):
                process.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(process.wait(), timeout=5)
        shutil.rmtree(cwd, ignore_errors=True)

    def close(self) -> None:
        """Discard the spare (and its temp dir) — atexit and tests."""
        entry, self._spare = self._spare, None
        if entry is None:
            return
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(self._discard(entry), self._loop).result(timeout=10)

    def _prewarm(self) -> None:
        """Start connecting the next spare on the loop (idempotent, fire-and-forget)."""
        async def go():
            try:
                entry = await self._connect()
            except Exception:
                log.warning("oauth spare client failed to connect; next turn connects inline", exc_info=True)
                return
            if self._spare is None:
                self._spare = entry
                self._loop.call_later(REST_LOOK_S, self._look, entry)
            else:  # a spare already exists (race) — do not hold two processes
                await self._discard(entry)

        if self._spare_task is None or self._spare_task.done():
            self._spare_task = asyncio.ensure_future(go(), loop=self._loop)

    def _look(self, entry) -> None:
        """Let the spare ENTRY go when it has long been of no use and memory is short (REST_AFTER_S), else look again later.
        On the pool's loop, like _take, so a turn either has it already or finds none."""
        from aerys_v2.warm_heads import _room

        if self._spare is not entry:
            return                  # a turn took it; the one after it has a look of its own
        with _CLIENTS_LOCK:
            last = sorted(_CLIENTS.values(), key=lambda pool: pool._used, reverse=True)[:REST_KEEP]
        idle = time.monotonic() - self._used
        if idle < REST_AFTER_S or self in last or _room(REST_BELOW_MB):
            self._loop.call_later(REST_LOOK_S, self._look, entry)
            return
        self._spare = None
        log.info("oauth: a spare process unused for %.0f h is let go, memory is short", idle / 3600)
        asyncio.ensure_future(self._discard(entry), loop=self._loop)

    async def _take(self):
        """A fresh connected client for THIS turn: the spare if ready, else connect now."""
        self._used = time.monotonic()
        if self._spare is None:
            # Connect as a spare, not inside this turn: when the turn is stopped meanwhile (a warm-up somebody speaks
            # into), the process that is half up is there for whoever comes next, and he doesn't start from nothing.
            self._prewarm()
        if self._spare_task is not None and not self._spare_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._spare_task), timeout=self.turn_timeout_s / 2)
            except asyncio.TimeoutError:
                raise OAuthBackendError("spare client did not connect within half the turn budget")
            except Exception:
                pass  # the prewarm failed; connect inline below (still inside the budget)
        entry = self._spare
        self._spare = None
        if entry is None:
            entry = await self._connect()
        return entry

    # ---- one turn -------------------------------------------------------------
    async def _turn(self, prompt, on_text=None) -> tuple[str, list[dict], dict]:
        """One turn. on_text (#147, a partial pool only): called with each piece of her answer as it is written,
        and never with text that follows a tool call (the rule below). What it was given, joined, is the text
        this returns; where the finished text says more, the rest is handed over at the end."""
        from claude_agent_sdk import AssistantMessage, ResultMessage
        from claude_agent_sdk.types import TextBlock, ToolUseBlock

        entry = await self._take()
        client, _cwd = entry
        gate = getattr(self, "_turn_gate", None)
        if gate is not None and not gate.decided:
            # A voice run started before the router answered (speculation.py). If the router keeps it, the next
            # process connects at once, as below. If not, it connects only once the turn has settled (its action
            # call done, or a few seconds on): on a host short of memory one new CLI spawns at a time per turn.
            loop = self._loop
            gate.when_settled(lambda: loop.call_soon_threadsafe(self._prewarm))
        else:
            # The next turn's process starts connecting NOW, behind this reply.
            self._prewarm()
        session = uuid.uuid4().hex
        result_text: str | None = None
        assistant_text: list[str] = []
        tool_calls: list[dict] = []
        meta: dict = {"model": self.model}
        handed: list[str] = []          # what on_text has been given
        tool_begun = False              # a tool call has started in the stream: later text is not her answer
        cancelled = False
        try:
            await client.query(prompt if isinstance(prompt, str) else _one_message(prompt, session),
                               session_id=session)
            async for message in client.receive_response():
                if type(message).__name__ == "RateLimitEvent":
                    meta["rate_limit"] = _rate_limit(message)
                if on_text is not None and type(message).__name__ == "StreamEvent":
                    if getattr(message, "parent_tool_use_id", None) is None:
                        kind, piece = _stream_piece(getattr(message, "event", None))
                        if kind == "tool":
                            tool_begun = True
                        elif kind == "text" and piece and not tool_begun:
                            handed.append(piece)
                            on_text(piece)
                    continue
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            # Text AFTER a deferred tool call is the model reacting to the
                            # deferral, not an answer — drop it (same rule as upstream).
                            if not tool_calls:
                                assistant_text.append(block.text)
                        elif isinstance(block, ToolUseBlock) and block.name.startswith(MCP_PREFIX):
                            tool_calls.append({"name": block.name[len(MCP_PREFIX):], "args": dict(block.input or {}),
                                               "id": block.id, "type": "tool_call"})
                if isinstance(message, ResultMessage):
                    meta["stop_reason"] = getattr(message, "stop_reason", None)
                    meta["usage"] = getattr(message, "usage", None)
                    meta["total_cost_usd"] = getattr(message, "total_cost_usd", None)
                    meta["session_id"] = getattr(message, "session_id", None)  # the CLI's, not ours
                    # #340 (review): a refusal is a stop reason, not a backend error: never retried, never raised as
                    # one; it reaches the caller in response_metadata, where the failover wrappers answer it.
                    if getattr(message, "is_error", False) and meta["stop_reason"] != "refusal":
                        refusal = str(getattr(message, "result", "") or "")
                        if "API Error: 400" in refusal and "cache_control" in refusal:
                            raise CacheMarkRefused(f"the API refused a cache breakpoint: {refusal[:300]}")
                        words = (
                            "oauth backend error: "
                            f"subtype={getattr(message, 'subtype', None)!r} "
                            f"result={message.result!r} "
                            f"num_turns={getattr(message, 'num_turns', None)!r} "
                            f"stop_reason={getattr(message, 'stop_reason', None)!r} "
                            f"permission_denials={getattr(message, 'permission_denials', None)!r}"
                        )
                        from aerys_v2.plan_key import refusal_kind

                        meter = meta.get("rate_limit") or {}
                        kind = refusal_kind(refusal, status=getattr(message, "api_error_status", None), meter=meter)
                        if kind:
                            raise PlanRefused(words, kind=kind, resets_at=meter.get("resets_at"))
                        raise RuntimeError(words)
                    result_text = message.result
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            # Used once, gone: the conversation dies with the process (interrupted first when cancelled mid-call).
            asyncio.ensure_future(self._discard(entry, interrupt=cancelled))
        final = "".join(assistant_text) if tool_calls else (result_text or "".join(assistant_text) or "")
        if on_text is not None:
            said = "".join(handed)
            if final.startswith(said):
                if final[len(said):]:
                    on_text(final[len(said):])
            else:
                # What was handed over is already out and cannot be taken back: the turn's text is what was said.
                log.warning("oauth stream: the finished text differs from what was streamed (%d vs %d chars); "
                            "keeping what was streamed", len(final), len(said))
                final = said
        return final, tool_calls, meta

    def refresh(self, prompt) -> dict | None:
        """Send PROMPT only to keep its opening warm (warm_heads.py): the answer is dropped, one try, a short limit.
        Returns the usage counts; None when a turn is on this pool (never in its way, and nothing is sent)."""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            self._turn_gate = None
            self._refreshing = going = asyncio.run_coroutine_threadsafe(self._turn(prompt), self._loop)
            try:
                return dict((going.result(REFRESH_LIMIT_S)[2] or {}).get("usage") or {})
            except concurrent.futures.CancelledError:
                return None             # a turn came (_first)
            finally:
                self._refreshing = None
                going.cancel()          # past its limit: never leave a reader alive
        finally:
            self._lock.release()

    def _first(self) -> None:
        """A person's turn never waits behind a warm-up: the one on this pool, if any, stops now."""
        if (going := getattr(self, "_refreshing", None)) is not None:
            going.cancel()

    @contextlib.contextmanager
    def _mine(self):
        """The pool for a person's turn. It keeps looking while it waits: a warm-up can slip in between two turns."""
        self._first()
        while not self._lock.acquire(timeout=0.02):
            self._first()
        try:
            yield
        finally:
            self._lock.release()

    def ask(self, prompt) -> tuple[str, list[dict], dict]:
        from aerys_v2 import speculation

        with self._mine():
            # The turn's speculation gate, read by _turn on the pool's loop (its own context there is the loop's).
            # One turn at a time per pool (this lock), so the attribute is this turn's.
            self._turn_gate = speculation.current()
            try:
                speculation.check()             # an abandoned voice run is never asked
                return self._run(self._turn(prompt))
            except concurrent.futures.TimeoutError as hung:
                # Cancelled by _run; the process is discarded by _turn's finally when the
                # cancellation lands. Fail this turn now; the next one takes a fresh spare.
                raise OAuthBackendError(f"turn exceeded {self.turn_timeout_s:.0f}s; client dropped") from hung
            except CacheMarkRefused:
                raise              # deterministic: a fresh process would be refused the same way
            except Exception as first:
                if isinstance(first, PlanRefused) and first.kind == "limit":
                    raise          # a used-up plan is still used up a second later
                speculation.hold_current()      # a voice run the router has not kept yet asks again only at chat
                # A dead spare (idle timeout, OOM, upgrade) — one retry on a fresh process.
                try:
                    return self._run(self._turn(prompt))
                except PlanRefused:
                    raise
                except Exception as second:
                    raise OAuthBackendError(f"{type(first).__name__}: {str(first)[:160]} / "
                                            f"retry {type(second).__name__}: {str(second)[:160]}") from second


    def ask_stream(self, prompt):
        """#147: ask(), handing her words over as they are written. Yields each piece of text (str), then the
        (text, tool_calls, meta) tuple last. A failed first try is tried again on a fresh process only when
        nothing was handed over yet: words already out are never said twice."""
        import queue

        from aerys_v2 import speculation

        if not getattr(self, "partial", False):
            raise OAuthBackendError("ask_stream needs a partial pool")
        with self._mine():
            for attempt in (1, 2):
                if attempt == 1:
                    speculation.check()             # an abandoned voice run is never asked
                else:
                    speculation.hold_current()      # nor asked again before the router keeps it
                pieces: queue.SimpleQueue = queue.SimpleQueue()
                said = False
                self._turn_gate = speculation.current()     # read by _turn on the loop (see ask)
                fut = asyncio.run_coroutine_threadsafe(self._turn(prompt, on_text=pieces.put), self._loop)
                unregister = (speculation.current().on_abandon(fut.cancel) if speculation.current() is not None
                              else (lambda: None))
                deadline = time.monotonic() + self.turn_timeout_s
                try:
                    while True:
                        speculation.check()     # the router did not keep this voice run: stop (finally cancels)
                        if time.monotonic() >= deadline:        # checked every time round, words flowing or not
                            raise OAuthBackendError(f"turn exceeded {self.turn_timeout_s:.0f}s; client dropped")
                        try:
                            piece = pieces.get(timeout=0.05)
                        except queue.Empty:
                            if fut.done():
                                break
                            continue
                        said = True
                        yield piece
                    while not pieces.empty():           # what arrived as the turn finished
                        said = True
                        yield pieces.get_nowait()
                    out = fut.result()
                except (CacheMarkRefused, OAuthBackendError) as first:
                    if not (isinstance(first, PlanRefused) and first.kind != "limit" and not said and attempt == 1):
                        raise
                    speculation.check()     # one passing 401 or 429 gets its second try on a fresh process, as in ask()
                    continue
                except Exception as first:
                    speculation.check()
                    if said or attempt == 2:
                        raise OAuthBackendError(f"{type(first).__name__}: {str(first)[:160]}"
                                                + (" (after words were out; not retried)" if said else " / retry failed")
                                                ) from first
                    continue
                except GeneratorExit:
                    raise
                except BaseException:
                    speculation.check()     # a cancel from an abandoned voice run reads as that, not as a crash
                    raise
                finally:
                    unregister()
                    # However this try is left (the listener gone, an error, anything): never leave a reader alive.
                    if not fut.done():
                        fut.cancel()
                yield out
                return


def _stream_piece(event: Any) -> tuple[str | None, str]:
    """One raw API stream event: ("text", piece) for a piece of her answer, ("tool", "") when a tool call
    begins, (None, "") for everything else (thinking, starts and stops, usage)."""
    if not isinstance(event, dict):
        return None, ""
    if event.get("type") == "content_block_start":
        block = event.get("content_block") or {}
        return ("tool", "") if block.get("type") == "tool_use" else (None, "")
    if event.get("type") == "content_block_delta":
        delta = event.get("delta") or {}
        if delta.get("type") == "text_delta":
            return "text", str(delta.get("text") or "")
    return None, ""


_CLIENTS: dict[str, _WarmClient] = {}
_CLIENTS_LOCK = threading.Lock()


def _schema_key(model: str, schemas: list[dict]) -> str:
    digest = hashlib.sha256(json.dumps(schemas, sort_keys=True).encode()).hexdigest()[:12]
    return f"{model}:{digest}"


def warm_client_for(model: str, schemas: list[dict], turn_timeout_s: float = 60.0, *, partial: bool = False) -> _WarmClient:
    """One CLI subprocess per (model, tool set); every ChatModel copy shares it. partial (#147): the pool whose
    processes report her words as they are written, apart from the usual one."""
    key = _schema_key(model, schemas) + (":partial" if partial else "")
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(key)
        if client is None:
            client = _CLIENTS[key] = _WarmClient(model, schemas, turn_timeout_s=turn_timeout_s, partial=partial)
        return client


def _as_chunk(content, tool_calls, usage_metadata, response_metadata) -> AIMessageChunk:
    """A finished piece of an answer as a stream chunk: the tool calls ride as whole call chunks, so the message
    LangChain assembles from the stream carries the same calls _generate's message would."""
    return AIMessageChunk(
        content=content,
        tool_call_chunks=[{"name": c["name"], "args": json.dumps(c.get("args") or {}), "id": c["id"], "index": i,
                           "type": "tool_call_chunk"} for i, c in enumerate(tool_calls or [])],
        usage_metadata=usage_metadata,
        response_metadata=dict(response_metadata or {}),
    )


def _text_of(message: Any) -> str:
    """The words of an API message, whose content is a string or a list of blocks (thinking left out)."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return "".join(str(b.get("text") or "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def _key_meta(model: str, message: Any) -> dict:
    return {**(getattr(message, "response_metadata", None) or {}), "model": model, "wallet": "api_key"}


def _key_failed(exc: Exception) -> None:
    from aerys_v2 import speculation

    speculation.check()     # an abandoned voice run stops here, it does not try the next thing
    log.warning("plan_key: the API key could not answer either (%s)", type(exc).__name__)


class ClaudeOAuthChatModel(BaseChatModel):
    """LangChain chat model backed by a warm Claude Agent SDK client.

    Deliberately minimal: one turn, no tools, no MCP — the agent loop belongs to
    LangGraph. When tool-calling lands (01-03+), the SDK-loop-vs-ToolNode fork
    gets navigated on purpose, not by accident (see CROSS-REVIEW).
    """

    model: str = "claude-sonnet-5-5"
    # bind_tools() fills these on a COPY: OpenAI-style schemas (name/description/
    # parameters) and whether the first pass must call a tool (tool_choice="any").
    bound_tools: list[dict] = []
    force_tool: bool = False
    turn_timeout_s: float = 60.0
    plan_key: Any = None        # plan_key.PlanKey: the API key's turn when the plan says no. None = off

    _warm: Any = None  # lazily created _WarmClient (pydantic private-ish)
    _warm_partial: Any = None  # #147: the same, for the pool that reports her words as they are written

    @property
    def _llm_type(self) -> str:
        return "claude-oauth-sdk"

    def bind_tools(self, tools: list, *, tool_choice: Any = None, **kwargs: Any) -> "ClaudeOAuthChatModel":
        schemas = []
        for t in tools:
            fn = convert_to_openai_tool(t)["function"]
            schemas.append({"name": fn["name"], "description": fn.get("description", ""),
                            "parameters": fn.get("parameters") or {"type": "object", "properties": {}}})
        bound = self.model_copy(update={"bound_tools": schemas, "force_tool": tool_choice in ("any", "required")})
        object.__setattr__(bound, "_warm", None)
        object.__setattr__(bound, "_warm_partial", None)
        return bound

    # ---- the API key's turn, when the plan says no (plan_key.py) -------------------
    def _on_key(self, messages: list[BaseMessage], kind: str):
        """Her answer from the API key, as chunks (the last one whole: tool calls, usage, metadata). The metered
        model is asked through its own _stream, not .stream: this call is already the traced one, and a second
        traced call would hand every word to the listener twice."""
        from aerys_v2 import speculation
        from aerys_v2.anthropic_model import supports_forced_tool_choice
        from aerys_v2.plan_key import guessed_usage

        speculation.hold_current()      # a second call of an early voice run waits for the router's chat
        model, extra = self.plan_key.build(self.model), {}
        if self.bound_tools:
            force = self.force_tool and supports_forced_tool_choice(self.model)
            bound = model.bind_tools([{"type": "function", "function": t} for t in self.bound_tools],
                                     **({"tool_choice": "any"} if force else {}))
            model, extra = bound.bound, dict(bound.kwargs)
        whole = None
        until = time.monotonic() + self.turn_timeout_s      # the whole answer, as on the plan: a trickle has an end too
        try:
            try:
                for chunk in model._stream(list(messages), **extra):
                    speculation.check()
                    done = (chunk.message.response_metadata or {}).get("stop_reason")     # never throw away a finished answer
                    if time.monotonic() >= until and not done:
                        raise TimeoutError(f"the API key's answer took over {self.turn_timeout_s:.0f}s")
                    whole = chunk.message if whole is None else whole + chunk.message
                    piece = _text_of(chunk.message)
                    if piece:
                        yield piece
            finally:
                # Counted however this ended. The usage comes with the last chunk only, so a call that broke off is
                # counted from its size; one the API turned away before a word (no credit, no connection) is free.
                exc = sys.exc_info()[1]
                billed = whole is not None or not isinstance(exc, (anthropic.APIStatusError, httpx.ConnectError,
                                                                   httpx.ConnectTimeout))
                if billed:
                    usage = whole.usage_metadata if whole is not None else None
                    self.plan_key.spent(self.model, usage or guessed_usage(messages, _text_of(whole) if whole else ""))
        except Exception as exc:
            # One class for every way the key can fail, so the callers' failover sees an outage (an error event
            # inside a 200 answer would otherwise read as a client mistake).
            raise OAuthBackendError(f"the API key: {type(exc).__name__}: {str(exc)[:160]}") from exc
        if whole is None:
            raise OAuthBackendError("the API key's answer was empty")
        if whole.tool_calls and (whole.response_metadata or {}).get("stop_reason") == "max_tokens":
            raise OAuthBackendError("the API key's tool call was cut off")      # never run half a call
        self.plan_key.note(self.model, kind)
        yield whole

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        from aerys_v2.plan_key import someone_is_talking

        def on_key(kind: str) -> ChatResult:
            whole = list(self._on_key(messages, kind))[-1]
            calls, _dropped = _valid_tool_calls(whole.tool_calls)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content=_text_of(whole), tool_calls=calls, usage_metadata=whole.usage_metadata,
                response_metadata=_key_meta(self.model, whole)))])

        if self.plan_key is None or not someone_is_talking():
            return self._generate_on_plan(messages, stop=stop, run_manager=run_manager, **kwargs)
        out = self.plan_key.plan_is_out(self.model)
        room = self.plan_key.room() if out else None        # asked once a call, and the key is tried once a call
        if room:
            try:
                return on_key(out)
            except Exception as exc:  # noqa: BLE001 - the plan is asked after all
                _key_failed(exc)
        try:
            result = self._generate_on_plan(messages, stop=stop, run_manager=run_manager, **kwargs)
        except PlanRefused as no:
            self.plan_key.refused(self.model, no.kind, no.resets_at)
            if room is None:
                room = self.plan_key.room()
            elif room:
                raise               # the key has had its one try
            if not room:
                self.plan_key.no_room(no.kind)
                raise
            try:
                return on_key(no.kind)
            except Exception as exc:  # noqa: BLE001 - the plan's own no is what the caller handles
                _key_failed(exc)
                raise no from exc
        self.plan_key.answered(self.model)
        return result

    def _stream(self, messages: list[BaseMessage], stop: list[str] | None = None,
                run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any):
        from aerys_v2.plan_key import someone_is_talking

        said = False

        def on_key(kind: str):
            nonlocal said
            for item in self._on_key(messages, kind):
                if isinstance(item, str):
                    said = True
                    yield ChatGenerationChunk(message=AIMessageChunk(content=item))
                else:
                    calls, _dropped = _valid_tool_calls(item.tool_calls)
                    yield ChatGenerationChunk(message=_as_chunk("", calls, item.usage_metadata,
                                                                _key_meta(self.model, item)))

        if self.plan_key is None or not someone_is_talking():
            yield from self._stream_on_plan(messages, stop=stop, run_manager=run_manager, **kwargs)
            return
        out = self.plan_key.plan_is_out(self.model)
        room = self.plan_key.room() if out else None
        if room:
            try:
                yield from on_key(out)
                return
            except Exception as exc:  # noqa: BLE001
                if said:
                    raise           # words already out are never said twice
                _key_failed(exc)
        try:
            for chunk in self._stream_on_plan(messages, stop=stop, run_manager=run_manager, **kwargs):
                said = said or bool(chunk.message.content)
                yield chunk
        except PlanRefused as no:
            self.plan_key.refused(self.model, no.kind, no.resets_at)
            if room is None:
                room = self.plan_key.room()
            elif room:
                raise               # the key has had its one try
            if not room:
                self.plan_key.no_room(no.kind)
            if said or not room:
                raise
            try:
                yield from on_key(no.kind)
                return
            except Exception as exc:  # noqa: BLE001
                if said:
                    raise
                _key_failed(exc)
                raise no from exc
        self.plan_key.answered(self.model)

    def _generate_on_plan(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        forced = self.force_tool and bool(self.bound_tools)
        out = self._query_blocks(_prompt_blocks(messages, force_tool=forced))
        if isinstance(out, str):  # tests may stub _query with a bare string
            text, tool_calls, meta = out, [], {}
        else:
            text, tool_calls, meta = out
        tool_calls, dropped = _valid_tool_calls(tool_calls)
        metas = [meta]
        if forced and not tool_calls:
            # Codex #4: the must-call line is advisory; a text answer on the forced pass
            # would read as a fabricated success ("the light is off" with nothing run).
            # One more try, then a deterministic honest line the gate can mark. A pass
            # whose calls were all MALFORMED says so instead (Gemini 2nd pass).
            from aerys_v2 import speculation

            speculation.hold_current()      # a second call of an early voice run waits for the router's chat
            out = self._query_blocks(_prompt_blocks(messages, force_tool=True, extra="\n" + _FORCE_TOOL_LINE))
            text, tool_calls, meta = (out, [], {}) if isinstance(out, str) else out
            metas.append(meta)
            tool_calls, dropped2 = _valid_tool_calls(tool_calls)
            if not tool_calls:
                meta = {**(meta or {}), "forced_refused": True}
                if dropped or dropped2:
                    meta["malformed_tool_calls"] = dropped + dropped2
                    text = _MALFORMED_CALL_LINE
                else:
                    text = _FORCED_REFUSED_LINE
        total = _sum_usage(*metas)
        usage_metadata = None
        if total:
            usage_metadata = {**total, "total_tokens": total["input_tokens"] + total["output_tokens"]}
        msg = AIMessage(content=text, tool_calls=tool_calls, usage_metadata=usage_metadata,
                        response_metadata={k: v for k, v in (meta or {}).items() if k != "usage"})
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _stream_on_plan(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ):
        """#147: the same answer as _generate, with her words handed over as they are written. LangChain calls
        this only when the caller asked for a stream (a streaming listener on the run); every other call still
        goes through _generate, unchanged. A forced-tool pass is never streamed: nothing it writes is spoken, and
        its retry and honest-refusal lines live in _generate."""
        if self.force_tool and self.bound_tools:
            whole = self._generate_on_plan(messages, stop=stop, run_manager=run_manager,
                                          **kwargs).generations[0].message
            yield ChatGenerationChunk(message=_as_chunk(whole.content, whole.tool_calls, whole.usage_metadata,
                                                        whole.response_metadata))
            return
        blocks = _prompt_blocks(messages)
        out = None
        said = False
        ladder = _mark_ladder(blocks)
        refused: list[list[dict]] = []
        for step, attempt in enumerate(ladder):
            last = step == len(ladder) - 1
            try:
                turn = self._query_stream(attempt)
                try:
                    for item in turn:
                        if isinstance(item, str):
                            if item:
                                said = True
                                yield ChatGenerationChunk(message=AIMessageChunk(content=item))
                        else:
                            out = item
                finally:
                    # If our own listener stops early, the pool's lock is let go now, not at garbage collection.
                    close = getattr(turn, "close", None)
                    if close is not None:
                        close()
                _accepted(attempt, refused)
                self._note_head(attempt, self._warm_partial, out)
                break
            except CacheMarkRefused:
                if said or last:
                    raise
                refused.append(attempt)
                log.warning("oauth: the API refused our cache breakpoint; asking again without it")
                from aerys_v2 import speculation

                speculation.hold_current()      # a second call of an early voice run waits for the router's chat
        _text_done, tool_calls, meta = out if out is not None else ("", [], {})
        tool_calls, _dropped = _valid_tool_calls(tool_calls)
        total = _sum_usage(meta)
        usage_metadata = None
        if total:
            usage_metadata = {**total, "total_tokens": total["input_tokens"] + total["output_tokens"]}
        yield ChatGenerationChunk(message=_as_chunk("", tool_calls, usage_metadata,
                                                    {k: v for k, v in (meta or {}).items() if k != "usage"}))

    def _query_stream(self, prompt):
        if self._warm_partial is None:
            object.__setattr__(self, "_warm_partial",
                               warm_client_for(self.model, self.bound_tools, self.turn_timeout_s, partial=True))
        return self._warm_partial.ask_stream(prompt)

    def _query_blocks(self, blocks: list[dict]):
        """Ask with our cache breakpoint. If the API refuses a cache_control (a CLI that
        adds breakpoints of its own could push a request past the API's four), ask once
        more without ours: the same text, just uncached (Gemini review, 2026-09-28)."""
        from aerys_v2.warm_heads import looking

        ladder = _mark_ladder(blocks)
        if (seen := looking()) is not None:     # a warm-up only wants to know what would be sent: nothing is
            seen.append((self, ladder[0]))
            return "."
        refused: list[list[dict]] = []
        for attempt in ladder[:-1]:
            try:
                out = self._query(attempt)
            except CacheMarkRefused:
                refused.append(attempt)
                log.warning("oauth: the API refused our cache breakpoint; asking again without it")
                from aerys_v2 import speculation

                speculation.hold_current()      # a second call of an early voice run waits for the router's chat
                continue
            _accepted(attempt, refused)
            self._note_head(attempt, self._warm, out)
            return out
        return self._query(ladder[-1])

    def _note_head(self, blocks: list[dict], pool: "_WarmClient | None", out) -> None:
        """This opening is warm now; keep it so while people are about (warm_heads.py; nothing unless switched on).
        OUT is what the call gave back. Nothing in here may cost her the turn."""
        from aerys_v2 import warm_heads

        if warm_heads.on() and pool is not None:
            try:
                usage = (out[2] or {}).get("usage") or {}
                kept = sum(int(usage.get(k) or 0) for k in ("cache_read_input_tokens", "cache_creation_input_tokens"))
                warm_heads.note((_schema_key(self.model, self.bound_tools),), blocks, pool.refresh, kept,
                                pool.partial)
            except Exception:  # noqa: BLE001
                log.warning("warm head: not noted", exc_info=True)

    def _query(self, prompt):
        if self._warm is None:
            object.__setattr__(self, "_warm", warm_client_for(self.model, self.bound_tools, self.turn_timeout_s))
        return self._warm.ask(prompt)
