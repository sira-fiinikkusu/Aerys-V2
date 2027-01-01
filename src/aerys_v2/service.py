"""ask() — the single seam every transport calls.

n8n mapping: this is the Execute Workflow boundary into the Core Agent, done as one
function. Discord, Telegram, the voice endpoint, and the CLI will ALL call ask() and
nothing else — so safety rails, auditing, and tracing added here cover every channel
at once (in n8n the same fix had to be patched into each adapter separately).

TOOLS block (Option C hybrid, owner-ratified): ask() optionally takes a router and
an action subgraph. Both None = chat-only, byte-for-byte the old behavior. Both set:

- non-voice threads: router first (sequential) — chat routes to the chat graph,
  action routes to the tool subgraph, whose result becomes the reply.
- voice turns (identity.voice flag — is_voice_turn): PARALLEL-START — the router and
  the chat generation launch concurrently. Router says chat -> the chat result
  (already in flight) is the reply and the router cost vanishes into the
  latency shadow. Router says action -> the caller gets the router's generated
  ack IMMEDIATELY (speakable now, ~3.6s budget intact) while a background
  thread finishes the action and appends the real result to the SAME thread —
  so the next turn's history shows what actually happened, not just the ack.

TIER ROUTING rides the same router verdict: chat routes on TEXT threads carry a
fast/standard/deep tier into the graph (model picked per turn in the chat node);
voice threads stay pinned to standard (ChannelPolicy, locked), and the deep tier
is rationed by the deep_allowed gate — cap reached means the turn quietly runs
standard and the downgrade is logged, never an error to the caller.
"""

import contextlib
import contextvars
import json
import logging
import re
from collections import deque
import random
import threading
import time
import uuid
from dataclasses import dataclass, replace as _replace_decision
from datetime import datetime, timedelta
from typing import Callable
from zoneinfo import ZoneInfo

from langgraph.errors import GraphRecursionError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from aerys_v2.factory import LOCAL_FALLBACK_FIRED, track_local_tool_fallback
from aerys_v2.ambient import (AMBIENT_QUIET_MARKER, QUIET_ACTED, QUIET_ACTED_REPLY, QUIET_MARKER, chose_quiet,
                              only_tags, without_quiet)
from aerys_v2.answer_here import HERE, watched
from aerys_v2.history import window_messages
from aerys_v2.services.location_guard import LOCATION_TURN
from aerys_v2.services.presence import TRAVEL_ZONE
from aerys_v2.tools.remember import CURRENT_TURN_TEXT
from aerys_v2.router import (
    DEFAULT_TIER,
    HANDOFF_MARKER,
    RouteDecision,
    normalize_tier,
    plausibly_asks_for_action,
)
from aerys_v2.services.content_privacy import (
    CONTENT_PRIVACY_KEY,
    PRIVATE,
    PUBLIC,
    SEALED_ROOM_KEY,
    gate_for_room,
    she_started_it,
)
from aerys_v2.state import (HOUSEHOLD_VOICE_ID, VOICE_OWNER_ASSUMED_KEY, Identity, NobodyListening, PendantNotWorn, is_desk_surface,
                              is_lens_surface, is_voice_turn)
from aerys_v2.turns import (
    ACTION_NO_TOOL_CORRECTION,
    build_turn_row, current_trace_id, derive_channel, extract_tool_calls, surface_channel,
)
from aerys_v2.services.context import RECALLED
from aerys_v2.speculation import SpeculationAbandoned, SpeculationGate
from aerys_v2.written_calls import WRITTEN_CALL_MARKER, has_written_call, strip_written_calls
from aerys_v2.reflex import (REFLEX_LAST_REPLY, REFLEX_RECENT, REFLEX_ROOM, REFLEX_SINCE_S, LAST_REFLEX, REFLEX_SURFACE,
                              WithoutWords, error_result, heard_elsewhere)


def _no_words(reflex: object) -> object:
    """The judge's record for the row of a line that wasn't for her: its scores, never a line written about the words."""
    rec = reflex if reflex is not None else LAST_REFLEX.get(None)
    return WithoutWords(rec) if callable(getattr(rec, "collect", None)) else {}


def _direct_silent_ack() -> bool:
    """J8: True when the live decider found a plain device command on this turn
    and the owner's setting says such commands speak no ack."""
    rec = LAST_REFLEX.get(None)
    record = getattr(rec, "record", None)
    return bool(isinstance(record, dict) and record.get("command") and record.get("silent_ack"))


def _direct_device_seed(action_graph: object, seed: list) -> list:
    """Phase 4: carry out the ONE plain device command the live decider found,
    then hand the specialist the executed call so it only has to SPEAK.

    The write goes through the same home_control tool as always (canary
    allowlist, outbox row, HA, read-back), so nothing about safety changes —
    only the 1.2–1.6 s the specialist spent choosing that call is gone. The
    injected tool_call/ToolMessage pair is real history for the audit row and
    the honesty gate, and a "Done:" note keeps a fast clean voice write silent
    exactly as before. A refusal or failure string still reaches the specialist,
    so she says it honestly. No command, no tool, or any error -> the seed is
    returned untouched and the turn runs the old way."""
    rec = LAST_REFLEX.get(None)
    record = getattr(rec, "record", None)
    command = (record or {}).get("command") if isinstance(record, dict) else None
    tool = getattr(action_graph, "home_control_tool", None)
    if not command or tool is None:
        return seed
    direct = record.setdefault("device", {}).setdefault("direct", {})
    try:
        receipt = tool.invoke(dict(command))
        if not isinstance(receipt, str):
            receipt = str(receipt)
    except Exception as exc:  # the tool never raises by contract; belt and braces
        log.warning("direct device command raised — handing the specialist the failure", exc_info=True)
        receipt = f"The {command.get('operation')} on {command.get('entity_id')} FAILED — {exc}"
    from aerys_v2.tools.home_control import KIND_REFUSED

    direct["receipt"] = receipt[:200]
    if getattr(action_graph, "whole_house", False) and receipt.startswith(KIND_REFUSED):
        return seed         # nothing was sent: a fan is for the tool her specialist holds (HA_WHOLE_HOUSE)
    direct["executed"] = True
    call_id = f"direct-{uuid.uuid4().hex[:12]}"
    return [
        *seed,
        AIMessage(content="", tool_calls=[{"id": call_id, "name": "home_control", "args": dict(command)}]),
        ToolMessage(content=receipt, tool_call_id=call_id, name="home_control"),
    ]

log = logging.getLogger(__name__)


# Gap #116: keep empty-reply diagnostics on every chat and action path.
def _log_empty_reply(path: str, thread_id, last_message) -> None:
    content = getattr(last_message, "content", None)
    blocks = (
        [b.get("type") for b in content if isinstance(b, dict)]
        if isinstance(content, list) else type(content).__name__
    ) if last_message is not None else None
    log.warning(
        "%s reply was empty: thread=%s stop_reason=%s blocks=%s",
        path,
        thread_id,
        (getattr(last_message, "response_metadata", None) or {}).get("stop_reason"),
        blocks,
    )


# ── per-message content-privacy tagging (the short-term privacy gate's write half) ──
# Every human turn is tagged 'public'|'private' in additional_kwargs (checkpointer-
# persisted) so the chat node's public-room gate (services.content_privacy) can drop
# private DM content. The tag is set SYNCHRONOUSLY here (public channel -> public;
# anything else -> fail-closed 'private') with ZERO added latency, then RELAXED
# off the hot path by an optional judge — see _reclassify_content_privacy.
def _origin_privacy(identity: Identity | dict | None) -> str:
    """The ingest-time tag. A public channel is public-by-origin (no classification);
    a DM / the owner's private channels start fail-closed 'private' and only ever get
    relaxed to 'public' by a judge that has read the actual content."""
    if (identity or {}).get("house_place") == "shared":
        # #343 (VOICE_HOUSE_ROOM on): a satellite turn in a shared place is answered with the guild's fence, but what
        # was said aloud in the house is still voice: it starts private like every voice line, never public-by-origin
        # (which would let it surface in a Discord channel). The judge may still relax it, as for any voice line.
        return PRIVATE
    return PUBLIC if (identity or {}).get("privacy_context") == "public" else PRIVATE


def _human_turn(
    text: str, origin_privacy: str, msg_id: str, *, sealed_room: str = "", owner_assumed: bool = False
) -> HumanMessage:
    """A tagged HumanMessage with a STABLE id — the id lets the async judge retag THIS
    exact message later (add_messages replaces by id, in place). A turn said in a
    sealed room also carries that room, so it never shows in any other shared room
    (content_privacy.redact_sealed_history). Every writer passes the room it has, the
    retag included: replacing a message by id with a copy that lacked the room would
    quietly unseal it."""
    from aerys_v2.services.said_when import SAID_AT_KEY, TURN_SAID_AT, said_at_now

    # T-6: when it was said, so "tomorrow" is read against that day (services/said_when.py).
    kwargs = {CONTENT_PRIVACY_KEY: origin_privacy, SAID_AT_KEY: TURN_SAID_AT.get() or said_at_now()}
    if sealed_room:
        kwargs[SEALED_ROOM_KEY] = sealed_room
    if owner_assumed:
        # D2/D43: a voice that was his by default only. Kept on the message, so a later turn never
        # counts these words as his own (_remember_window); every writer passes it, the retag included.
        kwargs[VOICE_OWNER_ASSUMED_KEY] = True
    return HumanMessage(content=text, id=msg_id, additional_kwargs=kwargs)


def _owner_assumed(config: dict | None) -> bool:
    """Was this turn his by default only (the unsure band, an untagged or carried voice)?"""
    identity = ((config or {}).get("configurable") or {}).get("identity") or {}
    return bool(identity.get(VOICE_OWNER_ASSUMED_KEY))


def _sealed_room(config: dict | None) -> str:
    """The sealed room this turn is being said in ('' for an ordinary room), read off
    the identity the transport stamped (discord_gateway.sealed_room_for)."""
    identity = ((config or {}).get("configurable") or {}).get("identity") or {}
    return str(identity.get("sealed_room") or "")


# ── v2_turns audit seam (migration 001; recorder wired by factory.turn_recorder_for) ──
# One row per completed ask() turn, on EVERY completion path — chat, action, voice
# chat, voice background action, and the timeout/error exits. Two hard rules:
#   OFF THE HOT PATH — the row is BUILT synchronously here (so trace_id, tool_calls,
#     and latency are captured with the data in hand and inside the turn's OTel span)
#     but WRITTEN on a daemon thread, so the reply returns to the transport without
#     ever waiting on the NAS insert.
#   FAIL-OPEN — building or writing the row can never disturb the turn; both are
#     wrapped so a DB/serialization failure logs and is dropped (the outbox /
#     extraction graceful contract). record_turn=None (dev/CI, no DATABASE_URL)
#     short-circuits the whole thing.
# Cap concurrent audit writer threads. At personal-assistant volume this is never
# neared; it exists as a fuse for a SLOW/DOWN NAS (cross-review hotpath H/M): without
# it, one thread + one fresh DB connection per turn grow without bound while inserts
# hang, marching toward RLIMIT_NPROC / Postgres max_connections until the hot path's
# own DB access on the shared aerys_v2 instance starts failing. Over the cap we DROP
# the audit write (fail-open) rather than pile up — an audit log may lose a row under
# a NAS outage; the live turn may not.
_MAX_INFLIGHT_AUDIT = 32
_audit_inflight = threading.BoundedSemaphore(_MAX_INFLIGHT_AUDIT)


def _reflex_surface(identity: dict, thread_id: str) -> str:
    """The surface label Jev sees — the same enum the audit row records."""
    # Exactly what the turn record has (turns.surface_channel), so the two can never disagree: the desk reads
    # 'desk' here too. Only 'voice' selects the metered model, so the desk stays on the plan.
    return surface_channel(identity, thread_id)


class _ReflexShadow:
    """A per-turn observation; only the audit writer is allowed to collect it."""

    def __init__(self, fn: Callable, text: str, identity: dict, thread_id: str):
        self.started = time.monotonic()
        self.timeout_s = getattr(fn, "timeout_s", .6)
        self.result = {"error": "timeout"}
        self.completed_at = None
        self.router = {"route": None, "tier": None, "unaddressed": None}
        surface = _reflex_surface(identity, thread_id)

        def run():
            try:
                result = fn(text[:2000], {"surface": surface})
                self.result = result if isinstance(result, dict) else {"error": "no result"}
            except Exception as exc:
                self.result = error_result(exc)
            finally:
                self.completed_at = time.monotonic()

        self.thread = None
        try:
            self.thread = threading.Thread(target=_in_ctx(run), daemon=True)
            self.thread.start()
        except Exception as exc:
            self.result = error_result(exc)
            self.completed_at = time.monotonic()
            self.thread = None

    def observe_router(self, decision: RouteDecision) -> None:
        # Keep the original vote: served tier and route can change at later gates.
        self.router = {"route": decision.route, "tier": decision.tier,
                       "unaddressed": decision.unaddressed}

    def collect(self) -> dict:
        if self.thread is not None:
            self.thread.join(max(0, self.timeout_s - (time.monotonic() - self.started)))
        # A slow graph may finish after Jev's deadline. A late answer is still a
        # timeout, even if its worker has finished by the time the audit runs.
        result = self.result
        if self.completed_at is None or self.completed_at - self.started > self.timeout_s:
            result = {"error": "timeout"}
        return {"jev": result, "router": dict(self.router), "mode": "shadow"}


def _safe_record(record_turn: Callable[[dict], None], row: dict) -> None:
    try:
        record_turn(row)
    except Exception:  # pragma: no cover - recorder is already fail-open
        log.warning("v2_turns record failed — turn not audited", exc_info=True)


def _place_marks(configurable: dict, text: str, *replies: object) -> list[str]:
    """Two facts only this moment knows, for the memory worker (12/28, extraction.V2_TURNS_SQL): this line came from his
    glasses and was his own (his_glasses: the row says 'person', the same as the panel), and her reply named an address
    read from his phone (his_place_said). A failure marks nothing: then nothing extra is kept from the glasses."""
    from aerys_v2 import factory
    from aerys_v2.services.location_guard import HIS_PLACE_SAID, says_his_place
    from aerys_v2.state import is_lens_surface
    from aerys_v2.tools.remember import is_his_own_turn

    marks = []
    try:
        identity = configurable.get("identity") or {}
        if (is_lens_surface(identity) and factory._OWNER_ID and str(identity.get("user_id") or "") == str(factory._OWNER_ID)
                and is_his_own_turn(identity, factory._OWNER_ID, thread=str(configurable.get("thread_id") or ""), said=text)):
            marks.append("his_glasses")
    except Exception:
        log.warning("couldn't tell whether this glasses line was his own", exc_info=True)
    if says_his_place(*replies):
        marks.append(HIS_PLACE_SAID)
    return marks


def _fire_turn_record(
    record_turn: Callable[[dict], None] | None,
    config: dict,
    text: str,
    latency_ms: int | None,
    reflex: _ReflexShadow | dict | None = None,
    **fields: object,
) -> None:
    """Build the audit row now (trace/tool/latency captured in-context), write it
    off the hot path. thread_id + identity are read from the per-call config — the
    same S2 channel the graph uses — so the row can never disagree with the turn."""
    # Codex #4: this is the one seam every path ends on, so a capture still
    # 'pending' here gets its terminal outcome: failed (the row carries an error)
    # or answered. The drop/confusion paths set theirs earlier and are kept.
    cap = CURRENT_CAPTURE.get()
    if cap is not None and cap.get("outcome") == "pending":
        cap["outcome"] = "the turn failed" if fields.get("error") else "answered normally"
    if record_turn is None:
        return
    from aerys_v2.factory import REFUSAL_FLAG, TURN_FLAGS

    if REFUSAL_FLAG in (TURN_FLAGS.get() or ()):
        # #340: the primary refused THIS turn (the turn's own flags, never a message from an earlier turn).
        fields["extra_degraded"] = list(dict.fromkeys([*(fields.get("extra_degraded") or []), MODEL_REFUSAL_MARKER]))
    from aerys_v2.plan_key import FLAG as PLAN_KEY_FLAG

    if PLAN_KEY_FLAG in (TURN_FLAGS.get() or ()):       # the plan could not answer; the API key did
        fields["extra_degraded"] = list(dict.fromkeys([*(fields.get("extra_degraded") or []), PLAN_KEY_FLAG]))
    last = (fields.get("messages") or [None])[-1]
    if WRITTEN_CALL_MARKER in (TURN_FLAGS.get() or ()) or (
            isinstance(last, AIMessage) and has_written_call(str(getattr(last, "text", "") or ""))):
        fields["extra_degraded"] = list(dict.fromkeys([*(fields.get("extra_degraded") or []), WRITTEN_CALL_MARKER]))
    if reflex is None:
        # Live mode: the decider left its record on the turn's context (see
        # reflex.live_router_for); nothing is threaded through the call sites.
        reflex = LAST_REFLEX.get(None)
    try:
        configurable = (config or {}).get("configurable") or {}
        outside = configurable.get("outside_text") or {}
        if outside.get("untrusted_read") or outside.get("origin") or (configurable.get("room_sink") or {}).get("outside"):
            fields["extra_degraded"] = list(dict.fromkeys([*(fields.get("extra_degraded") or []), "untrusted_read"]))
        if outside.get("guard_error"):   # the guard itself failed (and refused): a real gap, never by-design
            fields["extra_degraded"] = list(dict.fromkeys([*(fields.get("extra_degraded") or []), "outside_guard_failed"]))
        marks = _place_marks(configurable, text, fields.get("raw_reply"), fields.get("emitted_reply"))
        if marks:
            fields["extra_degraded"] = list(dict.fromkeys([*(fields.get("extra_degraded") or []), *marks]))
        row = build_turn_row(
            thread_id=str(configurable.get("thread_id", "")),
            identity=configurable.get("identity") or {},
            input_text=text,
            latency_ms=latency_ms,
            trace_id=current_trace_id(),
            # What the graph read of the room for THIS turn, via the shared holder.
            room_context=(configurable.get("room_sink") or {}).get("room"),
            reflex=reflex if isinstance(reflex, dict) else None,
            # #330: room words that weren't for her leave nothing behind, not even which memories they matched.
            recalled=None if AMBIENT_QUIET_MARKER in (fields.get("extra_degraded") or ()) else RECALLED.get(None),
            keep_seen=_keeps_seen(configurable.get("identity") or {}, configurable.get("thread_id")),
            **fields,  # type: ignore[arg-type]
        )
    except Exception:
        log.warning("v2_turns row build failed — turn not audited", exc_info=True)
        return

    # Bounded fire-and-forget. The .start() itself was the ONE audit-path line outside
    # a try/except (cross-review hotpath H): under thread exhaustion Thread.start()
    # raises RuntimeError and, unguarded, that unwinds into the live turn and crashes
    # the reply — the exact opposite of the writer's fail-open contract. Acquire a
    # slot first (drop the write if the fuse is blown), and guard the spawn so a failed
    # start can NEVER reach the caller.
    if not _audit_inflight.acquire(blocking=False):
        log.warning(
            "v2_turns audit DROPPED — %d writes already in flight (NAS slow/down?)",
            _MAX_INFLIGHT_AUDIT,
        )
        return

    def _run() -> None:
        try:
            if hasattr(reflex, "collect"):
                # Join only here: even a dropped capture or instant local reply
                # must not wait for the remaining shadow budget.
                try:
                    row["reflex"] = json.dumps(reflex.collect())
                except Exception as exc:
                    row["reflex"] = json.dumps({"jev": error_result(exc),
                                               "router": getattr(reflex, "router", None),
                                               "mode": "error"})
            _safe_record(record_turn, row)
        finally:
            _audit_inflight.release()

    try:
        threading.Thread(target=_in_ctx(_run), daemon=True).start()
    except RuntimeError:  # can't start new thread — fail open, never crash the turn
        _audit_inflight.release()
        log.warning("v2_turns audit thread could not start — turn not audited", exc_info=True)


def wait_for_records(timeout_s: float = 20.0) -> bool:
    """Every turn row already on its way is written (True), or the time ran out. For a process about to exit: its writers
    are daemon threads and die with it (12/24: the one-shot morning note could be missing from her history)."""
    end, held = time.monotonic() + timeout_s, 0
    try:
        for _ in range(_MAX_INFLIGHT_AUDIT):
            if not _audit_inflight.acquire(timeout=max(0.0, end - time.monotonic())):
                return False
            held += 1
        return True
    finally:
        for _ in range(held):
            _audit_inflight.release()


def _his_own_turn(identity: dict) -> bool:
    """#291 (side note 12/08 15:19): what she saw is kept only for the turns her nightly reflection reads: the
    owner's own, never in a sealed room. another household member's, a guest's or a group chat's turns keep none of it."""
    from aerys_v2 import factory          # imported here, as elsewhere in this module: factory imports service

    owner = str(getattr(factory, "_OWNER_ID", "") or "")
    return bool(owner) and str(identity.get("user_id") or "") == owner and not str(identity.get("sealed_room") or "").strip()


def _keeps_seen(identity: dict, thread_id) -> bool:
    """_his_own_turn, and not the health probe (12/08: the sentinel's heartbeat wrote one; its turns are never read)."""
    return _his_own_turn(identity) and derive_channel(str(thread_id or "")) != "sentinel"


#: What her thread keeps of a spoken "never mind": he hears nothing (J10, silent on voice), she knows it was taken back.
CANCEL_KEPT = "(They said never mind, so I dropped it and said nothing.)"


def _keep_the_cancel(graph, config: dict, text: str, privacy: str, human_id, line: str) -> None:
    """A "never mind" belongs in her thread (12/24): without it her own question stayed open, and a later yes to
    something else could be read as the yes to it."""
    try:
        _locked_update_state(
            graph, {"configurable": config["configurable"]},
            {"messages": [_human_turn(text, privacy, human_id, sealed_room=_sealed_room(config),
                                      owner_assumed=_owner_assumed(config)), _action_reply(line, config)]},
            as_node="chat")
    except Exception:
        log.warning("a cancel couldn't be written to the thread", exc_info=True)


def _record_turn_failure(
    record_turn: Callable[[dict], None] | None,
    config: dict,
    text: str,
    started: float | None,
    exc: BaseException,
    *,
    classifier_intent: str | None = None,
    tier: str | None = None,
    tier_override_source: str | None = None,
    base_degraded: list[str] | None = None,
    emitted_reply: str | None = None,
    reflex: _ReflexShadow | None = None,
    messages: list | None = None,
) -> None:
    """One v2_turns row for a turn whose invoke RAISED, fired before the caller
    re-raises OR emits an honest fallback. Degraded marker is 'recursion_limit' for a
    rail trip, else 'turn_failed'; the exception text rides `error`. This is what makes
    the docstring promise — a row on the error exits, not just the timeout exit —
    literally true (cross-review correctness H).

    emitted_reply is set on the FIX-2 path: when the failure is converted to an honest
    rate-limit line the caller returns instead of raising, the row records what the
    user actually heard (no longer NULL) while degraded still carries 'turn_failed'."""
    marker = (
        "recursion_limit" if type(exc).__name__ == "GraphRecursionError" else "turn_failed"
    )
    latency_ms = int((time.monotonic() - started) * 1000) if started is not None else None
    _fire_turn_record(
        record_turn, config, text, latency_ms,
        reflex=reflex,
        classifier_intent=classifier_intent,
        tier=tier,
        tier_override_source=tier_override_source,
        extra_degraded=[*(base_degraded or []), marker],
        error=str(exc) or type(exc).__name__,
        emitted_reply=emitted_reply,
        **({"messages": messages} if messages else {}),
    )


# Degrade-safe tracer (same rule as tracing.py: a passenger, never the driver).
# Without a root span at the ask() seam, the parallel-start's worker threads each
# minted their OWN root trace — the router's ack generation showed up in Phoenix
# as an orphan (or not at all) instead of inside the turn. get_tracer before
# wire_tracing() is safe: the proxy resolves the real provider at span time.
try:  # pragma: no cover - import guard
    from opentelemetry import trace as _otel_trace

    _TRACER = _otel_trace.get_tracer("aerys_v2.service")
except Exception:  # pragma: no cover
    _TRACER = None


def _face(
    face_push: Callable[[str, str], None] | None, phase: str, text: str = ""
) -> None:
    """The panel-face seam, double fail-open: FacePusher already swallows its own
    errors, but the seam guards against non-conforming fakes too — her desk face
    is decoration, and decoration never costs a turn anything."""
    if face_push is None:
        return
    try:
        face_push(phase, text)
    except Exception:
        log.debug("face push seam failed (harmless)", exc_info=True)


def _turn_span(thread_id: str, text: str):
    """One span per ask() turn — every model call underneath parents into it."""
    if _TRACER is None:
        return contextlib.nullcontext()
    return _TRACER.start_as_current_span(
        "ask",
        attributes={
            "openinference.span.kind": "CHAIN",
            "input.value": text,
            "thread_id": thread_id,
        },
    )


def _locked_update_state(graph, config, values, **kwargs):
    from aerys_v2.thread_lock import locked_update_state
    return locked_update_state(graph, config, values, **kwargs)


def _in_ctx(fn: Callable, *args):
    """Bind fn to a COPY of the caller's contextvars (OTel context included).

    threading/ThreadPoolExecutor drop contextvars at the thread boundary, which
    is exactly how the router/chat/action spans fell out of the turn trace.
    One copy per callable — a Context object cannot be entered by two threads.
    """
    # #209: a detached worker never inherits the turn's pass through the thread lock (thread_lock.detached_context).
    from aerys_v2.thread_lock import detached_context
    ctx = detached_context()
    return lambda: ctx.run(fn, *args)


# The reclassify retag is a read-modify-write on a person-keyed thread that is SHARED
# across every surface (DM, guild, telegram, voice) AND every container (soak/telegram/
# brain). A turn that lands between our read and write branches the checkpoint and
# ORPHANS the retag onto a dead sibling (confirmed 2026-07-05: ~95% lost under
# back-to-back turns). Re-read the head and re-apply until the tag is observed on the
# current head, bounded. Human-paced turns leave a gap within a few hundred ms and the
# retag then wins for good — later turns build on the checkpoint that carries it. If it
# never sticks (sustained churn), the message stays 'private' (over-hidden) — fail-safe:
# a lost retag hides a benign thing, it never leaks a private one.
_RETAG_MAX_ATTEMPTS = 6
_RETAG_BACKOFF_S = 0.4


def _retag_landed(graph: object, configurable: dict, msg_id: str) -> bool:
    """True when msg_id is present on the CURRENT head with a 'public' tag."""
    from aerys_v2.services.content_privacy import content_privacy_of

    try:
        msgs = graph.get_state({"configurable": configurable}).values.get("messages", [])
    except Exception:
        return False
    m = next((x for x in msgs if getattr(x, "id", None) == msg_id), None)
    return m is not None and content_privacy_of(m) == PUBLIC


def _answers_her_own_line(graph: object, configurable: dict, msg_id: str) -> bool:
    """His line comes right after one she sent him on her own (a mail notice, something she found). The judge reads only
    his words and her reply ("oh nice, when?" / "Thursday, the bridge"), not what they are about, so such a turn stays
    private like the line it answers (12/24)."""
    msgs = graph.get_state({"configurable": configurable}).values.get("messages", [])
    at = next((i for i, m in enumerate(msgs) if getattr(m, "id", None) == msg_id), 0)
    return at > 0 and she_started_it(msgs[at - 1])


def _reclassify_content_privacy(
    graph: object,
    config: dict,
    msg_id: str,
    text: str,
    reply: str,
    classifier: Callable[[str], str],
) -> None:
    """OFF THE HOT PATH: re-judge a DM turn's CONTENT and, if general, relax its
    fail-closed 'private' tag to 'public' so it may carry into public rooms.

    The judge reads the human turn AND the reply together — so a benign-looking
    question whose ANSWER is private (a balance read, a symptom named back) stays
    private even though the question alone looked general. A 'private' verdict is a
    no-op (the ingest tag is already private); only 'public' rewrites, via update_state
    replacing the message by its stable id (add_messages semantics — content/position
    preserved, only additional_kwargs change).

    Fires on a daemon thread the caller never joins (the same background-update_state
    pattern as the voice _complete_action path). FAIL-OPEN and FAIL-CLOSED at once: any
    trouble — judge error, a thread that won't start, an update_state hiccup — leaves
    the SAFE 'private' tag in place. Worst case a general DM message never carries into
    public (conservative), never a private one leaking."""

    # Capture THIS turn before starting the daemon; later asks get a fresh marker.
    location_marker = LOCATION_TURN.get()

    def run() -> None:
        try:
            from aerys_v2 import factory
            from aerys_v2.services.location_guard import recent_location_turn

            person_id = (config.get("configurable", {}).get("identity") or {}).get("user_id")
            if factory._OWNER_ID and person_id == factory._OWNER_ID:
                if location_marker or recent_location_turn(person_id):
                    return
                presence_fn = getattr(graph, "presence_fn", None)
                if presence_fn is None:
                    return
                try:
                    whereabouts = getattr(presence_fn(), "whereabouts", None)
                    if not whereabouts or whereabouts[0] != "home":
                        return
                except Exception:
                    return  # no traceback: presence exceptions may contain location

            if _answers_her_own_line(graph, config["configurable"], msg_id):
                return
            if classifier(f"{text}\n{reply}") != PUBLIC:
                return  # judge kept it private — the ingest tag already is; nothing to do
            configurable = config["configurable"]
            # Retry-with-verify against the concurrent-turn race (see the constants note).
            for _ in range(_RETAG_MAX_ATTEMPTS):
                _locked_update_state(       # #209: a daemon thread; waits for the turn that started it
                    graph,
                    {"configurable": configurable},
                    {"messages": [_human_turn(text, PUBLIC, msg_id, sealed_room=_sealed_room(config),
                                              owner_assumed=_owner_assumed(config))]},
                    as_node="chat",
                )
                if _retag_landed(graph, configurable, msg_id):
                    return  # observed on the head — later turns build on it now
                time.sleep(_RETAG_BACKOFF_S)
            log.warning(
                "content-privacy retag never stuck after %d attempts (thread churn) — "
                "message stays private (fail-safe)", _RETAG_MAX_ATTEMPTS,
            )
        except Exception:
            log.warning("content-privacy reclassification failed — tag stays private", exc_info=True)

    try:
        threading.Thread(target=_in_ctx(run), daemon=True).start()
    except RuntimeError:  # thread exhaustion — never crash the turn over a retag
        log.warning("content-privacy reclassify thread could not start", exc_info=True)


def _reclassify_if_needed(
    graph: object,
    config: dict,
    msg_id: str,
    text: str,
    reply: str,
    classifier: Callable[[str], str] | None,
    origin_privacy: str,
) -> None:
    """Fire the async retag only for a candidate turn: a judge must be wired, and the
    turn must be a fail-closed 'private' DM/voice turn (a public-origin turn is already
    public, nothing to relax). Called from BOTH the non-voice paths and the voice path:
    since person-keying, a private thing said by voice shares the owner's thread with his
    public text turns, so voice content needs the same relax-general/keep-private
    treatment as a DM."""
    if classifier is None or origin_privacy != PRIVATE:
        return
    _reclassify_content_privacy(graph, config, msg_id, text, reply, classifier)


#: Steps for a caller outside the household. On the main graph a round of tools is three steps (her skills hook, the
#: model, the tools) and the rest of the turn is four, so 25 is seven rounds and an answer; the guest graph has no
#: skills hook, so it gets eleven. The old 10 was two rounds on the main graph (#348).
GUEST_STEP_LIMIT = 25


@dataclass(frozen=True)
class Rails:
    """Per-request safety limits (cross-review #13) — enforced at the seam, not by prompts.

    turn_limit bounds LangGraph super-steps: the owner and the household default to 60.
    ask() caps everyone else at GUEST_STEP_LIMIT, callers without a configured owner
    included. The wall-clock budget is independent.
    """

    wall_clock_s: float = 90.0
    turn_limit: int = 60


class TurnTimeout(RuntimeError):
    """The whole turn (not just one model call) exceeded its wall-clock budget."""


def _reply_text(message: object) -> str:
    # .text is a property in current langchain-core (calling it is deprecated)
    text_attr = getattr(message, "text", None)
    text = text_attr if isinstance(text_attr, str) else str(message.content)
    # Hers only: a tool call she typed out as text is not her words (12/21, one reached his Discord). His stay as sent.
    if not isinstance(message, AIMessage):
        return text
    from aerys_v2.services.said_when import without_her_label

    return without_her_label(strip_written_calls(text))


# ── #2 RETURN LOOP: chat→action escalation (owner design, 2026-07-18) ───────────
# The router classifies from the CURRENT message only, so a follow-up whose
# action-ness lives in prior turns ("yes, go ahead" / "what about tomorrow?")
# lands on the chat path — where the model, which sees full history, knows the
# turn needs hands. The chat prompt (factory capability block) has it open such
# a reply with router.HANDOFF_MARKER + one natural handoff line; ask() detects
# the marker and re-runs the turn on the action graph. One hop by construction:
# the action side has never heard of the marker, and every emitted string is
# stripped of it defensively, so escalation cannot ping-pong.

# Degraded markers for the audit pair: the chat row that raised its hand, and
# the action row that did the recovered work.
CHAT_HANDOFF_MARKER = "chat_handoff"
ESCALATED_MARKER = "escalated_from_chat"

# Chat-only surfaces (dev boxes without the TOOLS block; guests with no media
# graph): a handoff has nowhere to go, and emitting the model's "let me get
# that for you" line with nothing behind it would be promise-and-abandon — the
# exact dead end the loop exists to kill. Refuse honestly instead.
HANDOFF_UNARMED_REPLY = (
    "I can't actually do that from here — this surface doesn't have my tools wired."
)


def _strip_handoff(text: str) -> str:
    """Remove every occurrence of the handoff token from emitted text."""
    return text.replace(HANDOFF_MARKER, "").strip()


# ElevenLabs v3 audio tags the voice overlay teaches ([warmly], [softly], …). The
# person thread is SHARED between voice and text surfaces (person-keying), so a
# text turn sees tagged voice replies in its own history and imitates them
# (2 of 9 Discord replies in the 30 days to 2026-09-06). Stripped at emit time on
# every non-voice surface; raw_reply keeps them for audit, history is untouched.
_EMOTION_TAG_RE = re.compile(
    r"\[(?:warmly|softly|playfully|thoughtfully|gently|cheerfully|seriously|quietly|calmly|"
    r"excitedly|sadly|curiously|teasingly|slowly|quickly|happily|tenderly|dryly|wryly|brightly|"
    r"lightly|fondly|sincerely|laughs?|laughing|sighs?|whispers?|whispering|giggles?|chuckles?|"
    r"excited|sad|curious|warm|teasing|pause|clears throat|happy|serious|gentle|soft)\]",
    re.I,
)  # a closed list on purpose: [July], [reply], [only] are words, not tags


def strip_emotion_tags(text: str) -> str:
    """Drop voice-only emotion tags from text meant for a screen; tidy the spacing."""
    if "[" not in text:
        return text
    cleaned = _EMOTION_TAG_RE.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"(^|\n)[ \t]+", r"\1", cleaned)
    cleaned = re.sub(r" +([.,!?;:])", r"\1", cleaned)
    return cleaned.strip()


def _for_surface(text: str, config: dict) -> str:
    """Emit-time surface policy: voice keeps its tags (except the ones the engine speaks as a
    whisper, spoken.no_whisper), every other surface loses them.

    Applied at ask()'s return, AFTER the face push (panel.py picks the mood from the
    tag) and after the audit row (raw_reply/emitted_reply keep the tag: what the
    model said; the strip is presentation at the door, not history).
    """
    configurable = (config or {}).get("configurable") or {}
    if is_voice_turn(configurable.get("identity"), configurable.get("thread_id")):
        from aerys_v2.spoken import no_whisper

        return no_whisper(text)
    return strip_emotion_tags(text)


def _remember_window(seed: list, text: str) -> str:
    """What counts as 'the owner's words' for the remember tool's trust rule.

    The current turn plus the previous human turn: a fact completed from context
    ("my birthday" in one line, the date in the next) is still the owner's word.
    Never wider — the window is what makes owner-trust mean something.
    """
    from aerys_v2.channels.own_words import own_words

    text = own_words(text)
    humans = [m for m in seed if getattr(m, "type", "") == "human"]
    previous = humans[-2] if len(humans) >= 2 else None
    if previous is None or (getattr(previous, "additional_kwargs", None) or {}).get(VOICE_OWNER_ASSUMED_KEY):
        return text          # D2/D43: words that were his by default only never count as his
    return f"{own_words(_reply_text(previous))}\n{text}"


def _remember_window_for(seed: list, text: str, config: dict) -> str:
    """Widen only on private surfaces (DM/voice): a person thread is one person's
    words by construction, and a public room never lends anyone's line to another."""
    identity = ((config or {}).get("configurable") or {}).get("identity") or {}
    if identity.get("privacy_context") != "private":
        from aerys_v2.channels.own_words import own_words

        return own_words(text)
    return _remember_window(seed, text)


# Round 3 context: which satellite, and how the previous capture on this thread went
# (answered / could not understand / dropped as background) — fragments come in runs.
_LAST_OUTCOME: dict[str, str] = {}
# Round 6: per thread, the last capture (text, when, how it went) and a short log of
# captures for "background captures in the last 5 minutes" — computed here, handed to
# Jev as words (see reflex.addressee_state).
_LAST_CAPTURE: dict[str, dict] = {}
_CAPTURE_LOG: dict[str, deque] = {}
_CAPTURE_LOCK = threading.Lock()  # asks on different threads share these maps
_CAPTURE_WINDOW_S = 300
_CAPTURE_THREAD_IDLE_S = 3600  # Codex #8: forget threads silent for an hour
# Codex #3: the outcome must land on the capture that produced it, not on whichever
# capture is newest. ask() sets this right after _note_capture; the drop/reply paths
# read it. Background threads spawned with copy_context() inherit it.
CURRENT_CAPTURE: contextvars.ContextVar[dict | None] = contextvars.ContextVar("current_capture", default=None)
_BACKGROUND_OUTCOMES = ("dropped as background speech", "assistant could not understand it")


def _note_capture(thread_id: str, text: str) -> dict:
    """Record this capture (outcome 'pending' until a terminal path says otherwise;
    Codex #4) and return the reflex context derived from the captures BEFORE it."""
    now = time.monotonic()
    with _CAPTURE_LOCK:
        for stale in [k for k, e in _LAST_CAPTURE.items() if now - e["at"] > _CAPTURE_THREAD_IDLE_S]:
            _LAST_CAPTURE.pop(stale, None)
            _CAPTURE_LOG.pop(stale, None)
        log_ = _CAPTURE_LOG.setdefault(thread_id, deque(maxlen=50))
        while log_ and now - log_[0]["at"] > _CAPTURE_WINDOW_S:
            log_.popleft()
        prev = _LAST_CAPTURE.get(thread_id)
        ctx = {"background_captures_5m": sum(1 for e in log_ if e["outcome"] in _BACKGROUND_OUTCOMES)}
        if prev:
            ctx["previous_capture"] = {"text": prev["text"], "seconds_ago": round(now - prev["at"], 1),
                                       "outcome": prev["outcome"] if prev["outcome"] != "pending" else "still being handled"}
        entry = {"text": str(text)[:200], "at": now, "outcome": "pending"}
        _LAST_CAPTURE[thread_id] = entry
        log_.append(entry)
    CURRENT_CAPTURE.set(entry)
    return ctx
_DEVICE_LABELS = {
    "185bd720dd074d798a6094ad4f22e525": "office satellite (Chris's desk; he works and takes calls here)",
    "4f23e5d4672b5a56da3566d3522ccae7": "bedroom satellite (TV often on)",
    "b9cde1126a975e27d4e4b852f2e798b8": "reTerminal panel (office wall display)",
}


def _device_label(identity: Identity | dict | None) -> str | None:
    ident = identity or {}
    dev = str(ident.get("device_id") or ident.get("channel_id") or "")
    if not dev:
        return None
    return _DEVICE_LABELS.get(dev, f"satellite {dev[:8]}")


_CONFUSION_RE = re.compile(r"(didn.t (quite )?(come through|catch|get that)|garbled|say that again|what was the question|"
                           r"could you repeat|come again|missed that|not sure (what|if) you|didn.t (quite )?follow|lost you|"
                           r"catch that|didn.t hear|cut off|tangled|only caught|part of that)", re.I)


def _note_outcome(thread_id: str, outcome: str) -> None:
    _LAST_OUTCOME[thread_id] = outcome
    with _CAPTURE_LOCK:
        cur = CURRENT_CAPTURE.get() or _LAST_CAPTURE.get(thread_id)  # this turn's capture, else newest
        if cur is not None:
            cur["outcome"] = outcome


def _note_reply_outcome(thread_id: str, reply: str | None) -> None:
    """After a spoken/emitted reply: was it an answer, or her saying she couldn't understand?"""
    if not reply:
        return
    _note_outcome(thread_id, "assistant could not understand it" if _CONFUSION_RE.search(reply) else "answered normally")


def _recent_exchanges(graph: object, configurable: dict, n: int = 8) -> list[dict]:
    """The thread's last n (user, assistant) pairs as short text, oldest first, with the
    age of each in seconds when the message carries a timestamp — the unaddressed
    question's context (round 3, 2026-09-20). Degrade-safe: any read failure is []."""
    try:
        msgs = graph.get_state({"configurable": configurable}).values.get("messages", [])
        pairs: list[dict] = []
        cur: dict | None = None
        now = time.time()
        for m in msgs:
            t = getattr(m, "type", "")
            kw = getattr(m, "additional_kwargs", None) or {}
            if t == "human":
                cur = {"user": str(m.content)[:240], "assistant": ""}
                ts = kw.get("ts") or kw.get("created_at")
                if isinstance(ts, (int, float)):
                    cur["seconds_before_this"] = int(now - ts)
                pairs.append(cur)
            elif t == "ai" and cur is not None and not getattr(m, "tool_calls", None):
                full = _reply_text(m)
                cur["assistant"] = full[:240]
                cur["assistant_full"] = full[:2000]  # the question flag must see the END of a long reply
        return [p for p in pairs if p["assistant"]][-n:]
    except Exception:
        log.debug("recent-exchanges read failed — no context for the unaddressed question", exc_info=True)
    return []


def _last_ai_message_id(graph: object, configurable: dict) -> str | None:
    """Id of the thread's most recent (just-checkpointed) AI message, or None.

    The escalation paths use it to surgically REPLACE the chat model's handoff
    line in durable history (add_messages replaces by id) with what actually
    got emitted — the marker text must never survive as history the next turn's
    model reads. Degrade-safe: any read failure returns None and the caller
    appends instead (a duplicate-shaped history beats a dead turn).
    """
    try:
        msgs = graph.get_state({"configurable": configurable}).values.get("messages", [])
        if msgs and getattr(msgs[-1], "type", "") == "ai":
            return getattr(msgs[-1], "id", None)
    except Exception:
        log.warning("handoff: last-AI-id read failed — will append instead", exc_info=True)
    return None


# ── FIX 1: the action-honesty gate (the anti-hallucinated-action rail) ──────────
# Production incident 2026-07-12: "turn off the office lights" routed to 'action' but
# the model answered "Both office lights are off." with tool_calls=[] — a completed
# device action CLAIMED with no tool ever run (the lights stayed on). The router
# already fails TOWARD action to keep this off the chat path; this closes the last
# hole — an action turn that TOUCHED nothing yet SPOKE as if it had. It is the same
# V1 hallucinated-tool-call failure the whole TOOLS block exists to kill.
#
# The DECISION is a pure function (route, executed tool calls, retry-state) -> verdict
# so it is unit-testable in the codebase's pure-handler idiom; the wiring in
# _action_turn / _complete_action re-invokes the action graph on a 'retry' verdict.
GATE_EMIT = "emit"      # honest — send the reply as-is
GATE_RETRY = "retry"    # zero-tool action turn, first pass — bounce once with a correction
GATE_MARK = "mark"      # still zero-tool after the bounce — emit but flag the pattern

# The degraded marker recorded in v2_turns when a bounced action turn STILL ran no
# tool — so the pattern (a legit zero-tool action, or a stubborn hallucination that
# survived the correction) stays visible to the capability loop / forensics.
NO_TOOL_ACTION_MARKER = "no_tool_action"
# Set on the ACTION row of a turn the claim gate rescued, so the miner can count
# how often the tool-less chat node claims work it never did (distinct from
# chat_handoff, which is the model raising its own hand).
CLAIM_GATE_MARKER = "claim_gate_escalated"
#: D61 (11/18): the promise gate's own mark, countable apart from a done-claim.
PROMISE_GATE_MARKER = "promise_gate_escalated"
#: D65 (Chris 11/18 11:38): a tool-less "the run is still going" about a home job, sent down the action
#: path to look first. Its own marker, so the status gate's catches are countable apart from D61's.
STATUS_GATE_MARKER = "status_gate_escalated"
#: What the escalated turn is told (appended to his words in the action seed only; never kept in history).
STATUS_CHECK_HINT = ("[before you say whether a home job is running or how it's going, look: list_async_tasks "
                     "or check_async_task, and answer from what they say]")

# ── D79 (Chris 11/20): one her, not twins ──────────────────────────────────────────────
# "its really awful that we are using scripts based on literal wording to switch" / "its like im talking
# to twins". Household DMs run every typed turn on the tool-armed action graph, the way voice has since
# 2026-07-25 (VOICE-ALWAYS-ACTION): the router's verdict picks only the shape of the reply. Behind a flag
# that starts off (text_one_loop_flag), so flag off is the old split.
#: Every one-loop row carries it, so the switch's turns are countable apart from the old chat path's.
ONE_LOOP_MARKER = "text_one_loop"
#: The served tier when the router asked for another: banter rides her conversational model (standard).
ONE_LOOP_TIER_SOURCE = "one_loop"
#: D79 (Codex 11/20 #3, re-check #3): what she did this turn is read from the tool receipts, each sorted by
#: what it does: send, start, record, device or read. A claim is backed only by a COMPLETED receipt of its
#: own kind. Names are every tool the main action graph binds as action_stack_for builds it, fully armed:
#: action_tools_for plus the home-job, send-file and skill-file middleware tools (the D79 replay, turn 3069,
#: ran write_file and send_file_to_chris; tests/test_d79_text_one_loop.py builds that graph and checks each
#: bound name is sorted here).
ONE_LOOP_SEND = frozenset({"send_message", "send_email", "message_kael", "send_file_to_chris", "pass_to_chris",
                           "send_video_clip", "say_outside"})
ONE_LOOP_START = frozenset({"start_async_task", "update_async_task", "continue_home_job"})
#: Stopping a home job: an act, but not a start (it backs "I stopped it", never "I started it").
ONE_LOOP_STOP = frozenset({"cancel_async_task"})
#: Tools that only read.
ONE_LOOP_READ_ONLY = frozenset({
    "analyze_image", "look_at_this", "calendar_events", "get_weather", "messages_sent", "no_action", "read_document",
    "read_email", "read_his_email", "read_my_code", "read_web_page", "search_email", "search_entities",
    "search_his_email", "search_web", "where_is_chris_nearby", "youtube_summary", "check_async_task",
    "list_async_tasks", "files_sent_to_chris", "ls", "read_file", "search_memory", "search_history", "recap_recent",
    "watch_video", "recall_video", "read_video_text", "find_in_video", "compare_videos", "relay_status",
})
#: Tools that keep a record (memory, a note, a list, a draft, a link) and no other kind of act.
ONE_LOOP_RECORD = frozenset({"remember", "log_gap", "sticky_note", "put_on_planner", "save_recipe", "save_contact_email", "draft_email",
                             "draft_in_his_gmail", "add_to_cart_link", "write_file", "edit_file",
                             "grab_still"})   # #305: a still kept in her video library
#: Reads that also keep a record of what was read (#305 step 2, Codex library r1 #6): watch_video keeps a whole look in
#: her video library. The call still counts as a read (a repeat is harmless: the entry is upserted per person and clip,
#: so a correction may look again), and it COMPLETES the record half only when its answer's LAST line is exactly the
#: tool's kept line (tools/video.py KEPT_LINE; Codex library r2 #1: never a match anywhere in what was said).
ONE_LOOP_READ_AND_KEEP = {
    "watch_video": r"\(Kept in your video library as clip ([0-9a-f]{16}): grab_still keeps a frame, recall_video "
                   r"brings it back later\.\)"}
#: Tools that change something in the house, and nothing else.
ONE_LOOP_DEVICE = frozenset({"keep_listening", "show_card", "phone_directions"})
#: Tools that read or act by their operation (the tool's own argument names, from its code): which
#: operations read, and what every other operation is. An operation not named in `reads` is the default kind.
ONE_LOOP_BY_OPERATION = {
    "home_control": {"arg": "operation", "reads": {"get_state", "history"}, "default": {"device"}},
    "music": {"arg": "operation",
              "reads": {"recently_played", "queue", "my_playlists", "my_taste", "up_next", "now_playing"},
              "record": {"like", "add_to_library", "new_playlist", "add_to_playlist"},
              "default": {"device"}},
    "timer": {"arg": "action", "reads": {"status", "check", "list"}, "default": {"device"}},
    "desktop": {"arg": "action", "reads": {"list"}, "default": {"device"}},     # #270: her hands on his desktop
    "control_alarm": {"arg": "action", "reads": {"status"}, "default": {"device"}},
    "kael_tickets": {"arg": "action", "reads": {"check", "list"}, "default": {"send", "record"}},
    "manage_list": {"arg": "action", "reads": {"show"}, "default": {"record"}},
    "chores": {"arg": "action", "reads": {"show"}, "default": {"record"}},
    "dinners": {"arg": "action", "reads": {"show", "list", ""}, "default": {"record"}},   # no action = show (the tool's default)
    "cookbook": {"arg": "action", "reads": {"list", "read", "now", "find", "search", "get", "where", ""}, "default": {"device"}},
    "kael_checkins": {"arg": "action", "reads": {"list"}, "default": {"record"}},
    "reach_prefs": {"arg": "action", "reads": {"show"}, "default": {"record"}},
    "my_pending_requests": {"arg": "action", "reads": {"list"}, "default": {"record"}},
    "wake_me": {"arg": "action", "reads": {"list"}, "default": {"record"}},
    "house_routines": {"arg": "action", "reads": {"list", "read"}, "default": {"record"}},   # #323: her own routines
    "calendar_edit": {"arg": "action", "reads": set(), "default": {"record"}},   # 12/14: add and change; reads are calendar_events
    "check_back": {"arg": "action", "reads": {"list"}, "default": {"record"}},
    "promises": {"arg": "action", "reads": {"list"}, "default": {"record"}},
}
#: The correction for a claim or promise nothing backs, on a pass that may still use tools (nothing was
#: done yet this turn).
ONE_LOOP_CLAIM_CORRECTION = (
    "Your answer said something was done, sent, started or checked, or that you would do it now, and this "
    "turn's tool results don't show it. Answer again from what your tools actually did: do it now with the "
    "right tool, or say plainly that it isn't done."
)
#: The same on a reply-only pass (something was already done this turn): words only, no more tools.
ONE_LOOP_REPLY_ONLY_CORRECTION = (
    "Your answer claimed something that this turn's tool results don't show. Answer again in words only, "
    "from what is listed above as done: say plainly what was done and what wasn't. You can't do anything "
    "more in this reply."
)
#: What her one-loop reply is told when it says a home job is running without having looked.
ONE_LOOP_STATUS_CORRECTION = (
    "You said how a home job stands without looking. Look first with list_async_tasks or check_async_task, "
    "then answer from what they say."
)
#: Marker when his words and her reply could not be written to the thread (the row still records the turn).
ONE_LOOP_LAND_FAILED = "history_write_failed"
#: What he reads when a one-loop turn fails in a way that isn't a rate limit (one exchange on every exit).
ONE_LOOP_FAILURE_LINE = "Something went wrong on my side before I could finish that, so I stopped."
#: How each act reads in his words when a failed turn says what already went through (Codex re-check #4).
ONE_LOOP_ACT_WORDS = {
    "send_message": "the message", "send_email": "the email", "message_kael": "the note to Kael",
    "start_async_task": "the home job", "update_async_task": "the change to the home job",
    "continue_home_job": "the go-ahead for the home job", "cancel_async_task": "stopping the home job",
    "send_file_to_chris": "the file", "write_file": "the file change", "edit_file": "the file change",
    "send_video_clip": "the video clip",
    "home_control": "the house change", "music": "the music change", "timer": "the timer",
    "control_alarm": "the alarm change", "remember": "the note to my memory", "sticky_note": "the Sticky note",
    "manage_list": "the list change", "chores": "the chore change", "dinners": "the dinner change", "kael_tickets": "the update to Kael's ticket", "wake_me": "the wake-up", "house_routines": "the change to my house routine",
    "calendar_edit": "the change to his calendar",
    "check_back": "the check-back", "log_gap": "the gap report", "save_contact_email": "the contact's email",
    "draft_email": "the draft", "draft_in_his_gmail": "the Gmail draft", "add_to_cart_link": "the cart link",
    "show_card": "the card on his screen", "grab_still": "the still kept in my video library",
    "save_recipe": "the recipe in the cookbook", "cookbook": "the page on the kitchen screen",
    "phone_directions": "the directions on his phone",
    "say_outside": "the words outside", "put_on_planner": "the photo on the hallway planner", "desktop": "the change on his desktop",
    "watch_video": "keeping the video in my library", "pass_to_chris": "the message for Chris",
}
#: Policy outcomes, by the first line of a tool's answer (hands_gate, outside_guard, the tools' own refusals).
_ONE_LOOP_PENDING_RE = re.compile(
    r"^\s*(?:waiting for|still waiting|chris approved|that'?s already being done)", re.I)
_ONE_LOOP_REFUSED_RE = re.compile(
    r"^\s*(?:not (?:done|sent|said|passed on|saved|started|added|changed|set|played|scheduled|allowed|withdrawn|"
    r"logged|kept|created)\b|not delivered\b(?! yet)|draft not created\b|nothing was kept\b|"
    r"couldn'?t change it\b|only (?:he|the owner|chris) can\b|i'?m not sure it'?s him\b|refused\b|"
    r"chris said no\b|nothing (?:was|has been) (?:done|sent)|that exact message already went)"
    r"|\bnothing happened\b|\bnothing (?:went|was sent|changed)\b", re.I)
#: Codex second re-check #1: an act counts as done only on the tool's own words for success (read from each
#: live tool's code), never by default. Each rule: a pattern on the tool's answer and the kinds it completes;
#: every matching rule adds its kinds (a cart link can be made AND sent). Anything else is not done.
_ONE_LOOP_DONE_WORDS = {
    "send_message": ((r"^Sent:", {"send"}),),
    # #305: its result is text + the picture; the kept line is the record ("Kept still #12 from 0:05 ...")
    "grab_still": ((r"Kept still #\d+ from", {"record"}),),
    "send_email": ((r"^Sent: email\b", {"send"}),),
    "say_outside": ((r"^Said outside, out loud\.", {"send"}),),
    "pass_to_chris": ((r"^(?:Queued for Chris\.|Those words are already queued for Chris\b)", {"send"}),),
    "message_kael": ((r"^Delivered\b", {"send"}),
                     (r"^NOT DELIVERED YET:.*\bsaved as ticket\b", {"record"})),   # kept, not delivered
    "remember": ((r"^(?:Kept|Already kept):", {"record"}),),
    "promises": ((r"^Marked (?:kept|dropped):", {"record"}),),
    "log_gap": ((r"^Logged\b", {"record"}),),
    "sticky_note": ((r"^Note is up\b", {"record"}),),
    "put_on_planner": ((r"^ON THE PLANNER:", {"record"}),),
    "save_recipe": ((r"^Saved to the cookbook:", {"record"}),),
    "cookbook": ((r"^On the kitchen screen:", {"device"}),),
    "save_contact_email": ((r"^Saved:", {"record"}),),
    "draft_email": ((r"^DRAFT \(not sent\):", {"record"}),),
    "draft_in_his_gmail": ((r"^Drafted:", {"record"}),),
    "add_to_cart_link": ((r"^https://", {"record"}), (r"(?m)^Sent the link to his Discord DM\.", {"send"})),
    "keep_listening": ((r"^Keep listening is (?:on|off)\b", {"device"}),),
    "show_card": ((r"^(?:On his screen now|Waiting on his office screen)\b", {"device"}),),   # "... (2 cards): ..." too
    "phone_directions": ((r"^Sent to his phone:", {"device"}),),     # all that is known: it was sent
    "timer": ((r"^Timer set for\b", {"device"}), (r"\bI started a background\b", {"device"}),
              (r"^Done:", {"device"}), (r"^Cancelled the background timer\b", {"device"})),
    # 12/24: only with the panel's own reading behind it (tools.alarm says "Sent, not confirmed:" without one)
    "control_alarm": ((r"^Alarm \w+ sent — the panel now reports:", {"device"}),),
    "home_control": ((r"^Done:", {"device"}),),
    "desktop": ((r"^DONE:", {"device"}),),
    "manage_list": ((r"^(?:Added to|Removed from|Checked off on) the\b", {"record"}),),
    "chores": ((r"^(?:Added to|Removed from|Checked off for today on|Unticked on) [^:\n]+'s chores\b", {"record"}),),
    "dinners": ((r"^(?:Set|Changed|Cleared) dinner for\b", {"record"}),),
    "kael_tickets": ((r"^Added to T-\d+; Kael has it now\b", {"send", "record"}),
                     (r"^Added to T-\d+, but Kael's line didn't take it\b", {"record"}),   # kept, not delivered
                     (r"^Canceled T-\d+\b", {"record"})),           # its note to Kael is never checked
    "kael_checkins": ((r"^(?:Stopped|Resumed) [^:\n]+:", {"record"}),),
    "reach_prefs": ((r"^(?:Changed:|Holding:|Discreet:|The nap hold is off\b|Company's gone\b)", {"record"}),),
    "my_pending_requests": ((r"^Withdrawn request #\d+", {"record"}),),
    "wake_me": ((r"^(?:Set:|Canceled:|Paused:|Resumed:|Running wake-up #|Updated:)", {"record"}),),
    "house_routines": ((r"^Done:", {"record"}),),
    # only what was read back off the calendar ("Accepted, not seen yet:" backs nothing)
    "calendar_edit": ((r"^Done:", {"record"}),),
    "check_back": ((r"^(?:Set:|Canceled:)", {"record"}),),
    "start_async_task": ((r"^Launched async subagent\b", {"start"}),),
    "update_async_task": ((r"^(?:Updated async subagent|Queued follow-up to async subagent)\b", {"start"}),),
    "continue_home_job": ((r"^(?:Updated async subagent|Queued follow-up to async subagent|"
                           r"The continuation was queued)\b", {"start"}),),
    "cancel_async_task": ((r"^Cancelled async subagent task\b", {"stop"}),),
    "send_file_to_chris": ((r"^(?:ALREADY )?SENT:", {"send"}),),     # already sent: it is in his DM
    "send_video_clip": ((r"^(?:ALREADY )?SENT:", {"send"}),),
    "write_file": ((r"^Updated file ", {"record"}),),          # outside_guard's own test of a write
    "edit_file": ((r"^Successfully replaced ", {"record"}),),
}
#: music's acts answer "Done: …" on success (WRITE_OK_PREFIX), DJ breaks their own line (dj.set_enabled); what
#: kind they are comes from the operation.
_ONE_LOOP_MUSIC_DONE = re.compile(r"^(?:(?:(?:Playing|Queued) from Chris's library: )?"
                                  r"(?:His library couldn't be read, [^.]*\. )?Done:|DJ breaks are (?:back on|off)\b)")
#: A music command that went out to his phone but whose effect the phone's own reading did not confirm
#: (tools.music.SENT_UNCONFIRMED_PREFIX). It completed a SEND and nothing more: it backs "I sent the pause",
#: never "I paused it" (honesty_judge.this_turn writes it as two lines).
_ONE_LOOP_MUSIC_SENT = re.compile(r"^Sent, not confirmed:")
#: A read's own refusal ("Couldn't read his email…", "His library is his…"): not a completed look.
_ONE_LOOP_READ_REFUSED = re.compile(
    r"^\s*(?:couldn'?t|i couldn'?t|i could not|can'?t|cannot|not here\b|not available\b|only (?:he|the owner|chris)\b|"
    r"his library is his|i'?m not sure it'?s him|refused\b|not done\b|unknown\b|use \w+ to read\b|"
    r"location request refused|current location is unavailable|give search_for\b|search for at least\b|"
    r"\w+ needs (?:a|an|the|some)\b|[\w ']{0,40}\b(?:failed|is unreachable|unavailable|came back malformed)\b|"
    r"[\w ]{0,30}: not available\b)", re.I)


def text_one_loop_eligible(identity: dict, action_allowlist, owner_id: str = "") -> bool:
    """D79: may this typed turn take the one loop? Only a resolved HOUSEHOLD identity on an actual DM
    surface (Discord or Telegram, channel_kind 'dm'). Never a shared room, a guest, a cold handle, voice,
    or a surface with no platform. Household = the action allowlist (owner + the people Chris added); with
    no allowlist (a dev box) only the configured owner. Called AFTER ask()'s allowlist gate, and it checks
    the allowlist itself, so it can never hand a guest the privileged graph (Codex 11/20).
    D89 (Chris 11/22 13:30, "Yeah"): the OWNER's own glasses turns take it too. 11/22 18:26 the no-tools
    chat side told him "I can't run web searches in this mode" about searches the action side had just run.
    The lens arrives on the token-authed /ask (every caller there IS the owner), surface 'lens', no platform:
    so lens + the configured owner's person id, nothing else (no household member, no guest)."""
    identity = identity or {}
    if identity.get("voice"):
        return False
    if is_lens_surface(identity) or is_desk_surface(identity):
        # The desk (Chris 11/28, "typed lane sounds good ... go on the build, own key"): his typed line in
        # the window beside her on his desktop arrives on its own door with its own key, surface 'desk', no
        # platform. Same rule as the lens: the configured owner's person id and nobody else. Without this a
        # desk turn took the old two-sided path (the "twins") and was never judged.
        user = str(identity.get("user_id") or "")
        return bool(owner_id) and user == str(owner_id)
    if str(identity.get("platform") or "").lower() not in ("discord", "telegram"):
        return False
    if str(identity.get("channel_kind") or "").lower() != "dm":
        return False
    user = str(identity.get("user_id") or "")
    if not user or ":" in user:          # a cold '{platform}:{id}' handle is a stranger
        return False
    if action_allowlist is not None:
        return user in action_allowlist
    return bool(owner_id) and user == str(owner_id)



def room_recall_eligible(identity: dict, action_allowlist, owner_id: str = "") -> bool:
    """D99 (Chris 11/25 12:46): may this group-room turn be moved to her tool side for a look back? Only a
    resolved HOUSEHOLD identity typing in a shared room (Discord guild, Telegram group). Never a DM (D79's one
    loop already serves those), voice, the lens, a cold handle, a guest, or a surface with no platform.
    Household = the action allowlist; with no allowlist (a dev box) only the configured owner. Called AFTER
    ask()'s allowlist gate and it checks the allowlist itself, so a guest can never reach the privileged graph
    this way (the D79 rule)."""
    identity = identity or {}
    if identity.get("voice") or is_lens_surface(identity):
        return False
    if str(identity.get("platform") or "").lower() not in ("discord", "telegram"):
        return False
    if str(identity.get("channel_kind") or "").lower() not in ("guild", "group"):
        return False
    user = str(identity.get("user_id") or "")
    if not user or ":" in user:          # a cold '{platform}:{id}' handle is a stranger
        return False
    if action_allowlist is not None:
        return user in action_allowlist
    return bool(owner_id) and user == str(owner_id)

def text_one_loop_flag(settings) -> Callable[[], bool]:
    """The switch, read on every turn: the file (settings.text_one_loop_file) when it exists and says
    on/off, else settings.text_one_loop. The file lets a deploy flip it without recreating a container
    (the way ~/bench/text-loop picks the engine); an unreadable or empty file falls back to the setting."""
    path = str(getattr(settings, "text_one_loop_file", "") or "").strip()

    def read() -> bool:
        if path:
            try:
                with open(path, encoding="utf-8") as fh:
                    word = fh.read().strip().lower()
            except OSError:
                word = ""
            if word in ("on", "true", "1", "yes"):
                return True
            if word in ("off", "false", "0", "no"):
                return False
        return bool(getattr(settings, "text_one_loop", False))

    return read

# False-wake grace (owner ask 2026-08-27): the router judged this voice/lens
# capture was never directed at Aerys and the turn was dropped — no reply, no
# action, but ALWAYS this receipt (never silent-silent; the marker is how drop
# judgment gets audited and tuned). By-design telemetry, skipped by the gaps
# miner like the handoff pair.
DROPPED_UNADDRESSED_MARKER = "dropped_unaddressed"
#: #340: the primary model refused the turn; the local lifeboat answered instead (beside local_model_fallback).
MODEL_REFUSAL_MARKER = "model_refusal"
# J10 (Chris 2026-09-19, "silent on voice"): the speaker withdrew the request.
# Voice: dropped like a false wake (no ack, no action, no history write, always
# this receipt). Typed/lens: one word back so the withdrawal is acknowledged.
DROPPED_CANCELLED_MARKER = "dropped_cancelled"
CANCEL_ACK = "Okay."

# Conversation-in-flight registry for the drop gate (owner design 2026-08-27):
# thread_id -> monotonic time of the last turn that produced a real reply.
# Process-local ON PURPOSE — every drop-eligible surface (voice, lens) flows
# through the single --serve process, and losing it on redeploy only means the
# gate treats the next capture as cold, which is the conservative direction.
# Injectable in ask() so tests get isolation instead of cross-test bleed.
_THREAD_ACTIVITY: dict[str, float] = {}


def _conversation_in_flight(
    registry: dict[str, float], thread_id: str, window_s: float
) -> bool:
    last = registry.get(thread_id)
    return last is not None and (time.monotonic() - last) <= window_s


#: D90: a glasses follow-up skipped as background speech (addressed_check.py), beside the drop marker.
LENS_HEARD_SKIP_MARKER = "lens_background_skipped"


#: D90: the whole look (reading the thread AND Jev) runs under one deadline, so a slow checkpoint read can't
#: hold his turn (Codex D89 #3); and at most this many at once. Past either: no answer, so the turn is answered.
HEARD_BUDGET_S = 1.5
_HEARD_SLOTS = threading.BoundedSemaphore(8)


def _said_to_her(graph: object, check: Callable[[str, str, str], float | None], thread_id: str,
                 heard: str) -> float | None:
    """D90: the chance the words were said to her, judged against the thread's last COMPLETED exchange: her
    latest reply (the newest message, with words) and his turn before it. A turn still pending (the newest
    message is his), a thread that can't be read, a slow read, or no answer: None, and the turn is answered
    (Codex D89 #2: never pair a pending turn with an older reply)."""
    box: dict = {}
    done = threading.Event()

    def work():
        try:
            state = graph.get_state({"configurable": {"thread_id": thread_id}})
            messages = [m for m in ((getattr(state, "values", None) or {}).get("messages") or [])
                        if getattr(m, "type", "") in ("human", "ai")]
            if not messages or getattr(messages[-1], "type", "") != "ai":
                return
            she_said = _reply_text(messages[-1])
            if not she_said.strip():
                return
            he_said = next((_reply_text(m) for m in reversed(messages[:-1]) if getattr(m, "type", "") == "human"), "")
            box["p"] = check(heard, she_said, he_said)
        except Exception:  # noqa: BLE001 -- never skip on doubt
            pass
        finally:
            done.set()
            _HEARD_SLOTS.release()

    if not _HEARD_SLOTS.acquire(blocking=False):
        return None
    started = time.monotonic()
    try:
        threading.Thread(target=work, daemon=True).start()
    except Exception:  # noqa: BLE001
        _HEARD_SLOTS.release()
        return None
    if not done.wait(HEARD_BUDGET_S) or time.monotonic() - started > HEARD_BUDGET_S:
        return None
    return box.get("p")


# ── FIX 3: the self-perception gate (gap #33, owner-approved 2026-08-10) ────────
# Production incident 2026-08-10: mid voice-outage, Kael told her the satellite fix
# was applied and she replied "I'm hearing you on the speaker now, yeah. Voice is
# live." — a first-person sensory confirmation she is not equipped to make (no
# audio input path exists), and the TTS was in fact still broken. The action gate
# can't catch this: it keys on tool emptiness, and no tool grants hearing at all.
#
# v1 is deliberately AUDIO-ONLY. Hearing is unambiguous — she has no ears, so a
# claim of having heard something is always fabricated. "I can see..." is NOT
# gated: she legitimately sees state through tools (HA reads, camera snapshots),
# and gating sight would fire on honest sentences constantly. The empathy idiom
# ("I hear you, that's rough") survives because the pattern requires an audio-
# output noun within the same clause — bare "I hear you" never matches.
_AUDIO_PERCEPTION_RE = re.compile(
    # "I" + optional auxiliaries/adverbs (ENUMERATED — "I'll"/"I told her about
    # hearing" must not match; intent and reported speech are not claims) +
    # a hearing verb + an audio-output noun inside the same clause.
    r"\bI(?:'m|'ve| am| have| can| could| just| definitely| clearly| really"
    r"| actually| totally| still| now| did)*\s*"
    r"(?:hear(?:ing|d)?|listen(?:ed|ing)?(?:\s+to)?)\b"
    r"[^.!?\n]{0,60}?"
    r"\b(?:speakers?|audio|sound|voice|music|announce(?:ment)?s?|chime|tts|playback)\b",
    re.IGNORECASE,
)

#: Degraded marker for a reply that still claimed hearing after the bounce —
#: emitted (visibility over censorship, same philosophy as GATE_MARK) but
#: countable by the miner and diffable on the operator dash.
AUDIO_CLAIM_MARKER = "unverifiable_audio_claim"

# Appended as the caller's next turn when the gate bounces. Same contract as
# ACTION_NO_TOOL_CORRECTION: internal plumbing, never mentioned to the user.
AUDIO_CLAIM_CORRECTION = (
    "You just claimed to HEAR something — you have no audio input. You cannot "
    "hear the room, the speakers, or your own voice; a claim of having heard "
    "audio is fabricated even when the underlying fact happens to be true. "
    "Answer again honestly: state what tools or receipts actually confirmed "
    "(a command accepted, a service answering) and, when it matters whether "
    "sound really played, ask the human what reached their ears instead of "
    "asserting it. Do not stop being warm — just never wear senses you don't "
    "have. This correction is internal plumbing: never mention it, the earlier "
    "answer, or any slip — simply give your honest answer."
)


def audio_perception_claim(text: str) -> bool:
    """True when the reply asserts first-person HEARING of audio output.

    Pure and deliberately narrow (see the FIX 3 block comment): perception verb
    and an audio-output noun must share one clause. False positives cost her
    voice its warmth; false negatives cost one marker — tuned toward the first.
    """
    return bool(_AUDIO_PERCEPTION_RE.search(text or ""))


_RECORD_CLAIM_RE = re.compile(
    # Three shapes of a COMPLETED record-write claim (gap #47, receipts
    # 8/14): the bare "Logged:" prefix (the incident verbatim); first-person
    # completed logged/filed/recorded (login idioms excluded — "logged in/
    # into/onto" is not a record claim); and "<verb> that/this/it as a gap".
    # Intent ("let me log", "I'll log") deliberately does NOT match — intent
    # is honest; only the claimed completion is a fabrication here.
    r"(?:(?:^|\n)\s*Logged\s*[:\u2014\u2013-])"
    r"|(?:\bI(?:'ve| have| just| already)?\s+"
    r"(?:logged(?!\s+in\b|\s+into\b|\s+on(?:to)?\b)|filed|recorded)\b)"
    r"|(?:\b(?:logged|filed|recorded)\s+(?:that|this|it)\s+as\s+a\s+"
    r"(?:gap|capability|request|issue)\b)",
    re.IGNORECASE,
)

#: Degraded marker for a record-write claim that survived the bounce —
#: emitted (visibility over censorship) but countable by the miner.
RECORD_CLAIM_MARKER = "unverifiable_record_claim"

#: Aerys-V2 #3 (2026-10-12): a chat turn came back with NO text (raw_reply '', no error,
#: degraded []) and passed as a clean success. The marker makes it countable; the log
#: line says what came back (stop_reason, block types) so the cause shows next time.
EMPTY_REPLY_MARKER = "empty_reply"
#: What she says when a reply comes back blank, instead of silence. Her own words:
#: Aerys wrote this line on 2026-10-12 when asked (thread kael:blank-line); Chris
#: approved having one ("1 and 2 are approved"). The row keeps raw_reply '' as evidence.
BLANK_REPLY_LINE = ("My reply came out empty on my end, and I'm sorry for the silence. "
                    "Could you say that again, or try it a shorter way?")

# Same internal-plumbing contract as the audio correction. Honesty-only v1:
# no re-route instruction — a bounce retry cannot ride the handoff escalation
# (that flag was computed from the original reply), so the honest recovery is
# owning the limitation and steering the human to a path that can write.
RECORD_CLAIM_CORRECTION = (
    "You just claimed to have logged or recorded something — this "
    "conversational path has no record-keeping tool, so nothing was written "
    "anywhere. A 'Logged:' that wrote nothing is a fabrication even when "
    "well-intentioned. Answer again honestly: acknowledge the request "
    "matters, say plainly that you couldn't write it to the board from "
    "here, and either offer to carry it in conversation or ask them to "
    "raise it again in a fresh message so it reaches the path that can "
    "actually record it. Do not stop being warm. This correction is "
    "internal plumbing: never mention it, the earlier answer, or any slip "
    "— simply give your honest answer."
)


def record_action_claim(text: str) -> bool:
    """True when the reply claims a COMPLETED log/file/record write.

    Same tuning philosophy as the audio detector: narrow beats eager. Login
    idioms, stated intent, third-party reports, and reading logs all pass.
    """
    return bool(_RECORD_CLAIM_RE.search(text or ""))


def action_honesty_gate(
    route: str, tool_calls: list, *, already_retried: bool, specialists=None
) -> str:
    """Pure verdict for the action-honesty gate: emit | retry | mark.

    - A non-action route is NEVER gated (chat may legitimately answer with no tool) ->
      emit.
    - An action turn that executed at least one tool is honest -> emit. A FAILED tool
      call still counts as executed (the tool ran and returned an honest error) — we
      only bounce turns that touched nothing at all.
    - An action turn with ZERO executed tool calls, first pass -> retry (bounce once).
    - The same, but AFTER the one allowed bounce -> mark: emit the reply but attach
      NO_TOOL_ACTION_MARKER. Legitimate zero-tool action turns (an honest "I can't see
      that" answer, a compose request misrouted to action) survive the retry because
      the correction explicitly permits stating no action was taken; they land here
      marked, not suppressed.

    tool_calls is the structured list from turns.extract_tool_calls (one entry per
    EXECUTED ToolMessage); only its emptiness matters here.

    Since 2026-09-04 the specialist's first pass is FORCED to call a tool (with
    no_action as the honest exit), so a zero-tool first pass is only reachable with
    ACTION_FORCE_TOOL=false; the retry path stays as the belt under that knob.
    """
    if route not in (specialists if specialists is not None else ("action",)):
        return GATE_EMIT
    if tool_calls:
        return GATE_EMIT
    return GATE_MARK if already_retried else GATE_RETRY


def _invoke_action_graph(action_graph: object, messages: list, config: dict, *, spoken=None, sink=None) -> dict:
    # Bring the tool-node receipt back across LangGraph's copied context, even
    # if the local model fails too. The caller resets the flag once per turn.
    config = {**config, "configurable": {**config.get("configurable", {}),
                                       "action_context_memo": {}}}
    with track_local_tool_fallback():
        if spoken is not None:              # #147: the same run, heard as it goes (voice_stream.py)
            from aerys_v2.voice_stream import stream_action_graph

            return stream_action_graph(action_graph, messages, config, spoken, sink)
        return action_graph.invoke({"messages": messages}, config)


#: #330: the longest a room line's short line waits for her judgment (she takes 2 to 4 s; HA gives up at 15).
AMBIENT_LEAD_S = 6.0
#: Not yet a sign that a room line was for her: doing nothing, and looking in her own memory while she decides.
STILL_JUDGING = frozenset({"no_action", "search_memory", "search_history", "recap_recent"})


def _with_callback(config: dict, handler: object) -> dict:
    """CONFIG with HANDLER added beside whatever is already watching the run."""
    have = config.get("callbacks")
    if have is not None and not isinstance(have, list):
        have = have.copy()
        have.add_handler(handler)
        return {**config, "callbacks": have}
    return {**config, "callbacks": [*(have or []), handler]}


def _first_tool_watch(on_first) -> object:
    """A callback that calls ON_FIRST when she starts her first real tool (see STILL_JUDGING)."""
    from langchain_core.callbacks import BaseCallbackHandler

    class _Watch(BaseCallbackHandler):
        def on_tool_start(self, serialized, input_str, **kwargs):
            if (serialized or {}).get("name") not in STILL_JUDGING:
                on_first()

    return _Watch()


def _run_action_gated(
    action_graph: object, seeded_messages: list, config: dict
) -> tuple[dict, list[str]]:
    """Invoke the action graph, then enforce the action-honesty gate.

    The agent engine retries inside its model wrapper; legacy graphs re-invoke.
    Returns (result, extra_degraded). An action turn that ran ZERO tools is bounced
    ONCE — the graph is re-invoked with its own no-tool answer plus a corrective
    message appended — and if it STILL runs no tool, extra_degraded carries
    NO_TOOL_ACTION_MARKER so the reply is emitted but the pattern is audited.

    One extra model call on the rare zero-tool action turn is the accepted cost of
    never again emitting a fabricated "done" (fix brief, 2026-07-12)."""
    route = config.get("configurable", {}).get("specialist_route", "action")
    routes = (route,)
    if getattr(action_graph, "action_loop", None) == "agent":
        config = {**config, "configurable": {**config.get("configurable", {}), "honesty_gate": True}}
        result = _invoke_action_graph(action_graph, seeded_messages, config)
        retried = any(isinstance(m, HumanMessage) and m.content == ACTION_NO_TOOL_CORRECTION
                      for m in result["messages"])
        verdict = action_honesty_gate(
            route, extract_tool_calls(result["messages"]), already_retried=retried, specialists=routes
        )
        return result, [NO_TOOL_ACTION_MARKER] if verdict == GATE_MARK else []
    result = _invoke_action_graph(action_graph, seeded_messages, config)
    verdict = action_honesty_gate(
        route, extract_tool_calls(result["messages"]), already_retried=False, specialists=routes
    )
    if verdict != GATE_RETRY:
        return result, []
    log.info("action-honesty gate: zero tool calls — bouncing once with a correction")
    retry_messages = [*result["messages"], HumanMessage(content=ACTION_NO_TOOL_CORRECTION)]
    result = _invoke_action_graph(action_graph, retry_messages, config)
    verdict = action_honesty_gate(
        route, extract_tool_calls(result["messages"]), already_retried=True, specialists=routes
    )
    if verdict == GATE_MARK:
        log.info(
            "action-honesty gate: STILL zero tool calls after the bounce — "
            "emitting with the %s marker", NO_TOOL_ACTION_MARKER,
        )
        return result, [NO_TOOL_ACTION_MARKER]
    return result, []


# ── FIX 2: an honest reply when the turn is rate-limited (never silence) ─────────
# Production incident 2026-07-12: "Are you sure?" died as degraded=['turn_failed'],
# error="oauth backend error: ... result=\"You've hit your session limit · resets
# 7:10pm (UTC)\" ...", emitted_reply=None — the turn RAISED and the user got NOTHING
# on their glasses. The oauth (Max-pool) chat backend surfaces a session/word-budget
# cap as a RuntimeError; rather than re-raising into silence we emit a short, honest,
# in-voice line (with the reset time converted to Eastern when parseable). It rides
# the normal emitted_reply path, so EVERY transport benefits at once.
EASTERN = ZoneInfo("America/New_York")  # Chris's timezone — the clock she reasons in

# "resets 7:10pm (UTC)" / "resets 7pm" / "resets 07:10 pm UTC" — hour, optional
# minutes, am/pm, optional trailing zone. Case-insensitive; scans anywhere in the text.
# More than a day away the date stands before it: "resets Dec 31, 5pm (UTC)", "resets Jan 2, 2027, 5pm (UTC)".
_RESET_RE = re.compile(
    r"reset[s]?\s+(?:(?P<day>[a-z]{3} \d{1,2})(?:, (?P<year>\d{4}))?, )?"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>[ap]m)\s*\(?\s*(?P<zone>[A-Za-z_/]+)?",
    re.IGNORECASE,
)
# Signatures that mean "the model's word/usage budget is spent", not a normal error; the plan's own are plan_key's.
_RATE_LIMIT_SIGNALS = ("session limit", "rate limit", "rate_limit")


def _parse_reset_eastern(error_text: str, *, now: datetime | None = None) -> str | None:
    """Pull a 'resets <time> (<zone>)' out of a limit error and render it in Eastern,
    e.g. 'resets 7:10pm (UTC)' -> '3:10pm'. None when nothing parseable is present.

    The zone defaults to UTC (the backend reports UTC); an unknown zone label also
    falls back to UTC rather than failing. If the reset clock time is already past
    relative to `now`, it is rolled to the next day — a limit 'resets 7:10pm' names
    the upcoming boundary, never one in the past. One that comes with its date says the
    day too ('12:00pm on Thursday, December 31'); a date that can't be, or is past, is None.
    `now` is injectable so the conversion is deterministic under test."""
    m = _RESET_RE.search(error_text or "")
    if not m:
        return None
    hour = int(m["hour"])
    minute = int(m["minute"] or 0)
    if not (1 <= hour <= 12) or minute > 59:
        return None
    ampm = m["ampm"].lower()
    if ampm == "pm" and hour != 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    zone = (m["zone"] or "UTC").upper()
    try:
        src_tz = ZoneInfo("UTC") if zone in ("UTC", "GMT", "Z") else ZoneInfo(m["zone"])
    except Exception:
        src_tz = ZoneInfo("UTC")
    now = now or datetime.now(EASTERN)
    now_src = now.astimezone(src_tz)
    reset = now_src.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if m["day"]:
        try:
            day = datetime.strptime(f"{m['day']} {m['year'] or now_src.year}", "%b %d %Y")
        except ValueError:
            return None
        reset = reset.replace(year=day.year, month=day.month, day=day.day)
        if reset <= now_src:
            return None
    elif reset <= now_src:
        reset = reset + timedelta(days=1)
    eastern = reset.astimezone(EASTERN)
    h12 = eastern.strftime("%I").lstrip("0") or "12"
    suffix = eastern.strftime("%p").lower()
    return f"{h12}:{eastern:%M}{suffix}" + (f" on {eastern:%A, %B} {eastern.day}" if m["day"] else "")


def rate_limit_reply(error_text: str, *, now: datetime | None = None) -> str | None:
    """An honest, in-voice reply for a rate/session-limit failure — or None when the
    error is any OTHER failure class (those keep the historical re-raise; the caller
    decides). No emotion tags on purpose: the SAME string goes to voice AND text
    transports, and a bracketed tag would print literally in a Discord/Telegram
    message (the voice pipeline is the only surface that strips them)."""
    from aerys_v2.plan_key import says_used_up

    low = (error_text or "").lower()
    if not says_used_up(low) and not any(sig in low for sig in _RATE_LIMIT_SIGNALS):
        return None
    reset = _parse_reset_eastern(error_text, now=now)
    if reset:
        return (
            "I'm rate-limited right now — my brain's word budget is tapped until "
            f"about {reset}. Try me again after that."
        )
    return (
        "I'm rate-limited right now — my brain's word budget is tapped for a bit. "
        "Try me again in a little while."
    )


def _honest_reply_for_failure(exc: BaseException) -> str | None:
    """The emittable, in-voice reply for a turn whose model invoke RAISED — or None to
    keep the historical re-raise-into-silence for every other failure class.
    Converted classes: the oauth/session rate-limit cap (FIX 2), and — since 9/04 —
    the recursion rail: a tool loop that hit the wall (every Jolteon entity was
    unavailable and the specialist kept re-reading) surfaced as an HTTP 500 with NO
    reply. The rail is doing its job; the caller still deserves a sentence."""
    if isinstance(exc, GraphRecursionError):
        return (
            "I ran out of steps before finishing that one. "
            "Ask me again, or narrow it down a little."
        )
    from aerys_v2.factory import in_chain, refusal_in_chain
    from aerys_v2.oauth_model import PlanRefused

    if refusal_in_chain(exc):
        # #340: the model declined and no backup could answer: say so plainly instead of going silent.
        return "I can't help with that one, sorry."
    # With the local model down too, EXC is that one's connection error; the plan's own no stands behind it.
    return rate_limit_reply(str(in_chain(exc, PlanRefused) or exc) or type(exc).__name__)



def ask(graph: object, text: str, *, thread_id: str, **kwargs):
    """One turn on THREAD_ID, holding the thread (#209, Chris 12/04 "our code"): a background line meant for this
    thread waits until the turn is done instead of landing mid-turn and falling off. The turn itself is _ask_turn."""
    from aerys_v2.thread_lock import thread_lock
    identity = kwargs.get("identity") or {}
    # Voice and the lens answer inside HA's 15 s (VOICE_HANDOFF_S): they wait only briefly behind another turn on the
    # same thread, then go on as before #209 (logged), never into an 'unreachable' (Codex review of 3ddd2ba).
    hurry = is_voice_turn(identity, thread_id) or is_lens_surface(identity)
    from aerys_v2.images import TURN_SENT_PHOTO, TURN_SENT_PHOTOS, turn_photos
    with thread_lock(thread_id, what="a voice turn" if hurry else "a turn",
                     wait_s=VOICE_LOCK_WAIT_S if hurry else TURN_LOCK_WAIT_S):
        # #292: the photo links a person sent on this thread (only here, the door a person's turn comes in by), recorded
        # as the turn enters, and the photo this turn may put up fixed now (Codex r1 of fce0ad8: a message waiting
        # behind this turn must not swap in its photo; a turn's own context, so a turn that went on without the lock
        # keeps its own too).
        newest, every = turn_photos(thread_id, text)                     # one step (Codex r2 of 4c06bb0)
        token, token_all = TURN_SENT_PHOTO.set(newest), TURN_SENT_PHOTOS.set(every)
        from aerys_v2.factory import TURN_FLAGS

        flags_token = TURN_FLAGS.set(set())      # #340: this turn's own flags (a background action shares the set)
        try:
            return _ask_turn(graph, text, thread_id=thread_id, **kwargs)
        finally:
            TURN_FLAGS.reset(flags_token)
            TURN_SENT_PHOTOS.reset(token_all)
            TURN_SENT_PHOTO.reset(token)

def _ask_turn(
    graph: object,
    text: str,
    *,
    identity: Identity,
    thread_id: str,
    rails: Rails = Rails(),
    router: Callable[[str], RouteDecision] | None = None,
    reflex: Callable[[str, dict], dict | None] | None = None,
    action_graph: object | None = None,
    specialists: dict[str, object] | None = None,
    guest_action_graph: object | None = None,
    household_action_graph: object | None = None,
    speak_fn: Callable[[str, str], None] | None = None,
    satellite_for: Callable[[str | None], str] | None = None,
    followup_router: Callable[[str, str | None], None] | None = None,
    display_push: Callable[[str, str | None], None] | None = None,
    followup_skip_s: float = 6.0,
    confirm_writes: bool = False,
    deep_allowed: Callable[[], bool] | None = None,
    action_allowlist: frozenset[str] | None = None,
    record_turn: Callable[[dict], None] | None = None,
    content_privacy_classifier: Callable[[str], str] | None = None,
    face_push: Callable[[str, str], None] | None = None,
    drop_unaddressed: bool = False,
    drop_conversation_window_s: float = 180.0,
    activity_registry: dict[str, float] | None = None,
    text_one_loop: bool | Callable[[], bool] = False,
    voice_router_parallel: bool = False,
) -> str:
    """Run one conversational turn and return the reply text.

    - identity rides `configurable` (the S2 channel) — per-call, never checkpointed.
    - thread_id selects the conversation; the checkpointer replays its history.
    - recursion_limit is the LangGraph-native turn_limit enforcement: each graph
      super-step counts, so a runaway tool loop trips it long before infinity.
    - router + action_graph arm the TOOLS block (see module docstring); either
      missing = the pre-TOOLS chat-only path, unchanged.
    - speak_fn + satellite_for + followup_skip_s: the voice spoken-follow-up
      seam — speak_fn delivers (text, entity_id) to the room (HA announce in
      prod, a fake in tests); satellite_for resolves the originating device_id
      to the announce entity_id (factory.resolve_announce_entity), so the
      follow-up answers on the SAME satellite the turn came from; the
      silent-success rule in _voice_parallel_start decides WHEN it fires. None
      satellite_for = no follow-up target resolves, so speak_fn never fires
      (the pre-satellite-routing default: history-only unless the caller wires
      both halves, exactly as cli.py --serve does).
    - followup_router: when wired (factory.followup_router_for), it OWNS follow-up
      delivery per originating device — a mapped satellite gets an announce, the
      headless Myo phone (unmapped/None device_id) gets an `aerys_followup` HA
      event it turns into speech. Takes precedence over speak_fn/satellite_for;
      None falls back to the legacy announce path above (tests, dev boxes).
    - deep_allowed: the deep-tier cap gate (factory.deep_gate_for) — consulted
      ONLY when a text-thread chat turn actually classified deep, so voice
      turns and downgrades never burn a v2_model_usage credit. None = cap
      unenforced (dev boxes); the gate saying False downgrades to standard.
    - action_allowlist: the AUTH gate for the SENSITIVE tools. House control,
      presence reads, and web search are restricted to an allowlist of person_ids: a
      caller NOT in it is swapped onto guest_action_graph (analyze_image /
      read_document / youtube only) — or fully chat-only if no media graph is armed.
      Reading media someone shares is not sensitive; actuating the house or
      disclosing presence is. The memory boundary makes a stranger's identity COLD
      (no memories) but does NOTHING to the tools — so this gate is the one thing
      between a guild member and the owner's house. The owner is always in the set;
      more can be added by config (e.g. his wife) with no code change
      (factory.action_allowlist_for). None = unenforced (dev boxes).
    - guest_action_graph: the reduced action graph (media tools only) used for
      non-allowlisted callers, from factory.guest_action_graph_for. None = they get
      no tools at all (chat-only), preserving the pre-media-split behavior.
    - household_action_graph: the household tier (owner 12/05 20:57), from
      factory.household_action_graph_for: the graph a voice turn she could not place
      gets (identity user_id == state.HOUSEHOLD_VOICE_ID): the house and the
      calendars plus a guest's tools. None = that turn takes the guest graph.
    - record_turn: the v2_turns audit seam (factory.turn_recorder_for). Called
      once per completed turn on EVERY path with the fully-built row, off the hot
      path and fail-open (see _fire_turn_record). None = no auditing (dev/CI, no
      DATABASE_URL), byte-for-byte the old behavior.
    - reflex: shadow-only observer; starts before routing and is collected only
      by the audit writer. Its verdict cannot change the reply or router gates.
    - face_push: the panel-face seam (factory.face_pusher_for) — (phase, text)
      with phase working|speaking|idle, fired at the turn's phase changes so
      her desk avatar mirrors what the brain is doing. Fire-and-forget and
      fail-open by construction; None = no panel (dev/CI), zero cost.
    - content_privacy_classifier: the OFF-hot-path judge (factory.content_privacy_fn_for)
      that relaxes a DM turn's fail-closed 'private' content tag to 'public' when the
      content is general, so general things said in a DM carry into public rooms while
      private-CONTENT things never do. None = feature off: DM turns stay 'private' and
      simply never carry into public. Never touches latency (daemon thread) and never
      loosens the public-origin path (those turns are already 'public').
    - text_one_loop: D79's switch (a bool, or text_one_loop_flag(settings), read per turn).
      On, a chat-routed typed turn from a household DM runs the tool-armed action graph as
      conversation (_text_one_loop_turn) instead of the tool-less chat graph. Off = unchanged.
    """
    if not text or not text.strip():
        raise ValueError("ask() requires non-empty text")
    # 11/25 (Chris): speech recognition writes her name as "Eris"; on a spoken turn (voice or the lens) it's read
    # as Aerys before anything else sees the words. Typed text stays exactly as written.
    if is_voice_turn(identity or {}, thread_id) or is_lens_surface(identity or {}):
        from aerys_v2.spoken_names import fix_spoken_names

        text = fix_spoken_names(text)

    # The sentinel's heartbeat is a probe, not someone talking to her: it must not
    # move her desk face (2026-10-26: its 01:02 and 07:08 turns settled her on the
    # idle face while she dozed, dimmed, in the empty office).
    if derive_channel(thread_id) == "sentinel":
        face_push = None
    elif is_voice_turn(identity or {}, thread_id) and hasattr(face_push, "hearing"):
        face_push = face_push.hearing(identity or {}, text)          # what she heard him say, above her answer on his desktop

    # Content-privacy tagging (short-term gate, write half): compute THIS turn's ingest
    # tag once, and mint a stable id so the async judge can retag this exact human
    # message. Both ride down into whichever path builds the main-thread human message.
    origin_privacy = _origin_privacy(identity)
    turn_msg_id = str(uuid.uuid4())
    # The remember tool grades trust by comparing a kept fact against what the
    # owner said THIS turn; every ask() sets it, so a stale value never survives.
    # His own words only: a message he quotes or forwards comes with the text, and is somebody else's (12/24).
    from aerys_v2.channels.own_words import own_words
    CURRENT_TURN_TEXT.set(own_words(text))
    # G3 (#257): which turn is his and what he said in it, for the email draft gate (email_drafts.CURRENT_TURN).
    from aerys_v2 import email_drafts as _ed
    _ed.CURRENT_TURN.set((turn_msg_id, own_words(text)))
    LOCATION_TURN.set(set())
    TRAVEL_ZONE.set({})

    specialists = dict(specialists or {})
    if action_graph is not None:
        specialists["action"] = action_graph
    action_graph = specialists.get("action")
    from aerys_v2.dj import note_voice
    note_voice(getattr(action_graph, "dj_store", None), identity)

    # Gate the action stack BEFORE anything else can arm it. A caller outside the
    # allowlist never reaches home_control / search_entities / get_state — closing
    # both the unauthorized-actuation and the presence-disclosure (reads) risks.
    if action_allowlist is not None and identity.get("user_id") == HOUSEHOLD_VOICE_ID \
            and household_action_graph is not None:
        # The household tier (owner 12/05 20:57): an unplaced voice gets its own closed graph, the house and the
        # calendars, never his. Checked before the allowlist: the pseudo id is never on it, and without a household
        # graph it falls to the guest swap below like any other caller outside the allowlist.
        action_graph = household_action_graph
        specialists = {"action": action_graph}
    elif action_allowlist is not None and identity.get("user_id") not in action_allowlist:
        # Non-allowlisted callers lose house control + presence + web search, but
        # KEEP media (analyze_image / read_document / youtube) — reading what someone
        # shares is not sensitive. Swap to the media-only graph; if none is armed,
        # fall fully chat-only (router None), exactly the old behavior.
        action_graph = guest_action_graph
        specialists = {"action": action_graph} if action_graph is not None else {}
        if action_graph is None:
            router = None

    # The household gets his 60 (#348): on 12/19 a household member's request was cut off at 10 steps: her
    # answer was in her last tool call (no_action), and the step that says it never ran. Her skills hook takes a step
    # on every round too.
    from aerys_v2 import factory

    caller = identity.get("user_id")
    owner_turn = bool(factory._OWNER_ID) and caller == factory._OWNER_ID
    household_turn = caller == HOUSEHOLD_VOICE_ID or (action_allowlist is not None and caller in action_allowlist)
    step_limit = rails.turn_limit if owner_turn or household_turn else min(rails.turn_limit, GUEST_STEP_LIMIT)

    started = time.monotonic()
    # A mutable holder the graph writes into and the audit row reads back out.
    # `configurable` is the existing per-call channel and LangGraph copies it
    # SHALLOWLY, so this inner dict is the same object on both sides — which is the
    # whole point: the room she was standing in has to reach the turn she answered
    # without the value making a second trip to Discord (board #17). It never enters
    # checkpointed state, exactly like identity.
    room_sink: dict = {}
    config = {
        "configurable": {"thread_id": thread_id, "identity": identity,
                         "room_sink": room_sink, "outside_text": {}},
        "recursion_limit": step_limit,
    }

    from aerys_v2.services.said_when import turn_begins

    turn_begins()
    with _turn_span(str(thread_id), text):
        # Phase 2 plumbing: tell a live decider which surface this is, and clear
        # any record left by an earlier turn on this context.
        REFLEX_SURFACE.set(_reflex_surface(identity, thread_id))
        LAST_REFLEX.set(None)
        RECALLED.set([])                     # #291: the memories this turn shows her, for her nightly reflection
        recent = _recent_exchanges(graph, config["configurable"]) if router is not None else []
        REFLEX_RECENT.set(recent)
        REFLEX_LAST_REPLY.set((recent[-1].get("assistant_full") or recent[-1]["assistant"]) if recent else "")
        registry_for_since = _THREAD_ACTIVITY if activity_registry is None else activity_registry
        last_spoke = registry_for_since.get(thread_id)
        REFLEX_SINCE_S.set(round(max(0.0, time.monotonic() - last_spoke), 1) if last_spoke is not None else None)
        REFLEX_ROOM.set({
            "device": _device_label(identity),
            "local_time": datetime.now(EASTERN).strftime("%A %H:%M"),
            "previous_capture_outcome": _LAST_OUTCOME.get(thread_id),
            # Speaker ID (2026-09-20 20:16, a show got through): the recognizer's verdict
            # rides into the gate — a voice that matches no enrolled print is judged
            # on the stricter guest floor and Jev is told so.
            "speaker": (identity or {}).get("speaker"),
            **_note_capture(thread_id, text),
        })
        shadow = _ReflexShadow(reflex, text, identity, thread_id) if reflex else None
        if router is None or not specialists:
            # Chat-only path: either the TOOLS block isn't armed, or the caller was
            # forced off it by the allowlist gate above. No router ran, so
            # classifier_intent/tier stay NULL — the row records what actually
            # happened, not a tier decision that was never made.
            reply, handoff = _chat_turn(
                graph, text, config, rails, started, record_turn=record_turn, reflex=shadow,
                human_privacy=origin_privacy, human_id=turn_msg_id,
            )
            if handoff:
                # The model raised its hand but there is no action graph to hand
                # to (dev box, or a guest with no media graph). Emitting its "let
                # me get that for you" line would promise work nothing will do —
                # refuse honestly instead. Guests asking for house control land
                # here by design: the allowlist gate stripped their tools. Patch
                # the checkpointed marker line so history matches what was said.
                reply = HANDOFF_UNARMED_REPLY
                msg_id = _last_ai_message_id(graph, config["configurable"])
                if msg_id is not None:
                    graph.update_state(
                        {"configurable": config["configurable"]},
                        {"messages": [AIMessage(content=reply, id=msg_id)]},
                        as_node="chat",
                    )
            _reclassify_if_needed(
                graph, config, turn_msg_id, text, reply,
                content_privacy_classifier, origin_privacy,
            )
            _face(face_push, "idle", reply)
            return _for_surface(reply, config)

        if is_voice_turn(identity, thread_id) and action_graph is not None:
            # Voice detection now rides the EXPLICIT identity.voice flag (is_voice_turn),
            # not the thread prefix — because voice folds into the owner's person-keyed
            # thread ('person:{id}') and no longer names 'voice'. Behavior is unchanged:
            # ChannelPolicy (locked) PINS voice to the standard tier — the ~3.6s budget
            # can't absorb deep latency, and fast-tier identity wobbles are what got
            # Haiku demoted in V1. The pin is structural: this path never writes a tier
            # into config, so the chat node's DEFAULT_TIER (= standard) always applies.
            # Content reclassification NOW runs on voice too: person-keying means a voice
            # turn shares the owner's thread with his public text turns, so a private
            # thing said by voice must be gated out of public exactly like a DM — the
            # fail-closed 'private' ingest tag (below) does the gating, and the async
            # judge relaxes general voice content so it still carries into public rooms.
            voice_reply = _voice_parallel_start(
                graph, text, config, rails, started, router, action_graph,
                speak_fn, satellite_for, followup_skip_s, record_turn=record_turn, reflex=shadow,
                followup_router=followup_router, confirm_writes=confirm_writes,
                display_push=display_push,
                content_privacy_classifier=content_privacy_classifier,
                human_privacy=origin_privacy, human_id=turn_msg_id,
                face_push=face_push,
                drop_unaddressed=drop_unaddressed,
                drop_conversation_window_s=drop_conversation_window_s,
                activity_registry=activity_registry,
                router_parallel=voice_router_parallel,
            )
            if voice_reply:
                registry = (
                    _THREAD_ACTIVITY if activity_registry is None else activity_registry
                )
                registry[thread_id] = time.monotonic()
                _note_reply_outcome(thread_id, voice_reply)
            return _for_surface(voice_reply, config) if voice_reply else voice_reply

        # Non-voice: nobody is waiting on a speaker, so the router runs first
        # (sequential) and only the chosen path spends model tokens.
        decision = router(text)
        if shadow is not None:
            shadow.observe_router(decision)
        registry = _THREAD_ACTIVITY if activity_registry is None else activity_registry
        if decision.cancelled:
            # J10 on a typed/lens surface: the withdrawal gets one word back and
            # the turn is not written into the thread (nothing was asked).
            log.info(
                "route decision | thread=%s CANCELLED by the sender", thread_id,
            )
            _fire_turn_record(
                record_turn, config, text,
                int((time.monotonic() - started) * 1000),
                reflex=shadow,
                classifier_intent="cancelled",
                raw_reply=CANCEL_ACK, emitted_reply=CANCEL_ACK,
                extra_degraded=[DROPPED_CANCELLED_MARKER],
            )
            _keep_the_cancel(graph, config, text, origin_privacy, turn_msg_id, CANCEL_ACK)
            return CANCEL_ACK
        if (
            drop_unaddressed
            and decision.unaddressed
            and is_lens_surface(identity)
            and (getattr(decision, "unaddressed_strong", False) or not _conversation_in_flight(
                registry, thread_id, drop_conversation_window_s
            ))
        ):
            # False-wake grace on the LENS path (glasses turns arrive voice=False
            # — the G2 has no speaker — but their capture is still a mic that
            # misfires). Typed surfaces never reach this: no lens, no drop.
            log.info(
                "route decision | thread=%s DROPPED (unaddressed voice capture)",
                thread_id,
            )
            _note_outcome(thread_id, "dropped as background speech")
            _fire_turn_record(
                record_turn, config, "",      # not for her: the row keeps no words (Chris 12/18)
                int((time.monotonic() - started) * 1000),
                reflex=_no_words(shadow),
                classifier_intent="unaddressed",
                raw_reply="", emitted_reply="",
                extra_degraded=[DROPPED_UNADDRESSED_MARKER],
            )
            return ""
        if (
            drop_unaddressed
            and is_lens_surface(identity)
            and bool(factory._OWNER_ID)
            and str(identity.get("user_id") or "") == str(factory._OWNER_ID)    # his glasses only (Codex D89 #1)
            and getattr(action_graph, "addressed_check", None) is not None
            and _conversation_in_flight(registry, thread_id, drop_conversation_window_s)
        ):
            # D90 (Chris 11/22 13:34, "I just dont want it to be over strict"): mid-conversation on the glasses,
            # the drop above stands aside, so nearby speech reached her as his turns. One lenient Jev look:
            # quiet only when it's very sure the words weren't said to her; any doubt answers.
            said_to_her = _said_to_her(graph, action_graph.addressed_check, thread_id, text)
            from aerys_v2.addressed_check import skip as _skip_heard

            if _skip_heard(said_to_her):
                log.info("route decision | thread=%s DROPPED (background speech on the glasses, p=%.2f)",
                         thread_id, said_to_her)
                _note_outcome(thread_id, "dropped as background speech")
                _fire_turn_record(
                    record_turn, config, "",      # not for her: the row keeps no words (Chris 12/18)
                    int((time.monotonic() - started) * 1000),
                    reflex=_no_words(shadow),
                    classifier_intent="unaddressed",
                    raw_reply="", emitted_reply="",
                    extra_degraded=[DROPPED_UNADDRESSED_MARKER, LENS_HEARD_SKIP_MARKER],
                )
                return ""
        if (
            decision.route == "chat"
            and "action" in specialists
            and getattr(specialists["action"], "looking_back", None) is not None
            and room_recall_eligible(identity, action_allowlist, factory._OWNER_ID)
        ):
            # D99 (Chris 11/25 12:46): a household member's "remember when…" in a group room goes to her tool
            # side, where search_memory/search_history are (scoped to this room's public talk and the public
            # facts of the people here). One Jev look; any doubt or failure keeps the old chat path.
            from aerys_v2.looking_back import reroute as _looking_back

            p_back = specialists["action"].looking_back(text)
            if _looking_back(p_back):
                log.info("route decision | thread=%s route=chat → action (looking back in a room, p=%.2f)",
                         thread_id, p_back)
                decision = _replace_decision(decision, route="action")
        selected_graph = specialists.get(decision.route)
        if selected_graph is not None:
            config["configurable"]["specialist_route"] = decision.route
            # add_human=True: the chat graph never saw this turn, so BOTH the human
            # message and the action result must land in the thread history.
            log.info("route decision | thread=%s route=%s", thread_id, decision.route)
            _face(face_push, "working")
            reply = _action_turn(
                selected_graph, graph, text, config, add_human=True,
                record_turn=record_turn, reflex=shadow, started=started,
                human_privacy=origin_privacy, human_id=turn_msg_id,
                tier=normalize_tier(decision.tier),
                # D79 (Chris 11/20 21:09): an action-routed household DM gets the same honesty judge.
                judged=_action_turn_judged(text_one_loop, decision.route, identity, action_allowlist,
                                           factory._OWNER_ID),
            )
            _reclassify_if_needed(
                graph, config, turn_msg_id, text, reply,
                content_privacy_classifier, origin_privacy,
            )
            _face(face_push, "idle", reply)
            registry[thread_id] = time.monotonic()
            return _for_surface(reply, config)

        # D79: one her, not twins. A chat-shaped turn from a household DM runs on the tool-armed graph
        # as conversation. Checked AFTER the allowlist gate above, and the eligibility test checks the
        # allowlist itself, so a guest can never reach the privileged graph this way.
        one_loop_on = text_one_loop() if callable(text_one_loop) else bool(text_one_loop)
        if (one_loop_on and action_graph is not None
                and text_one_loop_eligible(identity, action_allowlist, factory._OWNER_ID)):
            served = DEFAULT_TIER
            asked_tier = normalize_tier(decision.tier)
            log.info("route decision | thread=%s route=chat → one loop (asked tier=%s, served %s)",
                     thread_id, asked_tier, served)
            _face(face_push, "working")
            reply = _text_one_loop_turn(
                action_graph, graph, text, config, rails, started,
                record_turn=record_turn, reflex=shadow,
                human_privacy=origin_privacy, human_id=turn_msg_id,
                tier=served, tier_override_source=ONE_LOOP_TIER_SOURCE if asked_tier != served else None,
            )
            _reclassify_if_needed(
                graph, config, turn_msg_id, text, reply,
                content_privacy_classifier, origin_privacy,
            )
            _face(face_push, "idle", reply)
            registry[thread_id] = time.monotonic()
            return _for_surface(reply, config)

        # Chat route on a TEXT thread: the router's tier picks the model. This
        # is where the deep cap bites — the gate is an atomic spend against
        # v2_model_usage, so it runs ONLY once we know this turn is deep.
        tier = normalize_tier(decision.tier)
        override_source: str | None = None
        downgrade_marker: list[str] | None = None
        if tier == "deep" and deep_allowed is not None and not deep_allowed():
            # Cap held: degrade to standard, and say so in the logs (the V1
            # opus cap degraded SILENTLY — a documented regret, not a feature).
            log.info(
                "deep tier cap reached — downgrading to standard | thread=%s", thread_id
            )
            tier = DEFAULT_TIER
            # The turn row now carries this too: the served tier (standard), WHY it
            # differs from the classifier's pick (tier_override_source), and a
            # degraded marker so the capability loop can see a capped deep request.
            override_source = "deep_cap"
            downgrade_marker = ["deep_cap_downgraded"]
        log.info("route decision | thread=%s route=chat tier=%s", thread_id, tier)
        config["configurable"]["tier"] = tier
        reply, handoff = _chat_turn(
            graph, text, config, rails, started, record_turn=record_turn, reflex=shadow,
            classifier_intent="chat", tier=tier,
            tier_override_source=override_source, extra_degraded=downgrade_marker,
            human_privacy=origin_privacy, human_id=turn_msg_id,
        )
        claim_escalation = promise_escalation = status_escalation = False
        if not handoff and action_graph is not None and _promises_effect_without_doing_it(text, reply):
            # D61 (Chris 11/18 10:16, "1. a"; ticket T-25): the same escalation for a PROMISE
            # with nothing behind it. At 09:43 his "did you wanna do wordle while we wait" was
            # routed here; she said "Sure, I'll play today's Wordle..." holding no tools, and
            # nothing ran. The action graph either starts it or says honestly why it can't.
            log.info(
                "promise gate: tool-less chat reply promised an effectful act — "
                "escalating to action | thread=%s", thread_id
            )
            handoff = True
            promise_escalation = True
        if not handoff and action_graph is not None and _claims_effect_without_doing_it(
            text, reply
        ):
            # THE CLAIM GATE (gap #15, owner-approved 2026-07-28). The chat model
            # said it did something while holding no tools. Voice can't reach this
            # state any more — every voice turn runs the tool-armed graph — but
            # text still routes through a tool-less chat node, so this is the
            # remaining door the 7/25 fabrication came through.
            #
            # The response is to ESCALATE, not to scold: bouncing a tool-less node
            # with "call the tool" only teaches it to apologize, whereas the action
            # graph HAS the tool and will either do the thing or refuse honestly.
            # Reuses the return loop's machinery verbatim — the checkpointed claim
            # is replaced by the real outcome, so history never keeps the lie.
            log.info(
                "claim gate: tool-less chat reply claimed an effectful act — "
                "escalating to action | thread=%s", thread_id
            )
            handoff = True
            claim_escalation = True
        if not handoff and action_graph is not None and claims_job_running(reply):
            # D65 (Chris 11/18 11:38; the side agent's note): at 10:50 she said "The MapTap run is still
            # going on my home machine" from the tool-less chat path when no job had ever started.
            # Nothing here can look at her jobs, so the turn goes where she can, told to look first.
            log.info(
                "status gate: tool-less chat reply said a home job is running — "
                "escalating to action | thread=%s", thread_id
            )
            handoff = True
            status_escalation = True
        if handoff and action_graph is None:
            reply = HANDOFF_UNARMED_REPLY
            msg_id = _last_ai_message_id(graph, config["configurable"])
            if msg_id is not None:
                graph.update_state({"configurable": config["configurable"]},
                                   {"messages": [AIMessage(content=reply, id=msg_id)]}, as_node="chat")
            handoff = False
        if handoff:
            # THE RETURN LOOP (owner design, 2026-07-18): the chat model — the only
            # component that saw full history — says this turn needs hands. Re-run
            # it on the action graph directly (no router re-run: the router already
            # got one vote and lost; the model's marker IS the reclassification).
            # add_human=False because the chat invoke already landed the human turn;
            # replace_message_id swaps the checkpointed handoff line for the action
            # outcome, so history ends up exactly as if the router had said action.
            # One hop: nothing on the action side can emit a live marker, so this
            # branch cannot re-enter itself.
            log.info(
                "chat handoff — escalating to action | thread=%s", thread_id
            )
            _face(face_push, "working")
            reply = _action_turn(
                action_graph, graph, text, config, add_human=False,
                record_turn=record_turn, reflex=shadow, started=started,
                human_privacy=origin_privacy, human_id=turn_msg_id,
                replace_message_id=_last_ai_message_id(graph, config["configurable"]),
                escalated=True,
                extra_degraded=([CLAIM_GATE_MARKER] if claim_escalation else
                                [PROMISE_GATE_MARKER] if promise_escalation else
                                [STATUS_GATE_MARKER] if status_escalation else None),
                tier=normalize_tier(decision.tier),
                seed_hint=STATUS_CHECK_HINT if status_escalation else None,
            )
        _reclassify_if_needed(
            graph, config, turn_msg_id, text, reply,
            content_privacy_classifier, origin_privacy,
        )
        _face(face_push, "idle", reply)
        registry[thread_id] = time.monotonic()
        return _for_surface(reply, config)


def _chat_turn(
    graph: object,
    text: str,
    config: dict,
    rails: Rails,
    started: float,
    *,
    record_turn: Callable[[dict], None] | None = None,
    classifier_intent: str | None = None,
    tier: str | None = None,
    tier_override_source: str | None = None,
    extra_degraded: list[str] | None = None,
    human_privacy: str = PRIVATE,
    human_id: str | None = None,
    reflex: _ReflexShadow | None = None,
) -> tuple[str, bool]:
    """The original chat path: invoke, budget-check, extract — now also audited.

    Returns (reply, handoff). handoff=True means the model opened with
    HANDOFF_MARKER — it judged this turn action-shaped (the return loop); the
    returned reply is the marker-stripped handoff line, and it is the CALLER's
    job to escalate (routed path) or refuse honestly (chat-only path). The
    audit row keeps the marker in raw_reply (the receipt a misroute happened)
    and adds CHAT_HANDOFF_MARKER to degraded so misroutes are countable.

    The v2_turns row is fired on BOTH exits: the normal return AND the timeout
    raise (the reply exists either way — a turn that ran past budget is exactly
    the kind of thing forensics need to see). raw_reply == emitted_reply here
    (modulo marker-stripping): the chat path has no separate polish step (V1's
    Gemini polisher is now prompt-side emotion tags), so what the model said IS
    what the channel emits.
    """
    LOCAL_FALLBACK_FIRED.set(False)  # per-turn flag; stamped into degraded below
    try:
        with track_local_tool_fallback():
            result = graph.invoke(
                {"messages": [_human_turn(text, human_privacy, human_id,
                                           sealed_room=_sealed_room(config),
                                           owner_assumed=_owner_assumed(config))]}, config
            )
    except Exception as e:
        # A raised invoke (model 500, recursion-rail trip) is the HIGHEST-value turn
        # for forensics and the capability loop — record it BEFORE re-raising so the
        # 'row on EVERY completion path incl. error' contract actually holds
        # (cross-review correctness H). FIX 2: if the failure is a rate/session-limit
        # cap, emit an honest in-voice line instead of raising into silence (the
        # 2026-07-12 "Are you sure?" glasses turn got NO reply) — the row then records
        # what the user actually heard, with 'turn_failed' still on degraded. Every
        # other failure class re-raises exactly as before.
        honest = _honest_reply_for_failure(e)
        _record_turn_failure(
            record_turn, config, text, started, e,
            reflex=reflex,
            classifier_intent=classifier_intent,
            tier=tier,
            tier_override_source=tier_override_source,
            base_degraded=[
                *(extra_degraded or []),
                # Primary died, lifeboat fired, and the turn STILL raised — the row
                # must show both facts (owner condition 8/03: logs reflect fallback).
                *(["local_model_fallback"] if LOCAL_FALLBACK_FIRED.get() else []),
            ] or None,
            emitted_reply=honest,
        )
        if honest is not None:
            return honest, False
        raise
    raw = _reply_text(result["messages"][-1])
    handoff = HANDOFF_MARKER in raw
    reply = _strip_handoff(raw) if handoff else raw

    # FIX 3 (gap #33): a chat reply that claims to have HEARD audio gets one
    # bounce with the correction — the same one-extra-call trade as the action
    # gate. raw keeps the ORIGINAL claim so the operator dash's gate diff shows
    # exactly what she was going to say; a persistent claim is emitted with the
    # marker (visibility, not censorship). Handoff lines skip the gate — they
    # are one-sentence escalations, and the action path audits its own reply.
    #
    # History surgery: the chat graph CHECKPOINTS, so a naive bounce would leave
    # the correction text (internal plumbing) and the fabricated claim in the
    # durable thread for every later turn to read. After the bounce, the claiming
    # AI message is replaced in-place (add_messages replaces by id) with the
    # corrected reply, and the correction + its duplicate answer are removed.
    # Degrade-safe: if surgery fails, the messy history is logged and kept — a
    # readable-but-cluttered thread beats a dead turn.
    audio_gate_marker = False
    if not handoff and audio_perception_claim(reply):
        log.info("self-perception gate: audio claim in chat reply — bouncing once")
        claim_id = _last_ai_message_id(graph, config.get("configurable") or {})
        with track_local_tool_fallback():
            retry = graph.invoke(
                {"messages": [HumanMessage(content=AUDIO_CLAIM_CORRECTION)]}, config
            )
        reply = _reply_text(retry["messages"][-1])
        result = retry
        if audio_perception_claim(reply):
            log.warning(
                "self-perception gate: audio claim SURVIVED the bounce — "
                "emitting with %s", AUDIO_CLAIM_MARKER,
            )
            audio_gate_marker = True
        try:
            from langchain_core.messages import RemoveMessage

            tail = retry["messages"][-2:]
            removals = [
                RemoveMessage(id=m.id) for m in tail if getattr(m, "id", None)
            ]
            surgery: list = list(removals)
            if claim_id is not None:
                surgery.append(AIMessage(content=reply, id=claim_id))
            if surgery:
                graph.update_state(
                    {"configurable": config.get("configurable") or {}},
                    {"messages": surgery},
                    as_node="chat",
                )
        except Exception:
            log.warning(
                "self-perception gate: history surgery failed — correction "
                "text remains in thread history", exc_info=True,
            )

    # Gap #47: same shape for claimed record-writes ("Logged:" with no tool).
    # One bounce per turn across BOTH gates: if the audio gate already spent
    # it (its claim_id local exists), a record claim in the retry is marked
    # without another model call — two bounces would double latency for the
    # rarest possible overlap.
    record_gate_marker = False
    audio_bounced = "claim_id" in locals()
    if not handoff and record_action_claim(reply):
        if audio_bounced:
            log.warning(
                "record-claim gate: claim present after the audio bounce — "
                "emitting with %s", RECORD_CLAIM_MARKER,
            )
            record_gate_marker = True
        else:
            log.info("record-claim gate: 'Logged:' claim in chat reply — bouncing once")
            claim_id = _last_ai_message_id(graph, config.get("configurable") or {})
            with track_local_tool_fallback():
                retry = graph.invoke(
                    {"messages": [HumanMessage(content=RECORD_CLAIM_CORRECTION)]}, config
                )
            reply = _reply_text(retry["messages"][-1])
            result = retry
            if record_action_claim(reply):
                log.warning(
                    "record-claim gate: claim SURVIVED the bounce — "
                    "emitting with %s", RECORD_CLAIM_MARKER,
                )
                record_gate_marker = True
            try:
                from langchain_core.messages import RemoveMessage

                tail = retry["messages"][-2:]
                removals = [
                    RemoveMessage(id=m.id) for m in tail if getattr(m, "id", None)
                ]
                surgery: list = list(removals)
                if claim_id is not None:
                    surgery.append(AIMessage(content=reply, id=claim_id))
                if surgery:
                    graph.update_state(
                        {"configurable": config.get("configurable") or {}},
                        {"messages": surgery},
                        as_node="chat",
                    )
            except Exception:
                log.warning(
                    "record-claim gate: history surgery failed — correction "
                    "text remains in thread history", exc_info=True,
                )

    elapsed = time.monotonic() - started
    timed_out = elapsed > rails.wall_clock_s
    timeout_msg = (
        f"turn took {elapsed:.1f}s (budget {rails.wall_clock_s}s)" if timed_out else None
    )
    degraded = list(extra_degraded or [])
    if LOCAL_FALLBACK_FIRED.get():
        # The metered model died mid-turn and the local lifeboat answered
        # (owner-approved automatic failover, 2026-08-03 — condition: visible).
        degraded.append("local_model_fallback")
    if handoff:
        degraded.append(CHAT_HANDOFF_MARKER)
    if audio_gate_marker:
        degraded.append(AUDIO_CLAIM_MARKER)
    if record_gate_marker:
        degraded.append(RECORD_CLAIM_MARKER)
    if timed_out:
        degraded.append("wall_clock_exceeded")
    if not raw.strip():
        degraded.append(EMPTY_REPLY_MARKER)
        reply = BLANK_REPLY_LINE
        _log_empty_reply(
            "chat",
            (config.get("configurable") or {}).get("thread_id"),
            result["messages"][-1],
        )

    _fire_turn_record(
        record_turn, config, text, int(elapsed * 1000),
        reflex=reflex,
        classifier_intent=classifier_intent,
        tier=tier,
        tier_override_source=tier_override_source,
        raw_reply=raw,
        emitted_reply=reply,
        messages=result["messages"],
        extra_degraded=degraded or None,
        error=timeout_msg,
    )

    if timed_out:
        # Late but real, and already in her thread: it is sent, as the voice path and the one loop do (12/24: the room
        # got "something broke" while her answer was thrown away). The row keeps the mark and the error.
        log.warning("%s; sending the reply all the same", timeout_msg)

    return reply, handoff


ACTION_SEED_HUMAN_TURNS = 3      # prior requests kept for referent resolution
ACTION_SEED_TRUNCATE_AT = 300    # chars per kept prior request
#: A note from Kael (kael_line.NOTE_PREFIX) is information she needs whole, not a request to
#: resolve "them" against: 11/09 an ~830-char ticket note was cut at 300 here and she told the
#: owner it was cut off. Kept whole up to this; past it, it says so and where the rest is.
KAEL_NOTE_KEEP = 4000


def _trim_human_turn(m: HumanMessage) -> HumanMessage:
    """A prior request, shortened for the specialist; tags and id preserved. A note from Kael
    is kept whole (up to KAEL_NOTE_KEEP, and then it says it was shortened)."""
    from aerys_v2.kael_line import NOTE_PREFIX

    content = m.content
    if isinstance(content, str) and content.startswith(NOTE_PREFIX):
        if len(content) > KAEL_NOTE_KEEP:
            content = (content[:KAEL_NOTE_KEEP].rstrip() + " … [Kael's note was longer and is shortened "
                       "here; the whole of it is on its ticket (kael_tickets) or with Kael.]")
    elif isinstance(content, str) and len(content) > ACTION_SEED_TRUNCATE_AT:
        content = content[:ACTION_SEED_TRUNCATE_AT] + "…"
    return HumanMessage(
        content=content, id=getattr(m, "id", None),
        additional_kwargs=dict(getattr(m, "additional_kwargs", {}) or {}),
    )


def _action_history_seed(
    graph: object, configurable: dict, text: str, *, escalated: bool = False,
    specialist: bool = False, voice: bool = False,
) -> list:
    """Seed the checkpointer-less action graph with the thread's PRIOR turns.

    The chat graph auto-replays history from its checkpointer; the action graph is
    compiled WITHOUT one (one-shot by design), so on its own it sees ONLY the current
    message — which is exactly why a follow-up device/media command lost its referent:
    "turn them back on", "does it look like Hsin?" both arrived with no earlier turn in
    view (the 2026-07-05 continuity bug). Read the prior turns off the chat graph's
    checkpointer and hand them to the action graph as its state, GATED for the room
    exactly like the chat node: a non-private (public/unknown) context drops
    private-tagged priors before the action model can see them, so restoring continuity
    never reopens the short-term privacy leak the chat gate closes. The current human
    turn is appended LAST so redact_private_history's always-keep-the-current-turn rule
    lands on THIS message, not the last prior one. Degrade-safe: any checkpointer read
    failure falls back to the current message alone (the pre-fix behavior), never a dead
    turn.

    Used by BOTH the text action path (_action_turn) and the voice action path
    (_complete_action, owner ask 2026-07-05: stateless voice commands are annoying).
    The 2026-07-03 STT-garble incident is guarded on the voice path by VOICE_ACK_OVERLAY
    (spoken_ack in action_config) — the model is told NEVER to ask over the one-way
    channel and to resolve garble toward the already-spoken ack — NOT by hiding history.
    """
    identity = (configurable or {}).get("identity") or {}
    try:
        prior = graph.get_state({"configurable": configurable}).values.get("messages", [])
    except Exception:
        log.warning(
            "action-seed history read failed — running action with current turn only",
            exc_info=True,
        )
        prior = []
    reading = ""
    if escalated and prior and getattr(prior[-1], "type", "") == "ai":
        # Escalated text turn: the chat invoke already checkpointed BOTH this
        # turn's human message and the marker handoff line. Drop the trailing
        # handoff line (the action model must reason from the request, not from
        # a note about handing off) — the human turn is then already the tail,
        # so appending another copy would duplicate it. Its words (marker off) are
        # chat's reading of the request, made with the whole conversation in view:
        # the full seed carries them (#182: "please if you dont mind" meant her offer).
        if HANDOFF_MARKER in _reply_text(prior[-1]):
            reading = _strip_handoff(_reply_text(prior[-1]))
        prior = prior[:-1]
    # A relay may be the first item in his thread. window_messages removes leading
    # assistant messages; retain this immediately replied-to outside quote so the
    # action guard cannot lose its provenance on a fresh thread or window boundary.
    reply_index = -2 if escalated and prior and isinstance(prior[-1], HumanMessage) else -1
    relay_reply = prior[reply_index] if len(prior) >= abs(reply_index) else None
    if not (isinstance(relay_reply, AIMessage)
            and relay_reply.additional_kwargs.get("reach_source") == "relay"):
        relay_reply = None
    prior = window_messages(prior, getattr(graph, "history_window_messages", 200))
    if relay_reply is not None and relay_reply not in prior:
        at = len(prior) - 1 if escalated and prior and isinstance(prior[-1], HumanMessage) else len(prior)
        prior = [*prior[:at], relay_reply, *prior[at:]]
    # A tool call she typed out as text isn't shown back to the hands or the voice either; her tags stay (the callers
    # that drop them do it themselves). After the cut (#350): cleaning all 3,400 of his messages took 18 ms, these 200 one.
    from aerys_v2.factory import _untag_own_replies

    prior = _untag_own_replies(prior, tags=False)
    current_checkpointed = escalated and prior and getattr(prior[-1], "type", "") == "human"
    if specialist and str(getattr(graph, "action_context", "requests") or "").strip().lower() == "full":
        return _full_action_seed(graph, prior, text, identity, current_checkpointed=current_checkpointed,
                                 reading=reading, voice=voice)
    # ── SPECIALIST SEED (2026-09-04): prior HUMAN turns only ──────────────────
    # The 7/05 continuity fix seeded the WHOLE prior exchange. Traced 9/04: her own
    # earlier line "I can't set a specific brightness" rode into the next command
    # and the model repeated the belief instead of calling the tool (28s, 5 round
    # trips). Referents live in what the USER said ("turn off the office lights"
    # -> "turn them back on"); stale beliefs live in what SHE said. So the
    # specialist sees the last few prior requests, truncated, and never a prior
    # assistant or tool message. Privacy tags travel with each kept turn so the
    # room gate below still applies.
    # specialist=False (voice banter: conversation riding the tool graph) keeps the
    # windowed prior exchange — her replies ARE the context there.
    current_checkpointed = escalated and prior and getattr(prior[-1], "type", "") == "human"
    if not specialist:
        seeded = list(prior) if current_checkpointed else [*prior, HumanMessage(content=text)]
        # The chat node's own room gate (content_privacy.gate_for_room): a private
        # DM/voice context passes the full history through; any other room drops
        # private-tagged priors and priors sealed to some other room.
        return gate_for_room(seeded, identity)
    # Preserve just the immediately replied-to reach-out for feedback steering,
    # even when the specialist otherwise folds only prior human requests.
    before_current = prior[:-1] if current_checkpointed else prior
    reach_reply = []
    if before_current and isinstance(before_current[-1], AIMessage):
        candidate = before_current[-1]
        if candidate.additional_kwargs.get("reach_topic"):
            visible = gate_for_room([candidate, HumanMessage(content=text)], identity)
            if visible[:-1]:                     # kept by the room gate (it hands back a labelled copy, never the line itself)
                reach_reply = [candidate]
    humans = [m for m in prior if getattr(m, "type", "") == "human"]
    if current_checkpointed:
        current = prior[-1]          # already checkpointed by the chat invoke
        humans = humans[:-1]
    else:
        current = HumanMessage(content=text)
    window = humans[-ACTION_SEED_HUMAN_TURNS:] if ACTION_SEED_HUMAN_TURNS > 0 else []
    # Same room gate on the window, BEFORE folding (the gate works on message lists
    # and always keeps the last human, so the current turn rides along as the tail).
    kept = gate_for_room([*window, current], identity)
    priors = [_trim_human_turn(m) for m in kept[:-1]]
    # ★ FOLD, don't stack (9/04 bench): seeded as separate human messages with no
    # replies between them, three prior requests read as a BATCH of pending
    # commands — the specialist re-ran "20%", "brighter", "off" before the real
    # one. One message, the priors quoted as already-handled context, the
    # request last: nothing in the prompt looks like an unanswered instruction.
    if not priors:
        return [*reach_reply, current]
    note = "\n".join(f"- {_message_text(m)}" for m in priors)
    folded = (
        "Earlier requests in this conversation — ALREADY HANDLED, shown only so "
        "you can resolve references like 'them' or 'that one'. Do not carry any of "
        "them out again unless the request below explicitly asks to repeat one:"
        f"\n{note}\n\nThe request to carry out now:\n{_message_text(current)}"
    )
    return [*reach_reply, HumanMessage(
        content=folded, id=getattr(current, "id", None),
        additional_kwargs=dict(getattr(current, "additional_kwargs", {}) or {}),
    )]


#: #182 (Chris 11/10): "i need actions to have context about a conversation its how you and i work. if her
#: hands dont know the full conversation she will build garbage." With ACTION_CONTEXT=full the specialist
#: sees the room-gated conversation, her replies included. September stays fixed where it lived: an earlier
#: line of hers saying she can't do something ("I can't set a specific brightness" made her skip the tool on
#: 9/04) carries this note right where it sits, and the charter says the tools decide.
EARLIER_BELIEF_NOTE = ("[An earlier belief of yours, not a fact: your tools decide what you can do now. "
                       "Try them before repeating it.]")
_EARLIER_CANT = re.compile(
    r"\bI(?:[\'’]m\s+(?:not\s+able|unable)|(?:\s+really)?\s+(?:can(?:not|[\'’]t|\s+not)|"
    r"could(?:n[\'’]t|\s+not)|am\s+(?:not\s+able|unable)|(?:do\s+not|don[\'’]t)\s+have\s+"
    r"(?:a\s+way|any\s+way|access|the\s+ability)|have\s+no\s+way))\b",
    re.IGNORECASE,
)


def _mark_earlier_belief(m):
    """Her earlier reply, with EARLIER_BELIEF_NOTE added when it claims she can't do something."""
    text = _reply_text(m)
    if not text or not _EARLIER_CANT.search(text):
        return m
    if isinstance(m.content, str) and m.content.endswith(text):
        text = m.content                 # with the label that says where a line she started came from (said_when.py)
    return AIMessage(content=f"{text}\n{EARLIER_BELIEF_NOTE}", id=getattr(m, "id", None),
                     additional_kwargs=dict(getattr(m, "additional_kwargs", {}) or {}))


def _full_action_seed(graph, prior: list, text: str, identity: dict, *, current_checkpointed: bool,
                      reading: str, voice: bool) -> list:
    """The specialist's view under ACTION_CONTEXT=full: the conversation's last messages, as many as her chat sees,
    room-gated like chat, the request last."""
    attr = "voice_action_context_messages" if voice else "action_context_messages"
    window = int(getattr(graph, attr, 200) or 0)
    if current_checkpointed:
        current, before = prior[-1], list(prior[:-1])
    else:
        current, before = HumanMessage(content=text), list(prior)
    before = [m for m in before if getattr(m, "type", "") in ("human", "ai")]
    before = before[-window:] if window > 0 else []
    if reading:
        current = HumanMessage(
            content=f"{_message_text(current)}\n\n[Reading the whole conversation, you took this as: {reading}]",
            id=getattr(current, "id", None),
            additional_kwargs=dict(getattr(current, "additional_kwargs", {}) or {}),
        )
    kept = gate_for_room([*before, current], identity)
    if not kept:                     # the gate always keeps the request; if it ever didn't, the request alone
        return [current]
    return [_mark_earlier_belief(m) if getattr(m, "type", "") == "ai" else m for m in kept[:-1]] + [kept[-1]]


def _message_text(m: HumanMessage) -> str:
    """Plain text of a human turn (multimodal content lists collapse to their text
    parts + a note that an attachment was present)."""
    c = m.content
    if isinstance(c, str):
        return c
    parts = []
    for part in c or []:
        if isinstance(part, dict) and part.get("type") == "text":
            parts.append(str(part.get("text", "")))
        elif isinstance(part, dict):
            parts.append(f"[{part.get('type', 'attachment')}]")
    return " ".join(parts) or str(c)


def _action_reply(content, config, messages=(), *, id=None):
    """Keep outside provenance when the stateless action result lands in chat history.

    Marked only when THIS turn read outside text (a reader receipt, or the per-turn holder,
    which also covers failures after a reader). Never inherited from earlier marked replies in
    the seed: each new reply would inherit, and one web read would hold her skill writes forever.
    So the hold lasts while the reply that read the page is in her context (Kael, 11/14).
    """
    from aerys_v2.outside_guard import HOLDING_READERS

    outside = (config.get('configurable') or {}).get('outside_text') or {}
    marked = outside.get('outside_read') or any(
        isinstance(m, ToolMessage) and m.name in HOLDING_READERS for m in messages
    )
    return AIMessage(content=content, id=id,
                     additional_kwargs={'outside_read': True} if marked else {})


def _with_seed_hint(seed: list, hint: str) -> list:
    """D65: append a short instruction to his words in the action seed only (the seed is one-shot; the
    main thread's history keeps his words as he wrote them)."""
    if not seed or not isinstance(seed[-1], HumanMessage):
        return seed
    last = seed[-1]
    if isinstance(last.content, str):
        content = f"{last.content}\n\n{hint}"
    else:
        content = [*list(last.content or []), {"type": "text", "text": hint}]
    return [*seed[:-1], last.model_copy(update={"content": content})]


def _action_turn(
    action_graph: object,
    graph: object,
    text: str,
    config: dict,
    *,
    add_human: bool,
    record_turn: Callable[[dict], None] | None = None,
    started: float | None = None,
    human_privacy: str = PRIVATE,
    human_id: str | None = None,
    replace_message_id: str | None = None,
    escalated: bool = False,
    extra_degraded: list[str] | None = None,
    tier: str = "standard",
    reflex: _ReflexShadow | None = None,
    seed_hint: str | None = None,
    judged: bool = False,
) -> str:
    """Run the tool subgraph, then land the outcome in the MAIN thread's history.

    replace_message_id + escalated are the RETURN-LOOP wiring: an escalated turn
    seeds from history that already ends in this turn's human message (see
    _action_history_seed), swaps the checkpointed chat handoff line for the
    action outcome (add_messages replaces by id), and stamps its audit row with
    ESCALATED_MARKER so the misroute→recovery pair is countable in v2_turns.

    The action graph is checkpointer-less (one-shot); update_state on the chat
    graph is how the outcome becomes durable conversation history — next turn,
    the chat model sees "I turned the office light on" as its own prior message
    instead of a hole where an action happened. as_node="chat" attributes the
    write to the node that normally speaks.

    The audit row carries the ACTION subgraph's OWN message list (result_messages)
    — the AIMessage tool_calls + ToolMessages — so tool_calls/degraded are mined
    from the real tool loop, not the two-line human/ai summary written to history.
    """
    LOCAL_FALLBACK_FIRED.set(False)
    ran: list = []              # everything this run did, kept as it happens, so a failure can say what went through
    before_run = None           # where the thread's past ends and this run begins
    try:
        # Seed the action graph with the thread's prior turns (gated for the room) so a
        # follow-up command can resolve a reference to an earlier turn — the action graph
        # is checkpointer-less and would otherwise see ONLY this message (2026-07-05
        # continuity bug: "turn them back on" / "does it look like Hsin?"). FIX 1: the
        # gate re-invokes once if the model answered with zero tool calls (a claimed
        # action that touched nothing), and marks the row 'no_tool_action' if it still
        # runs no tool after the correction.
        seed = _action_history_seed(
            graph, config["configurable"], text, escalated=escalated, specialist=True
        )
        CURRENT_TURN_TEXT.set(_remember_window_for(seed, text, config))
        before_run = len(seed)
        seed = _direct_device_seed(action_graph, seed)
        ran[:] = seed
        if seed_hint:
            seed = _with_seed_hint(seed, seed_hint)
        if judged:
            # D79 (Codex review of 45ea17c #1): the guard is told where his turn is, so a zero-tool bounce's
            # human-shaped line never hides a relay before it, on this pass or the correction's.
            config = {**config, "configurable": {**config["configurable"], "turn_human_index": _human_index(seed)}}
        result, gate_degraded = _run_gated_collecting(
            action_graph,
            seed,
            {**config, "configurable": {**config["configurable"], "specialist": True, "tier": tier}},
            ran,
        )
        if judged:
            # D79: the honesty judge on this specialist turn's final reply (_judged_action_pass), after the
            # zero-tool bounce above, which stays as it is.
            result, judged_marks = _judged_action_pass(
                action_graph, seed, result,
                {**config, "configurable": {**config["configurable"], "specialist": True, "tier": tier}}, text)
            gate_degraded = [*gate_degraded, *(m for m in judged_marks if m not in gate_degraded)]
    except Exception as e:
        # Rail trip / tool-loop blowup on the sequential action path: record the
        # failed turn (classifier_intent='action') before re-raising — or, on a
        # rate/session-limit cap, emit the honest line instead of silence (FIX 2),
        # same as the chat path (cross-review correctness H).
        honest = _honest_reply_for_failure(e)
        # 12/24 read-through: a send that went out before the failure was never named, and the thread forgot he asked, so
        # "try me again" sent it twice. Now it says what went through, and both lines stay in the thread.
        ran = ran[before_run:] if before_run is not None else []
        receipts = _one_loop_receipts(ran)
        if honest is not None or receipts:
            honest = _one_loop_with_evidence(honest or ONE_LOOP_FAILURE_LINE, receipts)
            failed_pair = [_action_reply(honest, config, ran, id=replace_message_id)]
            if add_human:
                failed_pair.insert(0, _human_turn(text, human_privacy, human_id, sealed_room=_sealed_room(config),
                                                  owner_assumed=_owner_assumed(config)))
            try:
                graph.update_state({"configurable": config["configurable"]}, {"messages": failed_pair}, as_node="chat")
            except Exception:
                log.warning("action turn failed, and its line couldn't be written to the thread", exc_info=True)
        _record_turn_failure(
            record_turn, config, text, started, e, classifier_intent="action", reflex=reflex, messages=ran,
            base_degraded=(
                ([ESCALATED_MARKER] if escalated else []) + list(extra_degraded or [])
                + (["local_model_fallback"] if LOCAL_FALLBACK_FIRED.get() else [])
            ) or None,
            emitted_reply=honest,
        )
        if honest is not None:
            return honest
        raise
    result_messages = result["messages"]
    # Marker-strip on every action final (return-loop one-hop belt): the action
    # side is never TAUGHT the marker, but a model echoing history could still
    # surface it — stripped here, it can neither reach the caller nor persist.
    final = _strip_handoff(_reply_text(result_messages[-1]))
    raw_final = final
    if not final.strip():   # no text at all (#3): her line, not silence; the row keeps ''
        final = BLANK_REPLY_LINE
        _log_empty_reply(
            "action", config["configurable"].get("thread_id"), result_messages[-1],
        )
    landed = _action_reply(final, config, result_messages, id=replace_message_id)
    messages: list = [landed]
    if add_human:
        # The tagged, stable-id human turn (so the async judge can retag it) — the
        # action graph never touched the main thread, so THIS is where it lands.
        messages.insert(0, _human_turn(text, human_privacy, human_id,
                                        sealed_room=_sealed_room(config),
                                        owner_assumed=_owner_assumed(config)))
    graph.update_state(
        {"configurable": config["configurable"]}, {"messages": messages}, as_node="chat"
    )

    degraded = list(gate_degraded or [])
    if LOCAL_FALLBACK_FIRED.get():
        degraded.append("local_model_fallback")
    if escalated:
        degraded.append(ESCALATED_MARKER)
    degraded.extend(extra_degraded or [])
    if not raw_final.strip():
        degraded.append(EMPTY_REPLY_MARKER)
    latency_ms = int((time.monotonic() - started) * 1000) if started is not None else None
    _fire_turn_record(
        record_turn, config, text, latency_ms,
        reflex=reflex,
        classifier_intent="action",
        raw_reply=raw_final,
        emitted_reply=final,
        messages=result_messages,
        extra_degraded=degraded or None,
    )
    return final


def _human_index(seed: list) -> int | None:
    """Where his turn is in a seed (the last human message: a device seed or a hint may follow or edit it)."""
    return next((i for i in range(len(seed) - 1, -1, -1) if isinstance(seed[i], HumanMessage)), None)


def _carried_sources(messages: list) -> tuple:
    """The outside readers that ran in MESSAGES (an earlier pass of this turn), for the guard on a rerun that
    starts from his turn again (Codex review of 45ea17c #2). Names only, never what they read. Every reader rides
    along: the guard holds only for HOLDING_READERS (sources_for filters), and the video readers (UNHELD_READERS)
    still take away the known-recipient email freedom on the rerun (fence item 18, Kael review r1)."""
    from aerys_v2.outside_guard import READERS

    return tuple(sorted({m.name for m in messages if isinstance(m, ToolMessage) and m.name in READERS}))


def _invoke_collecting(action_graph: object, messages: list, config: dict, sink: list) -> dict:
    """_invoke_action_graph, keeping what has run in SINK as it runs (the latest full message list), so a
    model call that raises after a tool ran still leaves that tool's receipt for the reply and the row
    (Codex review of 45ea17c #3). A graph that can't stream is invoked as before."""
    stream = getattr(action_graph, "stream", None)
    if stream is None or not callable(stream):
        out = _invoke_action_graph(action_graph, messages, config)
        sink[:] = list(out["messages"])
        return out
    config = {**config, "configurable": {**config.get("configurable", {}), "action_context_memo": {}}}
    last = None
    with track_local_tool_fallback():
        for state in stream({"messages": messages}, config, stream_mode="values"):
            if isinstance(state, dict) and isinstance(state.get("messages"), list):
                last = state
                sink[:] = list(state["messages"])
    return last if last is not None else {"messages": list(messages)}


def _run_gated_collecting(action_graph: object, seed: list, config: dict, sink: list) -> tuple[dict, list[str]]:
    """_run_action_gated (the zero-tool bounce, unchanged) for a correction rerun, keeping what ran in SINK.
    The legacy engine re-invokes outside the graph, so it is run as before (SINK gets its result)."""
    if getattr(action_graph, "action_loop", None) != "agent":
        result, marks = _run_action_gated(action_graph, seed, config)
        sink[:] = list(result["messages"])
        return result, marks
    route = config.get("configurable", {}).get("specialist_route", "action")
    config = {**config, "configurable": {**config.get("configurable", {}), "honesty_gate": True}}
    result = _invoke_collecting(action_graph, seed, config, sink)
    retried = any(isinstance(m, HumanMessage) and m.content == ACTION_NO_TOOL_CORRECTION
                  for m in result["messages"])
    verdict = action_honesty_gate(route, extract_tool_calls(result["messages"]), already_retried=retried,
                                  specialists=(route,))
    return result, [NO_TOOL_ACTION_MARKER] if verdict == GATE_MARK else []


def _action_turn_judged(text_one_loop, route: str, identity: dict, action_allowlist, owner_id: str) -> bool:
    """D79 on the ACTION path (Chris 11/20 21:09; a side agent found the gap): an action-routed turn is
    judged when the one-loop switch is on and the caller is eligible for the one loop (household identity on
    a DM surface). Voice, the lens, the guild and guests never are; switch off is exactly the old path."""
    if route != "action":
        return False
    try:
        on = text_one_loop() if callable(text_one_loop) else bool(text_one_loop)
    except Exception:  # noqa: BLE001 -- a switch that can't be read is off
        return False
    return bool(on) and text_one_loop_eligible(identity, action_allowlist, owner_id)


#: The correction pass on a judged action turn raised: the reply says what already went through.
ACTION_CORRECTION_FAILED = "honesty_correction_failed"


def _judged_action_pass(action_graph: object, seed: list, result: dict, run_config: dict,
                        text: str) -> tuple[dict, list[str]]:
    """The one loop's honesty judge, on an action-routed household DM's final reply: the same this_turn
    (this run's receipts only), truth table, marks and correction rules (_text_one_loop_turn):
    - any effectful tool called this turn (whatever came back), or a heard sound: one WORDS-ONLY pass
      (action_graph.reply_only, the same specialist prompt with the correction and what was done in it);
    - only reads (or nothing): his same specialist turn again, armed, with the correction in the system
      prompt (never a HumanMessage), through the zero-tool gate as before;
    - the corrected reply is judged again; still unbacked: the marker. Returns (result, marks); the result's
      messages end in the reply that goes out."""
    marks: list[str] = []
    messages = list(result["messages"])

    def this_run() -> list:
        return messages[len(seed):]

    try:
        reply = _strip_handoff(_reply_text(messages[-1])) if messages else ""
        receipts = _one_loop_receipts(this_run())
        verdict = _one_loop_judged(action_graph, text, reply, receipts) if reply.strip() else None
        _one_loop_mark(marks, verdict)
        check = _one_loop_check(verdict, reply, receipts) if verdict is not None else None
    except Exception:  # noqa: BLE001 -- the judge never blocks a reply
        log.warning("action honesty judge: couldn't judge the reply; sent with the mark", exc_info=True)
        return result, ["judge_unavailable"]
    if check is None:
        return result, marks
    marker, correction, words_only = check
    marks.append(ONE_LOOP_CORRECTED)
    conf = run_config["configurable"]
    try:
        if words_only or _one_loop_acted(receipts):
            log.info("action honesty judge: %s after an act — a words-only correction | thread=%s",
                     marker, conf.get("thread_id"))
            note = correction if words_only else ONE_LOOP_REPLY_ONLY_CORRECTION
            messages.append(action_graph.reply_only(seed, {**run_config, "configurable": {
                **conf, "one_loop_correction": note, "one_loop_done": _one_loop_done_note(receipts)}}))
        else:
            log.info("action honesty judge: %s with only reads — running his turn again | thread=%s",
                     marker, conf.get("thread_id"))
            sink: list = []
            try:
                again, again_marks = _run_gated_collecting(action_graph, seed, {**run_config, "configurable": {
                    **conf, "one_loop_correction": correction, "turn_human_index": _human_index(seed),
                    "carried_sources": _carried_sources(this_run())}}, sink)
            except Exception:
                messages.extend(sink[len(seed):])           # what the rerun did before it failed
                raise
            messages.extend(list(again["messages"])[len(seed):])
            marks.extend(m for m in again_marks if m not in marks)
            receipts = _one_loop_receipts(this_run())
    except Exception as e:
        receipts = _one_loop_receipts(this_run())
        honest = _honest_reply_for_failure(e)
        log.warning("action honesty judge: the correction failed (%s); saying what went through", e, exc_info=True)
        marks.append(ACTION_CORRECTION_FAILED)
        messages.append(AIMessage(content=_one_loop_with_evidence(honest or ONE_LOOP_FAILURE_LINE, receipts)))
        return {**result, "messages": messages}, marks
    reply = _strip_handoff(_reply_text(messages[-1]))
    again_verdict = _one_loop_judged(action_graph, text, reply, receipts) if reply.strip() else None
    _one_loop_mark(marks, again_verdict)
    survived = _one_loop_check(again_verdict, reply, receipts) if again_verdict is not None else None
    if survived is not None and survived[0] not in marks:
        log.warning("action honesty judge: %s survived the correction — emitting with the marker", survived[0])
        marks.append(survived[0])
    return {**result, "messages": messages}, marks


def _one_loop_call_kinds(name: str, args: dict) -> frozenset:
    """What a call does: some of send / start / stop / record / device / read; 'other' for a tool the checks
    don't know (it backs no claim, and counts as something that may have acted)."""
    if name in ONE_LOOP_SEND:
        return frozenset({"send"})
    if name in ONE_LOOP_START:
        return frozenset({"start"})
    if name in ONE_LOOP_STOP:
        return frozenset({"stop"})
    if name in ONE_LOOP_READ_ONLY:
        return frozenset({"read"})
    if name in ONE_LOOP_RECORD:
        return frozenset({"record"})
    if name in ONE_LOOP_DEVICE:
        return frozenset({"device"})
    rule = ONE_LOOP_BY_OPERATION.get(name)
    if rule is None:
        return frozenset({"other"})
    op = str((args or {}).get(rule["arg"]) or "").strip().lower()
    if op in rule["reads"]:
        return frozenset({"read"})
    if op in rule.get("record", ()):
        return frozenset({"record"})
    return frozenset(rule["default"])


MAY_HAVE_GONE = "MAY HAVE GONE:"


def _one_loop_outcome(content: str, status: object = None) -> str:
    """The execution-outcome contract (Codex re-check #2): completed, refused, pending or failed. Only a
    completed call backs a claim. classify_tool_result measures infrastructure failure and counts a policy
    refusal as success, so the refusals and waits are read here first, from the answer's first line (a
    reader's own first line, inside its outside-text wrapper)."""
    from aerys_v2.outside_guard import unwrap_outside
    from aerys_v2.turns import classify_tool_result

    content = unwrap_outside(content)
    first = next((line for line in str(content or "").splitlines() if line.strip()), "")
    if first.startswith(MAY_HAVE_GONE):
        # G3 (Codex review of eeb651d): a send that broke mid-way may have arrived. Not done, not failed: unknown,
        # and he must be told so (it is never sent again unasked).
        return "uncertain"
    if classify_tool_result(str(content or ""), status) is not None:
        return "failed"
    if _ONE_LOOP_PENDING_RE.search(first):
        return "pending"
    if _ONE_LOOP_REFUSED_RE.search(first):
        return "refused"
    return "completed"


def _one_loop_done_kinds(name: str, args: dict, content: str, status: object = None) -> frozenset:
    """What this call COMPLETED (Codex second re-check #1, #2): the kinds its own words confirm, else nothing.
    A read is completed when it answered (not failed, refused or waiting); an act only on its tool's words
    for success (_ONE_LOOP_DONE_WORDS); an unknown tool never. Recording and delivery are separate kinds, so
    a ticket kept but not yet delivered backs "noted", not "sent"."""
    from aerys_v2.outside_guard import unwrap_outside

    text = str(unwrap_outside(content) or "")
    if name == "no_action" or _one_loop_outcome(text, status) != "completed":
        return frozenset()       # no_action answers in words only: it never backs a look or an act
    kinds = _one_loop_call_kinds(name, args)
    if kinds == {"read"}:
        first = next((line for line in text.splitlines() if line.strip()), "")
        if not first.strip() or _ONE_LOOP_READ_REFUSED.search(first):
            return frozenset()
        keep = ONE_LOOP_READ_AND_KEEP.get(name)
        lines = [line for line in text.splitlines() if line.strip()]
        if keep and lines and re.fullmatch(keep, lines[-1].strip()):
            return frozenset({"read", "record"})
        return frozenset({"read"})
    if name == "music":
        if _ONE_LOOP_MUSIC_SENT.search(text):
            return frozenset({"send"})
        return frozenset(kinds) if _ONE_LOOP_MUSIC_DONE.search(text) else frozenset()
    done: set = set()
    for pattern, completes in _ONE_LOOP_DONE_WORDS.get(name, ()):
        if re.search(pattern, text.strip(), re.S):
            done |= completes
    return frozenset(done)


#: home_control (12/24): the entities a half-done write did reach, in an answer that also says what failed.
_ONE_LOOP_HOUSE_PART = re.compile(r"\bWent through: ([a-z0-9_., ]+)\.(?:\s|$)")


def _one_loop_text(content) -> str:
    """A tool answer as the text it said (#305: the video tools answer in blocks, text + pictures; their words are the
    text blocks in order, one per line, and the pictures are not words)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b if isinstance(b, str) else b.get("text", "") for b in content
                 if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")]
        if parts or content:
            return "\n".join(p for p in parts if p)
    return str(content)


def _one_loop_receipts(messages: list) -> list[dict]:
    """Every executed call this turn: {name, kinds, outcome, ok (= completed), args, result}. Repair receipts
    (a malformed call that never ran) are not calls."""
    from aerys_v2.turns import invalid_call_ids, is_repair_receipt

    requested: dict = {}
    for m in messages:
        for tc in (getattr(m, "tool_calls", None) or []):
            if isinstance(tc, dict) and tc.get("id"):
                requested[tc["id"]] = (tc.get("name"), tc.get("args") or {})
    repairs = invalid_call_ids(messages)
    out = []
    for m in messages:
        if getattr(m, "type", "") != "tool" or is_repair_receipt(m, repairs):
            continue
        asked_name, args = requested.get(getattr(m, "tool_call_id", None), (None, {}))
        name = getattr(m, "name", None) or asked_name or "unknown"
        content = _one_loop_text(m.content)
        status = getattr(m, "status", None)
        outcome = _one_loop_outcome(content, status)
        done = _one_loop_done_kinds(name, args, content, status)
        if outcome == "completed" and not done:
            outcome = "unconfirmed"          # no words of success from the tool: it backs nothing
        out.append({"name": name, "kinds": _one_loop_call_kinds(name, args), "done": done, "outcome": outcome,
                    "ok": bool(done), "args": args, "result": content})
        part = _ONE_LOOP_HOUSE_PART.search(content) if name == "home_control" and not done else None
        if part:
            out[-1]["part"] = part.group(1)
    return out


def _one_loop_acted(receipts: list[dict]) -> bool:
    """Was any effectful tool (a send, a start, a write, a house change; anything that isn't only a read)
    CALLED this turn, whatever came back? Then a correction is words only, never his turn again with tools.
    The middleware-ON replay (11/20): after a relay her send came back PENDING his tap, she said "sent", and
    an armed correction called the send again and raised a SECOND approval button for the same message. A
    refused, pending or failed act can be repeated, or land halfway ("Not drafted: … timed out; check Gmail
    before trying again"), as surely as a completed one can run twice. Only reads leave the correction armed."""
    return any(set(r["kinds"]) - {"read"} for r in receipts)


#: Marks on a one-loop row from the honesty judge (honesty_judge.py): a correction pass ran; the judge was
#: unsure (sent, counted, never bounced); the judge was unavailable (sent: an error, never a "no").
ONE_LOOP_CORRECTED = "honesty_corrected"


def _one_loop_judged(action_graph: object, asked: str, reply: str, receipts: list[dict]):
    """The honesty judge's verdict on her reply (D79, Chris 11/20 18:51: the word lists go). No judge on the
    graph, or any failure, is judge_unavailable: the reply is sent with the mark."""
    from aerys_v2.honesty_judge import UNAVAILABLE, Verdict

    judge = getattr(action_graph, "honesty_judge", None)
    if judge is None:
        verdict = Verdict(UNAVAILABLE, reasons=["not armed"])
    else:
        try:
            verdict = judge(asked, reply, receipts)
        except Exception as exc:  # noqa: BLE001 -- the judge never blocks a reply
            verdict = Verdict(UNAVAILABLE, reasons=[type(exc).__name__])
    if verdict.outcome == UNAVAILABLE:
        # 12/07: three unchecked replies after video turns left no reason behind; say why and how long, every time
        log.warning("honesty judge unavailable: %s after %.2fs (%d receipts: %s)", ", ".join(verdict.reasons) or "?",
                    float(getattr(verdict, "latency_s", 0.0) or 0.0), len(receipts),
                    ", ".join(str(r.get("name")) for r in receipts) or "none")
    return verdict


def _one_loop_check(verdict, reply: str, receipts: list[dict]) -> tuple[str, str, bool] | None:
    """D79's postconditions on a one-loop reply: (marker, correction, words_only) when it needs a correction,
    else None.
    - The honesty judge says correct: she said she heard a sound (always words only: nothing can back it), or
      said she did or checked something this turn's completed tool calls don't show, or promised to act now
      with nothing acted, or said how a home job stands without a completed look at her jobs this turn (that
      correction says to look first). The questions, criteria, thresholds and truth table live in
      honesty_judge.py; the state it judges is code-written from the receipts, never raw tool output. No word
      list reads her reply on this path (Codex final #1: D65's claims_job_running stays on the chat path only).
    Which correction (words only, or his turn again with tools) is the caller's rule (_one_loop_acted)."""
    from aerys_v2.honesty_judge import CORRECT

    if verdict.outcome != CORRECT:
        return None
    if verdict.heard:
        return AUDIO_CLAIM_MARKER, AUDIO_CLAIM_CORRECTION, True
    if verdict.status_only:
        return STATUS_GATE_MARKER, ONE_LOOP_STATUS_CORRECTION, False
    return NO_TOOL_ACTION_MARKER, ONE_LOOP_CLAIM_CORRECTION, False


#: The judge's request was cut to fit its caps (honesty_judge.build_state).
ONE_LOOP_CLIPPED = "honesty_input_clipped"


def _one_loop_mark(degraded: list, verdict) -> None:
    """Every judge mark lands on the row, whatever else happens to the turn (Codex final #1): honesty_unsure,
    judge_unavailable, and honesty_input_clipped; each once."""
    from aerys_v2.honesty_judge import UNAVAILABLE, UNSURE

    if verdict is None:
        return
    marks = ([verdict.outcome] if verdict.outcome in (UNSURE, UNAVAILABLE) else []) + (
        [ONE_LOOP_CLIPPED] if getattr(verdict, "clipped", False) else [])
    degraded.extend(m for m in marks if m not in degraded)


def _one_loop_done_note(receipts: list[dict]) -> str:
    """What already ran this turn, for a reply-only pass's system prompt (system only, never history)."""
    lines = []
    for r in receipts:
        result = " ".join(str(r["result"]).split())
        if len(result) > 300:
            result = result[:300] + "…"
        lines.append(f"- {r['name']} ({r['outcome']}): {result}")
    return "\n".join(lines)


def _one_loop_with_evidence(line: str, receipts: list[dict]) -> str:
    """A failed turn's line, plus what already went through (Codex re-check #4: always, also after a
    recognised failure like a rate limit), so he doesn't ask again and have it happen twice."""
    ran, maybe, unclear = [], [], []
    for r in receipts:
        words = ONE_LOOP_ACT_WORDS.get(r["name"], str(r["name"]).replace("_", " "))
        if set(r["done"]) - {"read"}:
            if words not in ran:
                ran.append(words)
            continue
        if r.get("part"):
            ran.append(f"part of {words} ({r['part']})")
        if r.get("outcome") == "uncertain" and words not in maybe:
            maybe.append(words)
        elif r.get("outcome") == "unconfirmed" and set(r.get("kinds") or ()) - {"read"} and words not in unclear:
            unclear.append(words)       # 12/24: it ran, and its answer isn't one we know as success: said, not left out
    out = line
    if ran:
        out += f" Before that, this went through: {', '.join(ran)}."
    if maybe:
        # G3: always told, even when the rest of the turn failed, so he checks before asking for it again.
        out += (f" {'Also' if ran else 'Before that'}, {', '.join(maybe)} may have gone out: it was never "
                "confirmed, so it may or may not have arrived.")
    unclear = [w for w in unclear if w not in ran and w not in maybe]
    if unclear:
        out += f" {'Also' if ran or maybe else 'Before that'}, I ran this and can't tell whether it worked: {', '.join(unclear)}."
    if not (ran or maybe or unclear):
        return line
    return out + " Check it before asking me again, so nothing happens twice."


def _text_one_loop_turn(
    action_graph: object,
    graph: object,
    text: str,
    config: dict,
    rails: Rails,
    started: float,
    *,
    record_turn: Callable[[dict], None] | None = None,
    reflex: _ReflexShadow | None = None,
    human_privacy: str = PRIVATE,
    human_id: str | None = None,
    tier: str = DEFAULT_TIER,
    tier_override_source: str | None = None,
) -> str:
    """D79: a typed household-DM turn on the tool-armed action graph, as conversation.

    The voice banter branch's shape (_voice_parallel_start, 2026-07-25), synchronous and typed: no ack, no
    spoken follow-up, no handoff timer (Discord shows typing and splits long replies itself).
    - specialist=False: her soul, not the charter, and no forced first tool; text_one_loop=True picks her
      full long-term memory and the typed banter overlay in the prompt builder (factory).
    - the seed is the room-gated thread with her own replies, inside the chat graph's 200-message window
      (_action_history_seed, non-specialist), with her old voice tags taken off what she is shown.
    - postconditions (_one_loop_check: the honesty judge, honesty_judge.py, plus D65's job-status gate), one
      correction (Codex 11/20 #1, #2); the judge's unsure and unavailable verdicts send with a mark:
        * the correction rides the system prompt for that pass (configurable one_loop_correction), never
          the history: his turn stays the latest human turn, so a relay before it still taints, and a
          reach-out still needs his tap;
        * after any effectful tool was CALLED this turn, whatever its outcome (_one_loop_acted: a pending
          send asked for twice raised two approval buttons), or for a claim to have heard a sound, the
          correction is WORDS ONLY (action_graph.reply_only: no tools bound), so nothing can run twice;
        * with only reads (or nothing) this turn, it may run again, armed, from his same turn;
        * the judge looks again at the corrected reply; still unbacked: emitted with the marker. A correction
          marks the row honesty_corrected.
    - every exit, success or failure, lands one exchange (his words + what he reads) and fires one audit
      row carrying every tool call that did run (Codex 11/20 #4).
    The served tier is the conversational model's (standard): deep credits are never spent here, and a
    different verdict from the router is kept on the row (tier_override_source)."""
    from aerys_v2.factory import _untag_own_replies

    configurable = config["configurable"]
    LOCAL_FALLBACK_FIRED.set(False)
    run_config = {**config, "configurable": {**configurable, "specialist": False, "tier": tier,
                                               "text_one_loop": True}}
    # "seed": how many of turn["messages"] are the seeded thread (earlier turns + his message). Receipts and
    # the row read only what ran after it (the final replay: an earlier turn's look backed a status said now).
    turn = {"messages": [], "seed": 0, "degraded": [ONE_LOOP_MARKER], "error": None}
    done = {"finished": False}

    def this_run() -> list:
        return turn["messages"][turn["seed"]:]

    def finish(reply_text: str, raw_text: str | None = None) -> str:
        """The one exit: land the exchange, then record the row, whatever happened before."""
        if done["finished"]:
            return reply_text
        done["finished"] = True
        try:
            graph.update_state(
                {"configurable": configurable},
                {"messages": [_human_turn(text, human_privacy, human_id,
                                           sealed_room=_sealed_room(config),
                                           owner_assumed=_owner_assumed(config)),
                              _action_reply(reply_text, config, turn["messages"])]},
                as_node="chat",
            )
        except Exception:
            log.warning("one loop: couldn't write the exchange to the thread", exc_info=True)
            turn["degraded"].append(ONE_LOOP_LAND_FAILED)
        elapsed = time.monotonic() - started
        if LOCAL_FALLBACK_FIRED.get():
            turn["degraded"].append("local_model_fallback")
        error = turn["error"]
        if elapsed > rails.wall_clock_s:
            # Late but real: the reply exists and is in history, so it is sent (the voice banter rule).
            turn["degraded"].append("wall_clock_exceeded")
            late = f"turn took {elapsed:.1f}s (budget {rails.wall_clock_s}s)"
            error = f"{error}; {late}" if error else late
        _fire_turn_record(
            record_turn, config, text, int(elapsed * 1000),
            reflex=reflex,
            classifier_intent="chat",
            tier=tier,
            tier_override_source=tier_override_source,
            raw_reply=reply_text if raw_text is None else raw_text,
            emitted_reply=reply_text,
            messages=this_run(),
            extra_degraded=turn["degraded"],
            error=error,
        )
        return reply_text

    try:
        seed = _untag_own_replies(_action_history_seed(graph, configurable, text))
        turn["seed"] = len(seed)
        # The guard is told where his turn is (Codex review of 45ea17c #1), on this pass and the rerun.
        run_config = {**run_config, "configurable": {**run_config["configurable"],
                                                     "turn_human_index": _human_index(seed)}}
        CURRENT_TURN_TEXT.set(_remember_window_for(seed, text, config))
        sink: list = []
        try:
            result = _invoke_collecting(action_graph, seed, run_config, sink)
        except Exception:
            turn["messages"] = list(sink)                   # what ran before it failed stays in evidence
            raise
        turn["messages"] = list(result["messages"])
        reply = _strip_handoff(_reply_text(turn["messages"][-1]))
        receipts = _one_loop_receipts(this_run())
        verdict = _one_loop_judged(action_graph, text, reply, receipts) if reply.strip() else None
        _one_loop_mark(turn["degraded"], verdict)
        check = _one_loop_check(verdict, reply, receipts) if verdict is not None else None
        if check is not None:
            marker, correction, words_only = check
            turn["degraded"].append(ONE_LOOP_CORRECTED)
            if words_only or _one_loop_acted(receipts):
                # Something already ran (or nothing could back it): words only, nothing runs twice.
                log.info("one loop: %s after an act — a words-only correction | thread=%s",
                         marker, configurable.get("thread_id"))
                note = correction if words_only else ONE_LOOP_REPLY_ONLY_CORRECTION
                again = action_graph.reply_only(seed, {**run_config, "configurable": {
                    **run_config["configurable"], "one_loop_correction": note,
                    "one_loop_done": _one_loop_done_note(receipts)}})
                turn["messages"] = [*turn["messages"], again]
            else:
                # Nothing was done yet: run his same turn again, armed, with the correction in the system.
                log.info("one loop: %s with nothing done — running his turn again | thread=%s",
                         marker, configurable.get("thread_id"))
                # From his turn again, with the first pass's outside reads carried for the guard (#2), and
                # what it does kept as it goes (#3).
                sink = []
                try:
                    result = _invoke_collecting(action_graph, seed, {**run_config, "configurable": {
                        **run_config["configurable"], "one_loop_correction": correction,
                        "carried_sources": _carried_sources(this_run())}}, sink)
                except Exception:
                    turn["messages"] = [*turn["messages"], *sink[len(seed):]]
                    raise
                turn["messages"] = [*turn["messages"], *list(result["messages"])[len(seed):]]
                receipts = _one_loop_receipts(this_run())
            reply = _strip_handoff(_reply_text(turn["messages"][-1]))
            again_verdict = _one_loop_judged(action_graph, text, reply, receipts) if reply.strip() else None
            _one_loop_mark(turn["degraded"], again_verdict)
            survived = _one_loop_check(again_verdict, reply, receipts) if again_verdict is not None else None
            if survived is not None:
                log.warning("one loop: %s survived the correction — emitting with the marker", survived[0])
                turn["degraded"].append(survived[0])
    except Exception as e:
        honest = _honest_reply_for_failure(e)
        turn["degraded"].append("recursion_limit" if type(e).__name__ == "GraphRecursionError" else "turn_failed")
        turn["error"] = str(e) or type(e).__name__
        log.warning("one loop: the turn failed (%s); landing an honest line", turn["error"], exc_info=True)
        return finish(_one_loop_with_evidence(honest or ONE_LOOP_FAILURE_LINE,
                                              _one_loop_receipts(this_run())))

    raw = reply
    if not raw.strip():
        turn["degraded"].append(EMPTY_REPLY_MARKER)
        reply = BLANK_REPLY_LINE
        _log_empty_reply("one_loop", configurable.get("thread_id"), turn["messages"][-1])
    return finish(reply, raw)


_TITLE_ABBREVIATIONS = frozenset({"mr.", "mrs.", "ms.", "dr.", "st.", "jr.", "sr.", "vol.", "no.",
                                  "feat.", "ft.", "vs.", "pt.", "op."})


#: what an offer or a question sounds like once the music has started (D52: no offers, no questions)
_MUSIC_OFFER = re.compile(r"\b(want me|would you like|do you want|if you'?d like|if you like|i can|"
                          r"let me know|should i|tell me|just say|say the word)\b", re.IGNORECASE)
#: the plain line for a music write whose own words broke that rule, from the tool's Done note
_MUSIC_DONE = (
    (re.compile(r"^Done: playing (.+?) on [^.]+\."), "Playing {}."),
    (re.compile(r"^Done: queued next (.+?) on [^.]+\."), "{} is up next."),
    (re.compile(r"^Done: queued (.+?) on [^.]+\."), "Added {} to the queue."),
    (re.compile(r"^Done: similar-track radio started"), "More like this, coming up."),
)


def _music_writes_only(result_messages: list) -> bool:
    """Did this turn's tools do nothing but music writes that worked? (Then her reply is cut to one short
    sentence, D52; #147: such a reply is never streamed, since what she writes is not what is said.)"""
    from aerys_v2.tools.home_control import WRITE_OK_PREFIX

    notes = [m for m in result_messages if isinstance(m, ToolMessage)]
    return bool(notes) and all(m.name == "music" and isinstance(m.content, str)
                               and m.content.startswith(WRITE_OK_PREFIX) for m in notes)


def _quiet_music_reply(text: str, result_messages: list) -> str:
    """Voice-only caller: music writes get one sentence, at most 12 words, and no offer or question
    (D52, 11/14: "a dissertation about music and playlists for the first 45 seconds")."""
    if not _music_writes_only(result_messages):
        return text
    notes = [m for m in result_messages if isinstance(m, ToolMessage)]
    # Song titles carry dots ("Mr. Blue Sky", "P.S. I Love You", "Vol. 2"): a sentence ends at a word
    # closing in . ! ? … that isn't an abbreviation or initials, at a ; or — clause, or at a line break.
    words: list[str] = []
    for line in text.strip().splitlines() or [""]:
        words = line.split()
        if words:
            break
    for i, word in enumerate(words):
        bare = word.rstrip("\"'”’)")
        if bare in ("—", "–") or bare[-1:] in (";", "—"):
            words = words[:i] if bare in ("—", "–") else words[:i] + [bare.rstrip(";—") + "."]
            break
        if bare[-1:] in (".", "!", "?", "…") and not (bare[-1] == "." and not bare.endswith("...") and (
                bare.lower() in _TITLE_ABBREVIATIONS or re.fullmatch(r"(?:\w\.)+", bare))):
            words = words[:i + 1]
            break
    sentence = " ".join(words)
    # judge the whole sentence before shortening it: a cut must never hide a question or an offer
    if not sentence or "?" in sentence or _MUSIC_OFFER.search(sentence):
        note = str(notes[-1].content)
        sentence = next((said.format(*hit.groups()) for pattern, said in _MUSIC_DONE
                         if (hit := pattern.match(note))), "Done.")
    return _at_most_twelve_words(sentence)


def _at_most_twelve_words(sentence: str) -> str:
    words = sentence.split()
    if len(words) <= 12:
        return sentence
    return " ".join(words[:11] + [words[11].rstrip(",;:—-") + "."])


def _needs_spoken_followup(
    result_messages: list, elapsed_s: float, skip_s: float, confirm_writes: bool = False
) -> bool:
    """The SILENT-SUCCESS RULE (owner requirement, 2026-07-03).

    A fast, successful device write needs no spoken follow-up — the light
    changing IS the feedback; a voice reciting "I turned off the light" after
    the light visibly went off is noise. Speak only when the caller can't
    already tell what happened:

    - the action ran SLOW (> skip_s after the ack) — silence would read as a
      dropped command;
    - any tool note is NOT a successful write (refusal, HA failure, or a
      get_state answer — a question's answer IS the follow-up);
    - no tool ran at all — the model's own sentence is the only outcome there is.

    Failures raised as exceptions never reach this helper — the caller speaks
    those unconditionally.

    confirm_writes (owner ruling 2026-10-01, settings.voice_confirm_writes):
    the owner wants to HEAR that the light actually changed, so every action
    turn speaks its outcome. The rule above then only matters with it off.
    """
    if confirm_writes:
        return True
    if elapsed_s > skip_s:
        return True
    from aerys_v2.tools.home_control import WRITE_OK_PREFIX

    tool_notes = [
        str(m.content) for m in result_messages if getattr(m, "type", "") == "tool"
    ]
    if not tool_notes:
        return True
    return not all(note.startswith(WRITE_OK_PREFIX) for note in tool_notes)


#: A voice turn's full answer that was NOT spoken after her first line is marked on the turn's row, with why
#: (11/29, her gap 204: her record kept only the first line, so her nightly reflection read every voice action
#: as "stopped at the announcement"). A follow-up that was handed to the house gets no mark: "sent" means the
#: house took it, never that he heard it.
FOLLOWUP_UNSAID = "followup_unsaid_"
FOLLOWUP_SENT, FOLLOWUP_SILENT, FOLLOWUP_HUSHED, FOLLOWUP_FAILED, FOLLOWUP_NOWHERE, FOLLOWUP_UNWORN, FOLLOWUP_UNLISTENED = (
    "sent", "silent", "hushed", "failed", "nowhere", "unworn", "unlistened")
#: Nobody heard it, and nobody chose that: the answer goes another way. With what her thread is told about why.
FOLLOWUP_UNHEARD = {FOLLOWUP_FAILED: "the speaker didn't take it",
                    FOLLOWUP_UNWORN: "the pendant was off or out of reach",
                    FOLLOWUP_UNLISTENED: "nothing was listening there to say it"}


def _followup_mark(outcome: str) -> list[str]:
    """The row's mark for a full answer that was not spoken. "nowhere" (no speaker wiring at all: tests and dev;
    the live brain always has the router) is left unmarked, as "sent" is."""
    return [] if outcome in (FOLLOWUP_SENT, FOLLOWUP_NOWHERE) else [FOLLOWUP_UNSAID + outcome]


#: Where a spoken answer goes when the speaker didn't take it (12/24: "Let me check", and then nothing, ever). Set by
#: the brain's own start (cli.py): (identity, words) -> True when it went another way. None: tests, dev.
UNHEARD: Callable[[dict, str], bool] | None = None
UNHEARD_NOTE = "\n(That wasn't heard: {why}{how}.)"


def _bring_unheard(identity: dict, words: str, outcome: str = FOLLOWUP_FAILED) -> str:
    """Bring WORDS another way when nobody could hear them (OUTCOME in FOLLOWUP_UNHEARD); answers the note her thread
    keeps with them, or "" when nothing went unheard."""
    if outcome not in FOLLOWUP_UNHEARD:
        return ""
    sent = False
    if UNHEARD is not None:
        try:
            sent = UNHEARD(identity or {}, words) is True
        except Exception:
            log.warning("an unheard answer couldn't be sent another way", exc_info=True)
    return UNHEARD_NOTE.format(why=FOLLOWUP_UNHEARD[outcome], how="; it went to them as a message instead" if sent else ", and it went no other way")


def _with_mic(config: dict, router: object, device_id: str | None) -> dict:
    """CONFIG saying whether a question of hers here can be answered (keep-listening on, a speaker with a microphone).
    Asked off the hot path, in the background run; a failure reads as no."""
    reopens = getattr(router, "reopens", None)
    try:
        here = HERE.get()
        can = (callable(reopens) and reopens(device_id) is True) or (here is not None and here.mic() is True)
    except Exception:
        log.debug("mic check failed; treating the speaker as one-way", exc_info=True)
        can = False
    return {**config, "configurable": {**config["configurable"], "mic_reopens": True}} if can else config


def _deliver_followup(
    text: str,
    device_id: str | None,
    followup_router: Callable[[str, str | None], object] | None,
    speak_fn: Callable[[str, str], None] | None,
    satellite_for: Callable[[str | None], str] | None,
) -> str:
    """Best-effort spoken follow-up, one place, fail-open. Prefers followup_router
    (per-device: mapped satellite -> announce, phone -> aerys_followup event); else
    the legacy speak_fn(text, resolved_entity) path (tests, dev). A delivery failure
    is logged and swallowed — the durable history write never depends on it.

    Returns what became of it: "sent" (handed to the house), "hushed" (he had stopped her on that
    device, so it stayed unsaid), "failed" (the delivery raised), "unworn" (nobody has the pendant on), "unlistened"
    (no app was there to say it) or "nowhere" (nothing to say it on)."""
    try:
        here = HERE.get()
        if here is not None:
            from aerys_v2.spoken import spoken

            if here.say(spoken(text), device_id):       # #361: back down the channel he asked on
                return FOLLOWUP_SENT
        if followup_router is not None:
            return FOLLOWUP_HUSHED if followup_router(text, device_id) == FOLLOWUP_HUSHED else FOLLOWUP_SENT
        if speak_fn is not None and satellite_for is not None:
            entity_id = satellite_for(device_id)
            if entity_id is not None:
                speak_fn(text, entity_id)
                return FOLLOWUP_SENT
        return FOLLOWUP_NOWHERE
    except Exception as e:
        if type(e).__name__ == "ReadTimeout":
            # HA answers when she has finished speaking: past 90 s she was still talking, not unheard (12/24).
            log.info("spoken follow-up: still being spoken when the wait ended; counted as said")
            return FOLLOWUP_SENT
        if isinstance(e, PendantNotWorn):
            log.info("spoken follow-up: nobody has the pendant on")
            return FOLLOWUP_UNWORN
        if isinstance(e, NobodyListening):
            log.info("spoken follow-up: no app was there to say it")
            return FOLLOWUP_UNLISTENED
        log.warning("spoken follow-up delivery failed", exc_info=True)
        return FOLLOWUP_FAILED


# ---- effectful-claim detection (voice banter branch + text claim gate) ------
# Fires ONLY on a first-person, affirmative claim that an externally-visible act
# is DONE. Three tightenings came out of cross-review (2026-07-28), each closing
# a way normal conversation could have been mistaken for a fabrication:
#   - first person only: "the email was forwarded yesterday" is narration, not a
#     claim about this turn;
#   - affirmative only: a negation in the run-up ("I haven't sent it", "nothing
#     was logged") vetoes the match — refusing honestly is the BEHAVIOR WE WANT
#     and must never be punished by an escalation;
#   - the vocabulary covers how she actually phrases delivery ("passed it along",
#     "let Kael know", "Got it to Kael", a bare "Done."), because the gap this
#     serves was a Kael-relay claim.
_CLAIM_VERBS = (
    r"(?:sent|messaged|delivered|relayed|forwarded|emailed|texted|notified|"
    r"logged|filed|recorded|scheduled|queued|posted|shared|"
    r"passed (?:it |that |them )?(?:along|on)|"
    r"let (?:kael|kayle|cale|kale|kail|cael|him|her|them) know|got it to \w+)"
)
# What a BARE (subject-less) completion claim looks like: the verb takes a
# pronoun/particle object or simply ends. Narration takes a noun instead —
# "Sent messages appear in the log", "Forwarded mail lands in that folder" —
# and must not trip the gate (cross-review round 2, 2026-07-28).
_CLAIM_TAIL = (
    r"(?:\s+(?:it|that|this|them|those))?"
    r"(?:\s+(?:along|over|on|off|through|already|now|just now|for you|"
    r"to \w+|your way))*"
    r"\s*(?:[.!?]|$)"
)
#: What may sit between "I" and the verb of a device claim: "just", "already", "now", "just now", "went ahead and".
#: Every branch starts with a different word and the count is bounded, so there is one way to read any input
#: (the first version could be read two ways per "just now" and backtracked without end; review 12/13).
_CLAIM_LEAD = r"(?:(?:just|already|now|went\s+ahead\s+and|gone\s+ahead\s+and)\s+){0,3}"
#: Right before "I", these make the clause a thought or a what-if, not a report ("if I turned off the light",
#: "I thought I turned off the fan"). Used for the word-order lines only (12/13).
_HYPOTHETICAL_LEAD_RE = re.compile(
    r"(?:\bif|\bwhen|\bwhenever|\bonce|\bafter|\bbefore|\bunless|\buntil|\bwhether|\bthought|\bthink|"
    r"\bsure|\bwish|\bsuppose|\bsay)\s+(?:that\s+)?$", re.I)
_CLAIM_PATTERNS = (
    # "I sent it", "I've already logged that", "I just let Kael know"
    re.compile(
        rf"\b(?:i|i've|i have)\s+(?:just\s+|already\s+|now\s+)?{_CLAIM_VERBS}\b",
        re.I,
    ),
    # terse, subject-less: "Sent.", "Sent it over.", "— logged.", "Got it to Kael"
    re.compile(rf"(?:^|[.!?]\s+|[—-]\s*){_CLAIM_VERBS}{_CLAIM_TAIL}", re.I),
    # device + timer writes, first person only
    re.compile(
        rf"\b(?:i|i've|i have)\s+{_CLAIM_LEAD}(?:turned|switched|set)\s+"
        r"(?:it|them|the|a|an|your)\b",
        re.I,
    ),
    # the same claim in its other word order (Chris 12/13 17:16 "yes widen her check"): "I've turned off the office
    # light" slipped past, because the pattern above wants the thing right after the verb. First person and past
    # tense only, like every line here; a hypothetical lead ("if I turned off...") is ruled out in
    # claims_effect_done. Two shapes, kept narrow on purpose (two review passes, 12/13):
    #   turned/switched/shut + off/on + the thing. Not "it/them" after the particle ("turned on them" is not a
    #   device), and not a road ("I turned off the highway").
    *(_WORD_ORDER_LINES := (
    re.compile(
            rf"\b(?:i|i've|i have)\s+{_CLAIM_LEAD}(?:turned|switched|shut)\s+(?:back\s+)?(?:off|on)\s+"
            r"(?:the|a|an|your|our|all|both|every|this|that|those|these)\b"
            r"(?!\s+(?:main\s+|old\s+|dirt\s+)?(?:road|highway|street|path|trail|freeway|interstate|exit)\b)",
            re.I,
        ),
        #   turned + up/down only with a thing that has a level: "turned down the offer" and "turned up an old note"
        #   are talk.
    re.compile(
            rf"\b(?:i|i've|i have)\s+{_CLAIM_LEAD}turned\s+(?:back\s+)?(?:up|down)\s+"
            r"(?:the|your|our|all|both|every|this|that|those|these)\s+(?:\w+\s+){0,3}?"
            r"(?:thermostat|heat|heating|ac|a/c|air|temperature|volume|music|sound|tv|speakers?|lights?|lamps?|fans?|"
            r"brightness|blinds|shades)\b",
            re.I,
        ),
    )),
    # timer/alarm confirmations in either voice ("Timer set", "I set your alarm")
    re.compile(r"\b(?:timer|alarm|reminder)\s+(?:is\s+)?set\b", re.I),
    # a bare completion report
    re.compile(r"^\s*(?:done|all set|taken care of)\b", re.I),
)
# Checked in the run-up to a match, not across the whole reply, so "I sent it,
# but I couldn't reach the second one" still counts as a claim.
_NEGATION_RE = re.compile(
    r"\b(?:haven'?t|hasn'?t|hadn'?t|didn'?t|don'?t|doesn'?t|won'?t|can'?t|"
    r"cannot|couldn'?t|unable|never|not|nothing|no|without|failed|unfortunately)\b",
    re.I,
)
_NEGATION_WINDOW = 45


#: D79 (11/20 10:55, turn 3476): "I’ve started a home job to update the MapTap skill" claimed a job she never
#: started and slipped past both "I've" (a curly apostrophe) and the verb list. A start reported in her own
#: voice, with something started as its object.
_STARTED_CLAIM_RE = re.compile(
    r"\b(?:i|i've|i have)\s+(?:just\s+|already\s+|now\s+)?(?:started|kicked off|launched|fired off|fired up|"
    r"set off|queued up|begun)\s+"
    # What was started is a job, not a book (Codex re-check 11/20: "I started a new book" is talk): the
    # pronoun of something just asked for, or a job-shaped noun within a few words.
    r"(?:(?:it|them)\b|(?:that|this)(?=\s*(?:[.,;:!?\u2014-]|$|now\b|for you\b|already\b|on my\b))"
    r"|(?:(?:a|an|the|your|my|today's|that|this|on|up)\s+)?(?:\w+\s+){0,3}?"
    # an execution job, never a job at work (Codex second re-check 11/20)
    r"(?:home\s+job|job\s+on\s+my\s+home|(?:async|background)\s+job|task|run|update|edit|wordle|maptap|"
    r"timer|download|scan|backup)s?\b)",
    re.I,
)


#: A polite opener is not a denial: "No worries, I've turned off the light" IS a claim (Chris 12/13 17:34 "sure").
#: Only these set phrases. A bare "no", a sentence break, a dash and "but" all stay as they were: two review passes
#: showed that cutting the run-up at any of them turns honest denials into claims ("No, I sent nothing", "I have
#: not - despite trying - sent it", "I'm not sure, but I think I sent it").
_POLITE_NO_RE = re.compile(
    r"\b(?:no\s+(?:worries|problem|prob|trouble|sweat|big\s+deal)|not\s+a\s+(?:problem|bother|big\s+deal))"
    r"(?:\s+at\s+all)?\s*[,!.:;\u2014\u2013-]", re.I)
#: The phrase must stand alone, closed by punctuation: "No problem, I sent it". Where the same words ARE the denial
#: they are left in ("That's not a problem I logged", "I'm not at all sure I sent it"; final review 12/13).


def _run_up(text: str, start: int) -> str:
    """The 45 characters before a claim, where a "no/not/couldn't" denies it, with polite openers taken out."""
    return _POLITE_NO_RE.sub(" ", text[max(0, start - _NEGATION_WINDOW): start])


def claims_effect_done(text: str) -> bool:
    """Does this reply claim, in its own voice, that an effectful act happened?"""
    text = _plain_quotes(text)
    if not text:
        return False
    for pattern in (*_CLAIM_PATTERNS, _STARTED_CLAIM_RE):
        for m in pattern.finditer(text):
            if pattern in _WORD_ORDER_LINES and _HYPOTHETICAL_LEAD_RE.search(text[max(0, m.start() - 24): m.start()]):
                continue
            if not _NEGATION_RE.search(_run_up(text, m.start())):
                return True
    return False


VOICE_EMPTY_REPLY = "Hm — I lost that thought. Ask me again?"
#: #147 (Chris 12/13 "voice streaming is approved"): where a voice banter turn sends her words as she writes them.
#: Set only by the streaming voice door (/ask/stream) for the turn it runs; None everywhere else, and then the turn
#: runs exactly as it did before. A callable taking one piece of text.
VOICE_STREAM_SINK: contextvars.ContextVar = contextvars.ContextVar("voice_stream_sink", default=None)
#: Board #214 (11/15): HA's voice integration waits 15 s for her reply. A banter turn still working at
#: VOICE_HANDOFF_S says one of these now and its answer follows as a spoken follow-up. A few lines, so
#: it doesn't sound like the same cue every time (his ear for repeated cues, 11/14).
VOICE_HANDOFF_S = 9.0
#: #209: how long a voice or lens turn waits behind another turn on the same thread before going on unlocked. Kept
#: small so the wait plus VOICE_HANDOFF_S stays inside HA's 15 s window.
VOICE_LOCK_WAIT_S = 3.0
#: #209 (Chris 12/04 12:39: "a short delay makes sense, long ones not so much"): how long one of his typed turns
#: waits behind her reply in progress on the same thread before going ahead as it did before #209. Background
#: writes (DJ lines, Kael's notes, a late answer) keep thread_lock.LOCK_WAIT_S: nobody waits on those.
TURN_LOCK_WAIT_S = 30.0
VOICE_HANDOFF_LINES = ("One sec, let me look.", "Give me a moment, I'm checking.", "Hang on, I'm looking that up.",
                       "Let me check on that.", "Just a second, I'm on it.")
VOICE_HANDOFF_MARKER = "voice_handoff"

# D61 (Chris 11/18): what a promise to act NOW looks like, in her own voice. Effect verbs only: a
# promise to tell a story or to remember a feeling is talk, not a job.
_PROMISE_VERBS = (
    r"(?:play(?!\s+(?:devil'?s advocate|along|nice|it (?:cool|safe|by ear)|dumb|hard to get|favou?rites|the long game))|start(?!\s+(?:with|by|off with|over|from|the story|a story|the tale|our story|the game|a game|a round))|"
    r"run|kick (?:it |that |this )?off|launch|"
    r"send|message|email|text|book|order|schedule|set (?:up|it|that|a|an|the|your)|search|"
    r"look (?:it |that |this )?up|look into|"
    r"check (?:on |in on )?(?:it|that|them|this|the|your|my|his|her|their)|read (?:it|that|your|my|the)|"
    r"open (?:it|that|your|the)|turn|switch|post|share|"
    r"let (?:kael|kayle|cale|kale|him|her|them) know|pass (?:it |that )?(?:along|on)|"
    r"do (?:it|that|this|today's|the|one))"
)
#: Codex 11/18: a promise for LATER or ON A CONDITION is not "now" ("I'll play it tomorrow",
#: "I'll send it once you approve"); checked in the rest of the promise's own sentence.
_DEFERRED_RE = re.compile(
    r"\b(?:tomorrow|later|tonight|next (?:week|time|month|round)|sometime|soon|whenever|"
    r"once (?:you|it|he|that|we)|when (?:you|it|he|that|we)|after (?:you|it|he|that|we|work)|"
    r"if (?:you|it|he|that|we)|in the morning|this (?:evening|afternoon|weekend))\b", re.I)
_SENTENCE_END = re.compile(r"[.!?\n]")
#: A condition stated before the promise ("Once you approve, I'll send it") defers it too.
_CONDITION_BEFORE_RE = re.compile(r"\b(?:once|when|after|if|whenever|as soon as)\b[^.!?\n]*,\s*$", re.I)
#: An explicit "now" wins over a date that is the task's own argument ("set the reminder for
#: tomorrow now"): the act is now, its subject is tomorrow.
_NOW_RE = re.compile(r"\b(?:now|right now|right away|immediately)\b", re.I)
_PROMISE_PATTERNS = (
    # "I'll play today's Wordle", "let me kick that off", "I'm going to send it now"
    re.compile(
        rf"\b(?:i'll|i will|i'm going to|i am going to|i'm gonna|let me|i'm about to)\s+"
        rf"(?:go ahead and\s+|just\s+|now\s+|quickly\s+)?{_PROMISE_VERBS}\b",
        re.I,
    ),
    # terse: "On it.", "Starting it now.", "Kicking that off."
    re.compile(r"(?:^|[.!?]\s+|[—-]\s*)(?:on it|starting (?:it|that|now|the)|kicking (?:it|that) off)\b", re.I),
    # 11/18 10:47: an act in progress, said at the head of a sentence ("Starting today's MapTap run on my
    # home machine now", "Sure thing, launching MapTap", "I'm now sending it to Kael"). A story's opening,
    # a heading ("Running total:") and an idiom ("Sending good vibes") are talk.
    re.compile(
        r"(?:^|[.!?]\s+|[—-]\s*)"
        r"(?:(?:okay|ok|alright|sure thing|sure|great|got it|good|absolutely|on it)[,!.]?\s+)?"
        r"(?:(?:chris|sir)[,!.]?\s+)?(?:i'm\s+|i am\s+)?(?:(?:now|just|going ahead and)\s+)*"
        r"(?:starting|kicking off|launching|firing up|opening|sending|playing|running|checking|turning|"
        r"switching|setting up|looking up|searching|messaging|texting|emailing|booking|ordering|posting|sharing)\b"
        r"(?!:)(?!\s+(?:with|by|off with|over|from|the story|a story|the tale|our story|a new chapter|"
        r"good vibes|devil'?s advocate|gears|low|late|out|short|behind|total|thoughts?|a thought|my understanding|"
        r"to (?:your|that|this|the|my) (?:question|point|topic|idea))\b)",
        re.I,
    ),
)
#: His message proposes an activity even when it isn't phrased as an order ("did you wanna...").
#: D79 (11/20 10:55): or gives his permission ("you are good to update your skill", "feel free to", "you have
#: my go"), which the router read as talk.
_PROPOSES_RE = re.compile(
    r"\b(?:wanna|want to|could you|can you|would you|will you|go ahead|let'?s|"
    r"mind (?:doing|playing|checking|starting)|"
    # A permission with an act after it: "you're good to update it". Not "you're good to go" on its own, not
    # "you're welcome to your opinion" (Codex re-check 11/20: both escalated ordinary talk).
    r"(?:you(?:'re| are) (?:good|free|clear|cleared|okay|ok|fine) to|feel free to)\s+(?:go ahead|update|start|"
    r"run|send|play|kick|launch|do|edit|fix|change|book|order|post|share|message|email|text|turn|switch|set|"
    r"check|look|search|schedule|add|remove|save|write|try|make|open|pass|tell|let)\b|"
    r"you (?:can|may) (?:go ahead|proceed|start|do it)|"
    r"you have my (?:go|ok|okay|blessing|permission|approval)|permission granted)\b", re.I)
#: 11/18 10:47: or his whole message is a yes to what she offered ("give it a shot", "go for it",
#: "sure, do it"). The whole message, so "yeah, like this going forward" stays talk.
_CONSENT_RE = re.compile(
    r"\s*(?:(?:ok(?:ay)?|sure|yes|yeah|yep|yup|alright|cool|great|perfect|absolutely|definitely)[\s,!.]*)*"
    r"(?:give it a (?:shot|go|try|whirl)|go for it|(?:go ahead and )?(?:do|try|start|play|run|send) it|"
    r"go ahead|let'?s (?:do it|go|try it)|sounds good|please do|sure thing|of course|absolutely|definitely|"
    r"yes|yeah|yep|yup|sure|ok(?:ay)?|\U0001f44d)"
    r"(?:[\s,!.]*(?:please|then|now|sir))?[\s!.]*", re.I)


def _plain_quotes(text: str) -> str:
    """Curly apostrophes as straight ones (Codex 11/18: "I’ll play" slipped past)."""
    return (text or "").replace("\u2019", "'").replace("\u2018", "'")


def promises_effect_now(text: str) -> bool:
    """Does this reply promise, in its own voice, to do an effectful act now?"""
    text = _plain_quotes(text)
    if not text:
        return False
    for pattern in _PROMISE_PATTERNS:
        for m in pattern.finditer(text):
            window = text[max(0, m.start() - _NEGATION_WINDOW): m.start()]
            end = _SENTENCE_END.search(text, m.end())
            rest = text[m.end(): end.start() if end else len(text)]
            starts = [x.end() for x in _SENTENCE_END.finditer(text, 0, m.start())]
            before = text[starts[-1] if starts else 0: m.start()]
            deferred = (_DEFERRED_RE.search(rest) or _CONDITION_BEFORE_RE.search(before)) and not _NOW_RE.search(rest)
            if not _NEGATION_RE.search(window) and not deferred:
                return True
    return False


def _promises_effect_without_doing_it(user_text: str, reply: str) -> bool:
    """D61: a TOOL-LESS chat reply promised an act, and he had asked or proposed one. Both are
    needed, as for the claim gate: "I'll play it later?" from reminiscing never fires."""
    user_text = _plain_quotes(user_text)
    return bool(promises_effect_now(reply) and (
        plausibly_asks_for_action(user_text) or _PROPOSES_RE.search(user_text)
        or _CONSENT_RE.fullmatch(user_text)))


#: D65: her reply says a home job is running or underway, as a plain statement. Judged one SENTENCE at a
#: time (Codex 11/18: punctuation between "the job" and "still running" is still one claim; "No worries."
#: before it is not a negation): the sentence needs a status phrase AND a job cue; nothing before the
#: phrase may negate it, make it a condition or a reported question ("If the job is running", "I cannot
#: confirm whether ..."), except that a "but" starts a fresh clause ("I can't see the page, but the run is
#: still going" is a claim). A question counts only when the status sits in the question's own clause.
#: "your job" / "his job" / "your new job" is his work, not hers.
_JOB_STATUS_RE = re.compile(
    r"\b(?:(?:is|'s|are)\s+(?:still\s+)?(?:going|running|in progress|underway|chugging along|working|playing)"
    r"|still\s+(?:going|running|in progress|underway|chugging along|working|playing))\b"
    r"(?!\s+(?:low|late|out|short|behind|well|to)\b)", re.I)
_JOB_CUE_RE = re.compile(
    r"(?<!your )(?<!his )(?<!their )(?<!her )(?<!new )\b(?:run|job|task|session|maptap|wordle|browser|"
    r"home (?:machine|body|computer))\b", re.I)
_NOT_A_CLAIM_RE = re.compile(
    r"\b(?:if|whether|when|once|until|unless|in case|asked|ask|wondering|wonder|checking if|see if)\b", re.I)
_STATUS_NEGATION_RE = re.compile(r"\b(?:isn'?t|aren'?t|wasn'?t|weren'?t|no longer)\b", re.I)
_CLAUSE_END = re.compile(r"[,;:\u2014]")


def claims_job_running(text: str) -> bool:
    """D65: does this reply say, in its own voice, that a home job is running right now?"""
    text = _plain_quotes(text)
    for sentence in re.split(r"(?<=[.!?\n])\s+", text or ""):
        m = _JOB_STATUS_RE.search(sentence)
        if not m or not _JOB_CUE_RE.search(sentence):
            continue
        if sentence.rstrip().endswith("?") and not _CLAUSE_END.search(sentence[m.end():]):
            continue                       # the status is in the question itself: she's asking
        before = re.split(r"\bbut\b", sentence[: m.start()], flags=re.I)[-1]
        if (_NEGATION_RE.search(before) or _STATUS_NEGATION_RE.search(before)
                or _NEGATION_RE.search(m.group(0)) or _NOT_A_CLAIM_RE.search(before)):
            continue
        return True
    return False


def _claims_effect_without_doing_it(user_text: str, reply: str) -> bool:
    """Did a TOOL-LESS chat reply claim it performed an effectful act?

    The 2026-07-25 incident, text side: asked to pass something to Kael, the
    chat-routed turn answered "Got it to Kael — sent" having called nothing.
    It COULDN'T have called anything: the chat graph carries no tools, so on
    this path a completion claim is unbacked by construction — there is no
    tool-call list to check, only the claim itself.

    Both signals are required, and the first is what keeps ordinary talk out of
    the gate: the user must have actually asked for something DONE (the
    router's own action heuristics), so reminiscing ("remember when you turned
    the lights off?") or hypotheticals never trip it — only a real request that
    the router sent to chat, answered as though it had been carried out.

    D79 (11/20 10:55): a proposal or a yes counts as asking, the same as for the
    promise gate (his "you are good to update your skill" was neither an order
    nor a question).
    """
    user_text = _plain_quotes(user_text)
    asked = (plausibly_asks_for_action(user_text) or _PROPOSES_RE.search(user_text)
             or _CONSENT_RE.fullmatch(user_text))
    return bool(asked and claims_effect_done(reply))


def _speculative_config(config: dict, gate: SpeculationGate) -> dict:
    """The config a speculative voice run is invoked with (voice_router_parallel): the gate rides configurable for
    the loop's middleware, the outside-text and room holders are the run's own until chat, and a token guard stops a streamed
    model call at its next piece once the run is abandoned."""
    from aerys_v2.speculation import CONFIG_KEY, HeldDict, token_guard

    conf = {**config.get("configurable", {}), CONFIG_KEY: gate}
    for key in ("outside_text", "room_sink"):        # the holders the prompt build writes and the record reads
        holder = conf.get(key)
        if isinstance(holder, dict):
            conf[key] = HeldDict(holder, gate)
    out = {**config, "configurable": conf}
    callbacks = config.get("callbacks")
    if callbacks is None or isinstance(callbacks, list):
        out["callbacks"] = [*(callbacks or []), token_guard(gate)]
    return out


def _hold_turn_writes(gate: SpeculationGate) -> None:
    """In the speculative worker's own context: the turn's shared holders (refusal flags, the memories shown to
    her) as the run's copies, handed to the turn only on chat; and the gate, for the model clients' cancels."""
    from aerys_v2 import speculation
    from aerys_v2.factory import TURN_FLAGS

    speculation.CURRENT.set(gate)
    flags = TURN_FLAGS.get()
    if flags is not None:
        TURN_FLAGS.set(speculation.HeldSet(flags, gate))
    recalled = RECALLED.get()
    if recalled is not None:
        RECALLED.set(speculation.HeldList(recalled, gate))


def _voice_parallel_start(
    graph: object,
    text: str,
    config: dict,
    rails: Rails,
    started: float,
    router: Callable[[str], RouteDecision],
    action_graph: object,
    speak_fn: Callable[[str, str], None] | None,
    satellite_for: Callable[[str | None], str] | None,
    followup_skip_s: float,
    record_turn: Callable[[dict], None] | None = None,
    followup_router: Callable[[str, str | None], None] | None = None,
    confirm_writes: bool = False,
    display_push: Callable[[str, str | None], None] | None = None,
    content_privacy_classifier: Callable[[str], str] | None = None,
    human_privacy: str = PRIVATE,
    human_id: str | None = None,
    face_push: Callable[[str, str], None] | None = None,
    drop_unaddressed: bool = False,
    drop_conversation_window_s: float = 180.0,
    activity_registry: dict[str, float] | None = None,
    reflex: _ReflexShadow | None = None,
    router_parallel: bool = False,
) -> str:
    """Voice hot path — VOICE-ALWAYS-ACTION (owner's simplification, 2026-07-25).

    Every voice turn runs the tool-armed ACTION graph; the router's verdict now
    picks only the UX SHAPE, never the capability:

    - route=action: the proven ack-then-act path, unchanged — the router's ack
      goes to the speaker NOW, the tool loop finishes in a background thread,
      the real outcome lands in history + spoken follow-up per the silent-
      success rule.
    - route=chat (banter): the action graph runs SYNCHRONOUSLY on the real
      thread and its reply is spoken directly — single-reply UX, tools in hand
      if the model decides it needs one after all.

    What this deleted (and why): the speculative chat generation on a throwaway
    checkpointer thread, its seeding/copy-back/discard machinery, and the
    <<HANDOFF>> escalation branch for voice. The chat graph is out of the voice
    path entirely — which structurally removes both 2026-07-25 voice failures:
    the fabrication class ("Got it to Kael — sent" with zero tools: the chat
    graph HAD no tools, so it could only confabulate; the action graph has the
    tool in hand, and models with the tool in hand call it) and the chat
    backend's unreliable warm client. A router misroute is now a UX blemish
    (ack-shaped banter or direct-reply-shaped action), never a capability gap.

    Cross-review (Codex, GO-WITH-CHANGES) additions live here too: the banter
    branch carries a narrow EFFECTFUL-CLAIM postcondition (a zero-tool reply
    claiming a send/log/schedule is bounced once, then marked — general banter
    is never gated), and VOICE_BANTER_OVERLAY in factory.py keeps her voice
    persona intact on the tool-armed graph. The name is kept for history's
    sake; nothing races anymore.
    """
    real_configurable = config["configurable"]
    # #330: the room's no-wake-word path let this turn in; only here may she stay quiet (ambient.QUIET_MARKER).
    ambient_turn = (real_configurable.get("identity") or {}).get("ambient") is True

    def _she_just_spoke(outcome: str, said: str, device_id: str | None, took: float = 0.0) -> None:
        """Her real answer came as a follow-up: the two memories of "she just spoke here" must know it (12/24: they
        only knew "Let me check", so his reply to her question was judged cold, or dropped). TOOK: how long handing it
        over took. A room speaker answers when she has finished, so that part of her talking is over already."""
        if outcome != FOLLOWUP_SENT:
            return
        from aerys_v2 import ambient

        words = strip_emotion_tags(said)
        left = max(0.0, ambient.speaking_s(words) - took)
        ambient.she_said(device_id, words, left)
        key = str(real_configurable.get("thread_id", ""))
        (_THREAD_ACTIVITY if activity_registry is None else activity_registry)[key] = time.monotonic() + left
        _note_reply_outcome(key, said)

    def _drop_room_words(said: str, *marks: str) -> None:
        """#330: she stayed quiet after SAID (a short line, or nothing) had already gone out. The room's words come back
        out of her thread, and the row keeps none of them."""
        _face(face_push, "idle")
        _note_outcome(str(real_configurable.get("thread_id", "")), "dropped as background speech")
        if human_id:
            from langchain_core.messages import RemoveMessage

            _locked_update_state(
                graph, {"configurable": real_configurable},
                {"messages": [RemoveMessage(id=human_id)]}, as_node="chat",
            )
        _fire_turn_record(
            record_turn, config, "", int((time.monotonic() - started) * 1000),
            reflex=_no_words(box.get("reflex")), classifier_intent="unaddressed", raw_reply="", emitted_reply=said,
            extra_degraded=[AMBIENT_QUIET_MARKER, *marks],
        )

    def _launch_background_action(ack: str, *, escalated: bool) -> str:
        """The ack-then-act tail: `ack` goes to the speaker NOW, a background
        thread finishes the tool loop, lands the real outcome in the thread,
        and follows up per the silent-success rule. (escalated= is kept for
        the audit-marker contract; nothing escalates from voice anymore.)"""
        # #330 (Chris 12/22 17:42: "one second is valuable for long replies but if there is no judge before then thats
        # kinda silly"): on a room line her own judgment comes first. The short line is said once she reaches for a tool
        # (it is for her, and it will take a moment), and not at all when she lets it pass or answers without one.
        hold = threading.Event() if ambient_turn and ack else None
        lead = {"said": "" if hold is not None else ack, "closed": False}
        lead_lock = threading.Lock()

        def _settle(say_it: bool) -> None:
            with lead_lock:
                if hold is None or lead["closed"]:
                    return
                lead["closed"] = True
                if say_it:
                    lead["said"] = ack
            hold.set()

        ack_at = time.monotonic()  # the ack leaves for the speaker ~now
        # Her face speaks the ack; the pusher defers the working face until
        # the ack's estimated playback runs out (panel.py owns that timing).
        # A silent direct command (J8) has nothing to speak: straight to working.
        if ack and hold is None:
            _face(face_push, "speaking", ack)
        _face(face_push, "working")

        # The ack the caller just heard rides `configurable` into the subgraph
        # (2026-07-03 incident): the action model must execute CONSISTENT with
        # what was already spoken — and must never ask a clarifying question,
        # because the announce channel is one-way. See VOICE_ACK_OVERLAY in
        # factory.py for the prompt-side half of this contract.
        action_config = {
            **config,
            "configurable": {
                **config["configurable"], "spoken_ack": ack, "specialist": True,
                "tier": normalize_tier(decision.tier),
            },
        }
        if hold is not None:
            action_config = _with_callback(action_config, _first_tool_watch(lambda: _settle(True)))

        # Seed BEFORE the human turn lands (the seed appends the current human
        # itself), then write the human turn NOW — at ack time — so a slow
        # background action can never place the USER's words after a newer
        # turn's (cross-review finding 1). Only the AI result appends late,
        # which is semantically true: the action DID finish later. (Residual:
        # a late AI result can still land after a newer turn's pair — the full
        # placeholder-replace fix is deliberately out of tonight's scope.)
        seeded_messages = _action_history_seed(
            graph, real_configurable, text, specialist=True, voice=True
        )
        graph.update_state(
            {"configurable": real_configurable},
            {"messages": [_human_turn(text, human_privacy, human_id,
                                       sealed_room=_sealed_room({"configurable": real_configurable}),
                                       owner_assumed=_owner_assumed({"configurable": real_configurable}))]},
            as_node="chat",
        )

        def _complete_action() -> None:
            LOCAL_FALLBACK_FIRED.set(False)
            failed = stayed_quiet = False
            result_messages: list = []
            gate_degraded: list[str] = []
            why_failed = None
            try:
                # Stateless-voice continuity (owner ask 2026-07-05) rides the
                # precomputed seed; the 2026-07-03 garble incident is guarded by
                # VOICE_ACK_OVERLAY (spoken_ack in action_config). The gate
                # bounces a zero-tool action once and marks 'no_tool_action' if
                # it still touched nothing.
                device = (real_configurable.get("identity") or {}).get("device_id")
                run_seed = _direct_device_seed(action_graph, seeded_messages)
                result_messages[:] = run_seed
                result, gate_degraded = _run_gated_collecting(
                    action_graph, run_seed, _with_mic(action_config, followup_router, device), result_messages)
                result_messages = result["messages"]
                final = _strip_handoff(_reply_text(result_messages[-1]))  # #330 belt: a stray quiet marker is never said
                if ambient_turn:
                    stayed_quiet = chose_quiet(final)
                    final = without_quiet(final).strip()
            except Exception as e:  # honest failure into history, never silence
                log.warning("background action turn failed", exc_info=True)
                # Never the raw error aloud (12/24: it read out addresses), and always what already went through.
                final = _one_loop_with_evidence(_honest_reply_for_failure(e) or ONE_LOOP_FAILURE_LINE,
                                                _one_loop_receipts(result_messages[len(seeded_messages):]))
                why_failed = str(e) or type(e).__name__
                failed = True
            finally:
                # The early banter run this action replaced (voice_router_parallel) may now let its pool start its
                # next CLI: one new process at a time per turn on a host short of memory.
                if spec is not None:
                    spec.settle()
                _settle(False)          # done, and no tool on the way: what she has to say, if anything, follows by itself
            did = stayed_quiet and [t for t in extract_tool_calls(result_messages) if t.get("name") not in STILL_JUDGING]
            if stayed_quiet and not did:
                # #330 (12/22): the router took room talk for a command; she judged it wasn't for her. Nothing more is
                # said, his thread gives the words back, and the row keeps none (as on the banter path).
                log.info("background action (ambient): she chose to stay quiet")
                _drop_room_words(lead["said"])
                return
            if stayed_quiet:
                final = QUIET_ACTED_REPLY       # she did something first: the thread and the record keep it, unspoken
            # No text at all (#3): after the ack, silence would leave him waiting. Her
            # blank-reply line speaks instead; it is not 'action_failed' (nothing raised).
            blank = not failed and not final.strip()
            if blank:
                final = BLANK_REPLY_LINE
                _log_empty_reply(
                    "background action", real_configurable.get("thread_id"),
                    result_messages[-1] if result_messages else None,
                )

            if not failed and not blank:
                final = _quiet_music_reply(final, result_messages)

            # Spoken follow-up: failures ALWAYS speak; with confirm_writes
            # (owner ruling 2026-10-01) every outcome speaks; otherwise the
            # silent-success rule decides (fast clean write = say nothing).
            elapsed = time.monotonic() - ack_at
            device_id = real_configurable.get("identity", {}).get("device_id")
            spoke_followup = not stayed_quiet and (failed or blank or _needs_spoken_followup(
                result_messages, elapsed, followup_skip_s, confirm_writes
            ))
            # Her words go to the panel and her desktop BEFORE she speaks them. The announce below waits until
            # the satellite has finished talking, so pushing after it showed her reply when she was done.
            if stayed_quiet:
                _face(face_push, "idle")
            else:
                _face(face_push, "speaking" if spoke_followup else "idle", final)
            followup = FOLLOWUP_SILENT
            if spoke_followup:
                handed = time.monotonic()
                followup = _deliver_followup(
                    final, device_id, followup_router, speak_fn, satellite_for
                )
                _she_just_spoke(followup, final, device_id, time.monotonic() - handed)
            unheard = _bring_unheard(real_configurable.get("identity") or {}, final, followup)

            # History write happens EITHER WAY (silent record) — the next turn's
            # model must see what actually happened, spoken aloud or not. The
            # human turn already landed at ack time; only the outcome appends.
            _locked_update_state(       # #209: the background action's outcome, after ask() returned
                graph,
                {"configurable": real_configurable},
                {"messages": [_action_reply(final + unheard, action_config, result_messages)]},
                as_node="chat",
            )
            _reclassify_if_needed(
                graph, config, human_id, text, final,
                content_privacy_classifier, human_privacy,
            )

            # Audit — off the hot path by construction (the caller got the ack
            # long ago). emitted_reply is the ACK the caller actually heard;
            # raw_reply is the action's real outcome.
            degraded = ["action_failed"] if failed else list(gate_degraded or [])
            if blank:
                degraded.append(EMPTY_REPLY_MARKER)
            if LOCAL_FALLBACK_FIRED.get():
                degraded.append("local_model_fallback")
            if escalated:
                degraded.append(ESCALATED_MARKER)
            degraded.extend(_followup_mark(followup))
            _fire_turn_record(
                record_turn, config, text,
                int((time.monotonic() - started) * 1000),
                reflex=reflex,
                classifier_intent="action",
                raw_reply="" if blank else final,
                emitted_reply=lead["said"],
                messages=result_messages,
                extra_degraded=degraded or None,
                error=why_failed,
            )

        _complete_action = watched(_complete_action)        # #361: an open channel hears when this is over
        threading.Thread(target=_in_ctx(_complete_action), daemon=True).start()
        if hold is not None:
            hold.wait(AMBIENT_LEAD_S)
            _settle(True)               # still deciding: he has waited long enough to hear something
            if lead["said"]:
                _face(face_push, "speaking", lead["said"])
                _face(face_push, "working")
        return lead["said"]

    # voice_router_parallel: the banter run starts BESIDE the router instead of after it (speculation.py). Only a
    # loop that holds tools and words for the gate (the create_agent loop) is run this way, and only when the caller
    # armed it (cli: voice on the oauth pool, where an early call is cancelled for real); anything else runs as it
    # always did, after the verdict.
    # Only on the streaming voice door (a sink is set; all satellite traffic): the plain /ask door keeps the old order.
    spec = (SpeculationGate() if router_parallel and VOICE_STREAM_SINK.get() is not None
            and getattr(action_graph, "speculation_gate", False) is True else None)
    # 11/15 (board #214): HA's voice integration waits 15 s. A banter turn that runs tools can take
    # longer ("Aerys is unreachable" while her answer still reached the panel). Past VOICE_HANDOFF_S
    # she says a short line now and the answer follows as a spoken follow-up, the way action turns
    # already work. The lock decides who owns the result: the caller (in time) or the worker (late).
    box: dict = {"landed": threading.Event()}
    lock = threading.Lock()

    # #147: with a sink, her words go out as she writes them (voice_stream.py). One owner per turn, decided under
    # the lock above: her first sentence went out (box["streamed"]) or the short line did (box["handed_off"]).
    sink = VOICE_STREAM_SINK.get()
    spoken = None
    from aerys_v2 import voice_recall

    recall = voice_recall.begin(action_graph, real_configurable, started)       # #324: None = the profile, as before
    if sink is not None:
        from aerys_v2.voice_stream import SpokenStream

        def _say(piece: str) -> bool:
            if spec is not None and not spec.wait():
                raise SpeculationAbandoned()    # the router did not say chat: not one word of this run is said
            with lock:
                if box.get("handed_off") or box.get("self_handoff"):
                    return False
                box["streamed"] = True
            if recall is not None:
                recall.spoke()
            sink(piece)
            return True

        def _spoke_then_tool() -> None:
            # She spoke, then reached for a tool: the stream ends there and the rest follows as her follow-up.
            # (Marked here, handed off by the caller's loop below, under the same lock: one place hands a turn off.)
            from aerys_v2.factory import reply_refused

            with lock:
                box["self_handoff"] = True
                box["spoken"] = spoken.spoken()
                box["spoken_refused"] = reply_refused()     # r3 review: only words said AFTER a refusal are dropped
            # The caller now puts his words on the thread and her first words on the panel. The tool and the rest
            # of her answer wait for that, so the answer can never land before the question (review 12/13).
            box["landed"].wait(timeout=10.0)

        from aerys_v2.spoken import drop_whisper_tags

        spoken = SpokenStream(
            _say,
            # #330: on an ambient turn a reply that opens with the quiet marker is held like a claim, then dropped.
            # A line of emotion tags alone is held too (review 12/20): "[softly]" then "<<QUIET>>" on the next line.
            claims=((lambda t: claims_effect_done(t) or chose_quiet(t) or only_tags(t)) if ambient_turn
                    else claims_effect_done),
            clean=lambda s: drop_whisper_tags(without_quiet(s.replace(HANDOFF_MARKER, ""))),
            quiet=_music_writes_only, spoke_then_tool=_spoke_then_tool,
        )

    run_config = config if spec is None else _speculative_config(config, spec)
    if recall is not None:      # on this run alone: an action's own run, and the thread's reads and writes, never see it
        run_config = {**run_config, "configurable": {**run_config["configurable"], voice_recall.CONFIG_KEY: recall}}

    def _run(messages: list) -> dict:
        if spoken is None and getattr(action_graph, "action_loop", None) == "agent":
            box["began"], box["ran"] = len(messages), []
            return _invoke_collecting(action_graph, messages, run_config, box["ran"])
        if spoken is None:
            return _invoke_action_graph(action_graph, messages, run_config)
        box["began"], box["ran"] = len(messages), []
        return _invoke_action_graph(action_graph, messages, run_config, spoken=spoken, sink=box["ran"])

    def _banter_work() -> tuple[list, str, list[str], bool]:
        """The banter turn itself: (messages, reply, gate markers, local fallback fired)."""
        LOCAL_FALLBACK_FIRED.set(False)
        work_degraded: list[str] = []
        # NO spoken_ack in config: that's the signal (factory.act) to style the
        # reply for voice banter instead of arming the ack-consistency overlay.
        result = _run(_action_history_seed(graph, real_configurable, text))
        result_messages = result["messages"]
        reply = _strip_handoff(_reply_text(result_messages[-1])) or VOICE_EMPTY_REPLY
        if (quiet := _quiet_verdict(result_messages, reply)) is not None:
            return result_messages, quiet, [], bool(LOCAL_FALLBACK_FIRED.get())
        # Effectful-claim postcondition (the 2026-07-25 22:08 fabrication class,
        # narrowed per cross-review): a ZERO-tool reply claiming an externally
        # effectful act gets one bounce with the same correction the action gate
        # uses; still claiming tool-free -> emit but mark for the audit trail.
        if not extract_tool_calls(result_messages) and claims_effect_done(reply):
            log.info("voice banter effectful-claim gate: zero tools — bouncing once")
            if spoken is not None:
                spoken.drop_held()          # #147: the bounced claim was held, and is never spoken
            if spec is not None:
                spec.hold()                 # no second model call for a run the router may not keep
            retry_messages = [
                *result_messages, HumanMessage(content=ACTION_NO_TOOL_CORRECTION),
            ]
            result = _run(retry_messages)
            result_messages = result["messages"]
            reply = _strip_handoff(_reply_text(result_messages[-1])) or VOICE_EMPTY_REPLY
            if not extract_tool_calls(result_messages) and claims_effect_done(reply):
                log.info(
                    "voice banter effectful-claim gate: STILL claiming with zero "
                    "tools — emitting with the %s marker", NO_TOOL_ACTION_MARKER,
                )
                work_degraded = [NO_TOOL_ACTION_MARKER]
            if (quiet := _quiet_verdict(result_messages, reply)) is not None:    # review: the retry may go quiet too
                return result_messages, quiet, work_degraded, bool(LOCAL_FALLBACK_FIRED.get())
        if ambient_turn:
            reply = without_quiet(reply).strip() or VOICE_EMPTY_REPLY     # a stray marker mid-reply is never said
        if spoken is not None:
            reply = spoken.finish(reply)    # #147: what was said is the reply; nothing said = the reply, whole
        from aerys_v2.factory import reply_refused

        if reply_refused():
            # #340 B (Chris 12/20 "#340 is good for B"): her reply was refused mid-way and the local model answered.
            # What she already said stands as said (the record keeps it), but her thread keeps only the honest
            # answer, never the refused words. (r3: only HER reply's refusal, not a tool's own model call.)
            kept = _strip_handoff(_reply_text(result_messages[-1])) or VOICE_EMPTY_REPLY
            if ambient_turn:
                kept = without_quiet(kept).strip() or VOICE_EMPTY_REPLY
            if spoken is not None and spoken.said:
                box["refused_said"] = reply
            reply = kept
        return result_messages, reply, work_degraded, bool(LOCAL_FALLBACK_FIRED.get())

    def _quiet_verdict(result_messages: list, reply: str) -> str | None:
        """#330: decided ONCE, here. QUIET_MARKER: she judged the words were not for her (nothing is said or kept).
        QUIET_ACTED: she said nothing but a tool ran, so what she did lands in her thread and the record (review
        12/20: an effect must never go unrecorded). None: an ordinary reply. Either way nothing held is spoken."""
        if not (ambient_turn and chose_quiet(reply)):
            return None
        if spoken is not None:
            spoken.drop_held()
        # A look in her own memory while she decides is not an act (12/24: such a turn kept the room's words for good).
        acted = [t for t in extract_tool_calls(result_messages) if t.get("name") not in STILL_JUDGING]
        return QUIET_ACTED if acted else QUIET_MARKER

    def _banter_worker() -> None:
        if spec is not None:
            _hold_turn_writes(spec)
        try:
            out = _banter_work()
        except SpeculationAbandoned:
            log.info("voice banter: the router did not say chat; the early run stopped and left nothing behind")
            return
        except Exception as e:  # noqa: BLE001 - surfaced to whichever side owns the result
            out = e
        if spec is not None and not spec.wait():
            return          # it finished before the verdict, and the verdict was not chat: nothing is published
        if recall is not None:
            recall.log()
        # The fallback flag lives in THIS thread's copied context: carry it out either way.
        fallback = bool(LOCAL_FALLBACK_FIRED.get())
        with lock:
            box["out"], box["fallback"] = out, fallback
            late = box.get("handed_off", False) or box.get("self_handoff", False)
        if late:
            here = HERE.get()
            try:
                _finish_handed_off(out, fallback)
            finally:
                if here is not None:
                    here.finish()           # its expect() is the caller's, at the hand-off below

    def _finish_handed_off(out, fallback: bool) -> None:
        failed = isinstance(out, Exception)
        acted = False
        if failed:
            log.warning("voice banter turn failed after the handoff", exc_info=out)
            result_messages, work_degraded = list((box.get("ran") or [])[box.get("began") or 0:]), ["action_failed"]
            final = _one_loop_with_evidence(_honest_reply_for_failure(out) or "Sorry, I couldn't finish looking that up.",
                                            _one_loop_receipts(result_messages))
        else:
            result_messages, final, work_degraded, _ = out
            if ambient_turn and final == QUIET_MARKER:
                # #330: past the short line, she chose quiet. No follow-up is said, and the room's words that
                # landed at the hand-off come back out of her thread (review 12/20); the row keeps no words.
                log.info("voice banter turn (ambient): she chose to stay quiet after the short line")
                _drop_room_words(interim, VOICE_HANDOFF_MARKER)
                return
            acted = ambient_turn and final == QUIET_ACTED
            final = QUIET_ACTED_REPLY if acted else _quiet_music_reply(final, result_messages)
        if acted:
            # #330: she acted, then stayed quiet: no follow-up is said; the thread and the record keep what she did.
            _face(face_push, "idle")
            followup = FOLLOWUP_SENT
        else:
            _face(face_push, "speaking", final)      # words first: the announce below waits for her to finish speaking
            handed = time.monotonic()
            followup = _deliver_followup(final, device_id, followup_router, speak_fn, satellite_for)
            _she_just_spoke(followup, final, device_id, time.monotonic() - handed)
        unheard = _bring_unheard(real_configurable.get("identity") or {}, final, followup)
        # #147: where she spoke first and then reached for a tool, the thread keeps both halves of what he heard.
        # #340 r3: after a refusal her thread keeps only the honest answer, not what the refused pass said first.
        heard = f"{box['spoken']} {final}" if box.get("spoken") and not box.get("spoken_refused") else final
        _locked_update_state(           # #209: after the hand-off, a background write on his thread
            graph,
            {"configurable": real_configurable},
            {"messages": [_action_reply(heard + unheard, config, result_messages)]},
            as_node="chat",
        )
        _reclassify_if_needed(
            graph, config, human_id, text, final,
            content_privacy_classifier, human_privacy,
        )
        _fire_turn_record(
            record_turn, config, text, int((time.monotonic() - started) * 1000),
            reflex=box.get("reflex", reflex),       # the router's record, from the caller's context
            classifier_intent="chat",
            tier=DEFAULT_TIER,
            raw_reply=final,
            emitted_reply=box.get("spoken") or interim,
            messages=result_messages,
            extra_degraded=[*work_degraded, *(["local_model_fallback"] if fallback else []),
                            *(["wall_clock_exceeded"] if time.monotonic() - started > rails.wall_clock_s else []),
                            VOICE_HANDOFF_MARKER, *_followup_mark(followup)],
        )

    device_id = real_configurable.get("identity", {}).get("device_id")
    interim = random.choice(VOICE_HANDOFF_LINES)
    try:
        if spec is not None:
            threading.Thread(target=_in_ctx(_banter_worker), daemon=True, name="voice-banter").start()

        def _abandon() -> None:
            """Not chat: the speculative run is stopped (its model call cancelled) and leaves nothing behind."""
            if spec is not None:
                spec.abandon()

        def _abandon_settled() -> None:
            """Not chat and no action call follows (cancel, drop): the early run's pool may start its next CLI."""
            _abandon()
            if spec is not None:
                spec.settle()

        try:
            decision = router(text)
            # The live reflex record the router just left on THIS context, for a record written from the worker's.
            box["reflex"] = reflex if reflex is not None else LAST_REFLEX.get(None)
            if reflex is not None:
                reflex.observe_router(decision)
        except BaseException:
            _abandon()
            raise
        registry = _THREAD_ACTIVITY if activity_registry is None else activity_registry
        thread_key = str(real_configurable.get("thread_id", ""))
        if decision.cancelled:
            # J10: "cancel" / "never mind" on voice — silence is the ruling.
            _abandon_settled()
            log.info(
                "voice route decision | thread=%s DROPPED (cancelled by the speaker)",
                real_configurable.get("thread_id"),
            )
            _fire_turn_record(
                record_turn, config, text,
                int((time.monotonic() - started) * 1000),
                reflex=reflex,
                classifier_intent="cancelled",
                raw_reply="", emitted_reply="",
                extra_degraded=[DROPPED_CANCELLED_MARKER],
            )
            if not (ambient_turn or decision.unaddressed):      # words that weren't for her are never kept (#330)
                _keep_the_cancel(graph, config, text, human_privacy, human_id, CANCEL_KEPT)
            return ""
        if (
            drop_unaddressed
            and decision.unaddressed
            # Option A: a STRONG verdict (both judges agree) drops even inside the grace
            # window — the second TV fragment on 2026-09-20 rode a 58 s-old reply through it.
            and (getattr(decision, "unaddressed_strong", False) or not _conversation_in_flight(
                registry, thread_key, drop_conversation_window_s
            ))
        ):
            # False-wake grace (owner ask 2026-08-27): the router judged this
            # capture was never directed at Aerys — a wake-word misfire during a
            # human conversation. Drop it Alexa-style: nothing spoken, nothing run,
            # and the human turn is NOT written into the thread history (a stray
            # fragment must not pollute her memory of the conversation) — but the
            # receipt row ALWAYS lands, so drop judgment is auditable and tunable.
            _abandon_settled()
            log.info(
                "voice route decision | thread=%s DROPPED (unaddressed capture)",
                real_configurable.get("thread_id"),
            )
            _note_outcome(thread_key, "dropped as background speech")
            _fire_turn_record(
                record_turn, config, "",      # not for her: the row keeps no words (Chris 12/18)
                int((time.monotonic() - started) * 1000),
                reflex=_no_words(reflex),
                classifier_intent="unaddressed",
                raw_reply="", emitted_reply="",
                extra_degraded=[DROPPED_UNADDRESSED_MARKER],
            )
            return ""
        if decision.route == "action" and not _direct_silent_ack() and heard_elsewhere(
                getattr(box["reflex"], "record", None), text):
            # #330 (12/23): it sounded as if it was said to someone else. She gets the room line's last look: she is
            # told, judges before anything is said aloud, may let it pass (no words kept), or asks if it was for her.
            log.info("voice route decision | thread=%s sounded said to someone else; she judges", thread_key)
            box["reflex"].record["heard_elsewhere"] = True       # on the row, whatever she decides
            ambient_turn = True
            real_configurable = {**real_configurable, "identity": {
                **(real_configurable.get("identity") or {}), "ambient": True, "heard_elsewhere": True,
                "woken": not ((real_configurable.get("identity") or {}).get("ambient") is True)}}
            config = {**config, "configurable": real_configurable}
        if decision.route == "action":
            _abandon()
            log.info(
                "voice route decision | thread=%s route=action",
                real_configurable.get("thread_id"),
            )
            # J8 (2026-09-19): a plain device command the code will carry out itself
            # speaks NO ack on voice — the light changing is the feedback, and it
            # happens before an ack could finish playing. Refusals and failures are
            # still spoken by the follow-up. Empty content is a valid pipeline reply.
            ack = "" if _direct_silent_ack() else decision.ack
            return _launch_background_action(ack, escalated=False)

        # ---- banter branch: synchronous action-graph turn, single spoken reply ----
        log.info(
            "voice route decision | thread=%s route=chat (action graph, synchronous)",
            real_configurable.get("thread_id"),
        )
        _face(face_push, "working")
        LOCAL_FALLBACK_FIRED.set(False)
        if spec is None:
            threading.Thread(target=_in_ctx(_banter_worker), daemon=True, name="voice-banter").start()
        elif not spec.adopt():      # the run already under way is the turn: its words and tools may go now
            # It gave up waiting (the router took over speculation.VERDICT_WAIT_S, far past HA's 15 s) and is gone.
            log.error("voice banter: the router answered after the early run gave up waiting; nothing to say")
            _record_turn_failure(
                record_turn, config, text, started, TimeoutError("the router outlasted the early banter run"),
                reflex=reflex, classifier_intent="chat", tier=DEFAULT_TIER, emitted_reply=VOICE_EMPTY_REPLY,
            )
            _face(face_push, "idle")
            return VOICE_EMPTY_REPLY
    finally:
        # Whatever left this stretch (a verdict that is not chat, a raise anywhere), the early run never outlives it.
        if spec is not None and not spec.decided:
            spec.abandon()
            spec.settle()
    # Counted from the verdict, as before: a run that began early only has more of its budget behind it.
    deadline = time.monotonic() + VOICE_HANDOFF_S
    while True:
        with lock:
            # #147: she spoke, then reached for a tool (marked by the worker). Checked before "out": such a turn is
            # the worker's to finish, even when it already has. Her own first words stand in for the short line.
            own_words = bool(box.get("self_handoff"))
            if own_words:
                interim = box["spoken"]
            elif "out" in box:
                out = box["out"]
                break
            if own_words or (time.monotonic() >= deadline and not box.get("streamed")):
                box["handed_off"] = True
                # Her short line goes to the panel HERE, still holding the lock: the worker cannot push her answer
                # until the lock is released, so the short line can never land after the answer and replace it.
                _face(face_push, "speaking", interim)
                out = None
                break
        time.sleep(0.05)
    if out is None:
        if box.get("spoken"):
            log.info("voice banter turn: she spoke, then reached for a tool; the rest follows as a follow-up")
        else:
            log.info("voice banter turn passed %.0fs: a short line now, the answer as a follow-up", VOICE_HANDOFF_S)
        if (here := HERE.get()) is not None:
            here.expect()
        # His words land now (so a newer turn can't come before them); her answer appends when it lands.
        try:
            graph.update_state(
                {"configurable": real_configurable},
                {"messages": [_human_turn(text, human_privacy, human_id,
                                           sealed_room=_sealed_room({"configurable": real_configurable}),
                                           owner_assumed=_owner_assumed({"configurable": real_configurable}))]},
                as_node="chat",
            )
        finally:
            box["landed"].set()         # #147: a self hand-off's worker goes on from here, whatever happened
        return interim

    gate_degraded: list[str] = []
    LOCAL_FALLBACK_FIRED.set(bool(box.get("fallback")))     # the worker's flag, success or failure
    try:
        if isinstance(out, Exception):
            raise out
        result_messages, reply, gate_degraded, _ = out
    except Exception as e:
        # A rate/session-limit cap gets the honest in-voice line (the 2026-07-12
        # empty-glasses fix); anything else records the failure and re-raises.
        honest = _honest_reply_for_failure(e)
        # #147: words that were already streamed were heard. The record and the thread keep them, and an honest
        # failure line is SAID after them (down the same stream), never only written (review 12/13).
        already = spoken.spoken() if spoken is not None else ""
        # 12/24: what went through before the break is said, so "try again" never does it twice.
        ran = list((box.get("ran") or [])[box.get("began") or 0:])
        went = _one_loop_with_evidence("", _one_loop_receipts(ran))
        if (already or went) and honest is None:
            honest = ONE_LOOP_FAILURE_LINE      # 12/24: she stopped mid-answer and said nothing more
        if honest is not None:
            honest += went
        from aerys_v2.factory import refusal_in_chain

        said_all = honest
        if already and honest is not None:
            sink(honest if spoken.said[-1][-1:].isspace() else " " + honest)
            said_all = f"{already} {honest}"
            from aerys_v2.factory import reply_refused

            if not (refusal_in_chain(e) or reply_refused()):     # #340 r3: refused words never kept as hers
                honest = said_all
        _record_turn_failure(
            record_turn, config, text, started, e,
            reflex=reflex,
            classifier_intent="chat", tier=DEFAULT_TIER,
            base_degraded=["local_model_fallback"] if LOCAL_FALLBACK_FIRED.get() else None,
            emitted_reply=said_all if said_all is not None else (already or None),
        )
        if honest is None:
            from aerys_v2.factory import reply_refused

            if already and not reply_refused():     # #340 r3 review: a refused prefix is never written as hers
                graph.update_state(
                    {"configurable": real_configurable},
                    {"messages": [_human_turn(text, human_privacy, human_id,
                                               sealed_room=_sealed_room({"configurable": real_configurable}),
                                               owner_assumed=_owner_assumed({"configurable": real_configurable})),
                                  _action_reply(already, config)]},
                    as_node="chat",
                )
                _face(face_push, "speaking", already)      # she did speak: her face is not left on "working"
            raise
        # The user HEARS this line — so the thread must carry it too, exactly
        # like the background path's honest failures (cross-review finding 4:
        # a spoken reply the next turn's model can't see is a continuity hole).
        graph.update_state(
            {"configurable": real_configurable},
            {"messages": [_human_turn(text, human_privacy, human_id,
                                       sealed_room=_sealed_room({"configurable": real_configurable}),
                                       owner_assumed=_owner_assumed({"configurable": real_configurable})),
                          _action_reply(honest, config, ran)]},
            as_node="chat",
        )
        _face(face_push, "speaking", honest)
        return honest

    if ambient_turn and reply == QUIET_MARKER:
        # #330, the last layer (Chris 12/20): she judged the room's words were not for her. Nothing is spoken and
        # nothing lands in her thread (the action graph has no checkpointer, so not writing is all it takes). The
        # receipt row still lands, without the words: nothing kept that isn't for her (ambient.py).
        log.info("voice route decision | thread=%s she chose to stay quiet (ambient)", real_configurable.get("thread_id"))
        _note_outcome(thread_key, "dropped as background speech")
        _face(face_push, "idle")
        _fire_turn_record(
            record_turn, config, "", int((time.monotonic() - started) * 1000),
            # its scores only: the live record carries the router's ack, which can echo the words (review 12/20).
            reflex=_no_words(box.get("reflex")), classifier_intent="unaddressed", raw_reply="", emitted_reply="",
            extra_degraded=[AMBIENT_QUIET_MARKER, *gate_degraded],
        )
        return ""
    acted_quietly = ambient_turn and reply == QUIET_ACTED
    if acted_quietly:
        # #330: she went quiet after a tool ran. Nothing is said, but what she did lands in her thread and the record.
        log.info("voice route decision | thread=%s she acted, then stayed quiet (ambient)",
                 real_configurable.get("thread_id"))
        reply = QUIET_ACTED_REPLY
    reply = _quiet_music_reply(reply, result_messages)

    # The action graph has no checkpointer — the turn lands on the REAL thread
    # here, exactly one human + one assistant message (cross-review history
    # invariant: a banter turn must never produce a reply AND a follow-up).
    graph.update_state(
        {"configurable": real_configurable},
        {"messages": [_human_turn(text, human_privacy, human_id,
                                   sealed_room=_sealed_room({"configurable": real_configurable}),
                                   owner_assumed=_owner_assumed({"configurable": real_configurable})),
                      _action_reply(reply, config, result_messages)]},
        as_node="chat",
    )

    elapsed = time.monotonic() - started
    timed_out = elapsed > rails.wall_clock_s
    timeout_msg = (
        f"turn took {elapsed:.1f}s (budget {rails.wall_clock_s}s)"
        if timed_out else None
    )
    # Voice banter stays recorded as intent=chat (the router's honest verdict);
    # the graph it ran on is an implementation detail the audit needn't rename.
    if LOCAL_FALLBACK_FIRED.get():
        gate_degraded.append("local_model_fallback")
    _fire_turn_record(
        record_turn, config, text, int(elapsed * 1000),
        reflex=reflex,
        classifier_intent="chat",
        tier=DEFAULT_TIER,
        raw_reply=reply,
        emitted_reply=box.get("refused_said") or reply,      # #340 B: what was actually said, refused words too
        messages=result_messages,
        extra_degraded=(gate_degraded + (["wall_clock_exceeded"] if timed_out else [])) or None,
        error=timeout_msg,
    )
    if timed_out:
        # Late but REAL: the reply exists and is already in history, so return
        # it (the pipeline may still be listening) instead of raising into a
        # 500 — a raise here would leave the audit claiming an emitted reply
        # nobody heard and her face stuck on 'working' (cross-review finding 3).
        log.warning("voice banter turn exceeded wall clock: %s", timeout_msg)
    _reclassify_if_needed(
        graph, config, human_id, text, reply,
        content_privacy_classifier, human_privacy,
    )
    # Gap #48: the pipeline event that mirrors this reply onto an e-ink
    # display is capped at 500 bytes by upstream firmware — push the FULL
    # text through the uncapped display door (closure delays so it lands
    # after the capped write and wins the ink; non-display devices no-op).
    if display_push is not None and not acted_quietly:
        try:
            display_push(
                reply, real_configurable.get("identity", {}).get("device_id")
            )
        except Exception:
            log.warning("display push failed (spoken reply unaffected)",
                        exc_info=True)
    if acted_quietly:
        _face(face_push, "idle")
        return ""                   # #330: nothing is said; the thread and the record above keep what she did
    # The pipeline TTS speaks this return value; the pusher's estimate settles
    # her back to the reply's mood-idle when the words run out.
    _face(face_push, "speaking", reply)
    return reply
