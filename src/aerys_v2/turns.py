"""v2_turns audit row construction — the writer's pure, testable half.

n8n mapping: this is the record every workflow execution left behind in the n8n
Executions tab, done properly and durably. `db/migrations/001_turns_and_outbox.sql`
defines the table; `service.py` fires one row per completed ask() turn through the
recorder seam wired in `factory.turn_recorder_for`; the ONLY reader today is
`workers/extraction.py` (V2_TURNS_SQL). Everything here is pure — no DB, no network,
no OTel required — so the row shape is unit-tested with fakes exactly like the rest
of the codebase (tools, resolver, router).

Two fields are LOAD-BEARING for the capability-request loop
(docs/capability-request-loop-design.md §1) and must stay STRUCTURED, never prose:

  - tool_calls : list[{name, ok: bool, error_class: str|null}] — the self-iteration
    loop fingerprints structural gap signals on (tool_name, error_class). A prose
    string here defeats the whole downstream feature (cross-review M1).
  - degraded   : list[str] of markers (e.g. ["ha_unreachable"]) — the high-trust
    structural signal the model cannot fake.

Both are emitted as JSON strings here (ready for the `::jsonb` cast in the INSERT),
so the recorder factory stays a dumb `conn.execute(sql, row)`.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timedelta, timezone

from aerys_v2.state import VOICE_OWNER_ASSUMED_KEY, VOICE_OWNER_ASSUMED_MARKER, is_desk_surface, is_voice_turn

log = logging.getLogger(__name__)

ACTION_NO_TOOL_CORRECTION = (
    "You produced an answer without calling any tool. Either call the tool that "
    "performs the request, or — WHEN THE MESSAGE ACTUALLY ASKED YOU TO DO OR "
    "CHECK SOMETHING and you could not — state plainly that you did NOT perform "
    "any action. "
    "If no dedicated tool fits but search_web could ground the answer — prices, "
    "costs, availability, current facts — run search_web and answer with a "
    "clearly-labeled estimate instead of declining. "
    # The disclosure clause above is load-bearing (it is what stops her claiming
    # lights she never touched), but it was firing on messages that requested
    # nothing at all: "morning check — you good?" came back as "No tool call
    # needed here — that was just a status check, not a task with an action to
    # perform." That is the confession this correction's own last line forbids;
    # the prompt was telling her both to disclose and not to mention it, and she
    # resolved the contradiction by narrating. Naming the no-action branch
    # explicitly removes the conflict instead of leaving her to pick.
    "But if the message asked for NO action — a greeting, small talk, an "
    "opinion, thanks, a question about you — then there is nothing to disclose: "
    "simply answer it as yourself. Say NOTHING about tools, tool calls, checks, "
    "or what kind of request it was. 'No tool needed here' is exactly the kind "
    "of plumbing talk this correction forbids. "
    # 12/06: a photo plus "what do you think?" (and a video) went to the action path. She answered from
    # the photo, was bounced here, ran the image tool on the video, it failed, and she retracted a correct
    # answer he never saw ("I have to take back my last reply"). An attached image is already seen.
    "An image that LOADED with his message is already in front of you: looking at it "
    "needs no tool, and a tool failing on something else (a video, a link) never means "
    "you didn't see it. An image marked as not loaded you did not see: say so. Your "
    "earlier answer was NOT sent to him, so never take it back or refer to it: give your "
    "answer from what is actually in front of you. "
    "Never describe an action as done unless a tool call actually did it. This "
    "correction is internal plumbing: never mention it, the earlier answer, or "
    "any slip to the user — just act and confirm the result."
)

# The INSERT lives with the row builder so the columns and the dict keys can never
# drift apart. id + created_at are table-defaulted (GENERATED / DEFAULT now()).
# tool_calls / degraded ride in as JSON strings, cast to jsonb (same %s::jsonb
# convention as tools/home_control.py's outbox writes). person_id is cast to uuid;
# a None value passes as NULL::uuid, which is exactly the "cold caller" case.
# channel_id + display_name (migration 005) ride in alongside — the room's raw
# platform id and speaker label, powering the channel-recent room block. Both
# NULLABLE; a pre-005 database makes this INSERT fail, which the fail-open recorder
# swallows (an audit row lost, never a turn).
INSERT_TURN_SQL = """\
INSERT INTO v2_turns
  (thread_id, channel, channel_id, display_name, person_id, platform_identity,
   resolver_version, classifier_intent, tier, tier_override_source, guard_verdict,
   input_text, raw_reply, emitted_reply, tool_calls, degraded,
   error, latency_ms, trace_id, room_context, reflex, sealed_room, started_at, seen)
VALUES
  (%(thread_id)s, %(channel)s, %(channel_id)s, %(display_name)s, %(person_id)s::uuid,
   %(platform_identity)s, %(resolver_version)s, %(classifier_intent)s, %(tier)s,
   %(tier_override_source)s, %(guard_verdict)s, %(input_text)s, %(raw_reply)s,
   %(emitted_reply)s, %(tool_calls)s::jsonb, %(degraded)s::jsonb, %(error)s,
   %(latency_ms)s, %(trace_id)s, %(room_context)s, %(reflex)s::jsonb, %(sealed_room)s,
   %(started_at)s, %(seen)s::jsonb)
"""


#: Characters of surrounding room kept on one turn (migration 010, board #17).
#: This is what she READ at summon time, not a recording of the channel, so the
#: bound is per-turn and small: enough to make his reply make sense later, never
#: enough for one turn to carry a wall. A busy channel cannot grow this, because
#: the number of rows is set by how often HE speaks to her.
ROOM_CONTEXT_LIMIT = 4000


def _is_uuid(value: object) -> bool:
    """person_id must be a real UUID before it goes anywhere near `::uuid` SQL.

    Same rule as services.context._is_uuid: transports mint non-UUID identities
    ("cli-operator", "discord:12345") until the DB resolver maps them to a real
    persons.id. A resolved user_id IS the UUID; a cold one is a "platform:id"
    handle. This split is how the row separates person_id (UUID column) from
    platform_identity (the audit handle).
    """
    try:
        uuid.UUID(str(value))
        return True
    except (ValueError, AttributeError, TypeError):
        return False


# Channel taxonomy keyed off the checkpointer thread_id prefix — the one field
# every transport already sets. Order matters: 'voice' first because the voice
# thread ("voice:beta") is what arms ack-then-act in service.py. Longest/most
# specific prefixes before their shorter parents.
def derive_channel(thread_id: str) -> str:
    """thread_id -> the migration's channel enum ('discord_dm'|'guild'|'voice'|'cli'|...).

    Mirrors the thread_key builders in the transports (discord_gateway.thread_key,
    telegram_gateway.telegram_thread_key, http_api's 'voice:beta'/'http:default',
    cli's 'cli'). Unknown shapes degrade to the prefix before the first ':' rather
    than raising — channel is NOT NULL, so this must always return something.
    """
    tid = str(thread_id or "")
    lowered = tid.lower()
    if lowered.startswith("voice"):
        return "voice"
    if lowered.startswith("discord:dm"):
        return "discord_dm"
    if lowered.startswith("discord:guild"):
        return "guild"
    if lowered.startswith("telegram:dm"):
        return "telegram_dm"
    if lowered.startswith("telegram:group"):
        return "telegram_group"
    if lowered.startswith("telegram"):
        return "telegram"
    if lowered.startswith("cli"):
        return "cli"
    if lowered.startswith("http"):
        return "http"
    head = tid.split(":", 1)[0].strip()
    return head or "unknown"


#: The channel a turn typed in the window on the owner's desktop is recorded under. Before this it fell
#: through to the thread's prefix and was written as 'person', the same as his glasses and the panel, so the
#: turn record, the router's surface label and her look back could not tell the desk from them.
DESK_CHANNEL = "desk"


def surface_channel(identity: dict | None, thread_id: object) -> str:
    """The one place a turn's channel is decided: 'voice' for a voice turn (its explicit flag, or a legacy
    voice:* thread: state.is_voice_turn), 'desk' for the desk door's surface, then the resolved platform
    surface, then the thread's own prefix. Voice wins over the desk word (the desk is typed), so the turn
    record and the router's label can never disagree about what is voice."""
    identity = identity or {}
    if is_voice_turn(identity, thread_id):
        return "voice"
    if is_desk_surface(identity):
        return DESK_CHANNEL
    return channel_enum(identity.get("platform"), identity.get("channel_kind")) or derive_channel(str(thread_id or ""))


def channel_enum(platform: object, channel_kind: object) -> str:
    """The channel enum from the RESOLVED surface (identity.platform + channel_kind).

    Post person-keying, thread_id is 'person:{id}' for every discord/telegram surface,
    so derive_channel(thread_id) can no longer tell a DM from a guild — the surface
    now travels on identity instead. This maps it back to the SAME enum values
    derive_channel produces ('guild'|'discord_dm'|'telegram_group'|...). Returns ''
    when the surface is unknown (voice/cli/http never set these), signalling the
    caller to fall back to derive_channel(thread_id), whose thread_id still names
    those single-user surfaces directly.
    """
    p = str(platform or "").lower()
    k = str(channel_kind or "").lower()
    if p == "discord":
        return "discord_dm" if k == "dm" else "guild"
    if p == "telegram":
        return "telegram_dm" if k == "dm" else "telegram_group"
    return ""


# ── tool-call classification ────────────────────────────────────────────────
# The action-stack tools (tools/home_control.py, media.py, web_search.py) share
# ONE contract by design: they NEVER raise (an exception inside a ToolNode kills
# the whole action turn — the V1 failed-webhook-kills-execution outage). So a real
# infrastructure failure comes back as an honest STRING, not a ToolMessage with
# status='error'. That means status alone can't tell a good call from a failed one
# for these tools — we also match a small, curated set of failure sentinels these
# tools emit verbatim. Coupling note: these substrings track the tools' failure
# wording. It degrades SAFELY — a reworded failure under-reports (a missed gap),
# never over-reports, and the status=='error' path still catches any tool that
# genuinely raises. Refusals ("Refused: ... not on the allowlist") and empty
# results ("returned no results") are NOT failures: the tool did its job, so they
# stay ok=True and surface (if at all) via the complaint/reply-phrase detector.
_TOOL_FAILURE_SIGNALS: tuple[tuple[str, str], ...] = (
    # G3 (Codex review of 4243f47): a send that broke mid-way is an infrastructure failure for gaps mining, while
    # the receipt's uncertain flag keeps its delivery unknown (never "not sent").
    ("may have gone: the connection", "connection_broke_mid_send"),
    # 12/29 (the lifeboat's find): Discord or Telegram did answer, with a server error. Nothing broke on the way.
    ("may have gone: the upload", "upload_unconfirmed"),
    ("may have gone: the home machine", "home_unconfirmed"),
    ("failed — home assistant", "ha_write_failed"),  # home_control write POST failed
    ("failed — music assistant", "music_failed"),    # music: its own connection said no
    ("home assistant has no entity named", "no_entity"),  # home_control write can't-fulfil
    ("home assistant is unreachable", "unreachable"),     # home_control / search read
    ("saving the recipe failed", "recipe_not_saved"),     # save_recipe: the model or the cookbook
    ("couldn't reach the cookbook", "unreachable"),
    ("couldn't look:", "look_failed"),
    ("reading the cookbook failed with http", "http_error"),
    ("vision service is unreachable", "unreachable"),     # media analyze_image
    ("his desktop is unreachable", "unreachable"),        # show_card: the desktop's listener didn't answer
    ("summarization service is unreachable", "unreachable"),  # media youtube_summary
    ("search service is unreachable", "unreachable"),     # web_search
    ("web search failed", "search_failed"),
    ("failed with http", "http_error"),                   # media doc / youtube HTTP >=400
    ("couldn't fetch the document", "fetch_failed"),
    ("couldn't extract its text", "extract_failed"),
    ("came back malformed", "malformed_response"),
    ("returned a malformed response", "malformed_response"),
    ("i couldn't read the calendar", "calendar_read_failed"),   # calendar_edit: a read it needed before writing
)

#: The same, for the tools whose answers can begin with somebody else's words (a mail's subject, a caller's quote):
#: these must BEGIN the answer, so no such words can pass for a failure (12/24: the web, his mail, hers, the calendar,
#: videos and her messages broke without the gap log hearing of it). A refusal, a wrong argument or something that
#: isn't there is not a failure. tests/test_readthrough_1224_tools.py runs each tool's real words through here.
_TOOL_FAILURE_STARTS: tuple[tuple[str, str], ...] = (
    ("reading the page failed: the reading service is unreachable", "unreachable"),
    ("reading the page failed: the reading service returned", "page_read_failed"),
    ("couldn't read his email: google's mail service failed", "mail_failed"),
    ("email search failed:", "mail_failed"),
    ("email read failed:", "mail_failed"),
    ("not sent: the mail server is unreachable", "unreachable"),
    ("not sent: the house system", "phone_not_reached"),           # phone_directions
    ("may have gone: the house system", "phone_unconfirmed"),
    ("not sent: i couldn't check the recipient", "people_records_unreadable"),
    ("not drafted: token refresh", "mail_failed"),
    ("not drafted: google rejected", "mail_failed"),
    ("not drafted: draft creation", "mail_failed"),
    ("the calendar is unreachable right now", "calendar_read_failed"),
    ("couldn't get a transcript for video", "transcript_failed"),
    ("couldn't reach the forge", "unreachable"),
    ("not sent: couldn't reach the forge", "unreachable"),
    ("not sent: discord couldn't be reached", "unreachable"),
    ("not sent: the message record is unavailable", "message_record_failed"),
    ("not sent: i could not check the person or approval", "people_records_unreadable"),
    ("not sent: i can't check who that is right now", "people_records_unreadable"),
    ("not passed on: i could not confirm the desk took it", "relay_failed"),
    ("not saved: i couldn't reach my people records", "people_records_unreadable"),
    ("not done: your own spotify couldn't be read", "music_failed"),        # music: someone's own account
    ("not done: your own spotify isn't answering", "music_failed"),
    ("not done: chris's library couldn't be read", "music_failed"),
)

# When a tool genuinely RAISES (status=='error') the ToolNode-caught exception
# message is machine-set (not an attacker payload), so we can refine the coarse
# 'exception' class into a cause the capability loop can fingerprint distinctly
# (cross-review sharp-3 M: a timeout and an auth error must not merge). Order is
# most-specific-first; anything unmatched stays the honest 'exception'.
_EXCEPTION_CAUSE_SIGNALS: tuple[tuple[str, str], ...] = (
    ("timed out", "timeout"),
    ("timeout", "timeout"),
    ("connection refused", "unreachable"),
    ("connection reset", "unreachable"),
    ("unreachable", "unreachable"),
    ("name or service not known", "unreachable"),
    ("unauthorized", "auth_error"),
    ("forbidden", "auth_error"),
    ("401", "auth_error"),
    ("403", "auth_error"),
    ("jsondecode", "malformed_response"),
    ("expecting value", "malformed_response"),
)

# Turn-level degraded markers derived from the SAME tool contents — coarser than
# the per-tool error_class, and named per-subsystem so the capability loop can key
# on the marker directly (the migration's canonical example is ["ha_unreachable"]).
_DEGRADED_SIGNALS: tuple[tuple[str, str], ...] = (
    # A reachable-but-refusing HA (4xx write rejection) is a STRUCTURALLY different
    # gap from an unreachable HA — keep them as distinct markers so the capability
    # loop doesn't fingerprint a permissions/allowlist problem as a connectivity one
    # (cross-review sharp-3 L).
    ("failed — home assistant", "ha_write_failed"),
    ("home assistant is unreachable", "ha_unreachable"),
    ("vision service is unreachable", "vision_unreachable"),
    ("summarization service is unreachable", "summarizer_unreachable"),
    ("search service is unreachable", "search_unreachable"),
)


def _first_line(content: object) -> str:
    """The tools' honest failure strings are single-line and lead the content — a
    successful payload prepends nothing to them. Scanning ONLY the first line is the
    anti-forgery boundary (cross-review sharp-3 H): read_document success prefixes
    'Contents of <file>:\\n\\n<body>' and web_search success is '\\n'.join(results),
    so third-party/attacker text riding in those payloads lands on line 2+ and can
    never be substring-matched into a forged failure. Every real tool failure keeps
    its sentinel on line 1, so true-positive detection is unchanged. A reader's answer
    wrapped as outside text (G4) is read inside the wrapper: the tool's own line 1."""
    from aerys_v2.outside_guard import unwrap_outside

    return str(unwrap_outside(content)).split("\n", 1)[0].lower()


def classify_tool_result(content: str, status: object) -> str | None:
    """None when the call succeeded; an error_class string when it failed.

    status=='error' is LangChain's authoritative signal that ToolNode caught an
    exception (the tool raised) — highest trust; the exception message is machine-set
    so we refine it into a cause. Otherwise scan the FIRST LINE of the returned string
    for the never-raise tools' curated failure sentinels (see _first_line — a payload's
    echoed third-party text can't forge a failure). Anything else (a normal answer, a
    policy refusal, an empty result) is a success.
    """
    if status == "error":
        low = _first_line(content)
        for needle, error_class in _EXCEPTION_CAUSE_SIGNALS:
            if needle in low:
                return error_class
        return "exception"
    low = _first_line(content)
    for needle, error_class in _TOOL_FAILURE_SIGNALS:
        if needle in low:
            return error_class
    for start, error_class in _TOOL_FAILURE_STARTS:
        if low.lstrip().startswith(start):
            return error_class
    return None


def invalid_call_ids(messages: list) -> set:
    """Ids of tool calls the model only ever emitted MALFORMED (invalid_tool_calls).

    Nothing ran for them. create_agent (board #176) answers each with a synthetic
    "could not be executed" ToolMessage so the next model call is well-formed; that
    receipt is the loop's repair, not an execution, and must never count as one (the
    honesty gate and the audit row read tool messages as "a tool ran")."""
    valid, invalid = set(), set()
    for m in messages:
        for tc in (getattr(m, "tool_calls", None) or []):
            valid.add(tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None))
        for tc in (getattr(m, "invalid_tool_calls", None) or []):
            invalid.add(tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None))
    return (invalid - valid) - {None}


def is_repair_receipt(message, invalid_ids: set) -> bool:
    return getattr(message, "type", "") == "tool" and getattr(message, "tool_call_id", None) in invalid_ids


#: show_card's own answer when cards went up (tools/show_card.SHOWN / WAITING): "On his screen now (2 cards): ..."
_CARDS_UP = re.compile(r"^(On his screen now|Waiting on his office screen) \((\d+) cards?\)")


def _card_layout(args: dict) -> list[dict]:
    """Each card a show_card call asked for: its title (short), size and place, as she wrote them."""
    if not args:
        return []
    cards = args.get("spread") if isinstance(args.get("spread"), list) and args.get("spread") else [args]
    out = []
    for c in cards[:6]:
        if not isinstance(c, dict):
            continue
        out.append({"title": " ".join(str(c.get("title") or "").split())[:40],
                    "size": str(c.get("size") or "small")[:10], "place": str(c.get("place") or "auto")[:10]})
    return out


def extract_tool_calls(messages: list) -> list[dict]:
    """Structured per-tool record from an action subgraph's message list.

    One entry per ToolMessage (the executed call), in execution order:
    {name, ok: bool, error_class: str|null}. The name prefers the ToolMessage's
    own .name and falls back to the requesting AIMessage.tool_calls entry (mapped
    by tool_call_id) — belt-and-braces, since .name has been None across
    langchain-core versions. Duck-typed on `type`/attributes so fakes and every
    message class work without importing concrete langchain types.
    """
    id_to_name: dict[str, str] = {}
    id_to_args: dict[str, dict] = {}
    for m in messages:
        for tc in (getattr(m, "tool_calls", None) or []):
            tid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if tid and name:
                id_to_name[tid] = name
                args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)
                if isinstance(args, dict):
                    id_to_args[tid] = args

    calls: list[dict] = []
    repairs = invalid_call_ids(messages)
    for m in messages:
        if getattr(m, "type", "") != "tool" or is_repair_receipt(m, repairs):
            continue
        content = m.content if isinstance(getattr(m, "content", None), str) else str(getattr(m, "content", ""))
        name = (
            getattr(m, "name", None)
            or id_to_name.get(getattr(m, "tool_call_id", None))
        )
        if not name:
            # An unresolved tool name silently collapses distinct tools into one
            # (tool_error, unknown) fingerprint — make the blindness VISIBLE in logs
            # rather than letting the loop conflate subsystems (cross-review sharp-3 L).
            log.warning(
                "v2_turns: tool name unresolved (no .name, id=%r not in AIMessage map) "
                "— fingerprint collapses to 'unknown'",
                getattr(m, "tool_call_id", None),
            )
            name = "unknown"
        error_class = classify_tool_result(content, getattr(m, "status", None))
        call = {"name": name, "ok": error_class is None, "error_class": error_class}
        # G3 (Codex review of 10a3191): a send that broke mid-way may have arrived. Kept apart from the
        # infrastructure classification, so her reflection reads "may have gone", never "ok".
        if content.lstrip().startswith("MAY HAVE GONE:"):
            call["uncertain"] = True
        # 12/03: how many cards a show_card call put up, from its own answer (one call can carry a spread). Her
        # nightly reflection reads only these receipts; with the name alone it judged "both cards are up" invented.
        if name == "show_card" and error_class is None:
            got = _CARDS_UP.match(content)
            if got:
                call["cards"] = int(got.group(2))
                if got.group(1).startswith("Waiting"):
                    call["waiting"] = True
                # 12/03 (Chris: "it can also grade my reception of the cards and it would teach her to do it
                # differently next time"): what she put up, so her reflection sees the layout she chose
                layout = _card_layout(id_to_args.get(getattr(m, "tool_call_id", None)) or {})
                if layout:
                    call["layout"] = layout
        # G5: why a reach-out was let through (outside_guard writes it on the receipt); absent otherwise.
        basis = (getattr(m, "response_metadata", None) or {}).get("basis")
        if isinstance(basis, str) and basis:
            call["basis"] = basis
        calls.append(call)
    return calls


def unsure_how(call: dict) -> str:
    """Why a send's delivery is unknown, as every retelling of the turn says it: only a broken connection is one."""
    return ("the connection broke while sending" if call.get("error_class") == "connection_broke_mid_send"
            else "it was never confirmed")


def degraded_markers(messages: list, extra: list[str] | None = None) -> list[str]:
    """Turn-level degraded markers — subsystem markers mined from tool contents
    (e.g. 'ha_unreachable') PLUS any caller-supplied markers (deep-cap downgrade,
    wall-clock overrun, a failed background action). Deduped, insertion order
    preserved so the highest-signal marker leads.
    """
    ordered: list[str] = []

    def _add(marker: str) -> None:
        if marker and marker not in ordered:
            ordered.append(marker)

    for marker in (extra or []):
        _add(marker)
    for m in messages:
        if getattr(m, "type", "") != "tool":
            continue
        low = _first_line(getattr(m, "content", ""))  # same anti-forgery boundary
        for needle, marker in _DEGRADED_SIGNALS:
            if needle in low:
                _add(marker)
    return ordered


def _clip_room(room: str | None) -> str | None:
    """Bound the room kept on a turn, keeping the NEWEST lines.

    The lines immediately before his message are the ones that make it make sense;
    the top of the window is the least useful part to keep. Returns None for nothing,
    so the column distinguishes "no room" from "an empty room".
    """
    text = (room or "").strip()
    if not text:
        return None
    if len(text) <= ROOM_CONTEXT_LIMIT:
        return text
    cut = text[-ROOM_CONTEXT_LIMIT:]
    # Cut on a LINE boundary, not mid-word. A character cut leaves the first line a
    # fragment — "...rly worth a look" — which reads on the stick as though someone
    # said that, and half a sentence attributed to a real person is worse than one
    # line fewer (adversarial review, 2026-09-14).
    newline = cut.find("\n")
    return (cut[newline + 1:] if newline != -1 else cut).lstrip() or None


#: #291 (owner 12/08 13:15, "this is okay"): what she saw on a turn, kept 14 days for her nightly reflection, then
#: cleared (sleep.forget_seen): each tool's answer, trimmed, and the ids of the memories she was shown.
SEEN_RESULT_MAX = 600
#: What a search's opened pages said (#347), kept beside its results: without it she would call those details unbacked.
SEEN_PAGES_MAX = 2400
SEEN_KEEP_DAYS = 14
#: Tools whose answers hold stored memories (Codex #291 r1 #1): their words are never kept, so a memory forgotten later
#: stays forgotten. search_memory's rows join the recalled ids instead (re-read by id at night); the others keep their
#: receipt only.
MEMORY_TEXT_TOOLS = frozenset({"search_memory", "promises", "remember"})


def _outside_readers() -> frozenset:
    """Readers whose answers are words from outside her (outside_guard.READERS) plus the readers of quoted files
    (Codex #291 r4 #2: her vault and skill-shelf readers). For her reflection only: approval policy (READERS,
    HOLDING_READERS) is untouched, so nothing here holds her for a tap."""
    from aerys_v2.outside_guard import READERS

    return READERS | QUOTED_FILE_READERS


def _unwrapped(content: str) -> str:
    from aerys_v2.outside_guard import unwrap_outside

    return unwrap_outside(content)


#: Tools that return a file's own words (Codex #291 r4 #2), fenced in her reflection like outside text.
QUOTED_FILE_READERS = frozenset({"search_vault", "read_vault_note", "read_file"})


def _words_of(content) -> str:
    """A tool result's words. A picture that came with them is named, never copied: its first three hundred signs went into the
    record as if they were words (found 12/31)."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    out = []
    for b in content:
        if isinstance(b, str):
            out.append(b)
        elif isinstance(b, dict):
            out.append(str(b.get("text") or "") if b.get("type") == "text" else f"[{b.get('type') or 'something'}]")
    return "\n".join(x for x in out if x)


def seen_record(messages: list, recalled: list | None) -> dict | None:
    """{"tools": [{"name", "said"}], "recalled": [memory ids]} for this turn, or None when there was nothing."""
    id_to_name = {}
    for m in messages:
        for tc in (getattr(m, "tool_calls", None) or []):
            tid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if tid and name:
                id_to_name[tid] = name
    repairs = invalid_call_ids(messages)
    tools = []
    for m in messages:
        if getattr(m, "type", "") != "tool" or is_repair_receipt(m, repairs):
            continue
        content = _words_of(getattr(m, "content", ""))
        content = _unwrapped(content)        # Codex #291 r4 #1: the live fence comes off; the reflection fences again
        name = getattr(m, "name", None) or id_to_name.get(getattr(m, "tool_call_id", None)) or "unknown"
        if name in MEMORY_TEXT_TOOLS:
            tools.append({"name": name, "said": None, "memory": True})
            continue
        said = " ".join(content.split())
        kept = {"name": name, "said": said[:SEEN_RESULT_MAX] + ("…" if len(said) > SEEN_RESULT_MAX else "")}
        if name == "search_web":
            from aerys_v2.tools.web_search import PAGES_SAY

            head, mark, pages = said.partition(PAGES_SAY)
            if mark:
                kept["said"] = (head.strip()[:SEEN_RESULT_MAX] + " … " + mark + " " + pages.strip()[:SEEN_PAGES_MAX]
                                + ("…" if len(pages.strip()) > SEEN_PAGES_MAX else ""))
        if name in _outside_readers():
            kept["outside"] = True       # labeled as outside text when her reflection reads it (side note 12/08 16:14)
        tools.append(kept)
    ids = [str(i) for i in (recalled or []) if i]
    if not tools and not ids:
        return None
    return {"tools": tools, "recalled": ids}


def build_turn_row(
    *,
    thread_id: str,
    identity: dict | None,
    input_text: str,
    latency_ms: int | None,
    classifier_intent: str | None = None,
    tier: str | None = None,
    tier_override_source: str | None = None,
    guard_verdict: str | None = None,
    raw_reply: str | None = None,
    emitted_reply: str | None = None,
    messages: list | None = None,
    extra_degraded: list[str] | None = None,
    error: str | None = None,
    trace_id: str | None = None,
    resolver_version: str | None = None,
    room_context: str | None = None,
    reflex: dict | None = None,
    recalled: list | None = None,
    keep_seen: bool = True,
) -> dict:
    """Assemble the parameter dict for INSERT_TURN_SQL — the whole row, one place.

    person_id vs platform_identity: identity['user_id'] is EITHER a resolved
    persons.id (a UUID) OR a cold "platform:id" handle. A UUID lands in person_id
    (the column extraction/the capability loop filter on); anything else lands in
    platform_identity as the audit handle, with person_id NULL. That keeps the
    UUID-typed column clean while still recording who the cold caller was.
    """
    messages = messages or []
    identity = identity or {}
    if identity.get(VOICE_OWNER_ASSUMED_KEY):
        # D2: the extractor reads this marker and leaves the turn out of his memory.
        extra_degraded = [*(extra_degraded or []), VOICE_OWNER_ASSUMED_MARKER]
    if identity.get("house_unplaced"):
        # #343 (house_room.HOUSE_UNPLACED_KEY, set only with VOICE_HOUSE_ROOM on): voice ID placed this line as nobody,
        # so the house room labels it "unknown voice" whoever answered it.
        extra_degraded = [*(extra_degraded or []), "voice_unplaced"]
    if identity.get("house_place") == "shared":
        # #343: answered in a shared posture. Only these lines are read back into a shared place (house_room.py): one said
        # while the place was private never reaches a room that is shared now, even at the same satellite minutes later.
        extra_degraded = [*(extra_degraded or []), "house_shared"]
    user_id = str(identity.get("user_id") or "").strip()
    is_uuid = _is_uuid(user_id)
    person_id = user_id if is_uuid else None
    platform_identity = None if (is_uuid or not user_id) else user_id

    # channel: a voice turn is 'voice' by its explicit flag first — person-keying folds
    # voice into the owner's 'person:{id}' thread, so derive_channel(thread_id) would
    # otherwise mislabel it 'person'. Otherwise prefer the RESOLVED surface on identity
    # (person-keyed thread_id no longer encodes it); fall back to the thread_id prefix
    # for the single-user surfaces (voice:beta/cli/http) that never set platform/kind.
    # A turn typed at his desk is 'desk' (surface_channel), not the 'person' its thread prefix would give.
    channel = surface_channel(identity, thread_id)

    return {
        "thread_id": str(thread_id or ""),
        "channel": channel,
        # migration 005: the room's raw id + speaker label (NULL for single-user
        # surfaces that carry no channel_id / for a nameless cold caller).
        # Voice turns have no chat channel — their device_id lands here
        # instead (#45c), so "the satellite he was just talking to" is
        # recoverable for surface-continuity reach-outs.
        "channel_id": (
            str(identity.get("channel_id") or "").strip()
            or str(identity.get("device_id") or "").strip()
            or None
        ),
        "display_name": (str(identity.get("display_name") or "").strip() or None),
        "person_id": person_id,
        "platform_identity": platform_identity,
        "resolver_version": resolver_version,
        "classifier_intent": classifier_intent,
        "tier": tier,
        "tier_override_source": tier_override_source,
        "guard_verdict": guard_verdict,
        "input_text": input_text,
        "raw_reply": raw_reply,
        "emitted_reply": emitted_reply,
        # STRUCTURED, never prose — see module docstring / capability-loop design.
        "tool_calls": json.dumps(extract_tool_calls(messages)),
        "degraded": json.dumps(degraded_markers(messages, extra_degraded)),
        "error": error,
        "latency_ms": latency_ms,
        # migration 010 (board #17): the room she was standing in when she answered
        # THIS turn — other people's lines, as she read them live at summon time.
        # NULL on every private surface and whenever there was nothing to read, so
        # an absent room is absent rather than empty. Bounded; oldest goes first,
        # because the lines nearest his message are the ones that explain it.
        "room_context": _clip_room(room_context),
        "reflex": json.dumps(reflex) if reflex is not None else None,
        # The SEALED room this was said in (migration 012), else NULL. Extraction
        # reads it so a sealed room's memories land private.
        "sealed_room": (str(identity.get("sealed_room") or "").strip() or None),
        # When the turn STARTED (migration 017). The row is built the moment the turn
        # ends, but created_at is when the write lands, which can trail it (the audit
        # thread joins the reflex shadow first). "Did he talk to her after X?" (the
        # nap hold, the spoken-word follow-through) needs the start, not the landing.
        "started_at": (datetime.now(timezone.utc) - timedelta(milliseconds=latency_ms)
                       if latency_ms is not None else None),
        "trace_id": trace_id,
        "seen": (lambda s: json.dumps(s) if s else None)(seen_record(messages, recalled)) if keep_seen else None,
    }


# ── trace_id capture ────────────────────────────────────────────────────────
# Degrade-safe, exactly like service._TRACER: reading the current span is a
# passenger, never the driver. If OTel isn't installed or no span is active,
# trace_id is simply NULL and the row still writes.
try:  # pragma: no cover - import guard
    from opentelemetry import trace as _otel_trace
except Exception:  # pragma: no cover
    _otel_trace = None  # type: ignore[assignment]


def current_trace_id() -> str | None:
    """The active Phoenix/OTel trace id as 32 lowercase hex (schema note: trace_id
    joins to Phoenix once tracing lands, 01-05). None when tracing is off or no
    span is current — this must NEVER raise into the turn."""
    if _otel_trace is None:
        return None
    try:
        ctx = _otel_trace.get_current_span().get_span_context()
        if ctx is None or not ctx.is_valid:
            return None
        return format(ctx.trace_id, "032x")
    except Exception:  # pragma: no cover - defensive
        return None
