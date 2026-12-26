"""When each line in her thread was said (ticket T-6, 2026-11-11).

The owner said on Monday "i have a doctor's appointment in fairview tomorrow"; on Wednesday, by voice,
she read that line back out of the thread and told him the appointment was tomorrow. The thread's
messages carried no time, so "tomorrow" was read against today. Her long-term memories already carry
their dates (services/memory.py); conversation history did not.

The write half: every human line gets SAID_AT_KEY (UTC, ISO) in additional_kwargs as it's checkpointed.
The read half, with_said_dates: what a model is SHOWN of earlier days carries "[said Mon Nov 9, 2:39 PM]"
in front of the human line (Eastern time). Lines from earlier today stay as they are (the time line in
her prompt already says what today is), and the current turn is never labelled. A line from before
stamping existed that uses a relative day word ("tomorrow", "tonight") says its date wasn't recorded,
so she asks instead of guessing. Her own replies are never labelled: she copies patterns she sees in
her own lines (see factory._untag_own_replies); the prompt says a reply right after a dated line was said
then too. The checkpoint keeps the literal record; this is only what she is shown.

A line she started herself (a welcome, a brief, a heads-up) also says what it was built from, on the day itself too: she wrote it
with those facts in front of her, and only the line stays (12/26: she took back a true one because she saw nothing behind it).
"""
from __future__ import annotations

import contextvars
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from aerys_v2.services.reach_basis import REACH_BASIS

SAID_AT_KEY = "said_at"
EASTERN = ZoneInfo("America/New_York")
UNRECORDED = "[said earlier; its date wasn't recorded]"
#: Words that only mean something against the day they were said.
RELATIVE = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|this (morning|afternoon|evening|week|weekend)|"
    r"next (week|weekend|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"last night|later today|in (a|an|two|three|\d+) (hour|hours|day|days))\b",
    re.IGNORECASE,
)


#: When this turn's words were said: set as the turn begins, so a line written (or re-tagged) later keeps its own time.
#: 12/24: "the dentist tomorrow" said at 23:59 and re-tagged after midnight counted as said the next day.
TURN_SAID_AT: contextvars.ContextVar[str | None] = contextvars.ContextVar("aerys_turn_said_at", default=None)


#: Set by a door that hands her a message late (discord_gateway.catch_up): when it was written, for the turn about to begin.
_WRITTEN_AT: contextvars.ContextVar[str | None] = contextvars.ContextVar("aerys_written_at", default=None)


def said_then(at: str | None, fn, *args):
    """Run FN(*ARGS) as a turn whose words were written at AT (None: now)."""
    token = _WRITTEN_AT.set(at)
    try:
        return fn(*args)
    finally:
        _WRITTEN_AT.reset(token)


def turn_begins() -> None:
    TURN_SAID_AT.set(_WRITTEN_AT.get() or said_at_now())


def said_at_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def said_at_of(message: object) -> datetime | None:
    raw = (getattr(message, "additional_kwargs", None) or {}).get(SAID_AT_KEY)
    if not raw:
        return None
    try:
        when = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def said_label(when: datetime) -> str:
    """"[said Mon Nov 9, 2:39 PM]" in Eastern time (portable format: no %-d / %-I)."""
    et = when.astimezone(EASTERN)
    hour12 = et.strftime("%I").lstrip("0") or "12"
    return f"[said {et:%a %b} {et.day}, {hour12}:{et:%M} {et:%p}]"


#: The label with_said_dates puts on a line of hers. She copies what she sees in her own lines, so a reply that opens with one
#: loses it wherever it is read, spoken or shown again.
_HER_LABEL = re.compile(r"\A((?:\s*\[[a-z][a-z ]{1,24}\])*)\s*(?:\[you told them this on your own[^\]]*\]\s*)+")


def without_her_label(text: str) -> str:
    """TEXT without the label it opens with (a voice tag in front of it stays)."""
    return _HER_LABEL.sub(lambda m: f"{m[1].strip()} " if m[1].strip() else "", text) if text and "[you told them this" in text else text


def with_said_dates(messages: list, now: datetime | None = None) -> list:
    """Copies of earlier days' human lines with when they were said in front; everything else as is."""
    today = (now or datetime.now(timezone.utc)).astimezone(EASTERN).date()
    last_human = max((i for i, m in enumerate(messages) if getattr(m, "type", "") == "human"), default=-1)
    shown = []
    from aerys_v2.services.content_privacy import she_started_it

    for i, m in enumerate(messages):
        content = getattr(m, "content", None)
        if getattr(m, "type", "") == "ai" and isinstance(content, str) and she_started_it(m):
            # A brief or a check-in is no reply, so "tomorrow" in it had no day at all (12/24). Only these lines: her
            # replies stay bare (she copies what she sees in her own lines).
            if (m.additional_kwargs or {}).get("delivery_notice"):
                shown.append(m)            # not her words: it carries a label of its own (kael_line.DELIVERY_LABEL)
                continue
            when, built = said_at_of(m), REACH_BASIS.get(str((m.additional_kwargs or {}).get("reach_source") or ""))
            told = [f", {said_label(when)[6:-1]}"] if when is not None and (
                built or when.astimezone(EASTERN).date() != today) else []
            if built:
                told.append(f"; you wrote it from {built}")
            if told:
                m = m.model_copy(update={"content": f"[you told them this on your own{''.join(told)}]\n{content}"})
            shown.append(m)
            continue
        if getattr(m, "type", "") == "ai" and isinstance(content, str) and (bare := without_her_label(content)) != content:
            shown.append(m.model_copy(update={"content": bare}))       # a reply that copied a label is no example to copy again
            continue
        if getattr(m, "type", "") != "human" or i == last_human or not isinstance(content, str):
            shown.append(m)
            continue
        when = said_at_of(m)
        if when is not None:
            label = said_label(when) if when.astimezone(EASTERN).date() != today else ""
        else:
            label = UNRECORDED if RELATIVE.search(content) else ""
        shown.append(m.model_copy(update={"content": f"{label} {content}"}) if label else m)
    return shown
