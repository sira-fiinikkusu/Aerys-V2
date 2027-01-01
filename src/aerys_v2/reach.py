"""The reach-out desk: every message she starts herself goes through here (board #176, Stage 2).

The owner's rulings, 2026-11-08:
  D4 "3 a day plus briefs as a starting point but this can be adaptive, i'd like for an
     option for me to say chill out or annoy me more (not exactly in those words)."
  D6 "where-ever she detects my pressence (via our new home pressence + bluetooth
     awareness of my phone)"
  D7 "can we not use rigid emoji reactions for this? ... this should be natural language"
  D15 + the meeting rule: nothing spoken over a work meeting; it waits until 10 minutes
     after; quiet hours 21:00-09:00 make it quiet text.

So one desk, with its checks in code, in this order (decide() below):
  1. no repeats (a dedupe key already sent in the last day is dropped);
  2. safety warnings always go;
  3. topics he muted are dropped (an answer he asked for never is);
  4. the night: an answer he asked for, or anything timely, goes as quiet text; the rest
     waits for the morning;
  5. his meetings: everything goes as quiet text, never spoken (D66, 11/18); only her brief
     waits for the window (a nap keeps the older rule: timely and owed go quiet, the rest waits);
  6. the daily budget (his, in v2_reach_prefs): over it, routine things are dropped and
     timely ones still go.
Then delivery, where he is: the room the house places him in (his phone's Bluetooth plus
the room sensors: the settled room), if that room has a speaker; otherwise his last
surface (a voice device he spoke on minutes ago, Telegram, or a Discord DM). The headline
is what may be spoken; detail only ever goes as text. A spoken message he doesn't answer
within a few minutes gets a text copy. Never over a satellite that's mid-conversation.

The record (v2_reachouts, migration 016) holds every decision with its reason, so "why
did she go quiet?" has an answer. Everything she queues is delivered by the watcher when
its window opens; an answer he asked for is never dropped, only delayed (unless she told him it
herself while it waited, #341).

A brief (migration 018) is the one thing the desk treats differently: her morning brief
(brief.py) only exists once he's up and in the room it's for, so the night doesn't hold it and
it isn't counted against the budget (D4 "plus briefs"). It's pinned to that room: it waits for
him there and is never spoken anywhere else. It carries the routine items held overnight: they're
reserved for it before she composes (so they can't also go out on their own meanwhile) and
marked 'folded' in the same write that records the brief as sent; if it never goes, they go on
their own at its cutoff. With a brief armed, the night holds them until that cutoff, not 9.
Its text part (the carried items in full) is retried until it lands, like any detail.

D74 (the owner, 11/19, after a graded week on board #177): with his phone's sleep sensors armed
(wake.py), the night's quiet hours end when he's UP (out of the bedroom after waking), with 09:00
as the fallback when the phone gives nothing. Once he's AWAKE but not yet up, what she held
overnight reaches him as one quiet text (release_overnight), and anything new goes as quiet text
too; nothing is spoken until he's up. When the phone says he's asleep outside quiet hours (a nap,
or sleeping in past them), she holds the way a nap he named does.

Two more knobs (migration 019): a text_only message is never spoken, wherever he is (email:
today he gets a DM per mail, and the desk adds its rules without moving mail into the
speakers); and a safety warning inside quiet hours goes as a text that DOES buzz rather than
out loud, unless the owner turns safety_voice_at_night on (it breaks through either way; by
day it's spoken where he is).

What she says is the private part: never logged (logs carry ids, sources and statuses).
"""

from __future__ import annotations

import re

import logging
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, time, timedelta, timezone
from typing import Callable, Iterable, Protocol
from zoneinfo import ZoneInfo

from aerys_v2.ticker import tick_forever

log = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")
URGENCIES = ("routine", "timely", "safety")
BUDGET_MIN, BUDGET_MAX = 0, 8          # 8 and 4 are the table's own CHECKs (migrations 016, 020), not his words
CHECKINS_MIN, CHECKINS_MAX = 0, 4      # unasked check-ins a day he's said he wants (followups.py)
#: A topic he can mute that covers others: "stop checking up on me" mutes every unasked check-in.
MUTE_COVERS = {"follow-ups": ("appointments", "to-dos")}
DEDUPE_WINDOW = timedelta(hours=24)
BUSY_RETRY = timedelta(minutes=1)
FAIL_BACKOFF = (timedelta(minutes=1), timedelta(minutes=2), timedelta(minutes=5),
                timedelta(minutes=10), timedelta(minutes=30))
FOLLOW_THROUGH_FOR = timedelta(hours=1)
CHECK_IN_SOURCE = "check-in"           # her unasked check-ins (followups.py)
LATE_MORNING_H = 12                    # one the night holds lives at least until then
NAP_RECHECK = timedelta(minutes=2)     # a nap-held message is looked at again this often
NAP_GRACE = timedelta(seconds=10)      # clock skew only: replies are judged by when his turn STARTED
NAP_DEFAULT = timedelta(hours=1)
COMPANY_DEFAULT = timedelta(hours=6)  # "people are over" ends on its own if he forgets to say they left
ROOM_WAIT = timedelta(minutes=1)      # a message pinned to a room he isn't in is looked at again this often
DETAIL_FOR = timedelta(days=3)        # a spoken message whose detail never went keeps trying this long
TICK_S = 30
MISSED_PREFIX = "In case you missed what I said:"
OVERNIGHT_SOURCE = "overnight"        # D74: what the night held, in one quiet text when he wakes
CARRIED = "carried by"                # a reservation's reason prefix: a carrier holds this row
OVERNIGHT_CARRIED = "carried by the overnight note"
# D88 (the owner, 11/22 10:31, "yes this looks good"): a morning brief still waiting when he gets home is
# taken over by the welcome-home hello, so he's greeted once. What the brief held is freed for the hello
# (its hold is kept: nothing goes on its own early), with a reason that is NOT a carrier's.
TAKEN_OVER = "taken over by the welcome-home hello"
FREED_FOR_CARRIER = "free for a carrier: the brief it waited in was taken over"


@dataclass
class ReachEvent:
    source: str                       # who raised it: kael_note, ticket, ticket_notice, ...
    topic: str                        # what it's about: kael, weather, email, ... (mutable by him)
    headline: str                     # what may be spoken aloud
    detail: str = ""                  # text only, never spoken
    urgency: str = "routine"          # routine | timely | safety
    owed: bool = False                # an answer he asked for: never dropped, never budgeted
    dedupe_key: str | None = None
    expires_at: datetime | None = None
    room: str | None = None           # spoken only in this room; it waits for him there
    brief: bool = False               # a brief: outside the budget; the night doesn't hold it
    folds: tuple = ()                 # ids of held items it carries (marked 'folded' when it goes)
    text_only: bool = False           # never spoken, wherever he is (email)
    text_to: str | None = None        # a text_only message's surface (discord | telegram); None = the desk's default
    basis: str = ""                   # #291: the facts it was built from, for her nightly reflection (kept 14 days)


#: True for a speaker that refused, and for a watch or phone with nothing there to say it, spoken or typed (#361).
UNHEARD_LEAD = "I couldn't say my answer where you asked me. Here it is:"
UNHEARD_ON_PENDANT = "You asked me on the pendant, and I couldn't reach it any more when I had your answer. Here it is:"


def unheard_for(settings, desk, *, tell_member=None, clock=None, lead: str = UNHEARD_LEAD):
    """(identity, words) -> True when a spoken answer nobody could hear went as text to the person who asked (12/24).
    Him: queued on his desk, owed, text only (its own tick delivers it). A household member: their own DM. A voice that
    was only his by default, or nobody she knows: False, for a private answer must not reach the wrong person."""
    import uuid

    from aerys_v2.state import PENDANT_DEVICE, VOICE_OWNER_ASSUMED_KEY

    owner = str(getattr(settings, "owner_person_id", "") or "")
    clock = clock or (lambda: datetime.now(timezone.utc))

    def bring(identity: dict, words: str) -> bool:
        person = str((identity or {}).get("user_id") or "")
        from aerys_v2.service import strip_emotion_tags

        words = strip_emotion_tags(words or "")          # written, so without the tags her voice reads (1/1)
        if not person or not words.strip() or identity.get(VOICE_OWNER_ASSUMED_KEY):
            return False
        said = UNHEARD_ON_PENDANT if identity.get("device_id") == PENDANT_DEVICE else lead
        if person == owner and desk is not None:
            now = clock()
            desk.store.add_new(ReachEvent(source="answer", topic="answers", headline=said, detail=words, urgency="timely",
                                          owed=True, text_only=True, dedupe_key=f"unheard:{uuid.uuid4().hex}"),
                               now, status="queued", reason="it couldn't be said there", not_before=now)
            return True
        if person != owner and tell_member is not None:
            tell_member(person, f"{said}\n\n{words}", False)
            return True
        return False

    return bring


def basis_of(text_of, facts) -> str:
    """#291: the facts a message was built from, as text, for her nightly reflection; "" if that fails (it must never
    cost the message)."""
    try:
        return str(text_of(facts) or "")
    except Exception:  # noqa: BLE001
        log.warning("reach: the facts behind a message couldn't be kept", exc_info=True)
        return ""


#: T-7 (the owner, 11/11): "she can say 'Kael got back to you on that; the full answer is on Discord.' outloud
#: but that line shouldnt be echoed in discord". A spoken line that only points at the text is said aloud and
#: left out of the text it points to. kael_line builds them with pointer_line(); text_copy() knows them.
_POINTER_TAIL = re.compile(r"; the (?:full answer is|details are) on (?:Discord|Telegram)\.$")


def pointer_line(lead: str, what: str, where: str) -> str:
    """A spoken line that only points at the text copy: "<lead>; <what> on <where>."."""
    return f"{lead}; {what} on {where}."


def text_copy(headline: str, detail: str) -> str:
    """What goes as text for a reach-out: the headline and the detail, except a pointer headline, which the
    text it points to never repeats."""
    if detail and _POINTER_TAIL.search(headline or ""):
        return detail
    return (headline or "") + (f"\n\n{detail}" if detail else "")


def told_quietly(rows: Iterable, replied_since: Callable[[datetime], bool] | None = None) -> list:
    """What went as quiet text that a spoken brief may mention (somebody outside at night too: written without a sound while he slept,
    so the morning is when he hears of it): never a text_only message (email
    stays out of the room), except her overnight note (D74), which only says how many came in; and never
    an answer she had already told him herself (#341); and never a question of hers he has written back since (12/23,
    her own note to Kael: the brief said she'd asked him something he had answered two hours before)."""
    def settled(r) -> bool:
        if replied_since is None or "?" not in str(r.headline or "") or r.delivered_at is None:
            return False
        try:
            return replied_since(r.delivered_at) is True
        except Exception:
            log.warning("reach: couldn't tell whether he had answered; the brief may mention it", exc_info=True)
            return False

    return [r for r in rows if (not r.text_only or r.source == OVERNIGHT_SOURCE)
            and getattr(r, "reason", "") != TOLD_IN_PART and not settled(r)]


def stamped(row) -> str:
    """A held note as she (and he) reads it: when it happened, then what it said (D56: a note is how things
    stood then)."""
    at = getattr(row, "created_at", None)
    when = f"({at.astimezone(EASTERN).strftime('%-I:%M %p')}) " if isinstance(at, datetime) else ""
    return when + str(row.headline)


#: What she says about a moment ("the sunroom is at 88", "a Tornado Warning is out for here"): when it could only go hours
#: later, it says when it was so (review 12/24; nothing is given up any more, so it can come after a long outage).
OF_ITS_MOMENT = frozenset({"room_climate", "storm_watch", "finding", "glance"})
OLD_AFTER = timedelta(hours=2)
#: Of this very minute: said aloud where he is, or, when that can't be (the night, a meeting, people over, no speaker where he
#: is, he's out), written to him at once and without a sound; never later, never a second time. The sound is his phone's own
#: notification with the picture, from Home Assistant. (Owner 1/1: "at night time she could inform me via discord perhaps?":
#: written, it is in their conversation, and "tell them to wait" makes sense to her. Until then it was aloud or not at all.)
THIS_MINUTE = frozenset({"outside"})


def said_since(row, now: datetime) -> str:
    at = getattr(row, "created_at", None)
    if getattr(row, "source", "") not in OF_ITS_MOMENT or not isinstance(at, datetime) or now - at < OLD_AFTER:
        return ""
    then, today = at.astimezone(EASTERN), now.astimezone(EASTERN).date()
    day = "" if then.date() == today else "yesterday, " if then.date() == today - timedelta(days=1) else f"{then:%A}, "
    return f"From {day}{then.strftime('%-I:%M %p')}: "


def overnight_lines(held: list) -> str:
    """Her overnight note's text part: each held item with its time (12/24: last night's "the sunroom is at 88" read as
    now), its detail under it (written, never said)."""
    return "\n".join(f"- {stamped(r)}" + (f"\n  {r.detail}" if r.detail else "") for r in held)


def overnight_headline(n: int) -> str:
    return "While you slept, one thing came in:" if n == 1 else f"While you slept, {n} things came in:"


@dataclass
class Reach:
    """One row of the record."""

    id: int
    source: str
    topic: str
    urgency: str
    owed: bool
    headline: str
    detail: str = ""
    dedupe_key: str | None = None
    status: str = "queued"
    not_before: datetime | None = None
    expires_at: datetime | None = None
    reason: str = ""
    surface: str | None = None
    silent: bool = False
    spoken_at: datetime | None = None
    dm_at: datetime | None = None
    delivered_at: datetime | None = None
    acked_at: datetime | None = None
    attempts: int = 0
    created_at: datetime | None = None
    room: str | None = None
    brief: bool = False
    folds: tuple = ()
    text_only: bool = False
    text_to: str | None = None

    def event(self) -> ReachEvent:
        return ReachEvent(source=self.source, topic=self.topic, headline=self.headline, detail=self.detail,
                          urgency=self.urgency, owed=self.owed, dedupe_key=self.dedupe_key,
                          expires_at=self.expires_at, room=self.room, brief=self.brief, folds=tuple(self.folds),
                          text_only=self.text_only, text_to=self.text_to)


@dataclass
class Prefs:
    budget: int = 5
    muted: list = field(default_factory=list)
    hold_since: datetime | None = None   # a nap: he said so at hold_since...
    hold_until: datetime | None = None   # ...and it lasts until he talks to her again, or this
    checkins: int = 2                    # unasked check-ins a day (migration 020)
    company_until: datetime | None = None  # people are over: nothing said aloud until then (020)


@dataclass
class Decision:
    action: str                       # send | queue | drop
    reason: str = ""
    not_before: datetime | None = None
    silent: bool = False
    voice: str = "ok"                 # ok | reroute (text instead) | notify (a quiet HA notification) | wait
    breaks_through: bool = False      # safety: may speak at night or over a meeting (D4)
    anywhere: bool = False            # D66: in a meeting it goes as text now, even if pinned to a room he isn't in


_bad_mute_entries: set[str] = set()


def mute_entry(entry: str) -> tuple[str, datetime | None] | None:
    """Decode a plain mute or an aware timed quiet; bad records are inert."""
    raw = str(entry).strip()
    if "@" not in raw:
        return (raw.lower(), None) if raw else None
    topic, end = raw.split("@", 1)
    try:
        until = datetime.fromisoformat(end)
        if not topic.strip() or until.tzinfo is None:
            raise ValueError("quiet requires a topic and timezone")
        return topic.strip().lower(), until.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        if raw not in _bad_mute_entries:
            _bad_mute_entries.add(raw)
            log.warning("Ignoring malformed timed reach mute")
        return None


def active_mute_entries(prefs: "Prefs", now: datetime) -> list:
    """Keep active records for storage, without expanding umbrella topics."""
    return [entry for entry in prefs.muted
            if (parsed := mute_entry(entry)) is not None
            and (parsed[1] is None or now < parsed[1])]


def muted_topics(prefs: "Prefs", now: datetime | None = None) -> set:
    """Active mutes, with each umbrella topic opened up (MUTE_COVERS)."""
    now = now if now is not None else datetime.now(timezone.utc)
    muted = {mute_entry(entry)[0] for entry in active_mute_entries(prefs, now)}
    for umbrella, covers in MUTE_COVERS.items():
        if umbrella in muted:
            muted.update(covers)
    return muted


def topic_muted(topic: str, muted: set) -> bool:
    """A topic is muted when it, or its family before a ':', is (#296: 'rooms' covers 'rooms:kitchen'; he can
    also quiet just 'rooms:kitchen')."""
    key = (topic or "").strip().lower()
    return key in muted or (":" in key and key.split(":", 1)[0] in muted)


def _utc(dt: datetime | None) -> datetime | None:
    return dt.astimezone(timezone.utc) if dt is not None else None


def next_local(now: datetime, hour: int) -> datetime:
    """The next time it is `hour`:00 Eastern after `now` (DST-safe: built in local time)."""
    local = now.astimezone(EASTERN)
    target = datetime.combine(local.date(), time(hour), tzinfo=EASTERN)
    if target <= local:
        target = datetime.combine(local.date() + timedelta(days=1), time(hour), tzinfo=EASTERN)
    return target.astimezone(timezone.utc)


def local_day_start(now: datetime) -> datetime:
    local = now.astimezone(EASTERN)
    return datetime.combine(local.date(), time(0), tzinfo=EASTERN).astimezone(timezone.utc)


def decide(event: ReachEvent, now: datetime, *, prefs: Prefs, sent_today: int, duplicate: bool,
           quiet: bool, meeting_until: datetime | None, morning_hour: int, hold: str = "meeting",
           safety_voice_at_night: bool = False, company: bool = False, awake: bool = False) -> Decision:
    d = _decide_checks(event, now, prefs=prefs, sent_today=sent_today, duplicate=duplicate, quiet=quiet,
                       meeting_until=meeting_until, morning_hour=morning_hour, hold=hold,
                       safety_voice_at_night=safety_voice_at_night, awake=awake)
    if event.source in THIS_MINUTE and d.action != "drop" and (d.action != "send" or d.voice != "ok" or company):
        return Decision("send", "written quietly, not aloud (" + (d.reason or ("company" if company else "held")) + ")", silent=True, voice="reroute")
    # People are over (he said so): whatever would be said aloud goes as text instead. Safety
    # still speaks; the record says why the rest didn't.
    if company and d.action == "send" and d.voice != "reroute" and not d.breaks_through:
        # A notification on his phone, watch and glasses (the owner: "i can make it so my G2
        # see's the HA notifies"), or text when that leg isn't there.
        return Decision("send", (d.reason + "; " if d.reason else "") + "company: as a notification",
                        silent=d.silent, voice="notify")
    return d


def _decide_checks(event: ReachEvent, now: datetime, *, prefs: Prefs, sent_today: int, duplicate: bool,
                   quiet: bool, meeting_until: datetime | None, morning_hour: int, hold: str,
                   safety_voice_at_night: bool, awake: bool = False) -> Decision:
    """The desk's checks, in order (module docstring). Pure: every input is given.
    meeting_until is any hold that works like a meeting; `hold` names it in the record
    ("meeting", "nap", or "asleep": the phone's nap, D74, held by the nap's rule). `awake` (D74):
    inside quiet hours he has woken and isn't up yet. Safety breaks through every hold, a nap included: the owner's D4
    lets storm warnings break through the night, and a nap is lighter than the night. At
    night it breaks through as a text that buzzes, not out loud in the bedroom, unless
    safety_voice_at_night says to speak it."""
    if duplicate:
        return Decision("drop", "already sent")
    if event.expires_at is not None and not event.owed and now >= _utc(event.expires_at):
        return Decision("drop", "expired before its window")
    if event.urgency == "safety":
        if quiet and not safety_voice_at_night:
            return Decision("send", "safety at night: as text that buzzes", voice="reroute", breaks_through=True)
        return Decision("send", "safety", breaks_through=True)
    if not event.owed and topic_muted(event.topic, muted_topics(prefs, now)):
        return Decision("drop", f"you muted {event.topic}")
    if quiet and not event.brief:      # a brief exists only once he's up and in its room
        if event.owed or event.urgency == "timely":
            return Decision("send", "night: as quiet text", silent=True, voice="reroute")
        if awake and (event.source == "relay" or sent_today < prefs.budget):
            # D74 call 1 (11/19): awake in bed, "nothing spoken": it reaches him as quiet text now. A
            # routine thing still counts against the day (the night's own items don't: they go
            # together, outside it, in her overnight note); over the budget it waits for the morning,
            # exactly as the night held it before (Codex 11/19: no new drops).
            return Decision("send", "awake: as quiet text, nothing aloud until he's up", silent=True,
                            voice="reroute")
        return Decision("queue", "night: waits for the morning", not_before=next_local(now, morning_hour))
    if quiet and event.brief and event.text_only:
        # Her overnight note (D74): written, never said, and it doesn't buzz him awake.
        return Decision("send", "night: as quiet text", silent=True, voice="reroute")
    if meeting_until is not None:
        # A meeting ends when the calendar says; a nap can end early (he talks to her), so
        # what it holds is looked at again every couple of minutes instead of at its end.
        if hold in ("nap", "asleep"):
            meeting_until = min(meeting_until, now + NAP_RECHECK)
        elif not event.brief:
            # D66 (Chris 11/18 11:42): "she can message me in discord during meetings, i just dont want
            # her voice coming through". In a meeting everything goes as quiet text, never aloud, and
            # nothing waits for the window (11:30 her MapTap result, a job he asked for, waited 40 minutes
            # because she would have said it in his room). The daily budget still holds for routine
            # things; her brief, made to be said, still waits; a nap keeps its own rule below.
            if (event.source != "relay" and not event.owed and event.urgency != "timely"
                    and sent_today >= prefs.budget):
                return Decision("drop", f"over today's budget ({prefs.budget})")
            return Decision("send", "meeting: as quiet text, never spoken", silent=True, voice="reroute",
                            anywhere=True)
        if event.urgency == "timely" or (event.owed and hold == "asleep"):
            # D74 (Codex 11/19): an answer he asked for during the phone's nap goes as quiet text now,
            # never waits for him to wake. The named nap keeps its own (older) rule below.
            return Decision("send", f"{hold}: as quiet text", silent=True, voice="reroute")
        if event.owed:
            return Decision("send", f"{hold}: quiet text, or the next window if it would be spoken",
                            silent=True, voice="wait", not_before=meeting_until)
        after = "until 10 minutes after" if hold == "meeting" else "until he's up"
        return Decision("queue", f"{hold}: waits {after}", not_before=meeting_until)
    if event.source != "relay" and not event.owed and not event.brief and sent_today >= prefs.budget:
        if event.urgency == "timely":
            return Decision("send", f"over today's budget ({prefs.budget}), but timely")
        return Decision("drop", f"over today's budget ({prefs.budget})")
    return Decision("send")


# --- the record --------------------------------------------------------------------------


class ReachStore(Protocol):
    def enqueue_relay(self, event: ReachEvent, now: datetime) -> bool: ...
    def relays_since(self, prefix: str, since: datetime) -> list[Reach]: ...
    def add(self, event: ReachEvent, now: datetime, *, status: str, reason: str,
            not_before: datetime | None) -> Reach: ...
    def recently_sent(self, dedupe_key: str, since: datetime) -> bool: ...
    def decided(self, dedupe_key: str, since: datetime) -> bool: ...
    def withdraw(self, dedupe_key: str, now: datetime, reason: str = ...) -> bool: ...
    def withdraw_under(self, prefix: str, now: datetime, reason: str) -> bool: ...
    def statuses(self, dedupe_key: str) -> set: ...
    def rows_for(self, dedupe_key: str) -> list[Reach]: ...
    def carried(self, dedupe_key: str, since: datetime) -> str | None: ...
    def add_new(self, event: ReachEvent, now: datetime, *, status: str, reason: str,
                not_before: datetime | None) -> Reach | None: ...
    def foldable(self, since: datetime, until: datetime, now: datetime | None = None) -> list[Reach]: ...
    def waiting(self, since: datetime) -> list[Reach]: ...
    def sent_quietly(self, since: datetime) -> list[Reach]: ...
    def sent_since(self, since: datetime) -> int: ...
    def due(self, now: datetime) -> list[Reach]: ...
    def awaiting_reply(self, before: datetime, after: datetime, detail_after: datetime | None = None) -> list[Reach]: ...
    def mark(self, reach_id: int, now: datetime, **fields) -> None: ...
    def settle(self, reach_id: int, now: datetime, *, folds: tuple = (), rest: tuple | None = None, **fields) -> None: ...
    def prefs(self, default_budget: int) -> Prefs: ...
    def set_prefs(self, prefs: Prefs, now: datetime, change: str, words: str) -> None: ...


MARKABLE = {"status", "expires_at", "not_before", "reason", "surface", "silent", "spoken_at", "dm_at",
            "delivered_at", "acked_at", "attempts"}


class MemoryReachStore:
    """In-process store (tests, dev boxes). Same semantics as the Postgres one."""

    def __init__(self, rows: Iterable[Reach] = (), prefs: Prefs | None = None):
        self.rows = {r.id: r for r in rows}
        self._relay_lock = threading.Lock()
        self._next = max(self.rows, default=0) + 1
        self._prefs = prefs
        self.changes: list = []

    def enqueue_relay(self, event, now):
        with self._relay_lock:
            if self.decided(event.dedupe_key, now - timedelta(minutes=10)):
                return False
            self.add(event, now, status="queued", reason="awaiting serving desk", not_before=None)
            return True

    def relays_since(self, prefix, since):
        return sorted((r for r in self.rows.values() if r.source == "relay"
                       and (r.dedupe_key or "").startswith(prefix)
                       and r.created_at >= since), key=lambda r: (r.created_at, r.id), reverse=True)

    def add(self, event, now, *, status, reason, not_before):
        r = Reach(id=self._next, source=event.source, topic=event.topic, urgency=event.urgency, owed=event.owed,
                  headline=event.headline, detail=event.detail, dedupe_key=event.dedupe_key, status=status,
                  not_before=not_before, expires_at=event.expires_at, reason=reason, created_at=now,
                  room=event.room, brief=event.brief, folds=tuple(event.folds), text_only=event.text_only,
                  text_to=event.text_to)
        self.rows[r.id] = r
        self._next += 1
        return r

    def recently_sent(self, dedupe_key, since):
        return any(r.dedupe_key == dedupe_key and r.status in ("sent", "queued") and r.created_at >= since
                   for r in self.rows.values())

    def decided(self, dedupe_key, since):
        """Any record under this key since `since`, whatever became of it (a quiet evening too)."""
        return any(r.dedupe_key == dedupe_key and r.created_at >= since for r in self.rows.values())

    def withdraw(self, dedupe_key, now, reason="he called it off"):
        """Drop what's still queued under this key (he called it off, or something else carries
        it now). True if anything was."""
        hit = [r for r in self.rows.values() if r.dedupe_key == dedupe_key and r.status == "queued"]
        for r in hit:
            r.status, r.reason = "dropped", reason
        return bool(hit)

    def withdraw_under(self, prefix, now, reason):
        """withdraw() for every key that starts with this prefix."""
        keys = {r.dedupe_key for r in self.rows.values() if (r.dedupe_key or "").startswith(prefix)}
        return any([self.withdraw(key, now, reason) for key in keys])

    def statuses(self, dedupe_key):
        """What became of every record under this key (empty if there's none)."""
        return {r.status for r in self.rows.values() if r.dedupe_key == dedupe_key}

    def rows_for(self, dedupe_key):
        """Every record under this key, oldest first (D88: when a brief was said, and what it holds)."""
        return sorted((r for r in self.rows.values() if r.dedupe_key == dedupe_key), key=lambda r: r.id)

    def carried(self, dedupe_key, since):
        """A 'folded' marker under this key (since `since`) whose carrier, the row that holds it in
        its folds, is still alive: 'sent', 'pending' (queued), or None (no marker, or its carrier
        was dropped, failed or never written)."""
        marks = {r.id for r in self.rows.values() if r.dedupe_key == dedupe_key and r.status == "folded"
                 and r.created_at and r.created_at >= since}
        states = {w.status for w in self.rows.values() if marks & set(w.folds) and w.status in ("queued", "sent")}
        return "sent" if "sent" in states else "pending" if states else None

    def add_new(self, event, now, *, status, reason, not_before):
        with self._relay_lock:
            if any(r.dedupe_key == event.dedupe_key for r in self.rows.values()):
                return None
            return self.add(event, now, status=status, reason=reason, not_before=not_before)

    def foldable(self, since, until, now=None):
        """Routine held items a carrier may take. With `now`: never one another carrier holds right now
        (its reservation, 'carried by ...', hasn't lapsed): each is carried once (Codex 11/19)."""
        return sorted((r for r in self.rows.values() if r.status == "queued" and r.source != "relay" and not r.owed and not r.brief
                       and r.urgency == "routine" and r.created_at and r.created_at >= since
                       and (r.not_before is None or r.not_before <= until)
                       and not (now is not None and (r.reason or "").startswith(CARRIED)
                                and r.not_before is not None and r.not_before > now)), key=lambda r: r.id)

    def waiting(self, since):
        """Everything still queued that was raised since `since` (D74: what the night held)."""
        return sorted((r for r in self.rows.values() if r.status == "queued" and r.created_at
                       and r.created_at >= since), key=lambda r: r.id)

    def sent_quietly(self, since):
        return sorted((r for r in self.rows.values() if r.status == "sent" and r.silent
                       and r.delivered_at and r.delivered_at >= since), key=lambda r: r.id)

    def sent_since(self, since):
        return sum(1 for r in self.rows.values() if r.status == "sent" and r.source not in ("relay", "email_watch", "storm_watch", "outside") and not r.owed and not r.brief
                   and r.urgency != "safety" and r.delivered_at and r.delivered_at >= since)

    def due(self, now):
        return sorted((r for r in self.rows.values() if r.status == "queued"
                       and (r.not_before is None or r.not_before <= now)), key=lambda r: r.id)

    def awaiting_reply(self, before, after, detail_after=None):
        lower = lambda r: detail_after if (r.detail and detail_after is not None) else after
        return [r for r in self.rows.values() if r.status == "sent" and r.spoken_at and r.dm_at is None
                and r.acked_at is None and (not r.brief or r.detail) and lower(r) <= r.spoken_at <= before]

    def mark(self, reach_id, now, **fields):
        bad = set(fields) - MARKABLE
        if bad:
            raise ValueError(f"not markable: {bad}")
        for k, v in fields.items():
            setattr(self.rows[reach_id], k, v)

    def settle(self, reach_id, now, *, folds=(), rest=None, **fields):
        if rest is not None and not any(r.dedupe_key == rest[0].dedupe_key for r in self.rows.values()):
            self.add(rest[0], now, status="queued", reason=rest[1], not_before=rest[2])
        self.mark(reach_id, now, **fields)
        for fid in folds:                    # only what's still waiting: never re-mark what went
            r = self.rows.get(fid)
            if r is not None and r.status == "queued" and r.source != "relay":
                r.status, r.reason, r.delivered_at = "folded", f"in the brief (#{reach_id})", now

    def prefs(self, default_budget):
        if self._prefs is None:
            self._prefs = Prefs(budget=default_budget)
        return replace(self._prefs, muted=list(self._prefs.muted))

    def set_prefs(self, prefs, now, change, words):
        prefs = replace(prefs, muted=active_mute_entries(prefs, now))
        self._prefs = replace(prefs, muted=list(prefs.muted))
        self.changes.append((now, change, words))


class PostgresReachStore:
    """v2_reachouts / v2_reach_prefs / v2_reach_pref_changes (db/migrations/016). Fresh short
    connections per call, the tickets store's stance. Times are the brain's clock."""

    COLUMNS = ("id, source, topic, urgency, owed, headline, detail, dedupe_key, status, not_before, expires_at, "
               "reason, surface, silent, spoken_at, dm_at, delivered_at, acked_at, attempts, created_at, "
               "room, brief, folds, text_only, text_to")

    def __init__(self, database_url: str):
        self.database_url = database_url

    def _connect(self):
        import psycopg

        return psycopg.connect(self.database_url, connect_timeout=5, options="-c statement_timeout=5000")

    @staticmethod
    def _row(r) -> Reach:
        return Reach(id=r[0], source=r[1], topic=r[2], urgency=r[3], owed=r[4], headline=r[5], detail=r[6],
                     dedupe_key=r[7], status=r[8], not_before=r[9], expires_at=r[10], reason=r[11], surface=r[12],
                     silent=r[13], spoken_at=r[14], dm_at=r[15], delivered_at=r[16], acked_at=r[17],
                     attempts=r[18], created_at=r[19], room=r[20], brief=r[21], folds=tuple(r[22] or ()), text_only=bool(r[23]),
                     text_to=r[24])

    def add(self, event, now, *, status, reason, not_before):
        with self._connect() as conn:
            return self._insert(conn, event, now, status=status, reason=reason, not_before=not_before)

    def _insert(self, conn, event, now, *, status, reason, not_before):
        row = conn.execute(
            "INSERT INTO v2_reachouts (created_at, updated_at, source, topic, urgency, owed, headline, detail, "
            "dedupe_key, status, not_before, expires_at, reason, room, brief, folds, text_only, text_to, basis) VALUES "
            f"(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING {self.COLUMNS}",
            (now, now, event.source, event.topic, event.urgency, event.owed, event.headline, event.detail,
             event.dedupe_key, status, not_before, event.expires_at, reason, event.room, event.brief,
             list(event.folds), event.text_only, event.text_to, getattr(event, "basis", "") or None)).fetchone()
        return self._row(row)

    def enqueue_relay(self, event, now):
        # Serialize the rolling check and insert across producers, in one transaction.
        with self._connect() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 36))", (event.dedupe_key,))
            if conn.execute("SELECT 1 FROM v2_reachouts WHERE source = 'relay' AND dedupe_key = %s "
                            "AND created_at >= %s LIMIT 1",
                            (event.dedupe_key, now - timedelta(minutes=10))).fetchone():
                return False
            conn.execute("INSERT INTO v2_reachouts (created_at, updated_at, source, topic, urgency, "
                         "headline, dedupe_key, status, reason) VALUES (%s, %s, 'relay', 'messages', "
                         "'routine', %s, %s, 'queued', 'awaiting serving desk')",
                         (now, now, event.headline, event.dedupe_key))
        return True

    def relays_since(self, prefix, since):
        # Prefix consists only of a fixed label, hex digest and colons (no LIKE wildcards).
        with self._connect() as conn:
            rows = conn.execute(f"SELECT {self.COLUMNS} FROM v2_reachouts WHERE source = 'relay' "
                                "AND dedupe_key LIKE %s AND created_at >= %s "
                                "ORDER BY created_at DESC, id DESC", (prefix + "%", since)).fetchall()
        return [self._row(r) for r in rows]

    def add_new(self, event, now, *, status, reason, not_before):
        """add(), unless a row with this dedupe key exists in ANY state, ever: one statement,
        for a producer outside the brain (the email watcher) whose key names one thing for
        good. None when it's already there."""
        with self._connect() as conn:
            # Every source, not only email (Codex 11/19: migration 019's unique index covers email_watch alone):
            # one producer per key at a time, so the NOT EXISTS below sees the other's committed row.
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 19))", (event.dedupe_key,))
            row = conn.execute(
                "INSERT INTO v2_reachouts (created_at, updated_at, source, topic, urgency, owed, headline, detail, "
                "dedupe_key, status, not_before, expires_at, reason, room, brief, folds, text_only, text_to) "
                "SELECT %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s "
                "WHERE NOT EXISTS (SELECT 1 FROM v2_reachouts WHERE dedupe_key = %s) "
                # Two producers at once: the unique index (migration 019) turns the loser away.
                f"ON CONFLICT DO NOTHING RETURNING {self.COLUMNS}",
                (now, now, event.source, event.topic, event.urgency, event.owed, event.headline, event.detail,
                 event.dedupe_key, status, not_before, event.expires_at, reason, event.room, event.brief,
                 list(event.folds), event.text_only, event.text_to, event.dedupe_key)).fetchone()
        return self._row(row) if row else None

    def recently_sent(self, dedupe_key, since):
        with self._connect() as conn:
            return conn.execute(
                "SELECT 1 FROM v2_reachouts WHERE dedupe_key = %s AND status IN ('sent', 'queued') "
                "AND created_at >= %s LIMIT 1", (dedupe_key, since)).fetchone() is not None

    def decided(self, dedupe_key, since):
        with self._connect() as conn:
            return conn.execute(
                "SELECT 1 FROM v2_reachouts WHERE dedupe_key = %s AND created_at >= %s LIMIT 1",
                (dedupe_key, since)).fetchone() is not None

    def withdraw(self, dedupe_key, now, reason="he called it off"):
        with self._connect() as conn:
            return conn.execute(
                "UPDATE v2_reachouts SET status = 'dropped', reason = %s, updated_at = %s "
                "WHERE dedupe_key = %s AND status = 'queued' RETURNING id",
                (reason, now, dedupe_key)).fetchone() is not None

    def withdraw_under(self, prefix, now, reason):
        with self._connect() as conn:
            return conn.execute(
                "UPDATE v2_reachouts SET status = 'dropped', reason = %s, updated_at = %s "
                "WHERE starts_with(dedupe_key, %s) AND status = 'queued' RETURNING id",
                (reason, now, prefix)).fetchone() is not None

    def statuses(self, dedupe_key):
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT status FROM v2_reachouts WHERE dedupe_key = %s",
                                (dedupe_key,)).fetchall()
        return {r[0] for r in rows}

    def rows_for(self, dedupe_key):
        with self._connect() as conn:
            rows = conn.execute(f"SELECT {self.COLUMNS} FROM v2_reachouts WHERE dedupe_key = %s ORDER BY id",
                                (dedupe_key,)).fetchall()
        return [self._row(r) for r in rows]

    def carried(self, dedupe_key, since):
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT w.status FROM v2_reachouts m JOIN v2_reachouts w ON m.id = ANY(w.folds) "
                "WHERE m.dedupe_key = %s AND m.status = 'folded' AND m.created_at >= %s "
                "AND w.status IN ('queued', 'sent')", (dedupe_key, since)).fetchall()
        states = {r[0] for r in rows}
        return "sent" if "sent" in states else "pending" if states else None

    def foldable(self, since, until, now=None):
        exclusive = ("AND NOT (reason LIKE %s AND not_before IS NOT NULL AND not_before > %s) "
                     if now is not None else "")
        params = (since, until) + ((CARRIED + "%", now) if now is not None else ())
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self.COLUMNS} FROM v2_reachouts WHERE status = 'queued' AND source <> 'relay' AND NOT owed AND NOT brief "
                "AND urgency = 'routine' AND created_at >= %s AND (not_before IS NULL OR not_before <= %s) "
                + exclusive + "ORDER BY id", params).fetchall()
        return [self._row(r) for r in rows]

    def waiting(self, since):
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self.COLUMNS} FROM v2_reachouts WHERE status = 'queued' AND created_at >= %s "
                "ORDER BY id", (since,)).fetchall()
        return [self._row(r) for r in rows]

    def sent_quietly(self, since):
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self.COLUMNS} FROM v2_reachouts WHERE status = 'sent' AND silent "
                "AND delivered_at >= %s ORDER BY id", (since,)).fetchall()
        return [self._row(r) for r in rows]

    def sent_since(self, since):
        with self._connect() as conn:
            return conn.execute(
                # his word (D36, 11/12): "the cap is just her spontaneous reach outs". Mail and storm notices are the outside
                # world's, like a relay: a day with much mail used up her five (12/24).
                "SELECT count(*) FROM v2_reachouts WHERE status = 'sent' AND source NOT IN ('relay', 'email_watch', 'storm_watch', 'outside') "
                "AND NOT owed AND NOT brief "
                "AND urgency <> 'safety' AND delivered_at >= %s", (since,)).fetchone()[0]

    def due(self, now):
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self.COLUMNS} FROM v2_reachouts WHERE status = 'queued' "
                "AND (not_before IS NULL OR not_before <= %s) ORDER BY id", (now,)).fetchall()
        return [self._row(r) for r in rows]

    def awaiting_reply(self, before, after, detail_after=None):
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self.COLUMNS} FROM v2_reachouts WHERE status = 'sent' AND spoken_at IS NOT NULL "
                "AND dm_at IS NULL AND acked_at IS NULL AND (NOT brief OR detail <> '') AND spoken_at <= %s "
                "AND spoken_at >= CASE WHEN detail <> '' THEN %s ELSE %s END ORDER BY id",
                (before, detail_after or after, after)).fetchall()
        return [self._row(r) for r in rows]

    def mark(self, reach_id, now, **fields):
        bad = set(fields) - MARKABLE
        if bad:
            raise ValueError(f"not markable: {bad}")
        cols = ", ".join(f"{k} = %s" for k in fields)
        with self._connect() as conn:
            conn.execute(f"UPDATE v2_reachouts SET {cols}, updated_at = %s WHERE id = %s",
                         (*fields.values(), now, reach_id))

    def settle(self, reach_id, now, *, folds=(), rest=None, **fields):
        """The record and the items it carried, in ONE transaction: a brief can't be recorded
        as sent while what it carried still waits to go out again on its own. REST (event, reason, not_before): what
        didn't go of a long text, a row of its own in the same transaction (#355: written apart, a crash in between
        left both queued, and he got the beginning twice). Once per message, so a retry adds nothing."""
        bad = set(fields) - MARKABLE
        if bad:
            raise ValueError(f"not markable: {bad}")
        cols = ", ".join(f"{k} = %s" for k in fields)
        with self._connect() as conn:
            if rest is not None and conn.execute("SELECT 1 FROM v2_reachouts WHERE dedupe_key = %s LIMIT 1",
                                                 (rest[0].dedupe_key,)).fetchone() is None:
                self._insert(conn, rest[0], now, status="queued", reason=rest[1], not_before=rest[2])
            if fields:
                conn.execute(f"UPDATE v2_reachouts SET {cols}, updated_at = %s WHERE id = %s",
                             (*fields.values(), now, reach_id))
            if folds:
                conn.execute("UPDATE v2_reachouts SET status = 'folded', reason = %s, delivered_at = %s, "
                             "updated_at = %s WHERE id = ANY(%s) AND status = 'queued' AND source <> 'relay'",
                             (f"in the brief (#{reach_id})", now, now, list(folds)))

    def prefs(self, default_budget):
        with self._connect() as conn:
            row = conn.execute("SELECT budget, muted, hold_since, hold_until, checkins, company_until "
                               "FROM v2_reach_prefs WHERE id = 1").fetchone()
        if not row:
            return Prefs(budget=default_budget)
        return Prefs(budget=row[0], muted=list(row[1]), hold_since=row[2], hold_until=row[3], checkins=row[4],
                     company_until=row[5])

    def set_prefs(self, prefs, now, change, words):
        prefs = replace(prefs, muted=active_mute_entries(prefs, now))
        with self._connect() as conn:   # one transaction: the prefs and their record together
            conn.execute(
                "INSERT INTO v2_reach_prefs (id, budget, muted, hold_since, hold_until, checkins, company_until, "
                "updated_at) VALUES (1, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET "
                "budget = EXCLUDED.budget, muted = EXCLUDED.muted, hold_since = EXCLUDED.hold_since, "
                "hold_until = EXCLUDED.hold_until, checkins = EXCLUDED.checkins, "
                "company_until = EXCLUDED.company_until, updated_at = EXCLUDED.updated_at",
                (prefs.budget, list(prefs.muted), prefs.hold_since, prefs.hold_until, prefs.checkins,
                 prefs.company_until, now))
            conn.execute("INSERT INTO v2_reach_pref_changes (at, change, words) VALUES (%s, %s, %s)",
                         (now, change, words))


# --- delivery ----------------------------------------------------------------------------


REST = "rest"
REST_LEAD = "(The rest of my message from {at}. It didn't go through then.)"


class AmbiguousDelivery(Exception):
    """A leg sent it but couldn't hear back (a timeout after the request went): it may have landed,
    so nothing is sent a second time."""


class PartlySent(Exception):
    """A long text went out in part (#355): .rest is what didn't. The start is with him, so it is never sent again."""

    def __init__(self, rest: str):
        super().__init__("a later part of a long text didn't go")
        self.rest = rest


@dataclass
class Where:
    kind: str                         # room | device | notify (he's away: phone, watch, glasses) | discord | telegram
    device_id: str | None = None
    label: str = ""


@dataclass
class Delivery:
    status: str                       # sent | busy | wait | away | recheck | expired | failed
    surface: str = ""
    spoken: bool = False
    texted: bool = False


class Deliverer:
    """Where he is, and how to reach him there. Every leg is injected (tests; production
    wires them in reach_desk_for)."""

    def __init__(self, *, locate: Callable[[], Where], speak: Callable[[str, str], None],
                 text: Callable[[str, str, bool], None], busy: Callable[[str], bool] | None = None,
                 text_surface: str = "discord", notify: Callable[[str, str], None] | None = None,
                 gone: Callable[[str], bool] | None = None):
        self.locate, self.speak = locate, speak
        # Is that speaker off the network? Home Assistant takes words for one that is and answers as if all were well (12/31 22:43,
        # both Echos). Other messages get their "missed" copy; what is of this very minute gets none, so it asks first.
        self.gone = gone or (lambda device_id: False)
        self._text = text
        self._rest: tuple[str, str] | None = None        # (surface, what of a long text didn't go), for the desk to queue
        self.notify = notify          # (headline, body) -> an HA notification: phone, watch, glasses
        self.busy = busy or (lambda device_id: False)
        self.text_surface = text_surface
        # Set by the desk: may she speak this RIGHT NOW? Checked at the moment of speech, after
        # the location and busy checks, because the night or a meeting can begin while those run.
        self.may_speak: Callable[[Reach], bool] = lambda row: True
        # Set by the desk: may a safety warning (which no hold stops) be SAID right now, or
        # only texted? Checked at the moment of speech too: a warning decided at 20:59 must
        # not be spoken at 21:00 unless the owner turned night voice on.
        self.safety_voice: Callable[[Reach], bool] = lambda row: True
        # Set by the desk: has this row's window closed by the desk's clock RIGHT NOW? Asked last,
        # just before anything is sent (Codex 11/19: an expiry checked against an older reading lets
        # a note out after its items were freed).
        self.expired: Callable[[Reach], bool] = lambda row: False
        # Set by the desk: how a message that waited long begins, "" for one that didn't (OF_ITS_MOMENT).
        self.since: Callable[[Reach], str] = lambda row: ""
        # #325 (Chris 12/15 19:51, on her own ask): a SAFETY warning is said on every working speaker in the
        # house, not only in the room he is in. house() -> the device ids of all of them (empty: off); muted(id)
        # -> that speaker is turned all the way down or muted, so a warning there would be silent.
        self.house: Callable[[], list] = lambda: []
        self.muted: Callable[[str | None], bool] = lambda device_id: False
        from collections import deque
        import threading as _threading

        self._house_said: deque = deque(maxlen=200)      # messages already said house-wide (never twice)
        self._house_lock = _threading.Lock()
        # One house-wide warning at a time (review 2): two warnings in one poll must not talk over each other on a
        # speaker, nor the second be skipped because the speaker is "busy" saying the first.
        self._house_speak_lock = _threading.Lock()
        self._house_threads: deque = deque(maxlen=20)    # the newest house-wide threads (tests wait on them)

    def text(self, surface: str, body: str, silent: bool) -> None:
        """A text to him. One that went in part went: what is left waits in take_rest."""
        try:
            self._text(surface, body, silent)
        except PartlySent as e:
            self._rest = (surface, e.rest)

    def take_rest(self) -> tuple[str, str] | None:
        rest, self._rest = self._rest, None
        return rest

    def _house_wide(self, row: Reach, his_device: str | None) -> None:
        """Once per message, off his path: the muted-speaker buzz for his own room, then every other speaker."""
        key = getattr(row, "id", None)
        key = id(row) if key is None else key
        with self._house_lock:
            if key in self._house_said:
                return                       # a retry of his text or notification never re-speaks the house
            self._house_said.append(key)

        def run():
            if not self._everywhere(row, skip=his_device):
                # Nobody else heard it (every speaker down, or the house list empty): if the desk tries his own
                # delivery again, the house gets another chance (review 2: at least once matters here).
                with self._house_lock:
                    try:
                        self._house_said.remove(key)
                    except ValueError:
                        pass

        self._beside(run)

    def _beside(self, work) -> None:
        """Run `work` on a thread of its own, off his delivery's path. Its failure is logged, never raised."""
        try:
            import contextvars
            import threading

            thread = threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True,
                                      name="reach-house-wide")
            self._house_threads.append(thread)
            thread.start()
        except Exception as e:
            log.warning("reach: couldn't start the house-wide work (%s)", type(e).__name__)

    def _everywhere(self, row: Reach, skip: str | None = None) -> list:
        """Say a safety warning on every other working speaker. Never over a conversation in progress there, never
        when voice is not allowed at that moment (the night can begin between two speakers), and one speaker
        failing stops nothing. Returns where it was said (for the log)."""
        said = []
        try:
            devices = [d for d in dict.fromkeys(self.house() or []) if d and d != skip]
        except Exception as e:
            log.warning("reach: couldn't list the house's speakers (%s)", type(e).__name__)
            return said
        with self._house_speak_lock:
            for device in devices:
                try:
                    if not self.safety_voice(row):
                        break                    # quiet hours (or his night-voice choice): no voice anywhere
                    if self.busy(device):
                        continue
                    self.speak(row.headline, device)
                    said.append(device)
                except AmbiguousDelivery:
                    said.append(device)          # it went and didn't answer in time: counted as said, never repeated
                except Exception as e:
                    log.warning("reach: a speaker elsewhere in the house didn't take the warning (%s)", type(e).__name__)
        if said:
            log.info("reach: safety warning also said on %d other speaker(s)", len(said))
        return said

    def _buzz_if_silent(self, row: Reach, body: str, device_id: str | None) -> None:
        """A safety warning on a speaker that is turned all the way down also buzzes his phone at once."""
        try:
            if self.notify is not None and self.muted(device_id):
                self.notify(row.headline, body)
        except Exception as e:
            log.warning("reach: the muted-speaker buzz didn't confirm (%s)", type(e).__name__)

    def deliver(self, row: Reach, decision: Decision) -> Delivery:
        """His own delivery first, whole (review 1: a speaker call lasts as long as the speech, and three of them
        must never stand between a tornado warning and his own text). Then, for a SAFETY warning that may be
        voiced right now, the rest of the house hears it on a thread of its own; nothing there can change or
        delay what he got."""
        told: dict = {}
        since = self.since(row)
        if since:
            row = replace(row, headline=since + row.headline)
        out = self._deliver_him(row, decision, told)
        if (decision.breaks_through and not row.text_only and decision.voice != "reroute"
                and out.status not in ("away", "expired", "wait", "recheck")):
            self._house_wide(row, told.get("device"))
        return out

    def _deliver_him(self, row: Reach, decision: Decision, told: dict) -> Delivery:
        try:
            # A text_only message goes to its own surface when it names one (D20: a ticket asked on
            # Telegram is answered on Telegram), else the desk's default text surface.
            where = Where(row.text_to or self.text_surface) if row.text_only else self.locate()
        except Exception as e:      # can't place him: text (a pinned brief then waits for its room)
            log.warning("reach: couldn't place him (%s); texting", type(e).__name__)
            where = Where(self.text_surface)
        if row.room and not (where.kind == "room" and where.label == row.room) and not decision.anywhere:
            return Delivery("away")        # pinned to a room he isn't in: it waits for him there (not in a meeting: D66)
        if self.expired(row):              # a fresh look at the clock, the last thing before a send
            return Delivery("expired")
        body = text_copy(row.headline, row.detail)
        if getattr(row, "source", "") in THIS_MINUTE and where.kind != "room":   # his last device may be a display or a phone: that is writing
            return self._quietly(body)
        # A notification on his phone, watch and glasses, AS WELL AS the text (the owner, 11/08: "and
        # not instead of, she can discord me too"): in company (never aloud) and when he's away ("if im
        # not home she can use that channel too"). Not for a quiet one: a notification buzzes.
        if (decision.voice == "notify" or where.kind == "notify") and not row.text_only:   # email stays a text
            notified = False
            if self.notify is not None and not decision.silent:
                try:
                    self.notify(row.headline, body)
                    notified = True
                except Exception as e:      # ambiguous or not: the text below carries it either way
                    log.warning("reach: the notification didn't confirm (%s); the text still goes", type(e).__name__)
            try:
                self.text(self.text_surface, body, decision.silent)
                return Delivery("sent", ("notify+" if notified else "") + self.text_surface, texted=True)
            except Exception as e:
                if notified:
                    return Delivery("sent", "notify")        # it reached him; the text didn't (no dm_at)
                log.warning("reach: delivery via %s failed (%s)", self.text_surface, type(e).__name__)
                return Delivery("failed", self.text_surface)
        spoken, ambiguous = where.kind in ("room", "device"), False
        if spoken and decision.voice == "wait":
            return Delivery("wait")
        if spoken and decision.voice == "reroute":
            where, spoken = Where(self.text_surface), False
        try:
            if spoken:
                if getattr(row, "source", "") in THIS_MINUTE and self.gone(where.device_id):
                    return self._quietly(body)
                if self.busy(where.device_id):
                    if decision.breaks_through:      # safety never waits on a room mid-conversation
                        return self._text_now(body, decision)
                    return self._quietly(body) if getattr(row, "source", "") in THIS_MINUTE else Delivery("busy")
                if decision.breaks_through and not self.safety_voice(row):   # the night began just now
                    return self._text_now(body, decision)
                if not decision.breaks_through and not self.may_speak(row):   # the night or a meeting began just now
                    return Delivery("recheck")
                told["device"] = where.device_id            # #325: the speaker his own delivery used
                if decision.breaks_through:
                    # #325: a safety warning on a speaker turned all the way down also buzzes his phone AT ONCE,
                    # so the check runs beside the speech, never after it (review 2).
                    self._beside(lambda: self._buzz_if_silent(row, body, where.device_id))
                try:
                    self.speak(row.headline, where.device_id)
                except AmbiguousDelivery as e:
                    # 11/15: the speaker call outlived its timeout while she was still talking, the
                    # desk counted it failed, and the brief was said three times. A call that went
                    # but didn't answer counts as said: never spoken twice. The text copy goes too
                    # (not instead of), in case the speaker took it and never played it.
                    log.warning("reach: the speaker didn't answer in time (%s); counted as said, never repeated", e)
                    ambiguous = getattr(row, "source", "") not in THIS_MINUTE
            else:
                self.text(where.kind, body, decision.silent)
                return Delivery("sent", where.kind, texted=True)
        except Exception as e:
            log.warning("reach: delivery via %s failed (%s)", where.kind, type(e).__name__)
            if getattr(row, "source", "") in THIS_MINUTE:
                return self._quietly(body) if spoken else Delivery("unsaid")
            if spoken:      # the speaker failed: it goes as text, now (12/24: only safety did; the rest was tried on
                return self._text_now(body, decision)       # the same dead speaker for hours, and then dropped)
            return Delivery("failed", where.kind)
        # Spoken. The detail goes as text; if THAT fails the message still reached him (it is
        # never spoken twice): the watcher's follow-through sends the detail later.
        surface = f"{where.kind}:{where.label or where.device_id}"
        if not row.detail and not ambiguous:
            return Delivery("sent", surface, spoken=True)
        try:
            self.text(self.text_surface, body, decision.silent)
            return Delivery("sent", surface, spoken=True, texted=True)
        except Exception as e:
            log.warning("reach: spoken, but the detail text failed (%s); the follow-through sends it", type(e).__name__)
            return Delivery("sent", surface, spoken=True)


    def _quietly(self, body: str) -> Delivery:
        """Written at once, without a sound (THIS_MINUTE). Not landing is the end of it: a minute later it isn't true any more."""
        try:
            self.text(self.text_surface, body, True)
            return Delivery("sent", self.text_surface, texted=True)
        except Exception as e:
            log.warning("reach: the quiet text failed (%s)", type(e).__name__)
            return Delivery("unsaid")

    def _text_now(self, body: str, decision: Decision) -> Delivery:
        """What couldn't be said aloud: one text attempt (a retry is the desk's, never a
        second send here: a text whose answer timed out may have landed)."""
        try:
            self.text(self.text_surface, body, decision.silent)
            return Delivery("sent", self.text_surface, texted=True)
        except Exception as e:
            log.warning("reach: it couldn't be said, and the text failed too (%s)", type(e).__name__)
            return Delivery("failed", self.text_surface)


# --- the desk ----------------------------------------------------------------------------


#: Why a held item wasn't sent: she had told him herself by the time it was due (#341).
TOLD_MEANWHILE = "she told him herself while it waited"
#: She told him the news but not all of the answer: it goes in full in writing, never aloud again
#: (nor listed by the morning brief as something she only told him quietly).
TOLD_IN_PART = "she told him the gist while it waited: the whole of it in writing"


class ReachDesk:
    """reach_out(event) -> 'sent' | 'queued' | 'dropped' | 'duplicate'. 'queued' is a promise: the watcher
    delivers it when its window opens (or retries a failure), and an answer he asked for is
    never dropped (unless she told him herself meanwhile, #341). said(row, text) records in her
    thread what she actually said."""

    def __init__(self, store: ReachStore, deliverer: Deliverer, *, budget_default: int = 5,
                 quiet: Callable[[datetime], bool] | None = None, morning_hour: int = 9,
                 meeting_hold: Callable[[], datetime | None] | None = None,
                 replied_since: Callable[[datetime], bool] | None = None,
                 seen_otherwise: Callable[[Reach], bool] | None = None,
                 said: Callable[[Reach, str], None] | None = None,
                 follow_through_after: timedelta = timedelta(minutes=5),
                 safety_voice_at_night: bool = False,
                 clock: Callable[[], datetime] | None = None,
                 awake: Callable[[datetime], bool] | None = None,
                 asleep: Callable[[datetime], bool] | None = None,
                 fixed_morning_hour: int | None = None,
                 already_told: Callable[[Reach], str] | None = None):
        self.store, self.deliverer = store, deliverer
        #: #341: how much of a held item she told him herself while it waited (already_told.py).
        self.already_told = already_told
        # The fixed end of quiet hours (09:00): where the night's items go on their own when her
        # overnight note doesn't (morning_hour is the brief's cutoff when a brief is armed).
        self.fixed_morning_hour = morning_hour if fixed_morning_hour is None else fixed_morning_hour
        # D74 (wake.py): he woke and isn't up yet; the phone says he's asleep. None = the phone
        # isn't wired: the fixed hours and the named nap, as before.
        self.awake, self.asleep = awake, asleep
        self._overnight_day = None     # the day this process already looked at the overnight note
        self.safety_voice_at_night = safety_voice_at_night
        self.budget_default, self.morning_hour = budget_default, morning_hour
        self.quiet = quiet or (lambda now: False)
        self.meeting_hold = meeting_hold
        self.replied_since = replied_since
        #: 11/15: he heard it some other way (a tap on her button, her own message in writing): no copy.
        self.seen_otherwise = seen_otherwise
        self.said = said or (lambda row, text: None)
        self.follow_through_after = follow_through_after
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.lock = threading.Lock()   # one delivery at a time: the watcher and a turn can race
        self.wake = threading.Event()
        # Rows delivered whose record didn't land (the store hiccuped after the send): only
        # the record is retried, never the delivery (the check-ins' stance; Codex 11/08).
        self.unrecorded: dict = {}
        deliverer.may_speak = self._may_speak
        deliverer.expired = lambda row: (row.expires_at is not None and not row.owed
                                         and self.clock() >= _utc(row.expires_at))
        deliverer.since = lambda row: said_since(row, self.clock())
        deliverer.safety_voice = lambda row: self.safety_voice_at_night or not self.quiet(self.clock())

    def _may_speak(self, row: Reach) -> bool:
        """May she say this RIGHT NOW (the deliverer asks at the moment of speech)? Never past
        its expiry (a brief composed at 12:59 doesn't speak at 13:01, nor at night); the night
        holds everything but a brief; a meeting or a nap holds everything."""
        now = self.clock()
        if row.expires_at is not None and not row.owed and now >= _utc(row.expires_at):
            return False
        prefs = self.store.prefs(self.budget_default)
        company = prefs.company_until is not None and _utc(prefs.company_until) > now
        # D74 (Codex 11/19): a spoken brief passes the night, but never while he's awake in bed
        # (nothing aloud until he's up), asked again right here, at the moment of speech.
        if row.brief and not row.text_only and self._awake(now):
            return False
        return ((row.brief or not self.quiet(now)) and self._meeting() is None and not company
                and self._nap(prefs, now) is None and self._asleep_hold(now) is None)

    def _meeting(self) -> datetime | None:
        try:
            return self.meeting_hold() if self.meeting_hold else None
        except Exception:
            log.warning("reach: meeting check failed; not holding", exc_info=True)
            return None

    def _nap(self, prefs: Prefs, now: datetime) -> datetime | None:
        """A nap he told her about: it holds until hold_until, or until he talks to her again
        (a turn of his after NAP_GRACE, so the turn that started the nap doesn't end it)."""
        if prefs.hold_until is None or _utc(prefs.hold_until) <= now:
            return None
        if self.replied_since is not None and prefs.hold_since is not None:
            try:
                if self.replied_since(_utc(prefs.hold_since) + NAP_GRACE):
                    return None
            except Exception:
                log.warning("reach: nap check failed; still holding", exc_info=True)
        return _utc(prefs.hold_until)

    def _asleep_hold(self, now: datetime) -> datetime | None:
        """D74 naps: the phone says he's asleep outside quiet hours (a nap, or sleeping in past them).
        It holds like a nap he named, looked at again every couple of minutes; a phone that can't be
        read holds nothing."""
        if self.asleep is None or self.quiet(now):
            return None
        try:
            return now + NAP_RECHECK if self.asleep(now) else None
        except Exception:
            log.warning("reach: the sleep check failed; not holding", exc_info=True)
            return None

    def _awake(self, now: datetime) -> bool:
        """D74: inside quiet hours, he woke this morning and isn't up yet."""
        if self.awake is None or not self.quiet(now):
            return False
        try:
            return bool(self.awake(now))
        except Exception:
            log.warning("reach: the wake check failed; the night's rule stands", exc_info=True)
            return False

    def _decide(self, event: ReachEvent, now: datetime, *, fresh: bool) -> Decision:
        duplicate = bool(fresh and event.dedupe_key
                         and self.store.recently_sent(event.dedupe_key, now - DEDUPE_WINDOW))
        prefs = self.store.prefs(self.budget_default)
        company = prefs.company_until is not None and _utc(prefs.company_until) > now
        meeting, nap, slept = self._meeting(), self._nap(prefs, now), self._asleep_hold(now)
        # A nap keeps its own rule whenever one is on, even under a meeting that ends later (Codex
        # 11/18 on D66: the meeting's text-now rule must not slip a routine item through a nap).
        # The phone's nap (D74) holds by the same rule.
        hold = "nap" if nap is not None else "asleep" if slept is not None else "meeting"
        holds = [t for t in (_utc(meeting), nap, slept) if t is not None]
        until = max(holds) if holds else None
        return decide(event, now, prefs=prefs, sent_today=self.store.sent_since(local_day_start(now)),
                      duplicate=duplicate, quiet=self.quiet(now), meeting_until=until,
                      morning_hour=self.morning_hour, hold=hold,
                      safety_voice_at_night=self.safety_voice_at_night, company=company,
                      awake=self._awake(now))

    def voice_held(self, now: datetime | None = None) -> str | None:
        """Why her voice is held right now (a meeting or a nap), or None. The brief asks before
        it composes, so a held morning doesn't spend a model call on words that would wait."""
        now = now or self.clock()
        if self._meeting() is not None:
            return "meeting"
        if self._nap(self.store.prefs(self.budget_default), now) is not None:
            return "nap"
        if self._asleep_hold(now) is not None:
            return "asleep"
        if self._awake(now):
            return "awake"           # D74: awake in bed, not up: nothing aloud yet
        return None

    def reserve_for_brief(self, since: datetime, until: datetime, *, reason: str = "carried by the morning brief",
                          skip_topics: tuple = (), hold_until: datetime | None = None,
                          written: bool = False) -> list[Reach]:
        """The routine items held since `since` that a brief may carry, reserved for it: each
        waits until `until` (the brief's cutoff), so the watcher can't also send it while she
        composes. Not what has expired or what he's muted since (those the watcher drops), nor
        what another carrier holds right now (exclusive). If the brief never goes, they go on
        their own at `until` (or `hold_until` when given: the overnight note takes everything the
        night held but lets it go at the fixed morning hour). A text_only item is only for a `written`
        carrier: her brief and her hello are said aloud, and have what they carry in front of them."""
        with self.lock:
            now = self.clock()
            muted = muted_topics(self.store.prefs(self.budget_default), now)
            out = []
            for r in self.store.foldable(since, until, now):
                if self._delivered(r.id) or topic_muted(r.topic, muted) or r.topic in skip_topics:
                    continue
                if r.text_only and not written:
                    continue
                if r.expires_at is not None and now >= _utc(r.expires_at):
                    continue
                try:
                    self.store.mark(r.id, now, not_before=hold_until or until, reason=reason)
                except Exception:
                    log.warning("reach %s: couldn't reserve it for the brief; it goes on its own", r.id)
                    continue
                out.append(r)
            return out

    def release_overnight(self) -> str:
        """D74 call 1 (the owner, 11/19): once he's AWAKE (his phone) and before he's up, what she held
        overnight reaches him as quiet text, nothing spoken. The routine items go together in ONE note
        (folded into it, like her brief carries them, so they don't each count against the day);
        what the night held that a note doesn't carry (messages relayed from people, check-ins) is
        made due now and goes on its own, as quiet text too. Once a day: the note's key is on the
        record, and a pass with nothing to carry isn't repeated by this process. Her spoken brief
        later says how many came in (told_quietly)."""
        if self.awake is None:
            return "off"
        now = self.clock()
        day = now.astimezone(EASTERN).date()
        if self._overnight_day == day:
            return "done"
        if not self._awake(now):
            return "not awake"
        key = f"{OVERNIGHT_SOURCE}:{day.isoformat()}"
        if self.store.decided(key, local_day_start(now)):
            self._overnight_day = day
            return "done"
        from aerys_v2.followups import CHECK_IN_TOPICS

        since = datetime.combine(day - timedelta(days=1), time(18), tzinfo=EASTERN).astimezone(timezone.utc)
        # If the note never goes, they go on their own at the fixed morning hour (09:00); past it
        # already (he woke late), within the hour, never tomorrow (Codex 11/19).
        # Everything the night held routinely, whatever window it waits for (13:00 with a brief armed),
        # held until T. The note EXPIRES at the same T (Codex re-check 1): it can only go before T, its
        # items only at or after T, so the two can never both deliver.
        released_at = self._fallback_at(now)
        held = self.reserve_for_brief(since, now + timedelta(days=1), reason=OVERNIGHT_CARRIED,
                                      skip_topics=CHECK_IN_TOPICS, hold_until=released_at, written=True)
        carried = {r.id for r in held}
        released = 0
        with self.lock:
            for r in self.store.waiting(since):
                if r.id in carried or self._delivered(r.id) or not (r.reason or "").startswith("night:"):
                    continue
                try:
                    self.store.mark(r.id, now, not_before=now)
                    released += 1
                except Exception:
                    log.warning("reach %s: couldn't release it at his wake; it goes at its window", r.id)
        self._overnight_day = day
        if not held:
            log.info("reach: he's awake; nothing for an overnight note (%d released)", released)
            return "nothing held"
        # Delivery is at-least-once, like every desk row (Codex 11/19 #2): a note texted whose record then
        # fails, followed by a restart before the retry lands, can go twice. That is the desk's property,
        # not this note's; D74 adds no other path: the note's key is created once a day (decided above),
        # and what it carries is reserved to it alone (foldable's exclusivity) and folded with it.
        outcome = self.reach_out(ReachEvent(
            source=OVERNIGHT_SOURCE, topic=OVERNIGHT_SOURCE, headline=overnight_headline(len(held)),
            detail=overnight_lines(held), brief=True, text_only=True, folds=tuple(carried), dedupe_key=key,
            expires_at=released_at))
        if outcome == "dropped":                      # muted, or refused: what it carried isn't stranded
            self._free_carried(tuple(carried), now)
        log.info("reach: he's awake; overnight note %s (%d carried, %d released)", outcome, len(held), released)
        return outcome

    def _fallback_at(self, now: datetime) -> datetime:
        """The fixed morning hour today, or within the hour when it's already past."""
        day = now.astimezone(EASTERN).date()
        morning = datetime.combine(day, time(self.fixed_morning_hour), tzinfo=EASTERN).astimezone(timezone.utc)
        return morning if morning > now else now + timedelta(hours=1)

    def _free_carried(self, folds: tuple, now: datetime) -> None:
        """Her overnight note won't go (dropped, given up): what it held goes on its own at the fixed
        morning hour, and any other carrier may take it (its reservation is lifted). Only rows still
        reserved to the note."""
        rows = {r.id: r for r in self.store.waiting(now - timedelta(days=2))}
        for rid in folds:
            r = rows.get(rid)
            if r is None or r.reason != OVERNIGHT_CARRIED:
                continue
            # Never later than the hold it already had: freed after its T (the note expired), the item is
            # due now, whichever of the two the watcher reached first.
            at = self._fallback_at(now)
            if r.not_before is not None and _utc(r.not_before) < at:
                at = _utc(r.not_before)
            try:
                self.store.mark(rid, now, not_before=at,
                                reason="the overnight note didn't go: on its own in the morning")
            except Exception:
                log.warning("reach %s: couldn't lift the overnight note's hold; it lapses on its own", rid)

    def _carrier_ended(self, row: Reach, now: datetime) -> None:
        if row.source == OVERNIGHT_SOURCE and row.folds:
            self._free_carried(tuple(row.folds), now)

    def take_back(self, dedupe_key: str, now: datetime, reason: str) -> str:
        """Something else will say what's under this key (the welcome-home hello asks an appointment's
        question itself). Read and, if it's still waiting, withdrawn in ONE step under the delivery
        lock, so it can't be said in between: 'free' (nothing was said or waits), 'taken' (it
        waited and is withdrawn), or 'went' (it was said, or a delivery waiting for its record may
        be it): then it isn't the other's to say."""
        with self.lock:
            states = self.store.statuses(dedupe_key)
            if states & {"sent", "folded"} or ("queued" in states and self.unrecorded):
                return "went"            # said, or carried by a brief that was said
            if "queued" in states:
                return "taken" if self.store.withdraw(dedupe_key, now, reason=reason) else "went"
            return "free"

    def take_over_brief(self, dedupe_key: str, now: datetime, since: datetime, *, reason: str = TAKEN_OVER) -> str:
        """D88: the welcome-home hello carries a morning brief that is still waiting, so he's greeted
        once. In ONE step under the delivery lock, like take_back:
          'went'       a brief under this key was said (at any time: the caller checks how long ago),
                       or a LIVE hello already said it carried (store.carried == 'sent');
          'delivering' a live hello carrying it still waits, or a delivery waiting for its record may
                       be it: someone else greets him;
          'taken'      it waited: withdrawn, and the held items it reserved are freed for the hello to
                       carry (their hold kept, so nothing goes on its own early);
          'free'       nothing waits under this key.
        A 'folded' marker whose carrier died (a hello that was dropped or never written) is ignored, as
        the brief itself ignores it (Codex review of 5bdaab9). Everything is read BEFORE the brief is
        withdrawn, so a failed read changes nothing; once withdrawn, a held item that can't be freed
        still goes on its own at its hold."""
        with self.lock:
            rows = self.store.rows_for(dedupe_key)
            if any(r.status == "sent" for r in rows):
                return "went"
            carried = self.store.carried(dedupe_key, since)
            if carried == "sent":
                return "went"
            if carried == "pending":
                return "delivering"
            waiting = [r for r in rows if r.status == "queued"]
            if not waiting:
                return "free"
            if self.unrecorded:
                return "delivering"
            held = {r.id: r for r in self.store.waiting(now - timedelta(days=2))}
            if not self.store.withdraw(dedupe_key, now, reason=reason):
                return "delivering"          # it moved under us: whoever moved it says it
            for brief in waiting:
                for rid in brief.folds:
                    r = held.get(rid)
                    if r is None or not (r.reason or "").startswith(CARRIED):
                        continue
                    try:
                        self.store.mark(rid, now, reason=FREED_FOR_CARRIER)
                    except Exception:
                        log.warning("reach %s: couldn't free it from the taken-over brief; it goes at its hold", rid)
            return "taken"

    def _delivered(self, rid: int) -> bool:
        """Delivered (or carried by a delivered brief) but not yet recorded: never send it again."""
        return rid in self.unrecorded or any(rid in folds for _, folds in self.unrecorded.values())

    def _settle(self, rid: int, now: datetime, record: dict, folds: tuple = ()) -> None:
        """Record a delivery (and what it carried). Noted first in `unrecorded`, so a failed
        write is retried by the watcher and the delivery itself is never repeated."""
        self.unrecorded[rid] = (record, folds)
        try:
            self.store.settle(rid, now, folds=folds, **record)
            self.unrecorded.pop(rid, None)
        except Exception:
            log.warning("reach %s: delivered, but recording it failed; only the record is retried", rid)

    @staticmethod
    def _through_the_night(item, d: Decision, now: datetime) -> datetime | None:
        """The expiry of a check-in the night holds: never before the morning it waits for (12/24: one about his evening
        expired at 01:15, held until he was up, so an evening at home was never asked about)."""
        if item.source != CHECK_IN_SOURCE or item.expires_at is None or not d.reason.startswith("night:"):
            return item.expires_at
        return max(_utc(item.expires_at), next_local(now, LATE_MORNING_H), _utc(d.not_before or now) + timedelta(hours=1))

    def record_held(self, event: ReachEvent, reason: str):
        """D70: a follow-up held before it reached the desk (a tool-less turn that claimed an act) goes on
        the record as dropped, with her words and why, so it is never silent."""
        now = self.clock()
        row = self.store.add(event, now, status="dropped", reason=f"held: {reason}", not_before=None)
        log.info("reach %s (%s): held: %s", row.id, event.source, reason)
        return row

    def would_take(self, event: ReachEvent) -> bool:
        """Would this reach him if it came now, aloud or written (nothing is sent or written down)? Asked before the work of composing it."""
        try:
            return self._decide(event, self.clock(), fresh=True).action == "send"
        except Exception as e:  # noqa: BLE001
            log.warning("reach: couldn't tell whether it would go (%s); taken as no", type(e).__name__)
            return False

    def reach_out(self, event: ReachEvent) -> str:
        if event.urgency not in URGENCIES or not event.headline.strip():
            raise ValueError("a reach-out needs a headline and a known urgency")
        with self.lock:
            now = self.clock()
            d = self._decide(event, now, fresh=True)
            if d.action == "drop":
                row = self.store.add(event, now, status="dropped", reason=d.reason, not_before=None)
                log.info("reach %s (%s): dropped: %s", row.id, event.source, d.reason)
                # "duplicate" = the desk already holds this one (sent, or queued for its window):
                # a caller retrying the same item (a ticket relay whose own record failed) has
                # been heard, not refused.
                return "duplicate" if d.reason == "already sent" else "dropped"
            if d.action == "queue":
                event = replace(event, expires_at=self._through_the_night(event, d, now))
            # Written BEFORE any attempt: a crash mid-delivery leaves it queued, never lost.
            row = self.store.add(event, now, status="queued", reason=d.reason,
                                 not_before=d.not_before if d.action == "queue" else None)
            if d.action == "queue":
                log.info("reach %s (%s): queued: %s", row.id, event.source, d.reason)
                return "queued"
            return self._attempt(row, d, now)

    def _take_rest(self, row: Reach, now: datetime) -> dict:
        """What didn't go of a long text is a message of its own, tried until it lands (#355); it is written down together
        with the record that the start went (_settle), so neither stands without the other. It goes to where the start
        went, never aloud, and he asked for nothing new: outside his number a day and his mutes. {} when all of it went. Taken once: a second call finds nothing."""
        rest = self.deliverer.take_rest()
        if rest is None:
            return {}
        surface, text = rest
        if row.source != REST:
            text = REST_LEAD.format(at=now.astimezone(EASTERN).strftime("%I:%M %p").lstrip("0")) + "\n\n" + text
        log.warning("reach %s (%s): only its start went; the rest is queued", row.id, row.source)
        return {"rest": (ReachEvent(source=REST, topic=row.topic, headline=text, urgency=row.urgency, owed=True, text_only=True,
                                    text_to=surface, dedupe_key=f"rest:{row.id}"), "the rest of a long text", now + FAIL_BACKOFF[0])}

    def _attempt(self, row: Reach, d: Decision, now: datetime, *, rechecked: bool = False) -> str:
        result = self.deliverer.deliver(row, d)
        rest = self._take_rest(row, now)           # only ever beside a text that went: "sent" below
        if result.status == "expired":
            # Its window closed while the desk worked on it (the first send and every retry come here):
            # never sent; an overnight note frees what it carried, which goes at its own time.
            now = self.clock()
            self.store.mark(row.id, now, status="dropped", reason="expired before its window")
            self._carrier_ended(row, now)
            log.info("reach %s (%s): expired before its window", row.id, row.source)
            return "dropped"
        if result.status == "unsaid":
            self.store.mark(row.id, self.clock(), status="dropped", reason="of that very minute, and it could be neither said nor written")
            log.info("reach %s (%s): neither said nor written there and then, so not at all", row.id, row.source)
            return "dropped"
        if result.status == "recheck":
            # Speech was allowed when decided, not any more: decide again with the fresh clock.
            now = self.clock()
            if rechecked and row.source in THIS_MINUTE:
                self.store.mark(row.id, now, status="dropped", reason="of that very minute, and the window changed twice")
                return "dropped"
            if rechecked:
                self.store.mark(row.id, now, not_before=now + BUSY_RETRY, reason="the window changed; retrying")
                return "queued"
            d2 = self._decide(row.event(), now, fresh=False)
            if d2.action == "drop":
                self.store.mark(row.id, now, status="dropped", reason=d2.reason)
                self._carrier_ended(row, now)
                return "dropped"
            if d2.action == "queue":
                self.store.mark(row.id, now, not_before=d2.not_before, reason=d2.reason,
                                expires_at=self._through_the_night(row, d2, now))
                return "queued"
            return self._attempt(row, d2, now, rechecked=True)
        if result.status == "sent":
            record = dict(status="sent", delivered_at=now, surface=result.surface, silent=d.silent,
                          spoken_at=now if result.spoken else None, dm_at=now if result.texted else None,
                          attempts=row.attempts + 1, **rest)
            self._settle(row.id, now, record, tuple(row.folds))   # the items it carried went with it
            try:
                if row.source != REST:       # her thread took the whole message with its start
                    self.said(row, row.headline + (f"\n\n{row.detail}" if row.detail else ""))
            except Exception:
                log.warning("reach %s: delivered, but her thread didn't take the note", row.id, exc_info=True)
            log.info("reach %s (%s): sent via %s%s", row.id, row.source, result.surface, " (quiet)" if d.silent else "")
            return "sent"
        if result.status == "wait":
            self.store.mark(row.id, now, not_before=d.not_before, reason="meeting: waits for the window")
            return "queued"
        if result.status == "busy":
            self.store.mark(row.id, now, not_before=now + BUSY_RETRY, reason="the room was mid-conversation")
            return "queued"
        if result.status == "away":
            self.store.mark(row.id, now, not_before=now + ROOM_WAIT, reason=f"waits for him in the {row.room}")
            return "queued"
        # Never given up (12/24: a message somebody asked her to pass on was dropped after two hours without Discord, and
        # neither of them heard). What has its own expiry ends there (tick); the rest is tried every half hour.
        attempts = row.attempts + 1
        backoff = FAIL_BACKOFF[min(attempts - 1, len(FAIL_BACKOFF) - 1)]
        self.store.mark(row.id, now, not_before=now + backoff, attempts=attempts,
                        reason=f"delivery failed; retrying in {int(backoff.total_seconds() // 60)} min")
        return "queued"

    def tick(self) -> dict:
        """The watcher's pass: deliver what's due, and text a copy of what he didn't answer."""
        out = {"sent": 0, "queued": 0, "dropped": 0, "duplicate": 0, "copied": 0, "heard": 0}
        try:
            self.release_overnight()            # D74: takes the lock itself; logs what it did
        except Exception:
            log.warning("reach: the overnight note failed this pass; retried next", exc_info=True)
        with self.lock:
            now = self.clock()
            for rid, (record, folds) in list(self.unrecorded.items()):   # delivered; only the record is owed
                try:
                    self.store.settle(rid, now, folds=folds, **record)
                    self.unrecorded.pop(rid, None)
                except Exception:
                    log.warning("reach %s: the record still won't land; retried next pass", rid)
            for row in self.store.due(now):
                if self._delivered(row.id):            # sent already (or carried): never delivered twice
                    continue
                now = self.clock()                     # per row: a slow delivery can cross 21:00
                if row.source in THIS_MINUTE:          # left by a restart in mid-sentence: it may have been heard, and its moment is over
                    self.store.mark(row.id, now, status="dropped", reason="of that very minute, and its moment is over")
                    continue
                if row.expires_at and _utc(row.expires_at) <= now and not row.owed:
                    self.store.mark(row.id, now, status="dropped", reason="expired before its window")
                    self._carrier_ended(row, now)          # an expired overnight note frees what it carried
                    out["dropped"] += 1
                    continue
                d = self._decide(row.event(), now, fresh=False)
                if d.action == "drop":
                    self.store.mark(row.id, now, status="dropped", reason=d.reason)
                    self._carrier_ended(row, now)
                    out["dropped"] += 1
                elif d.action == "queue":
                    self.store.mark(row.id, now, not_before=d.not_before, reason=d.reason,
                                    expires_at=self._through_the_night(row, d, now))
                    out["queued"] += 1
                else:
                    told = self._told_meanwhile(row)
                    if told == "all":
                        self.store.mark(row.id, now, status="dropped", reason=TOLD_MEANWHILE)
                        self._carrier_ended(row, now)
                        log.info("reach %s (%s): %s", row.id, row.source, TOLD_MEANWHILE)
                        out["dropped"] += 1
                        continue
                    if told:
                        # Never said to him twice; what she left out still reaches him, and a step he has to take
                        # also buzzes his phone. (A night or meeting decision is already quiet: it stands.)
                        self.store.mark(row.id, now, reason=TOLD_IN_PART)
                        log.info("reach %s (%s): %s", row.id, row.source, TOLD_IN_PART)
                        if d.voice == "ok":
                            d = (Decision("send", TOLD_IN_PART, voice="notify") if told == "step"
                                 else Decision("send", TOLD_IN_PART, silent=True, voice="reroute"))
                    out[self._attempt(row, d, now)] += 1
            if self.replied_since is not None:
                for row in self.store.awaiting_reply(now - self.follow_through_after, now - FOLLOW_THROUGH_FOR,
                                                     detail_after=now - DETAIL_FOR):
                    if self._delivered(row.id):
                        continue
                    if row.source in THIS_MINUTE:     # never "in case you missed it"
                        self.store.mark(row.id, now, acked_at=now)
                        continue
                    try:
                        # A brief is never re-sent as "in case you missed it" (his phone has
                        # Kael's); only its text part, if that didn't land.
                        heard = True if row.brief else self.replied_since(_utc(row.spoken_at))
                        # "this follow up message is also silly" (11/15 20:25): he tapped her Approve
                        # after she spoke, and her Discord note had reached him; the copy went anyway.
                        if not heard and self.seen_otherwise is not None:
                            heard = bool(self.seen_otherwise(row))
                    except Exception:
                        log.warning("reach: reply check failed; no copy this pass", exc_info=True)
                        continue
                    if heard and not row.detail:
                        self.store.mark(row.id, now, acked_at=now)
                        out["heard"] += 1
                        continue
                    # Not answered: a copy. Answered but the detail never went (its text failed
                    # after the speech): the detail alone, he heard the headline.
                    copy = (row.detail if heard else f"{MISSED_PREFIX} {text_copy(row.headline, row.detail)}")
                    quiet_copy = self.quiet(now) and row.urgency != "safety"   # a warning still buzzes
                    try:
                        self.deliverer.text(self.deliverer.text_surface, copy, quiet_copy)
                    except Exception:
                        log.warning("reach %s: the text copy failed; retried next pass", row.id)
                        continue
                    rest = self._take_rest(row, now)
                    # He doesn't get Discord notifications (11/08): a copy of something he missed also
                    # pings his phone, watch and glasses, unless it's meant to be quiet.
                    if not heard and not quiet_copy and self.deliverer.notify is not None:
                        try:
                            self.deliverer.notify(row.headline, copy)
                        except Exception:
                            log.warning("reach %s: the copy's notification didn't confirm (the text went)", row.id)
                    # first noted: a failed record must not mean a second copy
                    self._settle(row.id, now, {"dm_at": now, **({"acked_at": now} if heard else {}), **rest})
                    out["copied"] += 1
        return out

    def _told_meanwhile(self, row: Reach) -> str:
        """"all", "part", "step" or "" (already_told.py). Not known: "", so it goes as it always did."""
        if self.already_told is None:
            return ""
        try:
            return self.already_told(row) or ""
        except Exception:
            log.warning("reach %s: couldn't check whether she already told him; it goes", row.id, exc_info=True)
            return ""

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick()
        log.info("reach-out desk up | every %d s", TICK_S)
        tick_forever(self.tick, TICK_S, "reach desk", log, wake=self.wake)


def start_reach_desk(desk: "ReachDesk | None") -> threading.Thread | None:
    if desk is None:
        return None
    thread = threading.Thread(target=desk.run_forever, daemon=True, name="reach-desk")
    thread.start()
    return thread
