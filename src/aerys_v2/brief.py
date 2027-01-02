"""Her morning brief: spoken in the office, the first time the house places him there after
he's up (board #176, Stage 2).

The owner, 2026-11-08: Kael's HA brief stays on his phone and watch ("since hers is over
voice and yours is on my phone/watch it is extremely helpful because im groggy af till i
have coffee in me"), and "her voice morning brief hits in the office when she first detects
me in there after waking ... this way im more awake and it doesnt impact [his wife]".

Once a day, from START until CUTOFF (Eastern), when all of these hold:
  1. the house has settled him in the brief's room, and motion there backs his phone up
     (the settled room's 'confirmed': a phone left charging there overnight is not him);
  2. he's up: one of the wake signals moved this morning (Kael's HA brief fired, his watch
     came on) or he's talked to her since START; from SOLO on, the room alone will do;
  3. nothing holds her voice (a meeting, a nap).
She composes it from facts only (the day's weather, what's left on today's calendar with
work meetings by time and title only, what she held or sent quietly overnight) and hands it to the
desk pinned to that room, outside the budget, carrying the items held overnight so they
don't also go out one by one. If her words can't be had, a plain version goes. Past CUTOFF
there's no brief; anything still held then goes on its own.

Her evening heads-up (EveningHeadsUp, below) is the brief's short sibling: once an evening,
before quiet hours, the first time the house places him in a room with a speaker that isn't
the bedroom, a sentence or three about TOMORROW, and only when tomorrow has something worth
the words (an early start, something personal on the calendar, rain). A quiet tomorrow gets
no heads-up at all: the owner's word for the brief he liked was "not noisy".

What she says is the private part: never logged.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Callable

from aerys_v2.followups import CHECK_IN_TOPICS, DATA_ONLY
from aerys_v2.reach import (EASTERN, OVERNIGHT_SOURCE, ReachEvent, basis_of, muted_topics, stamped,
                            told_quietly)
from aerys_v2.ticker import tick_forever

log = logging.getLogger(__name__)

TICK_S = 60
SOURCE = "brief"
TOPIC = "brief"          # he can mute it in words, like any topic (tools/reach_prefs.py)

#: A quiet night goes unsaid (Chris 11/20 08:41: "can you have her not include it unless there is
#: something of value? it does feel like noise tbh"); see facts_text's empty overnight line.
BRIEF_PROMPT = (
    "\n\n[Your morning brief] Chris just walked into his office. He's up, but groggy until "
    "he's had coffee. Give him his morning brief out loud: two to five short sentences, warm, "
    "first person, your own voice, the most useful thing first. Use ONLY the facts below and "
    "never add any: no weather, plans or news that aren't listed. Say times the way people say "
    "them (\"ten thirty\"). Work meetings carry their titles: say how many and when, and name one by its title when it matters. If "
    "something came in overnight, say so in a few words; the details are in his messages. If "
    "nothing did, leave it out: don't say so. Lean toward showing him: when there's a day to see (today's "
    "meetings as a timeline, the weather with the live radar), put it up with show_card first, with an "
    "\"I want to show you\" feel; it's never required, and what you say stays the same. Each "
    "overnight note carries the time it happened: it is how things stood THEN, so say it as what "
    "happened, never as how things are now. "
    "Nothing to read off a screen: no lists, no markdown, no emoji. Reply with ONLY what to say."
)

#: D56 (11/15): when her words come from her own turn (wakeups.her_turn_for), she has her tools and
#: decides what to look at before she speaks. His words: "she needs to be able to DECIDE to look at HA
#: or what have you at the time she plans to do the daily call ... we need to stop treating her like
#: a child." Nothing here names a device: what to check is hers.
TURN_TEACHING = (
    "\n\nThis is your own turn, with your usual tools in hand. The facts below were gathered a moment "
    "ago; what came in earlier carries the time it happened and may have changed since. Before you say "
    "how anything stands now, check it if you can, the way you would if he'd asked you (your house "
    "reads, your connections, a search). What you check yourself counts as a fact. Don't narrate the "
    "checks. If you change anything in the house while you're at it, he'll get a line about it in "
    "writing; say it too if it matters."
)
#: How long he waits for her own turn before the plain version goes (he's standing in the room).
TURN_WALL_S = 90.0


@dataclass
class Reading:
    room: str = ""                  # the settled room, lowercased ('' when unknown or away)
    confirmed: bool = False         # motion in that room backs his phone up
    woke_at: datetime | None = None # the latest wake signal this morning, if any


@dataclass
class Facts:
    weather: str = ""
    events: list = field(default_factory=list)    # '10:00 AM to 10:30 AM: the work meeting "Sprint review"', ...
    held: list = field(default_factory=list)      # Reach rows held overnight: the brief carries them
    quiet: list = field(default_factory=list)     # Reach rows already sent as quiet text overnight
    first_at: datetime | None = None              # the day's first timed event
    personal: int = 0                             # events from his personal calendars
    wet: bool = False                             # rain (or worse) in the forecast
    complete: bool = True                         # every source answered (else "quiet" may be a gap)
    unread: int = 0                               # calendars that didn't answer: "nothing on it" would be a guess
    promises: list = field(default_factory=list)  # #259: her open promises to him, newest first (<= 3)
    closed: list = field(default_factory=list)    # D101: closes he hasn't been told about: {"id", "text", "how"}


def built_from(text_of, facts, compose) -> str:
    """basis_of, plus what her nightly look back can't see otherwise: that she had their recent talk in front of her, and
    what she did in that turn before she spoke. Without the second she doubted "I put your day up on screen" two nights
    in a row (12/31, 1/1), and it had been up both times."""
    out = basis_of(text_of, facts)
    if getattr(compose, "talked", False) is True:
        out += "\n(You also had what he and you said since the day before in front of you.)"
    did = getattr(compose, "did", None)
    if isinstance(did, list) and did:
        out += "\nWhat you did yourself in that turn, before you said it:\n" + "\n".join(f"- {line}" for line in did)
    return out


def _at(day: date, hour: int) -> datetime:
    return datetime.combine(day, time(hour), tzinfo=EASTERN).astimezone(timezone.utc)


def calendar_facts(facts: Facts, name: str) -> str:
    """The calendar's own line. 12/24: a calendar that couldn't be read was told to him as an empty day."""
    if facts.events:
        return name + (": (one calendar couldn't be read, so this may not be all; say so)" if facts.unread else ":")
    if facts.unread:
        return f"{name}: couldn't be read (never say it's empty: look yourself if you can, or say you couldn't read it)"
    return f"{name}: nothing"


def plain_brief(facts: Facts) -> str:
    """The brief without her words (the model failed or answered nothing): the facts, plainly."""
    parts = ["Good morning."]
    if facts.weather:
        parts.append(f"Today: {facts.weather.rstrip('.')}.")
    if facts.events:
        when, _, what = facts.events[0].partition(": ")
        first = f"{what} at {when.split(' to ')[0]}" if what and not when.startswith("all day") else facts.events[0]
        more = len(facts.events) - 1
        parts.append(f"First up, {first}" + (f", and {more} more after that." if more else "."))
    elif facts.unread:
        parts.append("I couldn't read your calendar this morning, so check it yourself.")
    else:
        parts.append("Nothing on the calendar for the rest of today.")
    # Her overnight note (D74) is one message carrying several: count what it carried.
    overnight = len(facts.held) + sum(max(len(getattr(r, "folds", ()) or ()), 1)
                                      if getattr(r, "source", "") == OVERNIGHT_SOURCE else 1 for r in facts.quiet)
    if overnight == 1:
        parts.append("One thing came in overnight; it's in your messages.")
    elif overnight:
        parts.append(f"{overnight} things came in overnight; they're in your messages.")
    return " ".join(parts)


#: D101: how many closed promises the brief names before it counts the rest.
CLOSED_SHOWN = 3


def closed_promises_line(facts: Facts) -> str:
    """D101 (Chris 11/25 12:54): what she closed since yesterday's brief, said by code after her words so it is
    never left out. Empty when she closed nothing."""
    closed = [c for c in (facts.closed or []) if isinstance(c, dict) and c.get("text")]
    if not closed:
        return ""
    shown = "; ".join(f"{_in_her_voice(c['text'])} ({c.get('how') or 'closed'})" for c in closed[:CLOSED_SHOWN])
    more = len(closed) - CLOSED_SHOWN
    return f"Promises I closed since yesterday: {shown}" + (f"; and {more} more." if more > 0 else ".")


#: The extractor writes her promises about her ("Aerys promised to tell him…"); the brief says them as hers.
_ABOUT_HER = re.compile(r"^aerys (?:promised|said (?:she(?:'d| would| will)|she'll))\s+(?:to\s+)?", re.I)


def _in_her_voice(text: str) -> str:
    text = " ".join(str(text or "").split()).split(" -- ", 1)[0].rstrip(".")     # what it was, not how it came up
    hers = _ABOUT_HER.sub("", text, count=1)
    return re.sub(r"^Aerys\b", "I", hers) if hers == text else hers or text


#: The desk took the line: an owed text is durable once queued, so these count as told.
TOLD_OUTCOMES = ("sent", "queued", "duplicate")


def tell_closed_promises(desk, facts: Facts, told: Callable[[list], None] | None, *, key: str) -> str:
    """D101: the promises she closed reach him as their own owed text at the brief, the way report_house
    carries her house changes: never riding on a brief that might expire unsaid. Marked told only once the
    desk took it; a refusal leaves them untold for the next brief. Returns the desk's outcome ('' if none)."""
    line = closed_promises_line(facts)
    if not line:
        return ""
    ids = sorted(str(c["id"]) for c in facts.closed if isinstance(c, dict) and c.get("id"))
    # Codex 11/25 r2: the delivery is THIS batch (a hash of its ids), so "duplicate" can only mean these same
    # closes were already handed over; another batch the same morning (the hello taking over) goes on its own.
    batch = hashlib.sha1(",".join(ids).encode("utf-8")).hexdigest()[:10]
    try:
        outcome = desk.reach_out(ReachEvent(source=SOURCE, topic=TOPIC, owed=True, text_only=True,
                                            headline=line, dedupe_key=f"{key}:promises:{batch}"))
    except Exception:
        log.warning("brief: telling him her closed promises failed; they stay untold", exc_info=True)
        return "failed"
    if outcome in TOLD_OUTCOMES and told is not None:
        try:
            told([c["id"] for c in facts.closed if isinstance(c, dict) and c.get("id")])
        except Exception:
            log.warning("brief: marking her closed promises told failed; they may be named again", exc_info=True)
    return outcome


def facts_text(facts: Facts) -> str:
    """The facts as the model reads them."""
    ours = []
    lines = [f"Weather today: {facts.weather or 'unknown (say nothing about it)'}"]
    lines.append(calendar_facts(facts, "Left on today's calendar"))
    lines += [f"- {e}" for e in facts.events]
    if facts.held or facts.quiet:
        lines.append("Came in overnight, each with the time it happened (the details are in his messages):")
        lines += [f"- {stamped(r)}" for r in [*facts.held, *facts.quiet]]
    else:
        lines.append("Came in overnight: nothing (say nothing about it)")
    if facts.promises:
        # 12/16: "I'll nudge you before it's time to head out", from one of these lines, with nothing set to do it.
        ours.append("The things you said you'd do for him are at the end (yours; mention one only if it's due today or "
                    "clearly useful now, never list them all, and never as though he asked again). None of these happens "
                    "by itself: if one is for later today, see whether it's already set (your wake_me and check_back "
                    "lists), and if it isn't, set it with wake_me before you say you will. Or simply tell him now.\n\n")
        lines.append("Things you said you'd do for him:")
        lines += [f"- {p}" for p in facts.promises]
    # DATA_ONLY as in every other message of hers (12/24): anyone can send him an invite, and its title is in here.
    return "".join(ours) + DATA_ONLY + "\n".join(lines)


def report_house(desk, did: list | None, *, source: str, topic: str, key: str) -> None:
    """D54 on her own turns: what she changed in the house while composing reaches him as its own owed
    text, never tied to that moment's room or window (a brief that expires unsaid can't lose it; Codex
    11/15)."""
    if not did:
        return
    from aerys_v2.wakeups import _house_line

    try:
        desk.reach_out(ReachEvent(source=source, topic=topic, owed=True, text_only=True,
                                  headline=_house_line(list(did), "While I put that together, in the house: "),
                                  dedupe_key=f"{key}:house"))
    except Exception:
        log.warning("%s: couldn't report the house changes she made", source, exc_info=True)


def held_detail(held: list) -> str:
    """What the brief carries as text: the items held overnight, in full (detail is never spoken)."""
    if not held:
        return ""
    items = [f"- {stamped(r)}" + (f"\n  {r.detail}" if r.detail else "") for r in held]
    return "Held for you overnight:\n" + "\n".join(items)


#: A brief that couldn't be said this long after it was written is written again when it can be.
REWRITE_AFTER, REWRITE_BUSY_AFTER = timedelta(minutes=10), timedelta(hours=1)
REWRITTEN = "waited too long: written again when it can be said"


class MorningBrief:
    """tick() -> what happened this pass (logged, never the words). Every leg is injected."""

    def __init__(self, desk, *, read: Callable[[], Reading],
                 gather: Callable[[datetime, list, list], Facts],
                 compose: Callable[[Facts], str],
                 replied_since: Callable[[datetime], bool] | None = None,
                 room: str = "office", start_hour: int = 5, solo_hour: int = 8, cutoff_hour: int = 13,
                 clock: Callable[[], datetime] | None = None,
                 promises_told: Callable[[list], None] | None = None):
        if not (0 <= start_hour <= solo_hour <= cutoff_hour <= 24):
            raise ValueError("brief hours must run start <= solo <= cutoff")
        self.desk, self.read, self.gather, self.compose = desk, read, gather, compose
        self.replied_since = replied_since
        self.room = room.strip().lower()
        self.start_hour, self.solo_hour, self.cutoff_hour = start_hour, solo_hour, cutoff_hour
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.done: date | None = None   # the day this process already handed a brief to the desk
        # Shared with the welcome-home hello (welcome.py), which may carry the brief: one of them
        # decides and composes at a time, so the brief is never said twice.
        self.lock = threading.Lock()
        # defer(now) -> True while the welcome-home hello waits for him to settle after a trip (welcome.py
        # sets it): the hello carries the brief, so the brief doesn't race it to his room.
        self.defer: Callable[[datetime], bool] | None = None
        self.promises_told = promises_told    # D101: marks the closes the brief named
        self.waiting: date | None = None      # today's brief is with the desk and hasn't been said yet

    def _up(self, reading: Reading, since: datetime) -> bool:
        if reading.woke_at is not None and reading.woke_at >= since:
            return True
        if self.replied_since is None:
            return False
        try:
            return self.replied_since(since)
        except Exception:
            log.warning("brief: reply check failed; not counting it as up", exc_info=True)
            return False

    def tick(self) -> str:
        with self.lock:
            return self._tick()

    def _taken_back(self, key: str, now: datetime, start: datetime) -> bool:
        """12/21 (her own note): written at 09:00, held through his meetings, said at 11:10 as written: "the huddle is
        at ten". One still waiting for its moment is taken back, and she writes it again when it can be said: after
        ten minutes when a meeting, a nap or his leaving the room holds it, an hour when the room is busy. One the speaker can't deliver is
        left alone (writing it again wouldn't help). The desk's own take-over does it, so a brief being said, or said
        and not yet recorded, is never pulled, and what the night held is free for whoever greets him next."""
        rows = self.desk.store.rows_for(key)
        if rows and rows[-1].status == "dropped" and rows[-1].reason == REWRITTEN:
            return True                                # taken back already, and the answer to that was lost
        waiting = [r for r in rows if r.status == "queued" and r.created_at and not r.attempts
                   and now - r.created_at >= (REWRITE_AFTER if (r.reason or "").startswith(("meeting:", "nap:", "asleep:", "waits for him"))
                                              else REWRITE_BUSY_AFTER)]
        if not waiting or self.desk.take_over_brief(key, now, start, reason=REWRITTEN) != "taken":
            return False
        log.info("brief: waited too long to be said as written; she'll write it again")
        return True

    def _tick(self) -> str:
        now = self.clock()
        local = now.astimezone(EASTERN)
        day = local.date()
        if not (self.start_hour <= local.hour < self.cutoff_hour):
            return "outside the window"
        start, cutoff = _at(day, self.start_hour), _at(day, self.cutoff_hour)
        key = f"brief:{day.isoformat()}"
        store = self.desk.store
        if self.waiting == day:
            if self._taken_back(key, now, start):
                self.waiting = self.done = None
            elif not any(r.status == "queued" for r in store.rows_for(key)):
                self.waiting = None                    # it was said (or let go): nothing more to look at
        if self.done == day:
            return "done"
        if store.recently_sent(key, start):           # given (or waiting on a busy room) before a restart
            self.done = self.waiting = day
            return "done"
        # Carried by the welcome-home hello (welcome.py): done once that's said; while it waits
        # for its room the brief waits too; if it never goes, the brief is free to go on its own.
        carried = store.carried(key, start)
        if carried == "sent":
            self.done = day
            return "done"
        if carried == "pending":
            return "carried by the welcome-home hello"
        if TOPIC in muted_topics(store.prefs(self.desk.budget_default), now):
            return "muted"
        try:
            deferring = self.defer is not None and self.defer(now)
        except Exception:
            log.warning("brief: couldn't ask the welcome-home hello; going on", exc_info=True)
            deferring = False
        if deferring:
            return "waiting for the welcome-home hello"
        try:
            reading = self.read()
        except Exception:
            log.warning("brief: can't read the house this pass", exc_info=True)
            return "no reading"
        if reading.room != self.room or not reading.confirmed:
            return f"not in the {self.room}"
        if local.hour < self.solo_hour and not self._up(reading, start):
            return "not up yet"
        held_by = self.desk.voice_held(now)
        if held_by:
            return f"held: {held_by}"
        since = _at(day - timedelta(days=1), 18)       # "overnight": since yesterday evening
        # Reserved first: what it will carry can't also go out on its own while she composes.
        # Never a check-in (a question with its own life, followups.py): it goes on its own.
        held = self.desk.reserve_for_brief(since, cutoff, skip_topics=CHECK_IN_TOPICS)
        # Never a text_only one out loud, not even in the brief (email); her overnight note only counts.
        quiet = told_quietly(store.sent_quietly(since), self.desk.replied_since)
        try:
            facts = self.gather(now, held, quiet)
        except Exception:
            log.warning("brief: gathering the day failed; going with what she holds", exc_info=True)
            facts = Facts(held=held, quiet=quiet, complete=False, unread=1)
        text = ""
        try:
            text = (self.compose(facts) or "").strip()
        except Exception:
            log.warning("brief: her words failed; the plain version goes", exc_info=True)
        if not text:
            text = plain_brief(facts)
        written = len(store.rows_for(key))             # what she changed while writing it again is reported too
        report_house(self.desk, getattr(self.compose, "house", None), source=SOURCE, topic=TOPIC,
                     key=f"{key}:{written + 1}" if written else key)
        outcome = self.desk.reach_out(ReachEvent(
            source=SOURCE, topic=TOPIC, headline=text, detail=held_detail(held), room=self.room,
            brief=True, folds=tuple(r.id for r in held), dedupe_key=key, expires_at=cutoff,
            basis=built_from(facts_text, facts, self.compose)))
        tell_closed_promises(self.desk, facts, self.promises_told, key=key)   # D101: never left to her words
        self.done = day        # whatever the desk said, once a day: never a model call a minute
        self.waiting = day if outcome == "queued" else None
        log.info("brief %s: %s (%d held, %d quiet)", day, outcome, len(held), len(quiet))
        return outcome

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick()
        log.info("morning brief armed | %s, %02d:00-%02d:00", self.room, self.start_hour, self.cutoff_hour)
        tick_forever(self.tick, TICK_S, "brief", log)


def start_morning_brief(brief: "MorningBrief | None") -> threading.Thread | None:
    if brief is None:
        return None
    thread = threading.Thread(target=brief.run_forever, daemon=True, name="morning-brief")
    thread.start()
    return thread


# --- the evening heads-up --------------------------------------------------------------------

EVENING_SOURCE = "evening"
EVENING_TOPIC = "evening"

EVENING_PROMPT = (
    "\n\n[Your evening heads-up] It's evening and Chris is home. Give him a heads-up about "
    "TOMORROW, out loud: one to three short sentences, warm, first person, your own voice, the "
    "thing he'd most want to know first (an early start, something personal on the calendar, "
    "rain). Use ONLY the facts below and never add any. Say times the way people say them. Work "
    "meetings carry their titles: how many and when, and one by its title when it matters. Nothing to read off a screen: no "
    "lists, no markdown, no emoji. Lean toward showing him: when there's something to see (tomorrow's "
    "meetings with their times and titles, a bit of the weather), put it up with show_card first; it's never "
    "required, and what you say stays the same. Reply with ONLY what to say."
)


def worth_saying(facts: Facts, *, early_hour: int = 10) -> bool:
    """Tomorrow earns a heads-up with an early start, anything personal, or rain."""
    early = facts.first_at is not None and facts.first_at.astimezone(EASTERN).hour < early_hour
    return early or facts.personal > 0 or facts.wet


def plain_evening(facts: Facts) -> str:
    parts = ["Heads-up for tomorrow:"]
    if facts.events:
        when, _, what = facts.events[0].partition(": ")
        parts.append((f"{what} at {when.split(' to ')[0]}" if what and not when.startswith("all day")
                      else facts.events[0]) + (f", and {len(facts.events) - 1} more." if len(facts.events) > 1 else "."))
    if facts.weather:
        parts.append(f"Weather: {facts.weather.rstrip('.')}.")
    return " ".join(parts)


def evening_facts_text(facts: Facts) -> str:
    lines = [f"Tomorrow's weather: {facts.weather or 'unknown (say nothing about it)'}"]
    lines.append(calendar_facts(facts, "Tomorrow's calendar"))
    lines += [f"- {e}" for e in facts.events]
    return DATA_ONLY + "\n".join(lines)


class EveningHeadsUp:
    """tick() -> what happened this pass. Once an evening, in a room with a speaker that isn't
    the bedroom, before quiet hours, and only when tomorrow is worth a heads-up."""

    def __init__(self, desk, *, read: Callable[[], Reading], gather: Callable[..., Facts],
                 compose: Callable[[Facts], str], rooms: tuple = ("office", "kitchen"),
                 start_hour: int = 19, quiet_start_hour: int = 21, early_hour: int = 10,
                 clock: Callable[[], datetime] | None = None):
        self.desk, self.read, self.gather, self.compose = desk, read, gather, compose
        self.rooms = tuple(r.strip().lower() for r in rooms if r.strip() and r.strip().lower() != "bedroom")
        self.start_hour, self.quiet_start_hour, self.early_hour = start_hour, quiet_start_hour, early_hour
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.done: date | None = None

    def tick(self) -> str:
        now = self.clock()
        local = now.astimezone(EASTERN)
        day = local.date()
        # Never into quiet hours: it must be SAID by five minutes before they start.
        cutoff = _at(day, self.quiet_start_hour) - timedelta(minutes=5)
        if not (_at(day, self.start_hour) <= now < cutoff):
            return "outside the window"
        if self.done == day:
            return "done"
        key = f"{EVENING_SOURCE}:{day.isoformat()}"
        store = self.desk.store
        if store.recently_sent(key, _at(day, 0)) or store.decided(key, _at(day, 0)):
            self.done = day
            return "done"
        if EVENING_TOPIC in muted_topics(store.prefs(self.desk.budget_default), now):
            return "muted"
        try:
            reading = self.read()
        except Exception:
            log.warning("evening: can't read the house this pass", exc_info=True)
            return "no reading"
        if reading.room not in self.rooms or not reading.confirmed:
            return "not in a room for it"
        held_by = self.desk.voice_held(now)
        if held_by:
            return f"held: {held_by}"
        try:
            facts = self.gather(now, [], [], day=day + timedelta(days=1))
        except Exception:
            log.warning("evening: gathering tomorrow failed; no heads-up tonight", exc_info=True)
            self.done = day
            return "no facts"
        if not worth_saying(facts, early_hour=self.early_hour):
            if not facts.complete:                # a source didn't answer: a gap, not a quiet day
                return "incomplete reading"
            # A quiet tomorrow: nothing said, and recorded so a restart doesn't ask again.
            try:
                store.add(ReachEvent(source=EVENING_SOURCE, topic=EVENING_TOPIC, headline="(a quiet tomorrow)",
                                     brief=True, dedupe_key=key), now, status="dropped",
                          reason="nothing worth a heads-up", not_before=None)
            except Exception:
                log.warning("evening: couldn't record the quiet evening; this process remembers it", exc_info=True)
            self.done = day
            log.info("evening %s: nothing worth a heads-up", day)
            return "nothing worth saying"
        text = ""
        try:
            text = (self.compose(facts) or "").strip()
        except Exception:
            log.warning("evening: her words failed; the plain version goes", exc_info=True)
        if not text:
            text = plain_evening(facts)
        report_house(self.desk, getattr(self.compose, "house", None), source=EVENING_SOURCE, topic=EVENING_TOPIC,
                     key=key)
        outcome = self.desk.reach_out(ReachEvent(
            source=EVENING_SOURCE, topic=EVENING_TOPIC, headline=text, room=reading.room, brief=True,
            dedupe_key=key, expires_at=cutoff, basis=built_from(evening_facts_text, facts, self.compose)))
        self.done = day
        log.info("evening %s: %s", day, outcome)
        return outcome

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick()
        log.info("evening heads-up armed | %s, %02d:00 until quiet hours", "/".join(self.rooms), self.start_hour)
        tick_forever(self.tick, TICK_S, "evening", log)


def start_evening_heads_up(heads_up: "EveningHeadsUp | None") -> threading.Thread | None:
    if heads_up is None:
        return None
    thread = threading.Thread(target=heads_up.run_forever, daemon=True, name="evening-heads-up")
    thread.start()
    return thread


# --- production legs (wired from settings by morning_brief_for) --------------------------


def _csv(value) -> list[str]:
    return [e.strip() for e in str(value or "").split(",") if e.strip()]


def _ha(settings):
    base = str(getattr(settings, "ha_base_url", "")).rstrip("/")
    return base, {"Authorization": f"Bearer {settings.ha_token.get_secret_value()}"}


def reader_for(settings, *, post=None) -> Callable[[], Reading]:
    """One HA template call: the settled room, whether motion backs it, and the latest wake
    signal (an automation's last run, or a sensor that's on and came on). post(url, headers,
    json) is the test seam."""
    import json

    import httpx

    settled = str(getattr(settings, "presence_settled_entity", "") or "").strip()
    wakes = _csv(getattr(settings, "brief_wake_entities", ""))
    signals = ", ".join(
        f"state_attr({e!r}, 'last_triggered')" if e.startswith("automation.")
        else f"(states[{e!r}].last_changed if is_state({e!r}, 'on') else none)"
        for e in wakes)
    template = ("{{ {'room': states(" + repr(settled) + "), 'confidence': state_attr(" + repr(settled)
                + ", 'confidence'), 'wakes': [" + signals + "] | reject('none') | map('string') | list} | to_json }}")
    base, headers = _ha(settings)
    send = post or (lambda url, hdrs, body: httpx.post(url, headers=hdrs, json=body, timeout=5.0))

    def read() -> Reading:
        r = send(f"{base}/api/template", headers, {"template": template})
        r.raise_for_status()
        data = json.loads(r.text)
        times = []
        for raw in data.get("wakes") or []:
            try:
                t = datetime.fromisoformat(str(raw))
            except ValueError:
                continue
            times.append(t if t.tzinfo else t.replace(tzinfo=timezone.utc))
        return Reading(room=str(data.get("room") or "").strip().lower(),
                       confirmed=str(data.get("confidence") or "") == "confirmed",
                       woke_at=max(times) if times else None)

    return read


#: Conditions worth a heads-up the evening before.
WET = {"rainy", "pouring", "lightning", "lightning-rainy", "hail", "snowy", "snowy-rainy", "exceptional"}

#: HA's condition codes, as a person would say them.
CONDITIONS = {"partlycloudy": "partly cloudy", "clear-night": "clear", "lightning": "thunderstorms",
              "lightning-rainy": "thunderstorms", "pouring": "heavy rain", "rainy": "rain",
              "snowy-rainy": "a wintry mix", "windy-variant": "windy", "exceptional": "severe weather"}


def _weather_line(forecast: dict) -> str:
    raw = str(forecast.get("condition") or "")
    cond = CONDITIONS.get(raw, raw.replace("-", " "))
    bits = [cond] if cond else []
    if forecast.get("temperature") is not None:
        bits.append(f"high {round(float(forecast['temperature']))}")
    if forecast.get("templow") is not None:
        bits.append(f"low {round(float(forecast['templow']))}")
    if forecast.get("precipitation_probability") is not None:
        bits.append(f"{round(float(forecast['precipitation_probability']))}% chance of rain")
    return ", ".join(bits)


def gatherer_for(settings, *, get=None, post=None) -> Callable[[datetime, list, list], Facts]:
    """The day's facts from HA: the daily forecast, and what's left on today's calendars.
    Work calendars (owner_meeting_calendars) give times and the meeting's title, never its contents
    (the owner 12/02); personal ones (brief_calendars) give titles too. Each source fails open (logged) and the brief goes without it."""
    import httpx
    from urllib.parse import urlencode

    from aerys_v2.tools.calendar_events import _fmt_time, _parse_when

    base, headers = _ha(settings)
    weather_entity = str(getattr(settings, "brief_weather_entity", "") or "").strip()
    work = _csv(getattr(settings, "owner_meeting_calendars", ""))
    personal = [e for e in _csv(getattr(settings, "brief_calendars", "")) if e not in work]
    fetch = get or (lambda url, hdrs: httpx.get(url, headers=hdrs, timeout=5.0))
    send = post or (lambda url, hdrs, body: httpx.post(url, headers=hdrs, json=body, timeout=10.0))

    def forecast_for(day: date, today: date) -> dict:
        """The daily forecast entry for `day` (entries are dated in UTC; matched in local time)."""
        if not weather_entity:
            return {}
        r = send(f"{base}/api/services/weather/get_forecasts?return_response", headers,
                 {"entity_id": weather_entity, "type": "daily"})
        r.raise_for_status()
        forecast = ((r.json().get("service_response") or {}).get(weather_entity) or {}).get("forecast") or []
        for entry in forecast:
            try:
                if datetime.fromisoformat(str(entry.get("datetime"))).astimezone(EASTERN).date() == day:
                    return entry
            except (TypeError, ValueError):
                continue
        # Undated entries only: the first is today's (HA lists from today on). A dated list that
        # lacks the day is no answer for it; tomorrow always needs a date.
        undated = forecast and not any(e.get("datetime") for e in forecast)
        return forecast[0] if undated and day == today else {}

    def events(start_at: datetime, day: date, failed: list) -> list[tuple[datetime, str, bool]]:
        """(start, line, personal) for what's on `day` from start_at on, in time order. A
        calendar that can't be read is skipped and noted in `failed`."""
        end = datetime.combine(day + timedelta(days=1), time(0), tzinfo=EASTERN)
        window = urlencode({"start": start_at.isoformat(), "end": end.astimezone(timezone.utc).isoformat()})
        out = []
        for entity in [*work, *personal]:
            mine = []
            try:          # the read, the shape and every event: one calendar's failure boundary
                r = fetch(f"{base}/api/calendars/{entity}?{window}", headers)
                r.raise_for_status()
                items = r.json()
                if not isinstance(items, list):
                    raise ValueError("not a list of events")
                for ev in items:
                    if not isinstance(ev, dict):
                        raise ValueError("not an event")
                    start, start_day = _parse_when(ev.get("start"))
                    end_at, _ = _parse_when(ev.get("end"))
                    # Work meetings carry their TITLE and nothing more (the owner 12/02 19:14: "she can have the titles
                    # everywhere. its the contents that could be dangerous"): never the description, location,
                    # attendees or links, which are never read here.
                    summary = " ".join(str(ev.get("summary") or "").split())[:80]
                    title = ((f'the work meeting "{summary}"' if summary else "a work meeting") if entity in work
                             else (summary or "something"))
                    if start is None:
                        if start_day is not None and entity not in work:      # all-day: personal only
                            mine.append((datetime.combine(start_day, time(0), tzinfo=EASTERN), f"all day: {title}", True))
                        continue
                    start = start if start.tzinfo else start.replace(tzinfo=EASTERN)
                    when = _fmt_time(start.astimezone(EASTERN))
                    if end_at is not None:
                        end_at = end_at if end_at.tzinfo else end_at.replace(tzinfo=EASTERN)
                        when += f" to {_fmt_time(end_at.astimezone(EASTERN))}"
                    mine.append((start, f"{when}: {title}", entity not in work))
            except Exception as e:
                log.warning("brief: a calendar read failed (%s); going without it", type(e).__name__)
                failed.append(entity)
                continue
            out += mine
        return sorted(out, key=lambda x: x[0])

    def gather(now: datetime, held: list, quiet: list, day: date | None = None) -> Facts:
        """Today from now on, or (day given) all of that day: the evening heads-up's tomorrow."""
        target = day or now.astimezone(EASTERN).date()
        start_at = now if day is None else datetime.combine(day, time(0), tzinfo=EASTERN)
        failed: list = []
        weather, wet = "", False
        try:                      # the read AND the reading: a malformed forecast costs only the weather
            entry = forecast_for(target, now.astimezone(EASTERN).date())
            if entry:
                weather = _weather_line(entry)
                rain = entry.get("precipitation_probability")
                wet = str(entry.get("condition") or "") in WET or (rain is not None and float(rain) >= 40)
            elif weather_entity:
                failed.append(weather_entity)          # no entry for the day is a gap, not a quiet sky
        except Exception as e:
            log.warning("brief: the forecast read failed (%s); going without it", type(e).__name__)
            failed.append(weather_entity)
        unread: list = []
        found = events(start_at, target, unread)
        failed += unread
        promised = open_promises_for_brief(now) if day is None else []
        closed = closed_promises_for_brief(now) if day is None else []
        timed = [t for t, line, _ in found if not line.startswith("all day")]
        return Facts(weather=weather, events=[line for _, line, _ in found], held=held, quiet=quiet,
                     first_at=min(timed) if timed else None, personal=sum(1 for *_, mine in found if mine),
                     wet=wet, complete=not failed, unread=len(unread), promises=promised, closed=closed)

    def open_promises_for_brief(now: datetime) -> list[str]:
        """#259 step 4: up to 3 of her open promises to the owner from the last 14 days. Fails open."""
        url, owner = getattr(settings, "memories_database_url", None), getattr(settings, "owner_person_id", None)
        if not url or owner is None:
            return []
        try:
            import psycopg

            from aerys_v2.tools.promises import open_promises

            with psycopg.connect(url, connect_timeout=5, options="-c statement_timeout=5000") as conn:
                conn.read_only = True
                found = open_promises(conn, str(owner), limit=200)
        except Exception as e:
            log.warning("brief: reading her promises failed (%s); going without them", type(e).__name__)
            return []
        from aerys_v2.tools.promises import due_day

        # What is due today comes first, whatever its age (12/24: made two weeks and a day ago, it was left out on its day).
        today = now.astimezone(EASTERN).date()
        due = [p for p in found if due_day(p["date"], p["at"]) == today]
        recent = [p for p in found if p not in due and isinstance(p["at"], datetime) and now - p["at"] <= timedelta(days=14)]
        return ([f"(due TODAY) {p['text']}" for p in due]
                + [(f"(for {p['date']}) " if p["date"] else "") + p["text"] for p in recent[:3]])

    def closed_promises_for_brief(now: datetime) -> list[dict]:
        """D101: the promises she closed (kept or dropped) that he hasn't been told about. Fails open: they stay
        untold for the next brief, and the dashboard's "retired this week" has them."""
        url, owner = getattr(settings, "memories_database_url", None), getattr(settings, "owner_person_id", None)
        if not url or owner is None:
            return []
        try:
            import psycopg

            from aerys_v2.tools.promises import closed_promises

            with psycopg.connect(url, connect_timeout=5, options="-c statement_timeout=5000") as conn:
                conn.read_only = True
                return closed_promises(conn, str(owner))
        except Exception as e:
            log.warning("brief: reading her closed promises failed (%s); going without them", type(e).__name__)
            return []

    return gather


def composer_for(settings, *, model=None, prompt: str | None = None,
                 text_of: Callable[[Facts], str] | None = None, turn=None, kind: str = "brief",
                 wall_s: float = TURN_WALL_S, outside_of: Callable[[Facts], bool] | None = None,
                 talk: Callable[[], str] | None = None) -> Callable[[Facts], str]:
    """Her words for a brief-like moment. With `turn` (wakeups.her_turn_for, D56) they come from her own
    turn, tools in hand, on a thread of its own (<kind>:<time>); the house changes it made are left on
    compose.house for the caller to report (report_house), also when the turn failed or ran past wall_s,
    which closes it (its later house writes are refused) and gives way to the plain version. Without
    `turn`, one tool-free call over the facts. outside_of(facts) True: the facts carry outside text (D92:
    a map's place names), so her turn runs as one that has read outside text (no house writes). talk() is what he
    and she said since yesterday (recent_talk.py, 1/1): she starts from a blank page here, and what they agreed has to count."""
    from aerys_v2.recent_talk import LEAD, recent_talk

    said = talk or (lambda: recent_talk(settings))

    def laid_out(facts: Facts) -> str:
        text, words = (text_of or facts_text)(facts), said()
        compose.talked = bool(words)
        return f"{LEAD}\n\n{text}\n\n{words}" if words else text

    from langchain_core.messages import HumanMessage, SystemMessage

    def compose(facts: Facts) -> str:
        compose.house, compose.did = [], []
        if turn is not None:
            return _her_turn(facts)
        from aerys_v2.factory import build_model, load_soul
        from aerys_v2.service import _reply_text

        soul = load_soul(settings.soul_file_path)
        reply = (model or build_model(settings)).invoke([
            SystemMessage(content=soul + (prompt or BRIEF_PROMPT)),
            HumanMessage(content=laid_out(facts)),
        ])
        return _reply_text(reply).strip()

    def _her_turn(facts: Facts) -> str:
        seed = (prompt or BRIEF_PROMPT).strip() + TURN_TEACHING + "\n\n" + laid_out(facts)
        outside = bool(outside_of(facts)) if outside_of is not None else False
        thread = f"{kind}:{datetime.now(EASTERN):%Y-%m-%dT%H:%M:%S}"     # a clean thread each time
        box: dict = {}

        def work():
            try:
                box["out"] = turn(thread, seed, outside=True) if outside else turn(thread, seed)
            except Exception as e:
                box["err"] = e

        from aerys_v2.wakeups import close_house_record, open_house_record

        open_house_record(thread)               # before the turn starts: closed below, whatever happens
        worker = threading.Thread(target=work, daemon=True, name=f"{kind}-turn")
        worker.start()
        worker.join(wall_s)
        # The record is the account of what it did (and closing it refuses a still-running turn's writes).
        recorded = close_house_record(thread)
        if worker.is_alive():
            compose.house = recorded
            log.warning("%s: her own turn passed %ds; the plain version goes", kind, int(wall_s))
            return ""
        if "err" in box:
            compose.house = recorded
            raise box["err"]
        out = box["out"]
        compose.house = recorded or list(out.house or [])
        compose.did = list(getattr(out, "did", None) or [])
        return (out.text or "").strip()

    compose.house, compose.talked, compose.did = [], False, []
    return compose


def evening_heads_up_for(settings, desk, *, action_graph=None) -> EveningHeadsUp | None:
    """None unless armed: evening_heads_up on, a desk, HA, and a speaker in one of its rooms."""
    if not getattr(settings, "evening_heads_up", False) or desk is None or getattr(settings, "ha_token", None) is None:
        return None
    from aerys_v2.kael_line import parse_room_devices

    speakers = parse_room_devices(getattr(settings, "reach_room_devices", ""))
    rooms = tuple(r for r in (x.strip().lower() for x in _csv(getattr(settings, "evening_rooms", "office,kitchen")))
                  if r in speakers and r != "bedroom")
    if not rooms:
        log.warning("evening heads-up: no speaker in any of its rooms; not armed")
        return None
    from aerys_v2.wakeups import her_turn_for

    turn = her_turn_for(settings, action_graph)
    log.info("evening heads-up armed | %s", "her own turn" if turn else "tool-free words (no wake graph)")
    return EveningHeadsUp(
        desk, read=reader_for(settings), gather=gatherer_for(settings),
        compose=composer_for(settings, prompt=EVENING_PROMPT, text_of=evening_facts_text, turn=turn,
                             kind="evening"), rooms=rooms,
        start_hour=int(getattr(settings, "evening_start_hour", 19)),
        quiet_start_hour=int(getattr(settings, "owner_quiet_start_hour", 21)))


def promises_told_for(settings) -> Callable[[list], None] | None:
    """D101: marks closed promises as told (the brief named them). None without the memories database."""
    url, owner = getattr(settings, "memories_database_url", None), getattr(settings, "owner_person_id", None)
    if not url or owner is None:
        return None

    def told(ids: list) -> None:
        import psycopg

        from aerys_v2.tools.promises import mark_told

        with psycopg.connect(url, connect_timeout=5, options="-c statement_timeout=5000") as conn:
            mark_told(conn, str(owner), ids)

    return told


def morning_brief_for(settings, desk, *, replied_since=None, action_graph=None) -> MorningBrief | None:
    """None unless armed: morning_brief on, a desk, HA, and a speaker in the brief's room."""
    if not getattr(settings, "morning_brief", False) or desk is None or getattr(settings, "ha_token", None) is None:
        return None
    from aerys_v2.kael_line import parse_room_devices

    room = str(getattr(settings, "brief_room", "office") or "office").strip().lower()
    if room not in parse_room_devices(getattr(settings, "reach_room_devices", "")):
        log.warning("morning brief: no speaker configured for the %s; not armed", room)
        return None
    from aerys_v2.wakeups import her_turn_for

    turn = her_turn_for(settings, action_graph)
    log.info("morning brief armed | %s", "her own turn" if turn else "tool-free words (no wake graph)")
    return MorningBrief(
        desk, read=reader_for(settings), gather=gatherer_for(settings),
        compose=composer_for(settings, turn=turn, kind="brief"), promises_told=promises_told_for(settings),
        replied_since=replied_since or getattr(desk, "replied_since", None), room=room,
        start_hour=int(getattr(settings, "brief_start_hour", 5)),
        solo_hour=int(getattr(settings, "brief_solo_hour", 8)),
        cutoff_hour=int(getattr(settings, "brief_cutoff_hour", 13)))
