"""She looks around by herself (#356).

Chris, 12/26 14:25, about somebody's AI that says "your phone is still on my network but you're not in my room, tell me
where you went": "i would love this level of awareness from Aerys"; 14:28, to a nudge when the house doesn't add up: "Yeah
id like that". Until then she saw the house only when he talked to her, in her three sittings a day, or through watchers
that each know one thing (rain, a room off its usual, a storm, his arrival). None of them sees the whole picture.

  LOOK (code, no model, once a minute)  the rooms, the room his phone has settled in, home or away, and the house readings her
                                        sittings get. A state counts once it has held for STEADY: a walk to the kitchen is no news.
  GLANCE (her model, her soul)          when that picture has changed since her last glance, and he is home: what it was, what it
                                        is, what doesn't fit, what the two of them said lately, what she already said unasked
                                        today. She answers with words for him or QUIET. No tools: a glance looks, it doesn't act.
                                        Something that plainly doesn't fit is looked at when it begins, not at her next turn.
  Then the desk                         her words are one of her spontaneous messages: his number a day, his mutes ("around"), the
                                        night, naps and meetings hold for them as for everything she starts. Written, never said
                                        into a room: his memories and their talks are in front of her, and who else hears isn't known.

PACE is how often she looks up, not how often she may speak: with it a full day at home is 25 to 29 glances (a week of his real
record, 12/19-12/26); something that begins not to fit comes on top. All on his plan, and only there: her glance model has neither
the paid key nor the small local one behind it. When the plan is out she isn't asked, and looks again at her pace.

Nothing here tells her what a good line is: an example would be her line from then on. And nothing here knows WHO is in a room.

LOOKS_AROUND: "" (off), "shadow" (every glance is written to v2_glances and nothing is sent), "live".
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

from aerys_v2.reach import ReachEvent

log = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")
TICK_S = 60
STEADY = timedelta(minutes=10)
PACE = timedelta(minutes=45)
SOURCE, TOPIC = "glance", "around"
STATE = "her_last_glance"                # v2_followup_state: when it was and what it looked like
DARK = ("unknown", "unavailable", "none", "null", "")
TOLD = (("sent", "What you've already said to him unasked today"), ("queued", "What of yours is still on its way to him"),
        ("shadow", "What you wrote at earlier glances today (kept back while this is a trial: he hasn't heard it)"))
_QUIET = re.compile(r"^\W*QUIET\b", re.I)

GLANCE_PROMPT = (
    "\n\n[You look around] Nobody asked you anything. You glance at the house for a moment, the way anyone does who lives "
    "there, and Chris is home. Below is what it looked like at your last glance and what it looks like now, from real sensors. "
    "If something in it makes you want to say something to him, say it, briefly, in your own voice; it reaches him as a text, "
    "maybe a little later. If not, reply with exactly QUIET. Most glances are QUIET, and that is fine.\n"
    "What the sensors can't tell you: WHO is in a room (someone else may be home, and there are pets), and that a room is "
    "empty (a person who sits or sleeps still is easily missed). His phone's room lags by some minutes and is where the phone "
    "is, not where he is. How long something has been so is at least what is shown (a restart of the house starts the count "
    "over). So say what you see and wonder, never that he is or isn't somewhere as a fact. No times or places "
    "that aren't below. Reply with ONLY your words, or QUIET."
)


@dataclass(frozen=True)
class Reading:
    kind: str                            # room | phone | home | house
    what: str
    state: str
    since: datetime


def parse(data: object, retired: tuple[str, ...] = ()) -> list[Reading]:
    """Home Assistant's answer as readings. A dark one is absent, never a state; so is one he has marked as broken
    (SIGNAL_RETIRED_OPENINGS, by its Home Assistant name)."""
    broken = {n.strip().lower() for n in retired}
    out, bad = [], 0
    if not isinstance(data, list):
        raise ValueError("the house's answer is no list")
    for row in data:
        try:
            kind, what, state, since, name = row
            at = datetime.fromisoformat(since) if since else None
        except (TypeError, ValueError):
            bad += 1
            continue
        if at is None:
            continue                             # Home Assistant doesn't know this entity: absent
        if at.tzinfo is None:
            bad += 1                             # a time without its zone can't be placed: not read, and said
            continue
        if str(state).strip().lower() not in DARK and str(name).strip().lower() not in broken:
            out.append(Reading(str(kind), str(what), str(state).strip(), at))
    if bad:
        log.warning("looks around: %d of the house's readings couldn't be read", bad)
    return out


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def settle(now: datetime, readings: list[Reading], before: dict[str, str]) -> dict[str, str]:
    """The steady picture: each thing's state once it has held for STEADY, else what it was before. Numbers (a temperature
    creeping by tenths) are shown to her but never make a new picture; a thing that went dark keeps what it was."""
    out = dict(before)
    for r in readings:
        if not _is_number(r.state) and now - r.since >= STEADY:
            out[f"{r.kind}:{r.what}"] = r.state
    return out


def _ago(delta: timedelta) -> str:
    minutes = max(0, int(delta.total_seconds() // 60))
    if minutes < 90:
        return f"{minutes} min"
    return f"about {round(minutes / 60)} hours" if minutes < 48 * 60 else f"{minutes // 1440} days"


def _clock(at: datetime) -> str:
    local = at.astimezone(EASTERN)
    return f"{local:%A}, {local.strftime('%I').lstrip('0')}:{local:%M %p}"


def describe(now: datetime, readings: list[Reading], steady: dict[str, str]) -> str:
    """The house as she reads it: each thing with how long it has been so, and what it was before when it has only just changed."""
    lines = []
    for r in readings:
        held, was = _ago(now - r.since), steady.get(f"{r.kind}:{r.what}")
        if now - r.since < STEADY and was is not None and was != r.state:
            before = {"on": "somebody seen", "off": "nobody seen"}.get(was, was) if r.kind == "room" else {"on": "yes", "off": "no"}.get(was, was)
            held += f" (just changed; {before.lower()} before that)"
        if r.kind == "room":
            lines.append(f"- {r.what}: {'somebody seen' if r.state == 'on' else 'nobody seen'}, for {held}")
        elif r.kind == "phone":
            if r.state.lower() not in ("away", "not_home"):
                lines.append(f"- his phone: in the {r.state.lower()}, for {held}")
        elif r.kind == "house":
            lines.append(f"- {r.what}: { {'on': 'yes', 'off': 'no'}.get(r.state, r.state) }, for {held}")
    return "\n".join(lines)


def odd(now: datetime, readings: list[Reading]) -> list[str]:
    """What plainly doesn't fit, said as what is seen. Only with somebody seen elsewhere: a phone in a room where nobody is seen,
    and nobody anywhere, is mostly somebody asleep under a sensor that loses still people (his own record, 12/26)."""
    rooms = {r.what.lower(): r for r in readings if r.kind == "room"}
    phone = next((r for r in readings if r.kind == "phone"), None)
    here = rooms.get(phone.state.lower()) if phone is not None else None
    if here is None or here.state == "on" or min(now - here.since, now - phone.since) < STEADY:
        return []
    others = [r.what for r in rooms.values() if r.state == "on" and now - r.since >= STEADY]
    return [f"His phone is in the {here.what}, nobody has been seen there for {_ago(now - here.since)}, and somebody is in the "
            f"{' and the '.join(others)}."] if others else []


@dataclass
class Glance:
    at: datetime
    picture: str
    words: str
    outcome: str


class LooksAround:
    """tick() -> what became of this look. Every leg is injected (tests; production wires them in looks_around_for)."""

    def __init__(self, *, read: Callable[[], list[Reading]], say: Callable[[str], str | None], carry: Callable[[datetime], str],
                 told: Callable[[datetime], list], write: Callable[[Glance], int], store, desk=None, live: bool = False,
                 muted: Callable[[str], bool] | None = None, clock: Callable[[], datetime] | None = None,
                 ticking: Callable[[], float] = time.monotonic):
        self.read, self.say, self.carry, self.told, self.write = read, say, carry, told, write
        self.store, self.desk, self.live, self.muted = store, desk, live, muted
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.ticking = ticking
        self.asked: float | None = None          # when she was last asked, whatever came of it: a failure never makes her asked more
        self.owed: ReachEvent | None = None      # her words the desk couldn't take yet
        self.now_is: dict[str, str] = {}
        self.odd = False

    def _last(self) -> tuple[datetime | None, dict, str, bool]:
        """When she last looked, the steady picture then, how it read, and whether something didn't fit."""
        text = self.store.get_state(STATE)
        if text is None:
            return None, {}, "", False
        try:
            kept = json.loads(text)
            return datetime.fromisoformat(kept["at"]), dict(kept["is"]), str(kept["text"]), kept["odd"] is True
        except (KeyError, TypeError, ValueError):
            log.warning("looks around: what she saw last can't be read; this glance is taken as her first")
            return None, {}, "", False

    def tick(self) -> str:
        now = self.clock()
        if self.owed is not None:
            event, self.owed = self.owed, None
            return self._hand_over(event)
        readings = self.read()
        if not readings:
            return "dark"
        at, was, text, was_odd = self._last()
        self.now_is = settle(now, readings, self.now_is or was)
        if next((r.state for r in readings if r.kind == "home"), "") != "home":
            return "away"
        doubts = odd(now, readings)
        begins = bool(doubts) and not (self.odd or was_odd)
        self.odd = bool(doubts)
        pace = STEADY if begins else PACE
        # The steady clock once she was asked in this process; the wall clock (which can be set back, and then held her for
        # longer than her pace) only for what a restart left.
        if (self.ticking() - self.asked < pace.total_seconds() if self.asked is not None
                else at is not None and timedelta(0) <= now - at < pace):
            self.odd = self.odd and not begins            # it began while she had only just looked: still new in a moment
            return "not yet"
        if self.now_is == was:
            return "nothing new"
        if self.muted is not None and self.muted(TOPIC):
            return "muted"
        picture = describe(now, readings, was)
        seed = self._seed(now, at, text, picture, doubts)
        self.asked = self.ticking()
        words = self.say(seed)
        if words is None:
            return "no plan"                # her model wasn't there: nothing is kept, and she looks again at her pace
        words = words.strip()
        if not words or _QUIET.match(words):
            outcome, words = "quiet", ""
        elif not self.live:
            outcome = "shadow"
        else:
            outcome = "to the desk"
        n = self.write(Glance(now, picture, words, outcome))         # first the record, then "seen": a lost write is asked again
        self.store.set_state(STATE, json.dumps({"at": now.isoformat(), "is": self.now_is, "text": picture, "odd": bool(doubts)}), now)
        log.info("looks around #%s: %s", n, outcome)
        if outcome != "to the desk":
            return outcome
        return self._hand_over(ReachEvent(source=SOURCE, topic=TOPIC, headline=words, text_only=True, dedupe_key=f"glance:{n}"))

    def _hand_over(self, event: ReachEvent) -> str:
        try:
            outcome = self.desk.reach_out(event)
        except Exception as e:  # noqa: BLE001 -- the type only
            self.owed = event
            log.warning("looks around: the desk couldn't take her words (%s); again in a minute", type(e).__name__)
            return "owed"
        log.info("looks around: %s by the desk", outcome)
        return outcome

    def _seed(self, now: datetime, at: datetime | None, text: str, picture: str, doubts: list[str]) -> str:
        from aerys_v2.outside_guard import wrap_outside

        parts = [self.carry(now), f"Now: {_clock(now)}."]
        if at is not None and text:
            parts.append(f"The house at your last glance ({_clock(at)}):\n{text}")
        parts.append(f"The house now:\n{picture}")
        if doubts:
            parts.append("What doesn't fit:\n" + "\n".join(f"- {d}" for d in doubts))
        said = self.told(now)                    # [(how it stands, her words)]
        for stands, title in TOLD:
            lines = [f"- {' '.join(str(words).split())}" for how, words in said if how == stands]
            if lines:
                parts.append(f"{title}:\n" + wrap_outside("\n".join(lines)))
        return "\n\n".join(p for p in parts if p)

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick()
        log.info("looks around: %s | a look every %d s, a glance at most every %d min", "live" if self.live else "shadow",
                 TICK_S, PACE.total_seconds() // 60)
        pause = threading.Event()
        while True:
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001 -- the type only: her words and his can sit in the text
                log.warning("looks around: this look failed (%s); the next one is in a minute", type(e).__name__)
            pause.wait(TICK_S)


# ---- wiring -----------------------------------------------------------------------------------------------------


def template_for(rooms: dict[str, str], phone: str, person: str, house: dict[str, str]) -> str:
    """One call for everything, with when each last changed. Names go in as JSON strings, never as template text."""
    rows = [("room", what, entity) for what, entity in rooms.items()] + [("house", what, entity) for what, entity in house.items()]
    rows += [("phone", "his phone", phone)] if phone else []
    rows += [("home", "Chris", person)] if person else []
    cells = ", ".join(f"[{json.dumps(kind)}, {json.dumps(what)}, states({json.dumps(e)}), "
                      f"(states[{json.dumps(e)}].last_changed.isoformat() if states[{json.dumps(e)}] else ''), "
                      f"state_attr({json.dumps(e)}, 'friendly_name') or '']"
                      for kind, what, e in rows)
    return "{{ [" + cells + "] | to_json }}"


def reader_for(settings) -> Callable[[], list[Reading]]:
    import httpx

    from aerys_v2.services.presence import parse_rooms
    from aerys_v2.worldweave import parse_pairs

    retired = tuple(n for n in str(getattr(settings, "signal_retired_openings", "") or "").split(",") if n.strip())
    template = template_for(parse_rooms(settings.presence_rooms), settings.presence_settled_entity.strip(),
                            settings.presence_person_entity.strip(), parse_pairs(settings.worldweave_ha_entities))
    base, token = settings.ha_base_url.rstrip("/"), settings.ha_token.get_secret_value()

    def read() -> list[Reading]:
        r = httpx.post(f"{base}/api/template", headers={"Authorization": f"Bearer {token}"}, json={"template": template}, timeout=5.0)
        r.raise_for_status()
        return parse(json.loads(r.text), retired)

    return read


def words_for(settings) -> Callable[[str], str | None]:
    """Her words, or None when the plan didn't answer. Her model on his plan and nothing behind it: no paid key, no local one."""
    from langchain_core.messages import HumanMessage, SystemMessage

    from aerys_v2.factory import load_soul
    from aerys_v2.followups import DATA_ONLY
    from aerys_v2.oauth_model import ClaudeOAuthChatModel
    from aerys_v2.service import _reply_text

    model = ClaudeOAuthChatModel(model=settings.model, turn_timeout_s=settings.oauth_turn_timeout_s)

    def say(seed: str) -> str | None:
        try:
            return _reply_text(model.invoke([SystemMessage(content=load_soul(settings.soul_file_path) + GLANCE_PROMPT),
                                             HumanMessage(content=DATA_ONLY + seed)]))
        except Exception as e:  # noqa: BLE001 -- the type only
            log.warning("looks around: her words didn't come (%s)", type(e).__name__)
            return None

    return say


TOLD_SQL = ("SELECT status, headline FROM v2_reachouts WHERE NOT owed AND created_at >= %s AND status IN ('sent', 'queued') "
            "UNION ALL SELECT outcome, words FROM v2_glances WHERE person_id = %s::uuid AND taken_at >= %s AND outcome = 'shadow'")
WRITE_SQL = ("INSERT INTO v2_glances (person_id, taken_at, picture, words, outcome) VALUES (%s::uuid, %s, %s, %s, %s) RETURNING id")


def looks_around_for(settings, desk) -> LooksAround | None:
    """None unless LOOKS_AROUND says shadow or live, and she has a house to look at, a database and an owner."""
    mode = str(getattr(settings, "looks_around", "") or "").strip().lower()
    url, owner = getattr(settings, "database_url", None), getattr(settings, "owner_person_id", None)
    if not mode:
        return None
    if (mode not in ("shadow", "live") or settings.ha_token is None or not url or not owner or (mode == "live" and desk is None)
            or getattr(settings, "model_backend", "") != "oauth"):
        log.warning("looks around: not armed (LOOKS_AROUND is shadow or live, and it needs his plan, Home Assistant, a database, "
                    "an owner and, live, the desk)")
        return None
    from aerys_v2.climate_watch import desk_muted
    from aerys_v2.followups import PostgresFollowupStore
    from aerys_v2.worldweave import _carried, own_for

    def connect():
        import psycopg

        return psycopg.connect(url, connect_timeout=5, options="-c statement_timeout=5000")

    def told(now: datetime) -> list:
        midnight = now.astimezone(EASTERN).replace(hour=0, minute=0, second=0, microsecond=0)
        with connect() as conn:
            return [tuple(r) for r in conn.execute(TOLD_SQL, (midnight, str(owner), midnight)).fetchall()]

    def write(g: Glance) -> int:
        with connect() as conn:
            return conn.execute(WRITE_SQL, (str(owner), g.at, g.picture, g.words, g.outcome)).fetchone()[0]

    return LooksAround(read=reader_for(settings), say=words_for(settings), told=told, write=write,
                       carry=lambda now: _carried(own_for(settings, str(owner), now, tz=EASTERN)._replace(memory=None, talks=None)),
                       store=PostgresFollowupStore(url), desk=desk, live=mode == "live",
                       muted=desk_muted(desk) if desk is not None else None)


def start_looks_around(runner: "LooksAround | None") -> threading.Thread | None:
    if runner is None:
        return None
    thread = threading.Thread(target=runner.run_forever, daemon=True, name="looks-around")
    thread.start()
    return thread
