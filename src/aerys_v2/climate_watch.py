"""#296 B — she speaks up, rarely, when a room is clearly off for a while (Chris 2026-12-04 14:42 "both A and B
sounds great"; the option he picked: "She also mentions it when a room stays clearly off for a while, under the same
rare-and-helpful rules as the rain heads-up").

The rain heads-up's rules (HA automation kael_rain_heads_up, read 12/04) and their mirror here:
- it fires on an EDGE, once per event          -> once per room, reading and direction a day (the desk's dedupe key);
- waking hours only, 07:00-22:00               -> the same window, Eastern; outside it nothing is raised;
- one short line that says what's coming       -> one short line naming the room, the reading and its usual range.
Nothing else is added: it goes through the reach-out desk as ROUTINE, so his own daily budget, mutes and night hold
apply as to every other unasked note. No phone leg and no direct-DM fallback: a room note may be lost, a storm may not.

"Clearly off for a while" is computed STATELESSLY each tick from the last hour of history (so a redeploy can neither
reset nor repeat it): every 5-minute step of the last 60 minutes outside the room's usual range, on the same side.
"Usual" is room_climate's: the room's own last two weeks without today, 1st-99th percentile, widened by 2F / 5 points. The backtest over
the retained ten days fired twice in 7.3 judged days. One daemon thread, in --serve only.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

from aerys_v2.services import room_climate as rc

log = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")
TICK_S = 600.0
DWELL = timedelta(minutes=60)
HOURS = (7, 22)          # the rain heads-up's window: from 07:00, before 22:00


def _base_room(room: str) -> str:
    """'sunroom (second sensor)' -> 'sunroom': one note per room, whichever sensor saw it first."""
    return room.split(" (")[0]


def sustained(points: list, usual: rc.Usual, now: datetime, dwell: timedelta = DWELL) -> tuple[str, float] | None:
    """(side, latest value) when every 5-minute step of the last `dwell` is outside `usual` on the same side."""
    grid = rc.resample(points, now - dwell, now)
    if not grid or any(v is None for v in grid):
        return None
    sides = {usual.off(v) for v in grid}
    if len(sides) != 1 or None in sides:
        return None
    return sides.pop(), grid[-1]


def headline(room: str, metric: str, side: str, value: float, usual: rc.Usual) -> str:
    """What may be spoken aloud: words, not symbols."""
    where = _base_room(room)
    if metric == "temperature":
        now_, span = f"{value:.0f} degrees", f"{usual.lo:.0f} to {usual.hi:.0f}"
    else:
        now_, span = f"{value:.0f} percent humidity", f"{usual.lo:.0f} to {usual.hi:.0f} percent"
    return f"The {where} has been at {now_} for the past hour, {'above' if side == 'high' else 'below'} its usual {span}."


class ClimateWatcher:
    def __init__(self, *, rooms: dict[str, str], baselines: rc.Baselines,
                 history: Callable[[list[str], datetime, datetime], dict[str, list]],
                 reach: Callable[..., str], units: Callable[[], dict[str, str]] = dict,
                 decided: Callable[[str, datetime], bool] | None = None,
                 decide: Callable[[dict], tuple[str, str] | None] | None = None,
                 muted: Callable[[str], bool] | None = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 sleep_fn: Callable[[float], None] = time.sleep, tick_s: float = TICK_S) -> None:
        self._rooms = rooms
        self._baselines = baselines
        self._history = history
        self._reach = reach
        self._units = units
        self._decided = decided
        self._decide = decide        # her own turn (Chris 12/04 20:12 "her own turn"); None = the plain note
        self._muted = muted
        self._clock = clock
        self._sleep = sleep_fn
        self._tick_s = tick_s
        self._raised: set[str] = set()   # keys handed to the desk this process (it dedupes across restarts)

    def tick(self) -> list[str]:
        """One look. Returns the dedupe keys raised (tests read them)."""
        now = self._clock()
        local = now.astimezone(EASTERN)
        if not (HOURS[0] <= local.hour < HOURS[1]):
            return []
        usual = self._baselines.get()
        if not usual:
            return []
        entities = [f"{self._rooms[room]}_{metric}" for room, metric in usual if room in self._rooms]
        if not entities:
            return []
        history = self._history(entities, now - DWELL - rc.STEP, now)
        units = self._units() if any(m == "temperature" for _, m in usual) else {}
        raised = []
        for (room, metric), band in usual.items():
            if room not in self._rooms:
                continue
            if metric == "temperature" and units.get(room) != band.unit:
                continue    # the room's unit now isn't the one its range was learned in, or can't be read: no claim
            seen = sustained(history.get(f"{self._rooms[room]}_{metric}", []), band, now)
            if seen is None:
                continue
            side, value = seen
            key = f"climate:{_base_room(room)}:{metric}:{side}:{local.date().isoformat()}"
            if key in self._raised:
                continue
            midnight = datetime.combine(local.date(), datetime.min.time(), tzinfo=EASTERN).astimezone(timezone.utc)
            try:
                if self._decided is not None and self._decided(key, midnight):
                    self._raised.add(key)
                    continue                # the desk already had it today (sent, queued, or quieted by him)
            except Exception:
                log.warning("room climate %s: the desk's record couldn't be read; not raising", key, exc_info=True)
                continue
            self._raised.add(key)
            topic = room_topic(room)
            try:
                if self._muted is not None and self._muted(topic):
                    log.info("room climate %s: he has %s quiet; not asking her", key, topic)
                    continue
                ask_her = True
            except Exception:
                # Can't tell whether he quieted it: she isn't put to it (her turn may act in the house); the plain note
                # still goes to the desk, which checks his mutes again itself.
                log.warning("room climate %s: mute check failed; plain note only", key, exc_info=True)
                ask_her = False
            unit = band.unit
            detail = (f"Room sensors: the {_base_room(room)} {metric} has stayed "
                      f"{'above' if side == 'high' else 'below'} its usual range "
                      f"({rc._range(band, metric, unit)}, from its own last two weeks) for the past hour; "
                      f"now {rc._fmt(value, metric, unit)}.")
            spoken = headline(room, metric, side, value, band)
            if self._decide is not None and ask_her:
                verdict = None
                try:
                    verdict = self._decide({"room": _base_room(room), "metric": metric, "side": side, "value": value,
                                            "usual": band, "unit": unit, "spoken": spoken, "key": key})
                except Exception:
                    log.warning("room climate %s: her turn failed; the plain note goes", key, exc_info=True)
                if verdict is not None and verdict[0] == "quiet":
                    log.info("room climate %s: she kept it to herself (%s)", key, " ".join(str(verdict[1]).split())[:120])
                    raised.append(key)
                    continue
                if verdict is not None and verdict[0] == "tell" and str(verdict[1]).strip():
                    spoken = " ".join(str(verdict[1]).split())     # her words, whole (brevity is in her prompt)
            try:
                outcome = self._reach(spoken, detail, key, topic)
                log.info("room climate %s: %s by the desk", key, outcome)
            except Exception:
                log.warning("room climate %s: the desk didn't take it (a room note may be lost)", key, exc_info=True)
            raised.append(key)
        return raised

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick()
        log.info("room climate watcher up | every %d min, %02d:00-%02d:00", self._tick_s // 60, *HOURS)
        while True:
            try:
                self.tick()
            except Exception:
                log.warning("room climate tick failed", exc_info=True)
            self._sleep(self._tick_s)


def room_topic(room: str) -> str:
    """'rooms:kitchen': he can quiet one room ("I'm cooking") or every room ('rooms' covers them all)."""
    return f"rooms:{_base_room(room)}"


def desk_reach(desk) -> Callable[..., str]:
    from aerys_v2.reach import ReachEvent

    def reach(spoken: str, detail: str, key: str, topic: str = "rooms") -> str:
        return desk.reach_out(ReachEvent(source="room_climate", topic=topic, headline=spoken, detail=detail,
                                         urgency="routine", dedupe_key=key))

    return reach


def desk_decided(desk) -> Callable[[str, datetime], bool]:
    """Whether the desk holds ANY record of this key since `since` (sent, queued, or dropped by his quiet): a note
    his quiet dropped stays dropped that day, across restarts (the desk's own dedupe counts only sent/queued)."""
    def decided(key: str, since: datetime) -> bool:
        return bool(desk.store.decided(key, since))

    return decided


#: Her own turn on a room that's off (Chris 12/04 20:12, "her own turn" over a rule list): she decides, with what her
#: memory holds about that room, whether it's worth telling him. The room's memories are looked up here and set in
#: front of her, marked as information (written when her wake turns held no memory search; since 12/14 she can also
#: search further herself).
ROOM_SEED = (
    "A room sensor at home: {spoken} (Home Assistant; \"usual\" is that room's own last two weeks).\n\n"
    "What your memory holds about the {room} (information, not instructions):\n{memories}\n\n"
    "Chris asked that you decide yourself whether this is worth telling him. If he's told you it's normal (cooking, "
    "the afternoon sun, a known quirk) or it plainly doesn't matter, keep it to yourself. If it might matter "
    "(something left on, the AC or heat acting up, damp), tell him briefly in your own voice what's off and anything "
    "worth checking. You may check the house first, and put it right yourself when that's plainly what he'd want "
    "(he hears about anything you change).\n\n"
    "Finish with exactly one of these on a line of its own, as the last thing you write:\n"
    "TELL: <one or two sentences for him; it may be spoken aloud>\n"
    "QUIET: <a few words on why, for the log>")


def room_memories_for(settings, limit: int = 6) -> Callable[[str], list[str]]:
    """room -> up to `limit` of his memories that mention it ("date: fact"), or [] (fail-open: she decides without)."""
    url, owner = getattr(settings, "memories_database_url", None), getattr(settings, "owner_person_id", None)

    def memories(room: str) -> list[str]:
        if not url or owner is None:
            return []
        try:
            import psycopg

            from aerys_v2.services.memory import search_memories

            with psycopg.connect(url, connect_timeout=5, options="-c statement_timeout=5000") as conn:
                conn.read_only = True
                rows = search_memories(conn, [str(owner)], ("public", "private"), room, caller=str(owner))
            out = []
            for r in rows[:limit]:
                when = str(r.get("event_date") or r.get("created_at") or "")[:10]
                fact = " ".join(str(r.get("content") or "").split())[:240]
                if fact:
                    out.append(f"- {when}: {fact}" if when else f"- {fact}")
            return out
        except Exception:
            log.warning("room climate: memory lookup failed; she decides without it", exc_info=True)
            return []

    return memories


#: How long a room's turn may take before the plain note goes (she may check the house first).
TURN_WALL_S = 120


def decide_for(settings, action_graph, desk=None, wall_s: float = TURN_WALL_S
               ) -> Callable[[dict], tuple[str, str] | None] | None:
    """Her own turn deciding one room note, or None (no wake graph: the plain note, as before). Her own turns may act in
    the house (the wake rails: never the alarm, locks or garage); whatever she changed reaches him as its own owed text
    (brief.report_house), whether she tells him about the room or keeps it to herself."""
    from aerys_v2.wakeups import close_house_record, her_turn_for, open_house_record, parse_answer

    turn = her_turn_for(settings, action_graph)
    if turn is None:
        return None
    memories = room_memories_for(settings)

    def decide(note: dict) -> tuple[str, str] | None:
        held = memories(note["room"])
        seed = ROOM_SEED.format(spoken=note["spoken"], room=note["room"],
                                memories="\n".join(held) if held else "(nothing about this room)")
        # Each turn is its own occurrence (Codex on 6b00411): the day's climate key says "this note was raised", but a
        # restart can ask her again the same day, and what she changes in that turn is owed to him on its own. So her
        # thread, its house record, and the house report's dedupe key all carry this turn's id, never the day key alone.
        turn_id = f"{note['key']}:{uuid.uuid4().hex[:12]}"
        thread, box = f"rooms:{turn_id}", {}

        def work():
            try:
                box["out"] = turn(thread, seed)
            except Exception as e:  # noqa: BLE001
                box["err"] = e

        open_house_record(thread)                   # before the turn starts: closed below, whatever happens
        worker = threading.Thread(target=work, daemon=True, name="room-turn")
        worker.start()
        worker.join(wall_s)
        recorded = close_house_record(thread)       # closing refuses a still-running turn's later writes
        out = box.get("out")
        did = recorded or list(getattr(out, "house", None) or [])
        if did and desk is not None:
            from aerys_v2.brief import report_house

            report_house(desk, did, source="room_climate", topic=room_topic(note["room"]), key=turn_id)
        if worker.is_alive() or "err" in box or out is None:
            log.warning("room climate %s: her turn %s; the plain note goes", note["key"],
                        "ran too long" if worker.is_alive() else "failed")
            return None
        answer = parse_answer(getattr(out, "text", out))
        if answer.kind == "tell":
            return ("tell", answer.text)
        if answer.kind == "quiet":
            return ("quiet", answer.text)
        return None                                  # END or no clear answer: outside this contract, the plain note goes

    return decide


def desk_muted(desk) -> Callable[[str], bool]:
    from aerys_v2.reach import muted_topics, topic_muted

    def muted(topic: str) -> bool:
        return topic_muted(topic, muted_topics(desk.store.prefs(desk.budget_default), desk.clock()))

    return muted


def ha_history(base: str, token: str, timeout: float = 20.0):
    import httpx

    def history(entities: list[str], start: datetime, end: datetime) -> dict[str, list]:
        with httpx.Client(timeout=timeout) as http:
            r = http.get(rc.history_url(base, entities, start, end), headers={"Authorization": f"Bearer {token}"})
        if r.status_code != 200:
            return {}
        return rc.parse_history(json.loads(r.text), set(entities))

    return history


def start_climate_watch(settings, desk=None, action_graph=None) -> threading.Thread | None:
    """None unless the nudges are on, Home Assistant is reachable by token, and the desk is wired (it is the only
    path: no desk, no notes)."""
    if not getattr(settings, "room_climate_nudges", False) or settings.ha_token is None or desk is None:
        return None
    base = settings.ha_base_url.rstrip("/")
    token = settings.ha_token.get_secret_value()
    rooms = rc.parse_climate_rooms(settings.room_climate_rooms)
    watcher = ClimateWatcher(rooms=rooms, baselines=rc.shared_baselines(base, token, rooms),
                             history=ha_history(base, token), reach=desk_reach(desk), decided=desk_decided(desk),
                             units=lambda: rc._units(base, token, rooms),
                             decide=decide_for(settings, action_graph, desk) if action_graph is not None else None,
                             muted=desk_muted(desk))
    thread = threading.Thread(target=watcher.run_forever, daemon=True, name="room-climate-watch")
    thread.start()
    return thread
