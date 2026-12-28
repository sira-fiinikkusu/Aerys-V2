"""Her rooms' temperature, humidity and light — #296 (Chris 2026-12-04 14:39 "we should use the other sensors",
14:42 "both A and B sounds great").

Before this she read the eMotion Air sensors only for motion; temperature, humidity and light reached her only when
someone asked her to look one up. Now:

- A (the turn): on the OWNER's PRIVATE turns, a short block with the room his phone has settled in, plus any room
  reading outside its own usual range. It rides presence's ONE Home Assistant call, inside presence_block's fence,
  so it can never reach a guest or a public room.
- B (the watcher, climate_watch.py): when a room stays clearly outside its usual range for an hour, one note through
  the reach-out desk, under the rain heads-up's rules (07:00-22:00, once per episode, short, says what's off).

"USUAL" is learned from each room's OWN last two weeks in Home Assistant's hourly statistics, never a fixed comfort band:
the garage running at 80F is normal for the garage. The band is the room's 1st-99th percentile of those hours, widened by
2F / 5 points. TODAY is left out: until 12/28 it was the last 7 days up to a 6-hourly refresh, so a cold morning could make
itself "usual" before anybody heard of it. Backtest (kael-notes/rooms296/fresh1228; notes worth saying, old way against this
one): 71% / 73% in Oct-Nov, 39% / 51% in Nov-Dec, 54% / 78% on 12/24-12/28, days neither rule had been chosen on.
Light has NO usual range (a light switch is not an anomaly): it is described, never flagged.

Baselines are computed in a background thread, every 6 hours per process (30 minutes after a read that failed
outright), and NEVER on a turn: a turn reads
whatever the cache holds (nothing at first: then she just gets the readings, without "usual" words). Everything is
fail-open: a dark Home Assistant costs the block, never the turn.
"""

from __future__ import annotations

import bisect
import json
import logging
import threading
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

#: room (what she calls it, and what his settled-room sensor says, lowercased) -> the eMotion entity prefix. An
#: explicit map, not slug derivation: the sunroom has two sensors, and the names must match the settled room's.
DEFAULT_CLIMATE_ROOMS = {
    "office": "sensor.emotion_air_office",
    "living room": "sensor.emotion_air_living_room",
    "kitchen": "sensor.emotion_air_kitchen",
    "bedroom": "sensor.emotion_air_bedroom",
    "guest room": "sensor.emotion_air_guest_room",
    "sunroom": "sensor.emotion_air_sunroom",
    "sunroom (second sensor)": "sensor.emotion_air_sunroom_2",
    "garage": "sensor.emotion_air_garage",
}
METRICS = ("temperature", "humidity")          # the ones with a usual range
SUFFIXES = ("temperature", "humidity", "illuminance")
BAND = (0.01, 0.99)
MARGIN = {"temperature": 2.0, "humidity": 5.0}  # F and percentage points (a Celsius house gets MARGIN_C)
MARGIN_C = {"temperature": 1.1, "humidity": 5.0}
USUAL_DAYS = 14                                 # full local days, up to last midnight
MIN_HOURS = 72                                  # under three days of readings, no "usual" is claimed
EASTERN = ZoneInfo("America/New_York")
STEP = timedelta(minutes=5)
REFRESH = timedelta(hours=6)
RETRY = timedelta(minutes=30)                   # a FAILED read (HA dark, a timeout) is tried again this soon
_BAD = ("", "unknown", "unavailable", "none")


def parse_climate_rooms(spec: str) -> dict[str, str]:
    """'office=sensor.emotion_air_office,...' -> {room: entity prefix}. Empty = DEFAULT_CLIMATE_ROOMS; a malformed
    entry is skipped (a config typo must not take the block down)."""
    if not (spec or "").strip():
        return dict(DEFAULT_CLIMATE_ROOMS)
    out: dict[str, str] = {}
    for item in spec.split(","):
        room, sep, prefix = item.strip().partition("=")
        room, prefix = room.strip().lower(), prefix.strip()
        if not sep or not room or not prefix.startswith("sensor."):
            if item.strip():
                log.warning("climate rooms: skipping malformed entry %r", item)
            continue
        out[room] = prefix
    return out or dict(DEFAULT_CLIMATE_ROOMS)


def template_expr(rooms: dict[str, str]) -> str:
    """The Jinja expression presence's one call carries: a list (in the rooms' order, so no room name ever enters the
    template) of [temperature, humidity, illuminance, temperature unit] per room."""
    rows = []
    for prefix in rooms.values():
        t, h, i = (f"{prefix}_{s}" for s in SUFFIXES)
        rows.append(f"[states({t!r}), states({h!r}), states({i!r}), state_attr({t!r}, 'unit_of_measurement')]")
    return "[" + ", ".join(rows) + "]"


@dataclass(frozen=True)
class Reading:
    temperature: float | None
    humidity: float | None
    illuminance: float | None
    unit: str | None = "°F"   # None = HA named no unit we know: the temperature is then neither shown nor compared

    def value(self, metric: str) -> float | None:
        return getattr(self, metric)


def _num(raw) -> float | None:
    if raw is None or (isinstance(raw, str) and raw.strip().lower() in _BAD):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value == value and abs(value) < 1e6 else None   # NaN and nonsense are nothing


def parse_readings(raw, rooms: dict[str, str]) -> dict[str, Reading]:
    """presence's answer['climate'] -> {room: Reading}; a malformed answer is {}, an unavailable sensor is None."""
    if not isinstance(raw, list) or len(raw) != len(rooms):
        return {}
    out: dict[str, Reading] = {}
    for room, row in zip(rooms, raw):
        if not isinstance(row, list) or len(row) != 4:
            continue
        # An unknown unit stays unknown (Codex on 71a4577: a defaulted "°F" read a 21°C room as "21°F, below its usual").
        unit = row[3].strip() if isinstance(row[3], str) and row[3].strip() in ("°F", "°C") else None
        reading = Reading(_num(row[0]), _num(row[1]), _num(row[2]), unit)
        if reading.temperature is not None or reading.humidity is not None or reading.illuminance is not None:
            out[room] = reading
    return out


# --- the usual range ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Usual:
    lo: float
    hi: float
    unit: str = "°F"      # the temperature unit it was learned in (humidity ignores it)

    def off(self, value: float | None) -> str | None:
        """'high' | 'low' | None."""
        if value is None:
            return None
        return "high" if value > self.hi else "low" if value < self.lo else None


def resample(points: list[tuple[datetime, float | None]], start: datetime, end: datetime,
             step: timedelta = STEP) -> list[float | None]:
    """Change events -> the value in force at each grid step (a step function), so every five minutes count once."""
    points = sorted(points, key=lambda p: p[0])
    times = [p[0] for p in points]
    out: list[float | None] = []
    t = start
    while t <= end:
        i = bisect.bisect_right(times, t) - 1
        out.append(points[i][1] if i >= 0 else None)
        t += step
    return out


def _quantile(sorted_values: list[float], f: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, int(f * len(sorted_values)))]


def usual_from(hours: list[float], metric: str, unit: str = "°F") -> Usual | None:
    """A room's usual range from its own hourly means, or None when there aren't enough of them to say."""
    if len(hours) < MIN_HOURS:
        return None
    known = sorted(hours)
    margin = (MARGIN_C if unit == "°C" else MARGIN)[metric]
    return Usual(round(_quantile(known, BAND[0]) - margin, 1), round(_quantile(known, BAND[1]) + margin, 1), unit)


def usual_window(now: datetime) -> tuple[datetime, datetime]:
    """The USUAL_DAYS full days before today, house time: what today does never counts as usual today."""
    today = now.astimezone(EASTERN).date()
    start, end = (datetime.combine(d, datetime.min.time(), EASTERN) for d in (today - timedelta(days=USUAL_DAYS), today))
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


def parse_statistics(payload, wanted: set[str]) -> dict[str, list[float]]:
    """HA recorder.get_statistics (hourly means) -> {entity_id: [value]}. An hour without a reading is left out."""
    stats = ((payload or {}).get("service_response") or {}).get("statistics") if isinstance(payload, dict) else None
    out: dict[str, list[float]] = {}
    for entity, rows in (stats.items() if isinstance(stats, dict) else ()):
        if entity in wanted and isinstance(rows, list):
            values = [_num(r.get("mean")) for r in rows if isinstance(r, dict)]
            out[entity] = [v for v in values if v is not None]
    return out


def parse_history(payload, wanted: set[str]) -> dict[str, list[tuple[datetime, float | None]]]:
    """HA /api/history/period (minimal_response) -> {entity_id: [(time, value)]}. Unknown entities are ignored."""
    out: dict[str, list[tuple[datetime, float | None]]] = {}
    if not isinstance(payload, list):
        return out
    for series in payload:
        if not isinstance(series, list) or not series or not isinstance(series[0], dict):
            continue
        entity = series[0].get("entity_id")
        if entity not in wanted:
            continue
        pts = []
        for p in series:
            try:
                pts.append((datetime.fromisoformat(str(p["last_changed"])), _num(p.get("state"))))
            except (KeyError, TypeError, ValueError):
                continue
        out[entity] = pts
    return out


def history_url(base: str, entities: list[str], start: datetime, end: datetime) -> str:
    # end_time is REQUIRED: without it Home Assistant answers one day from the start (12/04: a "14-day" read came back
    # empty, and a "3-day" one held only that third day).
    return (f"{base.rstrip('/')}/api/history/period/{urllib.parse.quote(start.isoformat())}?"
            + urllib.parse.urlencode({"filter_entity_id": ",".join(entities), "end_time": end.isoformat()})
            + "&minimal_response&no_attributes")


def compute_baselines(hours: dict[str, list[float]], rooms: dict[str, str],
                      units: dict[str, str] | None = None) -> dict[tuple[str, str], Usual]:
    """Every room's usual range. A temperature range only for a room whose unit is known (Codex on bc570ed: a band
    learned in one unit must never be read against another, nor take the other unit's margin)."""
    out: dict[tuple[str, str], Usual] = {}
    for room, prefix in rooms.items():
        for metric in METRICS:
            unit = (units or {}).get(room)
            if metric == "temperature" and unit not in ("°F", "°C"):
                continue
            usual = usual_from(hours.get(f"{prefix}_{metric}", []), metric, unit or "°F")
            if usual is not None:
                out[(room, metric)] = usual
    return out


class Baselines:
    """Per-process cache of every room's usual range. get() never blocks and never fetches: when the cache is stale
    it starts ONE background refresh and answers with what it has (nothing, the first time)."""

    def __init__(self, fetch: Callable[[datetime], dict[tuple[str, str], Usual]],
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self._fetch = fetch
        self._clock = clock
        self._lock = threading.Lock()
        self._value: dict[tuple[str, str], Usual] = {}
        self._next_at: datetime | None = None
        self._running = False

    def get(self) -> dict[tuple[str, str], Usual]:
        now = self._clock()
        with self._lock:
            due = not self._running and (self._next_at is None or now >= self._next_at)
            if due:
                self._running = True
            value = self._value
        if due:
            threading.Thread(target=self._refresh, args=(now,), daemon=True, name="room-climate-baselines").start()
        return value

    def refresh_now(self) -> dict[tuple[str, str], Usual]:
        """Synchronous refresh (the watcher's own thread, and tests)."""
        with self._lock:
            self._running = True
        self._refresh(self._clock())
        return self._value

    def _refresh(self, now: datetime) -> None:
        try:
            value = self._fetch(now)
            with self._lock:
                if value:
                    self._value = value
                # An answer, even an empty one (not enough history yet), waits the full 6 hours; only a failed
                # read (HA dark, a timeout) is tried again sooner (Codex on bc570ed).
                self._next_at = now + REFRESH
        except Exception:
            log.warning("room climate: baseline refresh failed; trying again in %s", RETRY, exc_info=True)
            with self._lock:
                self._next_at = now + RETRY
        finally:
            with self._lock:
                self._running = False


def ha_baseline_fetch(base: str, token: str, rooms: dict[str, str], timeout: float = 60.0):
    """The real fetch: ONE read of every room's hourly means (Home Assistant keeps those for good; its history of single
    readings only ~10 days). Every 6 hours, off the turn path."""
    import httpx

    entities = [f"{prefix}_{metric}" for prefix in rooms.values() for metric in METRICS]

    def fetch(now: datetime) -> dict[tuple[str, str], Usual]:
        start, end = usual_window(now)
        with httpx.Client(timeout=timeout) as http:
            r = http.post(f"{base.rstrip('/')}/api/services/recorder/get_statistics?return_response",
                          headers={"Authorization": f"Bearer {token}"},
                          json={"start_time": start.isoformat(), "end_time": end.isoformat(), "statistic_ids": entities,
                                "period": "hour", "types": ["mean"]})
        if r.status_code != 200:
            raise RuntimeError(f"statistics answered {r.status_code}")      # a failed read: tried again sooner
        hours = parse_statistics(json.loads(r.text), set(entities))
        if not any(hours.values()):
            log.warning("room climate: Home Assistant has no hourly statistics for these rooms, so no usual ranges")
        units = _units(base, token, rooms)
        if not units and any(v for k, v in hours.items() if k.endswith("_temperature")):
            raise RuntimeError("the rooms' units did not come")      # what is known stays; asked again sooner
        return compute_baselines(hours, rooms, units)

    return fetch


def _units(base: str, token: str, rooms: dict[str, str]) -> dict[str, str]:
    """Each room's temperature unit (one small template call). Unknown is left out, never guessed: that room then
    gets no temperature range."""
    try:
        import httpx

        tmpl = "{{ [" + ", ".join(f"state_attr({p + '_temperature'!r}, 'unit_of_measurement')"
                                  for p in rooms.values()) + "] | to_json }}"
        with httpx.Client(timeout=5.0) as http:
            r = http.post(f"{base.rstrip('/')}/api/template", headers={"Authorization": f"Bearer {token}"},
                          json={"template": tmpl})
        units = json.loads(r.text) if r.status_code == 200 else []
        return {room: u for room, u in zip(rooms, units) if u in ("°F", "°C")}
    except Exception:
        return {}


# --- her turn ----------------------------------------------------------------------------------------------------

def light_word(lux: float | None) -> str | None:
    if lux is None:
        return None
    word = "dark" if lux < 3 else "dim" if lux < 50 else "lit" if lux < 500 else "bright"
    return f"{word} ({lux:.0f} lx)"


def _fmt(value: float, metric: str, unit: str) -> str:
    return f"{value:.0f}{unit}" if metric == "temperature" else f"{value:.0f}% humidity"


def _range(usual: Usual, metric: str, unit: str) -> str:
    return f"{usual.lo:.0f}-{usual.hi:.0f}{unit}" if metric == "temperature" else f"{usual.lo:.0f}-{usual.hi:.0f}%"


def band_for(baselines: dict[tuple[str, str], Usual], room: str, metric: str, unit: str) -> Usual | None:
    """The room's usual range for this reading, or None. A temperature band counts only in the unit it was learned
    in."""
    usual = baselines.get((room, metric))
    if usual is not None and metric == "temperature" and usual.unit != unit:
        return None
    return usual


def out_of_range(readings: dict[str, Reading], baselines: dict[tuple[str, str], Usual]
                 ) -> list[tuple[str, str, str, float, Usual, str]]:
    """[(room, metric, 'high'|'low', value, usual, unit)] for every reading outside its own usual range."""
    out = []
    for room, reading in readings.items():
        for metric in METRICS:
            usual = band_for(baselines, room, metric, reading.unit)
            value = reading.value(metric)
            side = usual.off(value) if usual else None
            if side:
                out.append((room, metric, side, value, usual, reading.unit))
    return out


def format_climate(readings: dict[str, Reading], baselines: dict[tuple[str, str], Usual],
                   his_room: str | None) -> str:
    """The block, or '' when there's nothing to say (no room for him and nothing out of range)."""
    if not readings:
        return ""
    lines: list[str] = []
    room = (his_room or "").strip().lower()
    reading = readings.get(room)
    if reading is not None:
        parts = []
        for metric in METRICS:
            value = reading.value(metric)
            if value is None or (metric == "temperature" and reading.unit is None):
                continue
            usual = band_for(baselines, room, metric, reading.unit)
            side = usual.off(value) if usual else None
            note = "" if usual is None else (f", {'above' if side == 'high' else 'below'} its usual "
                                             f"{_range(usual, metric, reading.unit)}" if side else ", usual for it")
            parts.append(_fmt(value, metric, reading.unit) + note)
        light = light_word(reading.illuminance)
        if light:
            parts.append(f"light {light}")
        if parts:
            lines.append(f"The {room}, where his phone has settled: " + "; ".join(parts) + ".")
    others = [o for o in out_of_range(readings, baselines) if o[0] != room]
    for other, metric, side, value, usual, unit in others:
        lines.append(f"The {other} is at {_fmt(value, metric, unit)}, {'above' if side == 'high' else 'below'} "
                     f"its usual {_range(usual, metric, unit)}.")
    if not lines:
        return ""
    return ("Room sensors at home (Home Assistant, right now; each room's \"usual\" is its own last two weeks). "
            "Background only: bring it up when it bears on what he says or a room is clearly off, never as a "
            "report.\n" + "\n".join(lines))


# --- the process-wide cache ---------------------------------------------------------------------------------------

_SHARED: dict[tuple[str, tuple], Baselines] = {}
_SHARED_LOCK = threading.Lock()


def shared_baselines(base: str, token: str, rooms: dict[str, str]) -> Baselines:
    """ONE cache per process and configuration, so the turn path and the watcher share a single read."""
    key = (base, tuple(rooms.items()))
    with _SHARED_LOCK:
        cache = _SHARED.get(key)
        if cache is None:
            cache = _SHARED[key] = Baselines(ha_baseline_fetch(base, token, rooms))
        return cache
