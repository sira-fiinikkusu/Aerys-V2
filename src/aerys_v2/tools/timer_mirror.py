"""timer_mirror: a room speaker's timers, written where a wall screen can read them.

Owner ask 11/30: a timer she sets on the kitchen speaker should count down on the hallway planner.
The speaker keeps its timers to itself: Home Assistant runs them on the device and exposes no
entity for them. But every timer asked of her goes through the timer tool, so on a successful start
or cancel for one of the configured devices the tool also calls this, and this writes the list to
ONE Home Assistant state:

    <entity>   state = how many are running
               attributes.timers = [{"name": "pasta", "ends": 1796083200}, ...]   (ends: epoch seconds)

A screen counts down from `ends` by its own clock. The list is read back from Home Assistant before
every change, so it survives a restart of this process, and anything that ended more than a minute
ago is dropped on the way.

What it cannot know: a timer stopped at the speaker itself (its button) never passes through her, so
it stays on the screen until its time is up.

Failure posture: a mirror must never cost a timer. Every failure is logged and swallowed, and the
tool's own answer never depends on it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

import httpx

log = logging.getLogger(__name__)

KEEP_AFTER_END_S = 60          # a finished timer stays listed this long, so a screen can show it as done
NAME_MAX = 40
LIST_MAX = 8


def devices_set(csv: str | None) -> frozenset[str]:
    return frozenset(p.strip() for p in (csv or "").split(",") if p.strip())


def build_timer_mirror(*, base_url: str, token: str, entity: str | None, devices: frozenset[str],
                       now_fn: Callable[[], float] = time.time,
                       client: httpx.Client | None = None) -> Callable[[str | None, int | None, str], None] | None:
    """Return mirror(device_id, seconds, label), or None when nothing is configured.

    seconds is the timer's length on a start, None on a cancel. A device that is not configured is
    ignored: only the rooms named in the setting reach the screen.
    """
    if not entity or not devices:
        return None
    url = f"{base_url.rstrip('/')}/api/states/{entity}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    http = client or httpx.Client(timeout=5.0)
    lock = threading.Lock()

    def _current(now: float) -> list[dict]:
        r = http.get(url, headers=headers)
        if r.status_code == 404:           # never written yet
            return []
        r.raise_for_status()
        rows = ((r.json().get("attributes") or {}).get("timers")) or []
        out = []
        for row in rows if isinstance(rows, list) else []:
            try:
                ends = float(row.get("ends"))
            except (AttributeError, TypeError, ValueError):
                continue
            if ends == ends and ends > now - KEEP_AFTER_END_S and ends < now + 86400 * 2:
                out.append({"name": str(row.get("name") or "")[:NAME_MAX], "ends": int(ends)})
        return out

    def mirror(device_id: str | None, seconds: int | None, label: str = "") -> None:
        if not device_id or device_id not in devices:
            return
        name = (label or "").strip()[:NAME_MAX]
        try:
            with lock:
                now = now_fn()
                rows = _current(now)
                if seconds is None:
                    # A cancel with no name only succeeds on the speaker when one timer is running there,
                    # so every listed one is gone (a leftover from a button press included).
                    rows = [r for r in rows if name and r["name"].lower() != name.lower()]
                else:
                    rows.append({"name": name, "ends": int(now + int(seconds))})
                rows = sorted(rows, key=lambda r: r["ends"])[:LIST_MAX]
                running = sum(1 for r in rows if r["ends"] > now)
                http.post(url, headers=headers, json={
                    "state": str(running),
                    "attributes": {"timers": rows, "friendly_name": "Kitchen timers", "icon": "mdi:timer-outline"},
                }).raise_for_status()
        except Exception as e:  # noqa: BLE001  (a mirror never costs a timer)
            log.warning("timer mirror: could not write %s (%s); the timer itself is unaffected", entity, e)

    return mirror
