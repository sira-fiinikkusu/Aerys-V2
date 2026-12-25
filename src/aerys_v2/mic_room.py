"""Was anybody in the room an open microphone heard a sentence in (#330, 12/24, her own wish: the chatter).

Measured over one day of open-mic lines: the two she wrongly answered in the office both came while its own sensors saw
nobody there, and every right one had somebody. Her prompt already listed the rooms with somebody in them, far from the
words she was judging. Said right beside them (factory.mic_room_line) it changes what she does; it stays a fact for her,
never a gate: a person who sits still, or calls in from the door, is real too.

Only rooms named in VOICE_AMBIENT_ROOM_SENSORS, so only rooms with a door: an open kitchen reads empty while people
stand at its counter. Unknown is never "empty": no answer, a late one, a member of the sensor's group that is away, or a
sensor that changed within the last minutes all say nothing."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable

log = logging.getLogger(__name__)

TIMEOUT_S = 0.7         # in all, however the answer trickles in: it stands between his words and her answer
#: Quiet this long before "nobody was in". The office's sensors lose somebody who sits still for up to two and a half
#: minutes; the two wrong answers came after 209 and 249 s.
EMPTY_FOR_S = 180.0
#: Asked in one template, so the age is counted by Home Assistant's own clock, and a group with a member that is away
#: (which still says "off") isn't believed.
TEMPLATE = ("{{% set e = '{entity}' %}}{{% set m = state_attr(e, 'entity_id') or [] %}}"
            "{{{{ {{'state': states(e), 'quiet_s': (now() - states[e].last_changed).total_seconds() if states[e] else 0,"
            " 'away': (expand(m) | selectattr('state', 'in', ['unavailable', 'unknown']) | list | count)"
            " + ((m | count) - (expand(m) | list | count))}} | to_json }}}}")


def room_sensors(spec: str) -> dict[str, tuple[str, str]]:
    """'<device_id>=<room>:binary_sensor.x,...' -> {device_id: (room, entity)}. A malformed entry is skipped, said once."""
    out: dict[str, tuple[str, str]] = {}
    for item in filter(None, (part.strip() for part in (spec or "").split(","))):
        m = re.fullmatch(r"([0-9a-f]{32})\s*=\s*([a-z][a-z ]{1,30}?)\s*:\s*(binary_sensor\.[a-z0-9_]+)", item)
        if m is None:
            log.warning("voice_ambient_room_sensors: skipping malformed entry %r", item)
            continue
        out[m[1]] = (m[2], m[3])
    return out


def mic_room_fn_for(settings, post: Callable | None = None, timeout_s: float = TIMEOUT_S):
    """(device_id) -> the room's name when its sensor has seen nobody for EMPTY_FOR_S, else None; None when unarmed.
    `post` is the HTTP seam (httpx.post by default)."""
    sensors = room_sensors(getattr(settings, "voice_ambient_room_sensors", "") or "") if settings is not None else {}
    if not sensors or getattr(settings, "ha_token", None) is None:
        return None
    base, token = str(settings.ha_base_url).rstrip("/"), settings.ha_token.get_secret_value()

    def read(entity: str, box: dict) -> None:
        try:
            import json

            import httpx

            r = (post or httpx.post)(f"{base}/api/template", headers={"Authorization": f"Bearer {token}"},
                                     json={"template": TEMPLATE.format(entity=entity)}, timeout=httpx.Timeout(timeout_s))
            r.raise_for_status()
            seen = json.loads(r.text)
            box["quiet_s"] = float(seen["quiet_s"]) if seen["state"] == "off" and seen["away"] == 0 else 0.0
        except Exception as exc:  # noqa: BLE001 -- a fact she can do without, never a reason to fail a turn
            box["why"] = type(exc).__name__

    def empty_room(device_id: str | None) -> str | None:
        room, entity = sensors.get(device_id or "", ("", ""))
        if not room:
            return None
        box: dict = {}
        reader = threading.Thread(target=read, args=(entity, box), name="mic-room", daemon=True)
        reader.start()
        reader.join(timeout_s)                      # httpx bounds each phase, not the whole
        quiet_s = box.get("quiet_s")
        if quiet_s is None:
            log.info("voice: the %s's sensor wasn't read (%s)", room, box.get("why", "too slow"))
            return None
        if quiet_s < EMPTY_FOR_S:
            return None
        log.info("voice: the %s was empty when the open microphone heard this (%d s)", room, quiet_s)
        return room

    return empty_room
