"""#330 heard cue (12/20): the satellite light that says "she heard you".

With no wake word the satellites stay quiet while they listen and think (noise reaches HA all the time, and a ring
that lit on every noise said nothing). So after he stops talking there were 5-9 s with no sign she would answer.
The moment the door lets a no-wake-word sentence in, it calls the satellite's own HA service (an ESPHome api action,
voice_heard_cue_map); the firmware shows its thinking look until she speaks, the turn ends quietly, or 20 s pass.

Fire-and-forget: the call runs on its own daemon thread with a short timeout, logs one line, and every failure is
swallowed. It is never part of the turn: it cannot delay, change or fail her reply.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

log = logging.getLogger(__name__)

TIMEOUT_S = 1.5


def heard_cue_for(settings, post: Callable | None = None) -> Callable[[str | None], bool] | None:
    """(device_id) -> bool (whether a call was started), or None when unarmed: no settings, no ha_token, or an empty
    voice_heard_cue_map. An unmapped device is a no-op (False). `post` is the HTTP seam (httpx.post by default)."""
    from aerys_v2.config import heard_cue_map

    if settings is None or getattr(settings, "ha_token", None) is None:
        return None
    cues = heard_cue_map(settings)
    if not cues:
        return None
    base = str(settings.ha_base_url).rstrip("/")
    token = settings.ha_token.get_secret_value()

    def call(device_id: str, domain: str, service: str, data: dict | None = None) -> None:
        started = time.monotonic()
        try:
            import httpx

            send = post if post is not None else httpx.post
            # The same bound on every phase (connect, write, read, pool), not only the read.
            r = send(f"{base}/api/services/{domain}/{service}",
                     headers={"Authorization": f"Bearer {token}"}, json=dict(data or {}), timeout=httpx.Timeout(TIMEOUT_S))
            r.raise_for_status()
            log.info("voice: heard cue on %s sent (%s.%s, %d ms)", device_id, domain, service,
                     (time.monotonic() - started) * 1000)
        except Exception as exc:     # never part of the turn: a failed light is only a log line
            log.info("voice: heard cue on %s not sent (%s.%s, %d ms, %s)", device_id, domain, service,
                     (time.monotonic() - started) * 1000, type(exc).__name__)

    def fire(device_id: str | None) -> bool:
        target = cues.get(device_id or "")
        if target is None:
            return False
        try:
            threading.Thread(target=call, args=(device_id, *target), daemon=True, name="heard-cue").start()
        except Exception as exc:     # a thread that cannot start costs the light, never the turn
            log.info("voice: heard cue on %s not started (%s)", device_id, type(exc).__name__)
            return False
        return True

    return fire
