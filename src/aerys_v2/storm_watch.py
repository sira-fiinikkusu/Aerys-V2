"""storm_watch — hurricane-season eyes that find the owner first (owner ask,
2026-08-17, from the bath the night the Sticky fleet shipped).

The house had radar iframes and spaghetti-model dashboards — all PULL. Nothing
came and found anyone. The owner's actual requirement is beating the crowd:
official watches post ~48 hours out, when the gas lines already exist. The
tiers map to that timeline:

- tier ① OUTLOOK (the beat-the-lines tier): NHC's tropical weather outlook
  flags disturbances with formation odds up to 7 days ahead — back when a
  supply run is quiet and boring. One calm nudge when an area's odds first
  cross a band (50/70/90%), never a repeat inside a band.
- named storms: anything new the NHC starts tracking in the Atlantic basin
  gets one heads-up by name.
- tier ③ WATCH/WARNING (the loud tier): official NWS alerts for the exact
  home point — hurricane / tropical storm / surge / tornado families — land
  the moment they post, radar picture attached.

Delivery reuses the proactive plumbing the kael line already proved: her own
Discord DM to the owner, plus (when configured) a Home Assistant phone
notification with the imagery attached. Both legs are independent and
fail-open — a dead Discord must not cost the phone ping, and vice versa.

With the reach-out desk wired (board #176, Stage 2: "storm, Kael-note and email
pings routed through it"), the Discord leg becomes the desk: it says the short
line where the house places him and texts the rest, under the owner's rules (a
WARNING breaks through the night, D4; anything else goes as quiet text at night
and is never dropped by the budget). The phone leg with the imagery stays as it
is: the desk has no image path. If the desk itself fails, the old Discord DM goes.

Deliberately a dumb poll loop (60s base tick; alerts every 10 min, outlook
every 6 h, both once at startup). All state is in-memory: a redeploy at worst
repeats one nudge, which beats carrying a table for four events a season.
Every network touch is fail-open — a dark feed just means no news this tick.
Runs as ONE daemon thread in the --serve container only.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger(__name__)

#: NWS requires a descriptive User-Agent and will 403 anonymous defaults.
_NWS_HEADERS = {
    "User-Agent": "aerys-v2 storm-watch (personal home installation)",
    "Accept": "application/geo+json",
}

ALERTS_URL = "https://api.weather.gov/alerts/active?point={point}"
TWO_TEXT_URL = "https://tgftp.nws.noaa.gov/data/raw/ab/abnt20.kmia.two.at.txt"
TWO_FALLBACK_URL = "https://www.nhc.noaa.gov/text/MIATWOAT.shtml"
STORMS_URL = "https://www.nhc.noaa.gov/CurrentStorms.json"
#: Regional NEXRAD frame attached to loud-tier alerts (same station the rain
#: nudge uses). Swap for your region if you are not on the eastern Gulf.
RADAR_IMAGE_URL = "https://radar.weather.gov/ridge/standard/KTBW_0.gif"
OUTLOOK_IMAGE_URL = "https://www.nhc.noaa.gov/xgtwo/two_atl_7d0.png"

#: Default loud-tier event matching: substring families (an NWS event named
#: "Hurricane Force Wind Warning" or "Tropical Storm Watch" should alarm
#: without enumerating every variant) plus two exact single-event names.
DEFAULT_EVENT_FAMILIES = ("Hurricane", "Tropical Storm", "Storm Surge", "Tornado")
#: "Severe Thunderstorm Warning" (Chris 12/13, her ticket T-36: he asked her for spoken storm warnings and she built
#: a text-only check of her own, not knowing this watch already speaks through the desk; this one event was the
#: only thing missing). The WARNING only: a Severe Thunderstorm WATCH is common in Florida and stays out.
DEFAULT_EVENT_EXACT = ("Extreme Wind Warning", "Flash Flood Warning", "Severe Thunderstorm Warning")

#: Outlook nudge bands: first crossing of each band gets one nudge. Reset to
#: quiet only after the basin calms below this floor, so a re-brewing system
#: re-alerts instead of hiding under an old high-water mark.
OUTLOOK_BANDS = (50, 70, 90)
OUTLOOK_RESET_BELOW = 40

_VTEC_RE = re.compile(r"/[OTEX]\.([A-Z]{3})\.([A-Z]{4})\.([A-Z]{2})\.([A-Z])\.(\d{4})\.")
#: VTEC actions that end a warning; a message carrying only these announces nothing.
_VTEC_OVER = ("CAN", "EXP", "UPG")
#: The weather service raises a warning already in force to its gravest form IN PLACE (same tracking number): a
#: tornado emergency, a destructive thunderstorm. That is news, so it is one more key, spoken once more.
_GRAVE = ("CATASTROPHIC", "DESTRUCTIVE")


def _vtec(props: dict) -> list[tuple[str, str]]:
    """[(action, 'office.phenomenon.significance.number')] for every VTEC line on the message."""
    vtec = ((props.get("parameters") or {}).get("VTEC") or [])
    out = []
    for line in vtec if isinstance(vtec, list) else [vtec]:
        for m in _VTEC_RE.finditer(str(line)):
            out.append((m.group(1), ".".join(m.groups()[1:])))
    return out


def warning_over(props: dict) -> bool:
    """Is this message only the end of a warning (a cancellation or an expiry)?"""
    lines = _vtec(props)
    return (str(props.get("messageType") or "").strip().lower() == "cancel"
            or (bool(lines) and all(action in _VTEC_OVER for action, _ in lines)))


def warning_key(props: dict, message_id: str) -> str:
    """What stays the same across every message about one warning: its VTEC tracking number (the line still in
    force, where a message carries several); else the oldest message it refers back to; else its own id."""
    lines = _vtec(props)
    # the line still in force; a brand-new one first, where a message carries more than one
    live = ([track for action, track in lines if action == "NEW"]
            + [track for action, track in lines if action not in _VTEC_OVER and action != "NEW"]
            or [track for _, track in lines])
    if live:
        params = props.get("parameters") or {}
        threats = " ".join(str(v) for k, v in params.items() if "threat" in str(k).lower()).upper()
        grave = any(word in threats for word in _GRAVE) or "emergency" in str(props.get("headline") or "").lower()
        return "vtec:" + live[0] + (":grave" if grave else "")
    refs = [r for r in (props.get("references") or []) if isinstance(r, dict) and r.get("sent") and r.get("identifier")]
    if refs:
        return str(min(refs, key=lambda r: str(r["sent"]))["identifier"])
    return message_id


ALERT_EVERY_TICKS = 1      # every minute (12/24: it was ten, and a tornado warning can be all of ten minutes)
DARK_AFTER_POLLS = 30      # half an hour without an answer: he hears that she can't see warnings
#: Kept with the warnings she has said (StormSeenStore), so a restart in between doesn't forget that he was told she
#: couldn't see (12/28: the service came back, she restarted, and he had to ask).
BLIND = "she-said-she-cannot-see"
FORGET_AFTER_POLLS = 60    # answers in a row without a warning before it counts as over
OUTLOOK_EVERY_TICKS = 360  # 6 h — NHC issues four outlooks a day

#: "Formation chance through 7 days...medium...60 percent." (also matches
#: "near 0 percent"). The 48-hour lines deliberately do NOT match.
_SEVEN_DAY_RE = re.compile(
    r"formation chance through 7 days[.\s\w]*?(\d+)\s*percent", re.IGNORECASE
)
#: Numbered area headers in the outlook text ("1. Eastern Tropical Atlantic:")
_AREA_SPLIT_RE = re.compile(r"^\s*\d+\.\s", re.MULTILINE)


def _fetch_text(url: str) -> str:
    import httpx

    r = httpx.get(url, headers=_NWS_HEADERS, timeout=15.0, follow_redirects=True)
    r.raise_for_status()
    return r.text


def _fetch_json(url: str) -> dict:
    import httpx

    r = httpx.get(url, headers=_NWS_HEADERS, timeout=15.0, follow_redirects=True)
    r.raise_for_status()
    return r.json()


def _strip_pre(html: str) -> str:
    """The shtml fallback wraps the raw product in a <pre> block."""
    m = re.search(r"<pre[^>]*>(.*?)</pre>", html, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else html


def parse_outlook_areas(text: str) -> list[tuple[int, str]]:
    """(seven_day_percent, first_sentence) per numbered outlook area.

    Areas without a 7-day line (or with unparseable text) are skipped —
    fail-open per area, so one malformed block never hides the others.
    """
    areas: list[tuple[int, str]] = []
    blocks = _AREA_SPLIT_RE.split(text)[1:]  # text before area 1 is boilerplate
    for block in blocks:
        m = _SEVEN_DAY_RE.search(block)
        if not m:
            continue
        pct = int(m.group(1))
        # First sentence of the descriptive text: skip the "Area Name:" header
        # line, then take up to the first period.
        body = block.split(":", 1)[1] if ":" in block.split("\n", 1)[0] else block
        sentence = " ".join(body.split(".")[0].split()).strip()
        areas.append((pct, sentence))
    return areas


def band_of(pct: int) -> int:
    """The highest outlook band this percentage has reached (0 = below all)."""
    return max((b for b in OUTLOOK_BANDS if pct >= b), default=0)


def event_matches(event: str, families: tuple, exact: tuple) -> bool:
    return any(fam in event for fam in families) or event in exact


@dataclass(frozen=True)
class StormNotice:
    """One message, with what the desk needs beside the legs' (title, message, image)."""

    kind: str          # warning | alert | outlook | storm | dark | sees (quiet: a line of text, nothing else)
    key: str           # stable per thing announced: the desk's dedupe key
    title: str
    spoken: str        # the short line she may say out loud
    message: str
    image_url: str


def compose_legs(*legs: Callable) -> Callable:
    """One deliver(title, message, image_url) fanned across legs, each leg
    independently fail-open — a dead Discord must not cost the phone ping."""

    def deliver(title: str, message: str, image_url: str) -> None:
        for leg in legs:
            try:
                leg(title, message, image_url)
            except Exception:
                log.warning("storm delivery leg failed (continuing)", exc_info=True)

    return deliver


class StormWatcher:
    def __init__(
        self,
        *,
        point: str,
        deliver: Callable[[str, str, str], None],
        event_csv: str = "",
        fetch_json: Callable[[str], dict] = _fetch_json,
        fetch_text: Callable[[str], str] = _fetch_text,
        sleep_fn: Callable[[float], None] = time.sleep,
        tick_s: float = 60.0,
        store: "StormSeenStore | None" = None,
        reach: "Callable[[StormNotice], None] | None" = None,
    ) -> None:
        self._point = point
        self._deliver = deliver
        self._reach = reach
        self._fetch_json = fetch_json
        self._fetch_text = fetch_text
        self._sleep = sleep_fn
        self._tick_s = tick_s
        exact_override = tuple(
            e.strip() for e in event_csv.split(",") if e.strip()
        )
        # A csv override is an EXACT allowlist; empty keeps the built-ins.
        self._families = () if exact_override else DEFAULT_EVENT_FAMILIES
        self._exact = exact_override or DEFAULT_EVENT_EXACT
        # Seen-state, durable when a store is wired (migration 009): the
        # original in-memory-only design ("a redeploy at worst repeats one
        # nudge") was written for rare deploys — the 2026-08-27 six-deploy
        # day re-announced Dolly on every boot. The store is fail-open in
        # BOTH directions: load failure = start empty (today's behavior),
        # write failure = logged and ignored (a nudge repeat, never a crash).
        self._store = store
        loaded = store.load() if store is not None else None
        self._seen_alerts: set[str] = set(loaded["alerts"]) if loaded else set()
        self._seen_storms: set[str] = set(loaded["storms"]) if loaded else set()
        self._outlook_high_water = int(loaded["outlook_hw"]) if loaded else 0
        # Countdowns start at 0 so both polls run once immediately at startup.
        self._alert_countdown = 0
        self._outlook_countdown = 0
        self._dark_polls = 0
        self._missing: dict[str, int] = {}      # a warning said, and how many answers in a row were without it

    def _notify(self, notice: StormNotice) -> None:
        """The legs (the phone, and Discord when there's no desk), then the desk."""
        if notice.kind != "sees":
            self._deliver(notice.title, notice.message, notice.image_url)
        elif self._reach is None:
            self._deliver(notice.title, notice.spoken, notice.image_url)
        if self._reach is not None:
            self._reach(notice)

    # -- tier ③: official alerts for the home point (fail-open) ------------
    def poll_alerts(self) -> None:
        try:
            data = self._fetch_json(ALERTS_URL.format(point=self._point))
        except Exception:
            self._dark_polls += 1
            if self._dark_polls in (1, DARK_AFTER_POLLS) or self._dark_polls % 360 == 0:
                log.warning("storm watch: the weather service didn't answer (%d in a row)", self._dark_polls, exc_info=True)
            if self._dark_polls == DARK_AFTER_POLLS and BLIND not in self._seen_alerts:      # a restart doesn't say it again
                self._notify(StormNotice(
                    kind="dark", key=f"storm:dark:{int(time.time() // 60)}", title="Weather warnings: no signal",
                    spoken="The weather service isn't answering me, so I can't see storm warnings right now.",
                    message=("The weather service hasn't answered for half an hour, so I can't see tornado or storm warnings "
                             "right now. Your phone's own alerts still work. I keep trying every minute."),
                    image_url=RADAR_IMAGE_URL))
                self._seen_alerts.add(BLIND)
                if self._store is not None:
                    self._store.replace_alerts(self._seen_alerts)
            return
        self._dark_polls = 0
        current: set[str] = set()
        for feature in data.get("features", []):
            props = feature.get("properties", {}) or {}
            event = str(props.get("event") or "")
            # ONE warning, however many messages: the weather service re-issues an active warning every ten or
            # fifteen minutes (a new id each time, messageType "Update"), and cancels it with another. Keyed on
            # the message id, one storm spoke two to four times and broke through the night each time (review
            # 12/13). The key is the warning's own tracking number (VTEC), or the first message it refers back to.
            alert_id = warning_key(props, str(props.get("id") or feature.get("id") or ""))
            if not alert_id or not event_matches(event, self._families, self._exact):
                continue
            if warning_over(props):
                continue                                  # a cancellation or expiry is never announced as a warning
            # A warning in its gravest form also counts as the plain warning having been said: when the weather
            # service later lowers it again, that is not news and must not speak (or page) a third time.
            base = alert_id[:-len(":grave")] if alert_id.endswith(":grave") else alert_id
            if alert_id in current:
                continue                                  # two messages about one warning in the same poll: once
            current.add(base)
            current.add(alert_id)
            if alert_id in self._seen_alerts:
                continue
            headline = props.get("headline") or event
            severity = props.get("severity") or ""
            detail = (props.get("instruction") or props.get("description") or "").strip()
            if len(detail) > 300:
                detail = detail[:297] + "..."
            message = f"{headline}"
            if severity:
                message += f" (severity: {severity})"
            if detail:
                message += f"\n{detail}"
            log.warning("NWS alert active: %s", event)
            self._notify(StormNotice(
                kind="warning" if "Warning" in event else "alert", key=f"storm:alert:{alert_id}",
                title=f"⚠️ {event}", spoken=f"Heads up: the weather service has a {event} out for here.",
                message=message, image_url=RADAR_IMAGE_URL))
        if BLIND in self._seen_alerts:          # after the warnings: a real one never waits behind this
            log.warning("storm watch: the weather service answers again")
            # Each outage has a key of its own: with one a day, the desk dropped the second "I can't see" and the
            # "I can again" of the first one stood there while she was blind (review 12/28).
            self._notify(StormNotice(
                kind="sees", key=f"storm:sees:{int(time.time() // 60)}", title="Weather warnings: back",
                spoken="The weather service answers again, so I can see storm warnings again.", message="", image_url=""))
            self._seen_alerts.discard(BLIND)
        # Every current id is now either old news or just delivered; dropping
        # expired ids keeps the set from growing across a whole season. 12/24: only once it has been gone for an
        # hour: the service sometimes answers with an empty list, and the warning's return paged him again.
        self._missing = {a: self._missing.get(a, 0) + 1 for a in self._seen_alerts - current}
        self._seen_alerts = current | {a for a, n in self._missing.items() if n <= FORGET_AFTER_POLLS}
        if self._store is not None:
            self._store.replace_alerts(self._seen_alerts)

    # -- tier ①: outlook bands + new named storms (fail-open) --------------
    def poll_outlook(self) -> None:
        text = None
        try:
            text = self._fetch_text(TWO_TEXT_URL)
        except Exception:
            log.debug("primary outlook fetch failed — trying fallback", exc_info=True)
            try:
                text = _strip_pre(self._fetch_text(TWO_FALLBACK_URL))
            except Exception:
                log.warning("storm watch: neither copy of the tropical outlook could be read", exc_info=True)
        if text:
            self._check_outlook(text)
        try:
            storms = self._fetch_json(STORMS_URL)
        except Exception:
            log.warning("storm watch: the current-storms list couldn't be read", exc_info=True)
            return
        self._check_new_storms(storms)

    def _check_outlook(self, text: str) -> None:
        areas = parse_outlook_areas(text)
        if not areas:
            return
        pct, sentence = max(areas, key=lambda a: a[0])
        if pct < OUTLOOK_RESET_BELOW:
            # Basin calmed down — re-arm so the next brewing system alerts.
            if self._outlook_high_water != 0 and self._store is not None:
                self._store.set_outlook_high_water(0)
            self._outlook_high_water = 0
            return
        band = band_of(pct)
        if band <= self._outlook_high_water:
            return
        self._outlook_high_water = band
        if self._store is not None:
            self._store.set_outlook_high_water(band)
        log.info("tropical outlook crossed the %d%% band (max %d%%)", band, pct)
        self._notify(StormNotice(
            kind="outlook", key=f"storm:outlook:{band}", title="🌀 Tropical outlook",
            spoken=f"Tropical outlook: an area out there is at {pct} percent odds of forming over the next week.",
            message=(f"An area is at {pct}% formation odds over the next 7 days — "
                     f"{sentence}. Worth staying ahead of the crowd."),
            image_url=OUTLOOK_IMAGE_URL))

    def _check_new_storms(self, data: dict) -> None:
        for storm in data.get("activeStorms", []) or []:
            sid = str(storm.get("id") or "")
            bin_number = str(storm.get("binNumber") or "")
            atlantic = sid.lower().startswith("al") or bin_number.upper().startswith("AT")
            if not sid or not atlantic or sid in self._seen_storms:
                continue
            self._seen_storms.add(sid)
            if self._store is not None:
                self._store.add_storm(sid)
            name = storm.get("name") or sid
            classification = storm.get("classification") or ""
            intensity = storm.get("intensity") or ""
            detail = " ".join(
                str(part) for part in (classification, intensity and f"{intensity} kt")
                if part
            )
            log.info("new named system in the Atlantic: %s", name)
            self._notify(StormNotice(
                kind="storm", key=f"storm:new:{sid}", title=f"🌀 {name}",
                spoken=f"The hurricane center is now tracking {name}.",
                message=(f"The NHC is now tracking {name}"
                         + (f" ({detail})" if detail else "")
                         + " in the Atlantic basin. Calm heads-up — track and cone attached."),
                image_url=OUTLOOK_IMAGE_URL))

    # -- loop --------------------------------------------------------------
    def tick(self) -> None:
        """One base tick — separated from the loop so tests drive it."""
        if self._alert_countdown <= 0:
            self._alert_countdown = ALERT_EVERY_TICKS
            self.poll_alerts()
        if self._outlook_countdown <= 0:
            self._outlook_countdown = OUTLOOK_EVERY_TICKS
            self.poll_outlook()
        self._alert_countdown -= 1
        self._outlook_countdown -= 1

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick()
        log.info(
            "storm watcher up | alerts every %d min, outlook every %d h",
            ALERT_EVERY_TICKS * self._tick_s // 60,
            OUTLOOK_EVERY_TICKS * self._tick_s // 3600,
        )
        while True:
            try:
                self.tick()
            except Exception:
                log.warning("storm watch tick failed", exc_info=True)
            self._sleep(self._tick_s)


def _legs_for(settings) -> tuple[Callable, Callable]:
    """The two real legs, (discord, phone). Discord = her own DM to the owner (the
    kael-line plumbing, owner id resolved fresh per event — storms are rare
    enough that a lookup per nudge is nothing, and it survives restarts of
    either side). Phone = an HA notify service with the imagery attached."""

    def discord_leg(title: str, message: str, image_url: str) -> None:
        token = settings.discord_bot_token
        if token is None:
            return
        from aerys_v2.kael_line import _discord_dm_send, _owner_platform_id

        owner_id = _owner_platform_id(settings, "discord")
        if not owner_id:
            return
        _discord_dm_send(
            token.get_secret_value(), owner_id, f"**{title}**\n{message}\n{image_url}"
        )

    def phone_leg(title: str, message: str, image_url: str) -> None:
        if not settings.storm_notify_service or settings.ha_token is None:
            return
        import httpx

        httpx.post(
            f"{settings.ha_base_url.rstrip('/')}/api/services/notify/"
            f"{settings.storm_notify_service}",
            json={
                "title": title,
                "message": message,
                "data": {"image": image_url},
            },
            headers={
                "Authorization": f"Bearer {settings.ha_token.get_secret_value()}"
            },
            timeout=10.0,
        ).raise_for_status()       # a renamed phone answers 404: that isn't delivered (12/24)

    return discord_leg, phone_leg


#: What each kind of storm message is to the desk (reach.py). A WARNING for the home
#: point is safety: the owner's D4 lets storm warnings, and only those, break through
#: the night, spoken where he is. A watch or other loud-family alert is timely: it goes
#: now (quiet text at night or in a meeting) and the daily budget never drops it. The
#: outlook band and a newly named storm are the days-ahead heads-ups this watcher
#: exists for ("beating the crowd"): a handful a season, so timely too, never budgeted
#: away; at night they go as quiet text rather than wait for the morning.
URGENCY = {"warning": "safety", "alert": "timely", "outlook": "timely", "storm": "timely"}


def storm_reach_for(desk, *, fallback: Callable[[str, str, str], None] | None = None
                    ) -> Callable[[StormNotice], None]:
    """notice -> the desk. If the desk can't take it (its record is the NAS), the old
    Discord DM goes instead: a storm warning must never be lost to a database blink."""
    from datetime import datetime, timezone

    from aerys_v2.reach import DEDUPE_WINDOW, ReachEvent

    def reach(notice: StormNotice) -> None:
        try:
            outcome = desk.reach_out(ReachEvent(
                source="storm_watch", topic="weather", headline=notice.spoken,
                detail=f"{notice.message}\n{notice.image_url}".strip(), text_only=notice.kind == "sees", urgency=URGENCY.get(notice.kind, "timely"),
                dedupe_key=notice.key))
            log.info("storm %s: %s by the desk", notice.kind, outcome)
        except Exception:
            # If its row landed, the desk has it and its watcher retries the delivery: a DM
            # now would be a second copy. Only a notice the desk never took goes direct. If
            # that can't be told (the ledger is unreachable), a WARNING goes direct anyway (a
            # second copy beats a lost warning); anything else doesn't (the phone leg has it).
            try:
                # The desk's own clock, as every desk decision: the wall clock here made this a time bomb in
                # the suite (11/10: a day after its fixed test date, the desk's row read as "not taken").
                now = desk.clock() if callable(getattr(desk, "clock", None)) else datetime.now(timezone.utc)
                taken = desk.store.recently_sent(notice.key, now - DEDUPE_WINDOW)
            except Exception:
                taken = URGENCY.get(notice.kind) != "safety"
            if taken:
                log.warning("storm %s: the desk has it (or can't say); not sending a direct DM",
                            notice.kind, exc_info=True)
                return
            log.warning("storm %s: the desk failed; sending the DM directly", notice.kind, exc_info=True)
            if fallback is not None:
                try:
                    fallback(notice.title, notice.message or notice.spoken, notice.image_url)
                except Exception:
                    log.warning("storm %s: the direct DM failed too", notice.kind, exc_info=True)

    return reach


class StormSeenStore:
    """Durable seen-state over v2_storm_seen (migration 009). Every method is
    fail-open: storms are rare and a repeated nudge is annoying, but a watcher
    that dies because the NAS blinked is the outage class this codebase keeps
    paying down. A fresh connection per call — the checkpointer-pool lesson:
    long-lived connections are how outages outlive their cause."""

    def __init__(self, database_url: str) -> None:
        self._url = database_url.replace("postgresql+psycopg://", "postgresql://")

    def _exec(self, sql: str, params: tuple = ()) -> list | None:
        import psycopg

        with psycopg.connect(self._url, connect_timeout=5) as conn:
            cur = conn.execute(sql, params)
            rows = cur.fetchall() if cur.description else None
            conn.commit()
            return rows

    def load(self) -> dict | None:
        try:
            rows = self._exec("SELECT kind, key, value FROM v2_storm_seen") or []
            state = {"alerts": set(), "storms": set(), "outlook_hw": 0}
            for kind, key, value in rows:
                if kind == "alert":
                    state["alerts"].add(key)
                elif kind == "storm":
                    state["storms"].add(key)
                elif kind == "outlook_hw":
                    state["outlook_hw"] = int(value or 0)
            return state
        except Exception:
            log.warning("storm seen-state load failed — starting empty", exc_info=True)
            return None

    def add_storm(self, sid: str) -> None:
        try:
            self._exec(
                "INSERT INTO v2_storm_seen (kind, key) VALUES ('storm', %s)"
                " ON CONFLICT DO NOTHING",
                (sid,),
            )
        except Exception:
            log.warning("storm seen-state write failed (harmless)", exc_info=True)

    def replace_alerts(self, current: set[str]) -> None:
        try:
            self._exec("DELETE FROM v2_storm_seen WHERE kind = 'alert'")
            for alert_id in current:
                self._exec(
                    "INSERT INTO v2_storm_seen (kind, key) VALUES ('alert', %s)"
                    " ON CONFLICT DO NOTHING",
                    (alert_id,),
                )
        except Exception:
            log.warning("alert seen-state write failed (harmless)", exc_info=True)

    def set_outlook_high_water(self, band: int) -> None:
        try:
            self._exec(
                "INSERT INTO v2_storm_seen (kind, key, value)"
                " VALUES ('outlook_hw', 'high_water', %s)"
                " ON CONFLICT (kind, key) DO UPDATE SET value = EXCLUDED.value,"
                " seen_at = now()",
                (str(band),),
            )
        except Exception:
            log.warning("outlook seen-state write failed (harmless)", exc_info=True)


def start_storm_watch(settings, desk=None) -> threading.Thread | None:
    """Arm-and-forget: None unless a home point is configured — the standard
    optional-seam pattern. The point stays in the environment: it is a street
    address in disguise and this repo is public. With the reach-out desk, it
    replaces the Discord leg; the phone leg stays."""
    point = (settings.storm_watch_latlon or "").strip()
    if not point:
        return None
    store = None
    if settings.database_url:
        store = StormSeenStore(settings.database_url)
    discord_leg, phone_leg = _legs_for(settings)
    watcher = StormWatcher(
        point=point,
        deliver=compose_legs(phone_leg) if desk is not None else compose_legs(discord_leg, phone_leg),
        event_csv=settings.storm_alert_events,
        store=store,
        reach=storm_reach_for(desk, fallback=discord_leg) if desk is not None else None,
    )
    thread = threading.Thread(
        target=watcher.run_forever, daemon=True, name="storm-watch"
    )
    thread.start()
    return thread
