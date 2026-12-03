"""Her evening heads-up, also as a card on his desktop (the owner, 2026-12-02: her pop-up cards, step 2).

OFF by default since 12/02 19:05: the first real card repeated, word for word, what her window had just printed
(the owner: "basically a text regurgitation of what was in her chat window"). Her own card tool makes the card
at heads-up time now, as visuals that support what she says; this stays as a switch (desk_cards).

Her desktop can show small cards that rise out of her core on her screen (step 1, on the desktop itself). This
sends one when her evening heads-up has been SAID ALOUD in a room of the house: the same words the room heard,
so he can read again what he just heard. It is the "while you were out" card's road and its rule
(desk_away.py): only what the house already heard (status sent, spoken in a room, not text-only), nothing while
he has company set. Nothing is written by her for the card and nothing here changes when, whether or how
anything is delivered: it only reads the reach-out desk's record after the fact.

    from    "evening heads-up"
    title   when she said it ("7:02 PM")
    items   one line: her words as the room heard them, voice tags taken out, clipped

A card is sent once per reach-out. What was said before this started is never sent (a restart at nine does
not show the seven o'clock card again, nor does one while he had company). Nothing said more than GIVE_UP ago
is posted, first try or retry: a heads-up card long after the words is worse than none.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")
#: The kinds of reach-out shown as a card, and the card's label. The owner's go (12/02 15:21) was the evening one.
SHOWN = {"evening": "evening heads-up"}
CARD_CHARS = 600
#: How far back each read looks. The desk stamps spoken_at when it decides, and the row is written after the
#: speaker has been handed the words, so a row can appear a little after its own time.
LOOKBACK = timedelta(minutes=10)
#: A card not on the desktop by then is given up (a failed post, or a row first seen late: after a read outage,
#: or when his company ends).
GIVE_UP = timedelta(minutes=5)
#: Posted ids remembered (each is one reach-out); far more than a day holds.
REMEMBER = 200


def clip(text, limit: int = CARD_CHARS) -> str:
    flat = " ".join(str(text or "").split())
    if len(flat) <= limit:
        return flat
    cut = flat.rfind(" ", 0, limit)
    return flat[: cut if cut > limit // 2 else limit].rstrip(" ,;:") + "…"


def heard(headline) -> str:
    """Her words as the room heard them, for a screen: what the speaker read, without voice tags."""
    from aerys_v2.service import strip_emotion_tags
    from aerys_v2.spoken import spoken

    return clip(strip_emotion_tags(spoken(str(headline or ""))))


def card_for(source: str, headline, said_at: datetime) -> dict | None:
    label = SHOWN.get(str(source))
    text = heard(headline)
    if label is None or not text:
        return None
    return {"size": "medium" if len(text) > 140 else "small", "importance": "normal", "from": label,
            "title": said_at.astimezone(EASTERN).strftime("%-I:%M %p"), "items": [{"t": "line", "text": text}]}


class PostgresCardSource:
    """Reads the reach-out desk's record: what of the shown kinds was said aloud in a room since `since`."""

    def __init__(self, database_url: str, connect=None):
        self.database_url, self._connect_with = database_url, connect

    def _connect(self):
        if self._connect_with is not None:
            return self._connect_with()
        import psycopg

        return psycopg.connect(self.database_url, connect_timeout=5, options="-c statement_timeout=5000")

    def read(self, since: datetime, now: datetime) -> list[tuple]:
        """[(id, source, headline, spoken_at)], oldest first; [] while he has company set."""
        with self._connect() as conn:
            prefs = conn.execute("SELECT company_until FROM v2_reach_prefs WHERE id = 1").fetchone()
            if prefs and prefs[0] is not None and prefs[0] > now:
                return []
            # The same filter as the "while you were out" card: said ALOUD in a ROOM of the house ('device:'
            # surfaces went to his phone or a note display, which the room did not hear), never text-only.
            return conn.execute(
                "SELECT id, source, headline, spoken_at FROM v2_reachouts WHERE status = 'sent' AND spoken_at >= %s "
                "AND surface LIKE 'room:%%' AND NOT text_only AND source = ANY(%s) ORDER BY spoken_at, id LIMIT 20",
                (since, sorted(SHOWN))).fetchall()


class DeskCards:
    """tick() reads what was said aloud lately and posts a card for each reach-out not yet sent, said after
    this started and no more than GIVE_UP ago. A read that fails changes nothing; a post that fails is tried
    next tick until GIVE_UP after it was said."""

    def __init__(self, url: str, reader: Callable[[datetime, datetime], list], *,
                 post: Callable[[str, dict], None] | None = None, clock: Callable[[], datetime] | None = None,
                 tick_s: float = 10.0):
        self.url, self.read, self.tick_s = url, reader, tick_s
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._post = post or self._http_post
        self._client = None
        self.done: list = []                 # reach-out ids already sent (or given up), oldest first
        self.started_at = self.clock()       # nothing said before this is ever sent
        self._stop = threading.Event()

    def _http_post(self, url: str, body: dict) -> None:
        if self._client is None:
            import httpx

            self._client = httpx.Client(timeout=2.0)
        self._client.post(url, json=body).raise_for_status()

    def _mark(self, rid) -> None:
        self.done.append(rid)
        del self.done[:-REMEMBER]

    def tick(self) -> list[str]:
        """What happened to each row read: "sent <id>", "failed <id>", "gave up <id>"; ["failed"] if the read failed."""
        now = self.clock()
        try:
            rows = self.read(now - LOOKBACK, now)
        except Exception as e:
            log.debug("desk cards: couldn't read what she said (%s)", type(e).__name__)
            return ["failed"]
        out = []
        for rid, source, headline, said_at in rows:
            if rid in self.done:
                continue
            if said_at < self.started_at:
                self._mark(rid)
                continue
            if now - said_at > GIVE_UP:
                self._mark(rid)
                log.info("desk cards: reach %s was said %d min ago; too late for a card", rid, int((now - said_at).total_seconds() // 60))
                out.append(f"gave up {rid}")
                continue
            card = card_for(source, headline, said_at)
            if card is None:
                self._mark(rid)
                continue
            try:
                self._post(self.url, {"card": dict(card, id=f"reach-{rid}")})
            except Exception as e:
                log.debug("desk cards: the desktop didn't take reach %s (%s); tried again", rid, type(e).__name__)
                out.append(f"failed {rid}")
                continue
            self._mark(rid)
            log.info("desk cards: reach %s (%s) sent as a card", rid, source)
            out.append(f"sent {rid}")
        return out

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick
        log.info("desk cards armed | %s | every %ss", ", ".join(sorted(SHOWN)), self.tick_s)
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                log.warning("desk cards tick failed", exc_info=True)
            self._stop.wait(self.tick_s)

    def start(self) -> threading.Thread:  # pragma: no cover - live only
        t = threading.Thread(target=self.run_forever, name="desk-cards", daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        self._stop.set()


def desk_cards_for(settings) -> DeskCards | None:
    """None unless armed: desk_cards on, the mirror listener's address and a database."""
    if (not getattr(settings, "desk_cards", False) or not getattr(settings, "panel_mirror_url", None)
            or not getattr(settings, "database_url", None)):
        return None
    return DeskCards(str(settings.panel_mirror_url), PostgresCardSource(settings.database_url).read)
