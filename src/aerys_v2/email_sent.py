"""Fence item 18 (Chris 12/14, "same here"): someone she has already emailed with his yes, she can write to again
without asking. A new person still waits for his yes (item 19, unchanged).

WHO gets that freedom (his_own_turn, below; Kael's ruling after review r1): only a turn the door itself calls him,
his own typed text or his voice as a strong named match (hands_gate.asker in HIMSELF), in a private room (a Discord
or Telegram DM, his desk, a voice turn through the token-authed door), never on Kael's line, a wake-up, a job's
return or his glasses lens. prepare_origin (outside_guard.py) writes the answer once per turn on the outside-text
holder (HIS_OWN); the guard and send_email both read it there (turn_is_his). No owner configured: no answer, so no
freedom.

"Already emailed with his yes" is this ledger (v2_email_sent, migration 041), and only this: a row that makes an
address known is written when the mail tool says 'Sent:' for a send that went on his yes to the draft he was shown
(G3), given in a turn that passes his_own_turn, or on his tap (his Approve button showing the exact mail). A yes on
another line (Kael's line, the panel, the lens, a bare /ask) still sends as before, but is recorded as OTHER_YES and
makes nobody known. Nothing else makes an address known: not a draft, not mail she received, not a saved contact,
not her own confirmed=true. The match is the exact address, lowercased and trimmed; display names, plus-addresses
and dots are not folded.

Sends that went because every recipient was already known are written too (how='known_recipient'), as is a send on
her own confirmed=true with the draft gate off (how='confirmed_flag'), so each email that went is on record. Neither
makes anyone known.

Send once (review r1 #5, the send_message reservation): a known-recipient send reserves its exact mail (the set of
recipients, the collapsed subject, the trimmed body) before it goes. The same mail while that attempt is unresolved,
or within ten minutes of it (sent, or broken off and so maybe gone), is refused as already sent. A definite refusal
before or by the mail server releases it. A different mail goes through.

Fails to today's behaviour: no ledger, or one that can't be read, means nobody is known (a new-recipient send, as
before); a record that can't be written is logged and never changes what the send said. A reservation that can't be
made refuses the send (it might be a second one).
"""
from __future__ import annotations

import hashlib
import logging
import threading
from datetime import datetime, timedelta, timezone

log = logging.getLogger(__name__)

HIS_YES, HIS_TAP, KNOWN, FLAG = "his_yes", "his_tap", "known_recipient", "confirmed_flag"
#: A yes to a shown draft from a line that isn't his own turn (Kael's line, the panel, the lens, a bare /ask).
OTHER_YES = "yes_not_his_own_turn"
#: The ways a send makes its recipients known.
MAKES_KNOWN = (HIS_YES, HIS_TAP)
HOWS = (HIS_YES, HIS_TAP, KNOWN, FLAG, OTHER_YES)

#: The outside-text holder's key for "this turn is his own" (written by outside_guard.prepare_origin).
HIS_OWN = "his_own_turn"

#: How long a finished known-recipient send blocks the exact same mail (send_message's window).
WINDOW = timedelta(minutes=10)
TWICE = "NOT SENT: that exact mail was just sent (or may have gone); I won't send it twice."
RESERVE_DOWN = "NOT SENT: I couldn't check whether this exact mail already went, so nothing was sent."
_TEXT_PLATFORMS = ("discord", "telegram")


def normalize(address) -> str:
    return str(address or "").strip().lower()


def recipients(to) -> list[str]:
    """`to` split as send_email splits it (commas, ends trimmed), each lowercased."""
    return [normalize(a) for a in str(to or "").split(",") if a.strip()]


def kael_line(thread_id) -> bool:
    """Kael's line (a kael: thread, any case, as turns.derive_channel compares) carries Chris's id but isn't him."""
    return str(thread_id or "").strip().lower().startswith("kael:")


def _private_room(identity: dict, thread_id) -> bool:
    """A DM (Discord or Telegram, channel_kind 'dm': text_one_loop_eligible's test), his desk, or a voice turn through
    the token-authed door (privacy_context 'private', which that door sets). Never a guild channel or a group."""
    from aerys_v2.state import is_desk_surface, is_voice_turn
    platform = str(identity.get("platform") or "").strip().lower()
    if platform in _TEXT_PLATFORMS:
        return str(identity.get("channel_kind") or "").strip().lower() == "dm"
    if is_desk_surface(identity):
        return True
    if is_voice_turn(identity, thread_id):
        return identity.get("privacy_context") == "private"
    return False


def his_own_turn(identity, thread_id, owner, members=None) -> bool:
    """The one test for "this turn is him" (fence item 18): see the module docstring. Fails closed."""
    from aerys_v2.hands_gate import HIMSELF, asker
    from aerys_v2.state import is_lens_surface
    ident = identity if isinstance(identity, dict) else {}
    if not owner or kael_line(thread_id):
        return False
    if (ident.get("unattended") or ident.get("home_job_return")
            or str(ident.get("platform") or "").strip().lower() == "wake" or is_lens_surface(ident)):
        return False
    if not _private_room(ident, thread_id):
        return False
    try:
        return asker(ident, thread_id, owner, members) in HIMSELF
    except Exception:
        log.warning("email: could not tell who is asking; not his own turn", exc_info=True)
        return False


def turn_is_his(configurable) -> bool:
    """What prepare_origin decided for this turn. Anything missing (no owner, no holder): False."""
    holder = (configurable or {}).get("outside_text") if isinstance(configurable, dict) else None
    return isinstance(holder, dict) and holder.get(HIS_OWN) is True


def mail_key(to, subject, body) -> str:
    """The exact mail for send-once: the set of recipients, the subject as sent (collapsed), the body (trimmed)."""
    addrs = ",".join(sorted(set(recipients(to))))
    subj = " ".join(str(subject or "").split())
    text = str(body or "").strip()
    return hashlib.sha256("\x1f".join((addrs, subj, text)).encode()).hexdigest()


class SentLedger:
    """v2_email_sent and v2_email_send_once (migration 041). connect is psycopg.connect-shaped; each call is one short
    transaction with a statement timeout."""

    def __init__(self, database_url: str, connect=None):
        self.url = database_url
        if connect is None:
            import psycopg
            connect = psycopg.connect
        self.connect = connect

    def _c(self):
        return self.connect(self.url, connect_timeout=5, options="-c statement_timeout=5000")

    def known(self, addresses) -> set[str]:
        """The given addresses that have at least one his_yes or his_tap row."""
        wanted = sorted({normalize(a) for a in addresses if normalize(a)})
        if not wanted:
            return set()
        with self._c() as c:
            # The predicate written out, so the partial index v2_email_sent_known (same predicate) applies.
            rows = c.execute("SELECT DISTINCT address FROM v2_email_sent WHERE address = ANY(%s) "
                             "AND how IN ('his_yes', 'his_tap')", (wanted,)).fetchall()
        return {r[0] for r in rows}

    def record(self, addresses, how: str, thread_id: str = "") -> None:
        assert how in HOWS
        addrs = [normalize(a) for a in addresses if normalize(a)]
        if not addrs:
            return
        with self._c() as c:
            for a in addrs:
                c.execute("INSERT INTO v2_email_sent (address, how, thread_id) VALUES (%s, %s, %s)",
                          (a, how, str(thread_id or "")))

    def reserve(self, key: str):
        """The attempt's id, or None when the same mail is unresolved or went (or may have) within WINDOW."""
        with self._c() as c:
            c.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 41))", ("v2_email_send_once:" + key,))
            existing = c.execute(
                "SELECT id FROM v2_email_send_once WHERE mail_hash = %s AND (status = 'pending' OR "
                "(status IN ('ok', 'failed') AND attempted_at >= now() - interval '10 minutes')) LIMIT 1",
                (key,)).fetchone()
            if existing:
                return None
            return c.execute("INSERT INTO v2_email_send_once (mail_hash) VALUES (%s) RETURNING id",
                             (key,)).fetchone()[0]

    def finish(self, attempt, status: str) -> None:
        assert status in ("ok", "failed", "cleared")
        with self._c() as c:
            c.execute("UPDATE v2_email_send_once SET status = %s WHERE id = %s AND status = 'pending'",
                      (status, attempt))


class MemorySentLedger:
    """The same contract in memory (tests, and a body with no database)."""

    def __init__(self):
        self.rows: list[dict] = []
        self.attempts: list[dict] = []
        self.lock = threading.Lock()

    def known(self, addresses) -> set[str]:
        have = {r["address"] for r in self.rows if r["how"] in MAKES_KNOWN}
        return {normalize(a) for a in addresses if normalize(a)} & have

    def record(self, addresses, how: str, thread_id: str = "") -> None:
        assert how in HOWS
        for a in addresses:
            if normalize(a):
                self.rows.append({"address": normalize(a), "how": how, "thread_id": str(thread_id or "")})

    def reserve(self, key: str):
        with self.lock:
            now = datetime.now(timezone.utc)
            if any(a["key"] == key and (a["status"] == "pending"
                                        or (a["status"] in ("ok", "failed") and a["time"] >= now - WINDOW))
                   for a in self.attempts):
                return None
            self.attempts.append({"key": key, "time": now, "status": "pending"})
            return len(self.attempts)

    def finish(self, attempt, status: str) -> None:
        assert status in ("ok", "failed", "cleared")
        with self.lock:
            if self.attempts[attempt - 1]["status"] == "pending":
                self.attempts[attempt - 1]["status"] = status


# Per process (the factory installs it), like the G3 draft store.
_store = None


def install(store) -> None:
    global _store
    _store = store


def current():
    return _store


def all_known(to) -> bool:
    """True only when there is at least one recipient and every one of them is already written to with his yes.
    No ledger, or one that can't be read: False (a new-recipient send)."""
    addrs = recipients(to)
    store = _store
    if not addrs or store is None:
        return False
    try:
        return set(addrs) <= store.known(addrs)
    except Exception:
        log.warning("email ledger could not be read; treating the recipients as new", exc_info=True)
        return False


def reserve(to, subject, body):
    """('go', attempt) | ('twice', None) | ('down', None). No ledger: down (refused; never a silent second send)."""
    store = _store
    if store is None:
        return ("down", None)
    try:
        attempt = store.reserve(mail_key(to, subject, body))
    except Exception:
        log.warning("email send-once record could not be read; nothing sent", exc_info=True)
        return ("down", None)
    return ("twice", None) if attempt is None else ("go", attempt)


def finish(attempt, status: str) -> None:
    """Never raises."""
    store = _store
    if store is None or attempt is None:
        return
    try:
        store.finish(attempt, status)
    except Exception:
        log.warning("email send-once record could not be finished (%s)", status, exc_info=True)


def record_sent(to, how: str, thread_id: str = "") -> None:
    """After a real 'Sent:' only. Never raises."""
    store = _store
    if store is None:
        return
    try:
        store.record(recipients(to), how, thread_id)
    except Exception:
        log.warning("email ledger could not record a sent email (%s)", how, exc_info=True)
