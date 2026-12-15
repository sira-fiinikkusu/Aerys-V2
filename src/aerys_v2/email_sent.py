"""Fence item 18 (Chris 12/14, "same here"): someone she has already emailed with his yes, she can write to again
without asking. A new person still waits for his yes (item 19, unchanged).

"Already emailed with his yes" is this ledger (v2_email_sent, migration 041), and only this: a row is written when the
mail tool says 'Sent:' for a send that code let go on his yes (the G3 draft gate: the draft he was shown, then his
plain yes) or on his tap (his Approve button showing the exact mail). Nothing else makes an address known: not a
draft, not mail she received, not a saved contact, not her own confirmed=true. The match is the exact address,
lowercased and trimmed; display names, plus-addresses and dots are not folded.

Sends that went because every recipient was already known are written too (how='known_recipient'), as is a send on
her own confirmed=true with the draft gate off (how='confirmed_flag'), so each email that went is on record. Neither
makes anyone known.

Fails to today's behaviour: no ledger, or one that can't be read, means nobody is known (a new-recipient send, as
before); a record that can't be written is logged and never changes what the send said.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

HIS_YES, HIS_TAP, KNOWN, FLAG = "his_yes", "his_tap", "known_recipient", "confirmed_flag"
#: The ways a send makes its recipients known.
MAKES_KNOWN = (HIS_YES, HIS_TAP)
HOWS = (HIS_YES, HIS_TAP, KNOWN, FLAG)


def normalize(address) -> str:
    return str(address or "").strip().lower()


def recipients(to) -> list[str]:
    """`to` split as send_email splits it (commas, ends trimmed), each lowercased."""
    return [normalize(a) for a in str(to or "").split(",") if a.strip()]


class SentLedger:
    """v2_email_sent (migration 041). connect is psycopg.connect-shaped; each call is one short transaction."""

    def __init__(self, database_url: str, connect=None):
        self.url = database_url
        if connect is None:
            import psycopg
            connect = psycopg.connect
        self.connect = connect

    def known(self, addresses) -> set[str]:
        """The given addresses that have at least one his_yes or his_tap row."""
        wanted = sorted({normalize(a) for a in addresses if normalize(a)})
        if not wanted:
            return set()
        with self.connect(self.url, connect_timeout=5) as c:
            rows = c.execute("SELECT DISTINCT address FROM v2_email_sent WHERE address = ANY(%s) AND how = ANY(%s)",
                             (wanted, list(MAKES_KNOWN))).fetchall()
        return {r[0] for r in rows}

    def record(self, addresses, how: str, thread_id: str = "") -> None:
        assert how in HOWS
        addrs = [normalize(a) for a in addresses if normalize(a)]
        if not addrs:
            return
        with self.connect(self.url, connect_timeout=5) as c:
            for a in addrs:
                c.execute("INSERT INTO v2_email_sent (address, how, thread_id) VALUES (%s, %s, %s)",
                          (a, how, str(thread_id or "")))


class MemorySentLedger:
    """The same contract in memory (tests, and a body with no database)."""

    def __init__(self):
        self.rows: list[dict] = []

    def known(self, addresses) -> set[str]:
        have = {r["address"] for r in self.rows if r["how"] in MAKES_KNOWN}
        return {normalize(a) for a in addresses if normalize(a)} & have

    def record(self, addresses, how: str, thread_id: str = "") -> None:
        assert how in HOWS
        for a in addresses:
            if normalize(a):
                self.rows.append({"address": normalize(a), "how": how, "thread_id": str(thread_id or "")})


# Per process (the factory installs it), like the G3 draft store.
_store = None


def install(store) -> None:
    global _store
    _store = store


def current():
    return _store


def kael_line(thread_id) -> bool:
    """Kael's line (a kael: thread) carries Chris's id but is not Chris asking; send_message refuses it outright.
    It keeps today's rule: every email from there needs the draft and a yes, as before this ruling."""
    return str(thread_id or "").startswith("kael:")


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


def record_sent(to, how: str, thread_id: str = "") -> None:
    """After a real 'Sent:' only. Never raises."""
    store = _store
    if store is None:
        return
    try:
        store.record(recipients(to), how, thread_id)
    except Exception:
        log.warning("email ledger could not record a sent email (%s)", how, exc_info=True)
