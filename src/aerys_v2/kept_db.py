"""One read of her database without a new connection each time (#350 item 12, 12/24).

A reply waits for six or seven small reads (who is talking, what she remembers, the people named, her sticks, her mood, the
house's lines, her running jobs). Each opened its own connection: about 19 ms, for a read that takes one. reading(url) lends
one that is kept, for READING only; whatever goes wrong with a kept one (the NAS restarted, it sat too long, the server took
the question and never answered) means a new one, once, before the caller sees anything. Everything that WRITES keeps opening
its own, as before. The saver's pool asks the same question the same way (still_there)."""
from __future__ import annotations

import logging
import select
import threading
import time
from contextlib import contextmanager

log = logging.getLogger(__name__)

KEEP = 4                    # per database; a burst opens more and lets them go again
IDLE_S = 300.0
ANSWER_S = 2.0              # a server that is up answers "are you there" in a millisecond or two
OPTIONS = {"connect_timeout": 5, "tcp_user_timeout": 5000, "options": "-c statement_timeout=5000"}
_LOCK = threading.Lock()
_IDLE: dict[tuple, list] = {}


def _new(url: str):
    import psycopg

    conn = psycopg.connect(url, **OPTIONS)
    conn.read_only = True
    return conn


def _let_go(conn) -> None:
    try:
        conn.close()
    except Exception:  # noqa: BLE001
        log.debug("kept db: closing one failed", exc_info=True)


def still_there(conn) -> None:
    """Raises, and closes the connection, unless the server answers on it within ANSWER_S. conn.execute can't be used to ask: when
    the server is stuck but its machine still takes the bytes, no timeout of psycopg's or Postgres's own ends that wait."""
    import psycopg

    pg, until = conn.pgconn, time.monotonic() + ANSWER_S
    try:
        pg.send_query(b"SELECT 1")
        waiting = select.poll()
        waiting.register(pg.socket, select.POLLIN)
        answered = False
        while True:
            pg.flush()
            while not pg.is_busy():
                result = pg.get_result()
                if result is None:
                    if answered:
                        return
                    raise psycopg.OperationalError("the kept connection gave no answer")
                answered = result.status == psycopg.pq.ExecStatus.TUPLES_OK
            left = until - time.monotonic()
            if left <= 0 or not waiting.poll(left * 1000):
                raise psycopg.OperationalError(f"the server didn't answer on a kept connection within {ANSWER_S:g} s")
            pg.consume_input()
    except Exception:
        _let_go(conn)
        raise


def _kept(key: tuple):
    """An idle connection that still answers, or None. When one doesn't, the others that sat beside it go too: whatever cut one
    off cut them all, and trying each in turn would make somebody wait for every one of them."""
    while True:
        with _LOCK:
            idle = _IDLE.get(key)
            conn, since = idle.pop() if idle else (None, 0.0)
        if conn is None:
            return None
        if time.monotonic() - since >= IDLE_S or conn.closed:
            _let_go(conn)
            continue
        try:
            still_there(conn)
            return conn
        except Exception:  # noqa: BLE001 -- it is gone: a new one
            with _LOCK:
                others = _IDLE.pop(key, [])
            for other, _ in others:
                _let_go(other)
            return None


@contextmanager
def reading(url: str):
    """with reading(url) as conn: a read-only connection. Nothing is ever committed on it."""
    import psycopg

    key = (psycopg.connect, str(url))
    conn = _kept(key) or _new(url)
    fine = False
    try:
        yield conn
        fine = True
    finally:
        if fine:
            try:
                conn.rollback()             # ends the read; the next one sees the newest rows
                with _LOCK:
                    idle = _IDLE.setdefault(key, [])
                    if len(idle) < KEEP and not conn.closed:
                        idle.append((conn, time.monotonic()))
                        conn = None
            except Exception:  # noqa: BLE001
                log.debug("kept db: one couldn't be kept", exc_info=True)
        if conn is not None:
            _let_go(conn)
