"""#350 item 12: a read borrows a kept connection; a dead one is never noticed by the caller."""
import socket
import threading
import time

import psycopg
import pytest

from aerys_v2 import kept_db


class PG:
    """The few calls of a libpq connection the question uses, on a real socket: answers, or takes the bytes and says nothing."""

    def __init__(self, conn):
        self.conn, self.results = conn, []
        self.mine, self.server = socket.socketpair()
        self.socket = self.mine.fileno()

    def send_query(self, sql):
        if self.conn.dead:
            raise psycopg.OperationalError("the connection is closed")
        self.conn.asked += 1
        if not self.conn.stuck:
            self.server.send(b"1")

    def flush(self):
        return 0

    def is_busy(self):
        return self.results is not None and not self.results

    def consume_input(self):
        self.mine.recv(1)
        self.results = [type("R", (), {"status": psycopg.pq.ExecStatus.TUPLES_OK}), None]

    def get_result(self):
        result = self.results.pop(0)
        return result


class Conn:
    made, asked, stuck = 0, 0, False

    def __init__(self, url, **options):
        type(self).made += 1
        self.url, self.options, self.closed, self.dead, self.ran, self.read_only = url, options, False, False, [], False
        self.pgconn = PG(self)

    def execute(self, sql, params=None):
        if self.dead:
            raise psycopg.OperationalError("the connection is closed")
        self.ran.append(sql)

    def rollback(self):
        if self.dead:
            raise psycopg.OperationalError("the connection is closed")

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    Conn.made = 0
    monkeypatch.setattr(kept_db, "_IDLE", {})
    monkeypatch.setattr(psycopg, "connect", lambda url, **kw: Conn(url, **kw))


def test_one_connection_serves_one_read_after_another_and_only_reads():
    seen = []
    for _ in range(5):
        with kept_db.reading("db") as conn:
            conn.execute("SELECT x")
            seen.append(conn)
    assert Conn.made == 1 and len(set(map(id, seen))) == 1 and conn.read_only is True
    assert conn.options["connect_timeout"] == 5 and "statement_timeout" in conn.options["options"]


def test_one_that_died_or_sat_too_long_is_replaced_before_anybody_notices(monkeypatch):
    with kept_db.reading("db") as first:
        pass
    first.dead = True                                       # the NAS restarted
    with kept_db.reading("db") as second:
        second.execute("SELECT x")
    assert second is not first and first.closed
    now = kept_db.time.monotonic()
    monkeypatch.setattr(kept_db.time, "monotonic", lambda: now + kept_db.IDLE_S + 1)
    with kept_db.reading("db") as third:
        pass
    assert third is not second and second.closed


def test_a_read_that_failed_never_hands_its_connection_on():
    with pytest.raises(ValueError):
        with kept_db.reading("db") as conn:
            raise ValueError("bad row")
    assert conn.closed
    with kept_db.reading("db") as other:
        assert other is not conn


def test_two_at_once_never_share_one_and_a_burst_is_let_go_again():
    seen, gate = [], threading.Barrier(8)

    def read():
        with kept_db.reading("db") as conn:
            seen.append(id(conn))
            gate.wait(5)
    threads = [threading.Thread(target=read) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(set(seen)) == 8 and sum(len(v) for v in kept_db._IDLE.values()) == kept_db.KEEP


def test_two_databases_are_never_mixed_up():
    with kept_db.reading("one") as a, kept_db.reading("two") as b:
        pass
    with kept_db.reading("two") as again:
        assert again is b and again.url == "two" and a.url == "one"


def test_a_server_that_takes_the_question_and_never_answers_costs_a_moment_not_the_reply(monkeypatch):
    monkeypatch.setattr(kept_db, "ANSWER_S", 0.05)
    with kept_db.reading("db") as a, kept_db.reading("db") as b, kept_db.reading("db") as c:
        pass
    a.stuck = b.stuck = c.stuck = True
    began = time.monotonic()
    with kept_db.reading("db") as fresh:
        fresh.execute("SELECT x")
    assert time.monotonic() - began < 1 and fresh not in (a, b, c) and a.closed and b.closed and c.closed
    assert a.asked + b.asked + c.asked == 1                 # the others are let go, not waited for one by one


def test_the_question_itself(monkeypatch):
    monkeypatch.setattr(kept_db, "ANSWER_S", 0.05)
    conn = Conn("db")
    kept_db.still_there(conn)
    assert not conn.closed
    conn = Conn("db")
    conn.stuck = True
    with pytest.raises(psycopg.OperationalError, match="didn't answer"):
        kept_db.still_there(conn)
    assert conn.closed                                      # so a pool that asked opens a new one
