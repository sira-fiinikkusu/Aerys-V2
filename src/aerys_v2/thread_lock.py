"""#209 (Chris 12/04 11:50, "our code"): one writer at a time per conversation thread.

LangGraph OSS has no per-thread concurrency control (LangSmith Agent Server's "double texting" is not in the open
source framework). A background writer's update_state that lands while a turn on the same thread is running can be
lost: the turn's next checkpoint builds on its own parent and the background line falls off his thread (Codex 11/15,
repro tests/test_209_background_write_race.py). So every turn and every background write on a thread takes this
lock first: a background line waits for the turn to finish, the same 'enqueue' Agent Server does by default.

Two layers, both keyed on the thread id:
  - an in-process lock, so two OS threads in one container never interleave on a thread;
  - a Postgres session advisory lock on the brain's own database (set_lock_database at process start), so her
    containers (brain, soak, telegram, the workers) don't either.
Re-entrant for the holder: the same OS thread, and the turn's own work on other threads while it still holds the
thread (a tool LangGraph runs on its executor, with the turn's context). A thread the turn spawned that writes AFTER
the turn let go waits like any other writer.

It never stops her talking: a lock that can't be had within the wait (a stuck turn) or a database that can't be
reached is logged and the work goes on unlocked, the behaviour before #209.
"""
from __future__ import annotations

import contextvars
import logging
import threading
import time
from contextlib import contextmanager

log = logging.getLogger(__name__)

#: How long a writer waits for the thread. A turn can run for minutes (an action loop with tools); a background
#: line is never urgent. Past this, the writer goes ahead unlocked (logged), as before #209.
LOCK_WAIT_S = 300.0
#: The advisory lock's first key: '#209'. The second is the thread id's hash (Postgres hashtext).
_LOCK_CLASS = 209

_database_url: str | None = None
_registry_guard = threading.Lock()
_local: dict[str, threading.Lock] = {}
_held = threading.local()          # per OS thread: {thread_id: depth}
#: The holder's context: {"tid", "active"}. Copied into the threads a turn's work runs on (LangGraph's tool executor,
#: _in_ctx), so a write from inside the turn's own work never waits on the turn (no deadlock); the SAME dict is
#: shared, so once the holder lets go ("active" False) a thread it spawned waits like any other writer.
_HOLDER: contextvars.ContextVar[dict | None] = contextvars.ContextVar("aerys_thread_lock_holder", default=None)


def set_lock_database(url: str | None) -> None:
    """Called once at process start (cli.main, workers main) with the brain's own database URL. None (tests, a
    process with no database) leaves the in-process lock alone."""
    global _database_url
    _database_url = url or None


def _depths() -> dict:
    d = getattr(_held, "depths", None)
    if d is None:
        d = _held.depths = {}
    return d


def _local_lock(thread_id: str) -> threading.Lock:
    with _registry_guard:
        lock = _local.get(thread_id)
        if lock is None:
            lock = _local[thread_id] = threading.Lock()
        return lock


def _pg_acquire(thread_id: str, deadline: float):
    """A connection holding the session advisory lock for THREAD_ID, or None (no database, unreachable, or the
    time ran out). Connecting and waiting both come out of the ONE deadline the caller set (Codex review of 927ca4f:
    a slow connect could add 5 s to a voice turn's 3 s). Never raises."""
    if not _database_url:
        return None
    remaining = deadline - time.monotonic()
    if remaining < 2.0:                 # libpq treats a connect timeout under 2 s as 2 s (Gemini, 12/04): no overrun
        log.warning("thread lock: no time left for the database lock; going on with the in-process lock only")
        return None
    try:
        import psycopg

        conn = psycopg.connect(_database_url, connect_timeout=min(5, int(remaining)), autocommit=True)
    except Exception:  # noqa: BLE001
        log.warning("thread lock: database unreachable; going on with the in-process lock only")
        return None
    try:
        left_ms = int((deadline - time.monotonic()) * 1000)
        if left_ms < 50:
            raise TimeoutError("no time left")
        conn.execute(f"SET lock_timeout = '{left_ms}ms'")
        conn.execute("SELECT pg_advisory_lock(%s, hashtext(%s))", (_LOCK_CLASS, thread_id))
        return conn
    except Exception:  # noqa: BLE001
        log.warning("thread lock: the database lock wasn't had by the deadline; going on with the in-process lock only")
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
        return None


def _pg_release(conn, thread_id: str) -> None:
    try:
        conn.execute("SELECT pg_advisory_unlock(%s, hashtext(%s))", (_LOCK_CLASS, thread_id))
    except Exception:  # noqa: BLE001
        log.warning("thread lock: unlock failed; closing the connection releases it")
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


@contextmanager
def thread_lock(thread_id: object, *, what: str = "", wait_s: float | None = None):
    """Hold THREAD_ID for one turn or one background write. Re-entrant for the calling OS thread."""
    tid = str(thread_id or "")
    if not tid:
        yield
        return
    depths = _depths()
    holder = _HOLDER.get()
    if depths.get(tid) or (holder is not None and holder.get("tid") == tid and holder.get("active")):
        depths[tid] = depths.get(tid, 0) + 1
        try:
            yield
        finally:
            depths[tid] -= 1
            if not depths[tid]:
                depths.pop(tid, None)
        return
    wait = LOCK_WAIT_S if wait_s is None else wait_s
    started = time.monotonic()
    deadline = started + wait            # ONE budget for the in-process wait, the connect and the database wait
    local = _local_lock(tid)
    got_local = local.acquire(timeout=wait)
    if not got_local:
        log.warning("thread lock: %s waited %.0fs in-process for a busy thread; going on unlocked", what or "a writer",
                    wait)
    conn = _pg_acquire(tid, deadline) if got_local else None
    waited = time.monotonic() - started
    if waited > 1.0:
        log.info("thread lock: %s waited %.1fs for its thread", what or "a writer", waited)
    depths[tid] = 1
    mine = {"tid": tid, "active": True}
    token = _HOLDER.set(mine)
    try:
        yield
    finally:
        mine["active"] = False
        _HOLDER.reset(token)
        depths.pop(tid, None)
        if conn is not None:
            _pg_release(conn, tid)
        if got_local:
            local.release()


def detached_context() -> contextvars.Context:
    """A copy of the caller's context for a DETACHED worker (one the caller doesn't wait for): everything carried
    over except the right to skip the lock. Codex review of 3ddd2ba: a background write copied the holder's pass,
    wrote mid-turn and was lost, and the voice hand-off's answer could land before his words. LangGraph's own tool
    executor makes its own copy, so a tool inside the turn keeps the pass (no self-deadlock)."""
    ctx = contextvars.copy_context()
    ctx.run(_HOLDER.set, None)
    return ctx


def locked_update_state(graph, config: dict, values, **kwargs):
    """graph.update_state under the thread's lock: the one form every background writer uses."""
    tid = ((config or {}).get("configurable") or {}).get("thread_id")
    with thread_lock(tid, what="a background write"):
        return graph.update_state(config, values, **kwargs)
