"""Two small numbers for her desktop: how many things she is working on, and how many wait on him.

Her desktop (the mirror listener, panel_mirror_url) lights its job lights and a "something for you"
pulse from these. The owner's rule (2026-11-28): the job lights are her home jobs and her wake-ups;
"something for you" is an approval waiting for his tap or a home job paused at a check-in:
"basically any time she needs something from me".

Only counts leave this module: never a task, a name or a word of a job.

How a home job is read. Her own record of a job (v2_home_tasks) changes only when she calls a job
tool, so on its own it says "running" long after a job has ended. The home body's notices
(v2_home_notices) say how it really went. A job is ONE THREAD there: a long job is cut into hourly
runs, each with a new run id and no notice in between, so a job is followed by its thread, never
by a run id. For each job her record calls unfinished, the newest notice on its thread since she
last started or changed it decides:

    none yet            working (unless it is older than a job can run before it checks in)
    interrupted         working: a newer request replaced that run on the same thread. It never
                        outranks a notice that the job ended or paused (the home body resends from
                        an outbox, so one can arrive late and out of order)
    check_in            paused: it waits for his word, and counts as "something for you"
    anything else       over

Her record can itself say a job is paused: when she checks on a job at its check-in, the official
tool writes the home body's own word for it ("check_in"; "waiting" is the official word for a job
that is asking him something). Those count as paused without a notice. A check that changes the
record also moves its "last changed" time, so for any word other than plain pending or running the
notices on the thread are read whatever their time: better a rare light that goes out early than
one that stays on for a day.

Whose: every job she is running lights a job light (her work is her work), but only the owner's own
paused job counts as waiting on him (a household member is told about hers in her own messages).

A separate watcher, not a face push: the face pusher keeps only the latest message, and a count must
never be dropped behind her words or drop them. It sends when a number changes, and again every
minute, so a desktop that started late catches up and one that hears nothing can put the lights out.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable

log = logging.getLogger(__name__)

TICK_S = 10.0
HEARTBEAT_S = 60.0
#: The desktop shows at most this many job lights.
MAX_JOBS = 4
#: A home job checks in after 24 hours of running. One her record still calls unfinished, with no
#: notice of any kind, this long after she last touched it is not treated as working: a notice
#: that never came must not leave a light on for good.
STALE_AFTER = timedelta(hours=26)

#: A check-in nobody answered stops counting after this long (her record can also be left behind
#: when a "keep going" reached the home body but could not be written down).
PAUSED_FOR = timedelta(days=7)

WORKING = ("pending", "running")
#: #276 part 3: a progress line older than this isn't shown (home_progress.FRESH).
PROGRESS_FRESH = timedelta(hours=3)
OVER = ("success", "error", "cancelled", "timeout")
#: What her record calls a job that has ended (the official task statuses that never change).
FINISHED = ("success", "error", "cancelled", "timeout", "interrupted")
#: What her record calls a job that is waiting on him.
ASKING = ("check_in", "waiting")


@dataclass(frozen=True)
class JobRow:
    """One job from her record: its thread on the home body, what her record calls it, when the
    record last changed, and whether it is the owner's own."""
    thread_id: str
    status: str
    since: datetime
    his: bool = True


@dataclass(frozen=True)
class NoticeRow:
    id: int
    thread_id: str
    status: str
    received_at: datetime


@dataclass(frozen=True)
class Signals:
    jobs: int = 0
    attn: int = 0
    #: #276 part 3: each of his running jobs' latest progress, short, for the line under the job chip. Sent only
    #: when there is one, so the desktop's message is unchanged otherwise.
    lines: tuple = ()

    def body(self) -> dict:
        body = {"jobs": self.jobs, "attn": self.attn}
        if self.lines:
            body["lines"] = list(self.lines)
        return {"signals": body}


def job_state(job: JobRow, notices: Iterable[NoticeRow], now: datetime) -> str:
    """"working", "paused" or "over" for one job her record calls unfinished."""
    if job.status in FINISHED or not job.status:
        return "over"
    if job.status in ASKING:
        # Her record says it is asking; a notice since then that it ended is newer than her record.
        if any(n.thread_id == job.thread_id and n.status in OVER and n.received_at >= job.since for n in notices):
            return "over"
        return "paused" if now - job.since <= PAUSED_FOR else "over"
    plain = job.status in WORKING
    mine = [n for n in notices if n.thread_id == job.thread_id and (n.received_at >= job.since or not plain)]
    decided = [n for n in mine if n.status != "interrupted"]
    if not decided:
        latest = max([job.since, *(n.received_at for n in mine)])
        return "working" if now - latest <= STALE_AFTER else "over"
    last = max(decided, key=lambda n: n.id)
    if last.status == "check_in":
        return "paused" if now - last.received_at <= PAUSED_FOR else "over"
    return "over"


def ended_by(job: JobRow, notice: NoticeRow) -> bool:
    """True when this one notice says the job her record still holds open has ended: the same reading
    job_state gives it, for the one place that writes her record (home_notices.record_closer_for)."""
    if job.status in FINISHED or not job.status or notice.status not in OVER or notice.thread_id != job.thread_id:
        return False
    # An odd word in her record (see the module note) is closed by a notice of any time; a record that
    # says working or asking only by one that came after her record last changed.
    return notice.received_at >= job.since or job.status not in (*WORKING, *ASKING)


#: #276 part 3: how much of each running job's line the desktop gets, and for how many jobs.
CHIP_LINE_CHARS = 110
CHIP_LINES = MAX_JOBS


def chip_line(line: str, done: int, total: int) -> str:
    text = " ".join(str(line or "").split())
    if len(text) > CHIP_LINE_CHARS:
        text = text[:CHIP_LINE_CHARS - 1].rstrip() + "…"
    return f"{done}/{total} · {text}" if total else text


def count(jobs: Iterable[JobRow], notices: Iterable[NoticeRow], wakeups_running: int,
          approvals_waiting: int, now: datetime, progress: dict | None = None) -> Signals:
    """progress: thread id -> (line, done, total) for jobs that sent one (#276 part 3); only his working jobs'
    lines go to the desktop."""
    jobs, notices = list(jobs), list(notices)
    states = [(job_state(j, notices, now), j.his) for j in jobs]
    working = sum(1 for state, _ in states if state == "working") + max(0, int(wakeups_running))
    waiting = sum(1 for state, his in states if state == "paused" and his) + max(0, int(approvals_waiting))
    lines = tuple(chip_line(*progress[j.thread_id]) for j, (state, his) in zip(jobs, states)
                  if state == "working" and his and j.thread_id in (progress or {}))[:CHIP_LINES]
    return Signals(jobs=min(MAX_JOBS, working), attn=waiting, lines=lines)


def _stamp(value) -> datetime | None:
    try:
        return datetime.strptime(str(value), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


class PostgresSignalSource:
    """Reads the four things the counts are made of. One short connection per read."""

    #: How long the owner's approval address is remembered between lookups.
    APPROVER_FOR_S = 600.0
    #: After a lookup that found nothing, how long before it is asked again (not on every read: a
    #: failing lookup logs each time).
    APPROVER_RETRY_S = 60.0

    def __init__(self, database_url: str, owner: str = "", approver: Callable[[], int | None] | None = None,
                 connect: Callable | None = None):
        # owner: his person id, as her job record keeps it. approver(): the id approvals are addressed
        # to (a different id: the one his approval button is tied to); looked up now and then, not on
        # every read.
        self.database_url, self.owner, self.approver = database_url, str(owner or ""), approver
        self._connect_with = connect
        self._approver_id, self._approver_at, self._approver_wait = "", None, self.APPROVER_FOR_S

    def _approver(self, now: datetime) -> str:
        fresh = self._approver_at is not None and (now - self._approver_at).total_seconds() < self._approver_wait
        if self.approver is not None and not fresh:
            try:
                found = str(self.approver() or "")
            except Exception:
                found = ""
            # A lookup that found nothing keeps the last answer and is asked again soon, not at once.
            self._approver_id = found or self._approver_id
            self._approver_at, self._approver_wait = now, (self.APPROVER_FOR_S if found else self.APPROVER_RETRY_S)
        return self._approver_id

    def _connect(self):
        if self._connect_with is not None:
            return self._connect_with()
        import psycopg

        return psycopg.connect(self.database_url, connect_timeout=5, options="-c statement_timeout=5000")

    def read(self, now: datetime) -> Signals:
        approver = self._approver(now)          # its own lookup: done before this read's connection opens
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT task->>'thread_id', task->>'status', task->>'last_updated_at', task->>'created_at', "
                "updated_at, owner FROM v2_home_tasks WHERE NOT (COALESCE(task->>'status', '') = ANY(%s))",
                (list(FINISHED),)).fetchall()
            jobs = [JobRow(thread_id=str(r[0]), status=str(r[1]), since=_stamp(r[2]) or _stamp(r[3]) or r[4],
                           his=str(r[5] or "") == self.owner)
                    for r in rows if r[0]]
            notices: list[NoticeRow] = []
            if jobs:
                found = conn.execute(
                    "SELECT id, thread_id, status, received_at FROM v2_home_notices WHERE thread_id = ANY(%s)",
                    (sorted({j.thread_id for j in jobs}),)).fetchall()
                notices = [NoticeRow(id=r[0], thread_id=str(r[1]), status=str(r[2]), received_at=r[3])
                           for r in found]
            # A wake-up being run holds a claim until it ends (released) or its claim runs out.
            wakeups = conn.execute("SELECT count(*) FROM v2_wakeups WHERE claimed_until > %s", (now,)).fetchone()[0]
            # His to answer: addressed to no one in particular (the owner's own), or to him among others.
            approvals = conn.execute(
                "SELECT count(*) FROM v2_approvals WHERE status = 'pending' AND expires_at > %s "
                "AND (approvers IS NULL OR %s = ANY(approvers))", (now, approver)).fetchone()[0]
            progress = {}
            if jobs:
                # #276 part 3, read last and on its own: a missing table (before migration 036) or a slow read never
                # costs the counts.
                try:
                    from aerys_v2.home_progress import RUN_ENDED

                    with conn.transaction():        # a savepoint: its failure rolls back only itself
                        found = conn.execute(
                            "SELECT p.thread_id, p.line, p.done, p.total FROM v2_home_progress p "
                            "WHERE p.thread_id = ANY(%s) AND p.updated_at > %s AND NOT EXISTS (SELECT 1 FROM "
                            "v2_home_notices n WHERE n.run_id = p.run_id AND n.status = ANY(%s))",
                            # an ended run's line never shows under a resumed job (Codex on 15bd1f1)
                            (sorted({j.thread_id for j in jobs}), now - PROGRESS_FRESH, list(RUN_ENDED))).fetchall()
                    progress = {str(r[0]): (str(r[1]), int(r[2] or 0), int(r[3] or 0)) for r in found}
                except Exception as e:  # noqa: BLE001
                    log.debug("desk signals: no progress lines (%s)", type(e).__name__)
        return count(jobs, notices, wakeups, approvals, now, progress)


class DeskSignals:
    """tick() reads the counts and posts them when they changed or the heartbeat is due. A read or
    a post that fails changes nothing and is tried again next tick: after a failed post the next
    tick sends again, so the desktop never keeps a number the brain has moved on from."""

    def __init__(self, url: str, read: Callable[[datetime], Signals], *, post: Callable[[str, dict], None] | None = None,
                 clock: Callable[[], datetime] | None = None, tick_s: float = TICK_S,
                 heartbeat_s: float = HEARTBEAT_S):
        self.url, self.read = url, read
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.tick_s, self.heartbeat_s = tick_s, heartbeat_s
        self._post = post or self._http_post
        self._client = None
        self._sent: Signals | None = None
        self._sent_at: datetime | None = None
        self._stop = threading.Event()

    def _http_post(self, url: str, body: dict) -> None:
        if self._client is None:
            import httpx

            self._client = httpx.Client(timeout=2.0)
        self._client.post(url, json=body).raise_for_status()

    def tick(self) -> str:
        """"sent", "same" (nothing new and the heartbeat isn't due) or "failed"."""
        now = self.clock()
        try:
            signals = self.read(now)
        except Exception as e:
            log.warning("desk signals: couldn't read the counts (%s)", type(e).__name__)
            return "failed"
        due = self._sent_at is None or (now - self._sent_at).total_seconds() >= self.heartbeat_s
        if signals == self._sent and not due:
            return "same"
        try:
            self._post(self.url, signals.body())
        except Exception as e:
            log.debug("desk signals: the desktop didn't take them (%s)", type(e).__name__)
            self._sent, self._sent_at = None, None
            return "failed"
        if signals != self._sent:
            log.info("desk signals: jobs=%d attn=%d lines=%d", signals.jobs, signals.attn, len(signals.lines))
        self._sent, self._sent_at = signals, now
        return "sent"

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick
        log.info("desk signals armed | every %ss", self.tick_s)
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                log.warning("desk signals tick failed", exc_info=True)
            self._stop.wait(self.tick_s)

    def start(self) -> threading.Thread:  # pragma: no cover - live only
        t = threading.Thread(target=self.run_forever, name="desk-signals", daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        self._stop.set()


def desk_signals_for(settings) -> DeskSignals | None:
    """None unless armed: the mirror listener's address, a database, and desk_signals left on."""
    url = getattr(settings, "panel_mirror_url", None)
    if not url or not getattr(settings, "desk_signals", True) or not getattr(settings, "database_url", None):
        return None
    from aerys_v2.approvals import owner_id_for

    source = PostgresSignalSource(settings.database_url, str(getattr(settings, "owner_person_id", "") or ""),
                                  approver=owner_id_for(settings))
    return DeskSignals(str(url), source.read)
