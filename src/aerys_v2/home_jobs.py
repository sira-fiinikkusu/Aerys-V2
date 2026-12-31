"""Her new loop starts long jobs on her home body (board #176, s3-02).

Her home body is aerys-portable's home/server.py on her own VM: an Agent Protocol server, which
is exactly what LangChain's AsyncSubAgentMiddleware (deepagents) talks to. So this wires the
official middleware into her create_agent loop (action_loop.py) with ONE async subagent, "home",
and puts the D10 gate (hands_gate.py) in front of it:

  * his typed words, and his voice on a strong match (12/14), start any home job; a voice she wasn't
    sure of waits for his Approve button (D10), and the approved job is started by the watcher with
    the same official tool, once;
  * a change mid-job interrupts the running job on the same thread (D11, "adjust in flight");
  * "I'm done" comes back through the done-notice (home_notices.py, Stage 3), not by polling:
    notify_parent is off, as the middleware documents for apps that deliver results themselves.

Two things differ from a stock deep agent, both because of how her turns run:

  * Her action turns are ONE-SHOT (no checkpointer; the main thread keeps the conversation), so
    the middleware's `async_tasks` state would vanish when the turn ends and a later "how's the
    planner?" couldn't find the job. His jobs are kept in a small ledger (v2_home_tasks), keyed to
    him, not to a thread: a job started from Discord is found from the office speaker. The ledger
    is handed to the official tools through their own runtime state, and every update the tools
    return is written back.
  * Her turns run on `invoke` (sync). The official hooks only check task statuses on the async
    path, and as graph nodes they would cost super-steps against her recursion rail. They're left
    out (a subclass resets them to the base class's), so the compiled graph is still model + tools:
    statuses come from check/list, and the outcome from the done-notice.

Fail closed: nothing arms without HOME_JOBS, the new loop, her home address and token, and the
D10 gate armed on the approval button. The LangGraph SDK sends any LANGGRAPH/LANGSMITH/LANGCHAIN
API key in the environment as x-api-key, so it won't arm with one present (that key isn't hers to
give her home machine). The job's words are the private part: never logged here.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from aerys_v2.hands_gate import ASKED_ON as ROW_ASKED_ON
from aerys_v2.hands_gate import (
    CANCEL,
    HOME_JOB,
    HOME_TOOLS,
    OTHER,
    OWNER_TEXT,
    OWNER_VOICE,
    OWNER_ASK,
    READS,
    START,
    TEXT_PLATFORMS,
    UPDATE,
    HandsGate,
    HandsWatcher,
    asker,
    hands_gate_for,
    home_job_middleware,
)
from aerys_v2.config import HOME_LOCAL
from aerys_v2.state import identity_from_config, is_voice_turn

log = logging.getLogger(__name__)

HOME_AGENT = "home"
#: The assistant id her home server runs (home/server.py takes any; 'hands' is its default).
HOME_GRAPH_ID = "hands"
#: #335 (Chris 12/19: "we already have Aerys, would just need to get her coding side more available on the home side"):
#: the same home machine, folder and rails, with that one job on a local model. Off unless home_job_local.
HOME_LOCAL_AGENT = HOME_LOCAL
HOME_LOCAL_GRAPH_ID = "hands-local"
#: Sent with every message about a job while home_job_local is on: her home server can't see this switch, and a job the
#: Claude plan stopped may only go on with the local model while it is (home/server.py LOCAL_HEADER, #335).
LOCAL_HEADER = {"X-Home-Local": "1"}
#: Sent with a start or a change that isn't his word: her own when a job reports back (job_chain.py), and a household
#: member's (only he continues a job, D41). Her home server then doesn't give the job its money again for it (#324).
NOT_HIS_HEADER = {"X-Home-Own": "1"}
_NOT_HIS: ContextVar[bool] = ContextVar("home_job_not_his_word", default=False)
#: The id of a start or a change, made up before it is sent and sent with every request of it: her home server makes the new
#: thread and the run under it (home/server.py START_HEADER). So she knows what to look for when the answer is lost, and the
#: same request again is the same job. It names the job; the token stays the only key.
START_HEADER = "X-Home-Start"
_START_ID: ContextVar[str | None] = ContextVar("home_job_start_id", default=None)
#: What broke this start or change. The official tools give back only its words, which don't tell a lost answer from a
#: refusal; the exception itself passes only through their log line (_NoSdkText).
_BROKE: ContextVar[BaseException | None] = ContextVar("home_job_broke", default=None)
#: How long she goes on asking her home server after a lost answer: a restart of a few seconds is waited for, and his other
#: calls on his jobs give up waiting for this one after LOCK_WAIT_S.
ASK_S = 9.0
#: Said when it can't be known, whether nothing came back or a server error did (service.MAY_HAVE_GONE and the hands watcher read the first words): neither failed nor done.
MAY_HAVE_GONE = "MAY HAVE GONE: the home machine gave no clear answer, so "
START_UNSURE = MAY_HAVE_GONE + "this job may have started. Look at the list of home jobs before it is asked for again."
CHANGE_UNSURE = MAY_HAVE_GONE + "this change may have reached the job. Look at how that job stands before it is asked for again."
EXTEND_UNSURE = MAY_HAVE_GONE + "the job may have its time and still be waiting to go on. His keep going can be said again."
#: What the record of such a job says until a look at it settles it.
UNKNOWN = "not known yet"


class _JobHeaders(Mapping):
    """The headers for her home server as they are for THIS call: the official tools read them anew each time."""

    def __init__(self, always: dict):
        self._always = always

    def _now(self) -> dict:
        start_id = _START_ID.get()
        return {**self._always, **(NOT_HIS_HEADER if _NOT_HIS.get() else {}), **({START_HEADER: start_id} if start_id else {})}

    def __getitem__(self, key):
        return self._now()[key]

    def __iter__(self):
        return iter(self._now())

    def __len__(self):
        return len(self._now())


#: Environment keys the LangGraph SDK would send to her home machine as x-api-key.
SDK_KEY_ENV = ("LANGGRAPH_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
#: What a turn loads: EVERY unfinished job (so none can become unreachable), up to MAX_TASKS
#: finished ones from the last few days, newest first, and the job a call names, whatever its age (12/24).
KEEP_FINISHED = timedelta(days=3)
MAX_TASKS = 25
#: "check_in" is a job paused for his word: a look at it writes that into her record, and it is as unfinished as the rest.
_UNFINISHED = ("pending", "running", "waiting", "check_in", UNKNOWN)
#: How long a home tool waits for another call on his jobs to finish (they're quick HTTP calls).
LOCK_WAIT_S = 30
#: Where he last asked about a job (discord | telegram | voice), kept on its record: its done-notice goes
#: back there as text when that was Discord or Telegram (the owner's D20 rule, for jobs since #183 11/10).
ASKED_ON = "asked_on"

#: What a job is told when he says "keep going" at a check-in: the brain's own line, never read as a change of his.
KEEP_GOING = "He said keep going. Continue the job from your workspace and notes."

CANT_READ = ("Not done: I couldn't get to his home jobs just now (they couldn't be read, or another "
             "request on them was still going), so nothing happened. Try again in a moment.")
NOT_RECORDED = (" (I couldn't write this job down, so I may not be able to check on it or change it "
                "later. He still hears when it's done.)")

HOME_DESCRIPTION = (
    "Your own home machine (a VM that's yours): you there, on Opus, with your helpers and minions, "
    "for long work that shouldn't hold up a conversation: building something, researching in depth, "
    "organizing files. A job can run up to 24 hours; then it checks in with Chris and waits for his word. Deleting, "
    "money, messaging people and reaching outside the machine still stop for him there."
)
HOME_LOCAL_DESCRIPTION = (
    "Your own home machine, the same as home (your folder, your tools, your rails), with this one job run on a local "
    "model on Chris's own hardware: free and in no hurry. Good for long, well-described work with a clear way to "
    "check it (code with tests, sorting files, a big mechanical change). It is slower and less sharp than home, so spell "
    "the job out. The model runs only at night, while nobody is using that computer. A job given to it by day waits for "
    "the night, and one that is interrupted goes on by itself once the computer is free: tell him that when you start "
    "one. It never moves to your usual model by itself. When it finishes, a different model, in the cloud on his plan, "
    "reads the request and the finished files once before the job counts as done. If he wants a job to stay entirely at "
    "home, or it holds something plainly private (health, money, family papers), put the line \"Keep at home\" on its own in "
    "the job: then no other model works on it or reads its files."
)
#: A household member's own project (D19 slice 4): the same home machine, her own folder there.
MEMBER_DESCRIPTION = (
    "A household member's own project on your home machine ({project}): you there, the same as "
    "home, but in her own folder, for long work SHE asked for herself. Only for her requests; "
    "Chris's jobs always go to home, and nothing here touches his work."
)

# 12/14 trim: the file sender and its record teach themselves (send_file_to_chris and files_sent_to_chris,
# tools/send_file.py: "a file your home job made", "don't send a file again because he asked about it").
# Split in two so a wake turn is told only what it can do: the wake fence refuses continue_home_job and
# cancel_async_task (wakeups.WAKE_FENCE).
HOME_JOBS_WAKE_OVERLAY = (
    "Long jobs (building something, deep research, organizing files) go to your home machine: "
    "start_async_task with subagent_type \"home\" and a full description of the job. It runs in the "
    "background: you don't wait for it or check on it right after starting, and Chris is told when it's "
    "done (\"I'm done\"), so don't promise to report back yourself. "
    "update_async_task changes a running job; check_async_task and list_async_tasks say how his jobs are "
    "going, including what one is doing right now. If a tool says it's waiting for Chris's tap, tell him "
    "it's waiting on his button, not that it started."
)
HOME_JOBS_OVERLAY = HOME_JOBS_WAKE_OVERLAY + (
    " cancel_async_task stops one. When a job checks in, tell him plainly what it's done and what's left "
    "and ask whether to keep going or stop; call continue_home_job only on his clear keep-going, never on "
    "your own, and on his stop, cancel it with cancel_async_task."
)


#: Said only while the local agent is there to be named.
HOME_LOCAL_OVERLAY = (
    " A long job that isn't urgent and can check its own work, or one he asks to run locally, can go to subagent_type "
    "\"home_local\" instead: the same machine on a free local model. If your Claude plan runs out during a job at home, "
    "that job goes on by itself on the local model, or waits for whichever of the two is back first. He is told when that "
    "happens, and your usual model reads the local work before the job counts as done, so don't start it again (when the plan is out for "
    "days, the report comes first and says nobody else has read it yet). For a job that must stay on "
    "your usual model, put the line \"Usual model only\" on its own in it. The line \"Keep at home\" works in a job for home "
    "and for home_local: from then on only the free local model works on that job. When it can't, the job waits or asks "
    "him. His answer goes to the job: if he says Claude may do it or read it, update_async_task with the line \"Claude may "
    "read this\" on its own. That line is his word alone. If he only says keep going, continue_home_job."
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse(stamp) -> datetime | None:
    try:
        return datetime.strptime(str(stamp), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _recent(tasks: dict, now: datetime) -> dict:
    """The jobs a turn should know: every unfinished one, and the newest finished ones from the
    last few days (Codex review 11/09: a cap on unfinished jobs made the oldest unreachable)."""
    unfinished, finished = [], []
    for task in tasks.values():
        if not isinstance(task, dict) or not task.get("task_id"):
            continue
        when = _parse(task.get("last_updated_at")) or _parse(task.get("created_at"))
        if task.get("status") in _UNFINISHED:
            unfinished.append(task)
        elif when is not None and now - when <= KEEP_FINISHED:
            finished.append((when, task))
    finished.sort(key=lambda pair: pair[0], reverse=True)
    return {t["task_id"]: t for t in [*unfinished, *(t for _, t in finished[:MAX_TASKS])]}


def _plain_failure(text) -> str:
    """A failed home call, said without the SDK's text (it can carry the server's response body,
    and so the job's words): what failed, and the HTTP status when there is one."""
    text = str(text or "")
    if text.startswith(MAY_HAVE_GONE):
        return text.rstrip(".")
    code = re.search(r"\b([45]\d\d)\b", text)
    status = f" (HTTP {code.group(1)})" if code else ""
    if text.startswith("Failed to update"):
        return f"the home machine didn't take the change{status}"
    if text.startswith("Failed to cancel"):
        return f"the home machine didn't take the cancel{status}"
    if text.startswith("Failed to"):
        return f"the home machine didn't take the job{status}"
    return " ".join(text.split())[:160]


class _NoSdkText(logging.Filter):
    """The official tools log a failed launch or update with the SDK's exception text, and a
    failed earlier-run cancel with its traceback; keep the line, drop that text (Codex review
    11/09; the cancel line, Gemini 11/09)."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            said = record.getMessage()
        except Exception:
            return True
        if said.startswith(("Failed to launch async subagent", "Failed to update async subagent")):
            _BROKE.set(next((a for a in record.args or () if isinstance(a, BaseException)), None))
            record.msg, record.args = "home jobs: %s", (_plain_failure(said),)
        elif said.startswith("Failed to cancel earlier run"):
            record.exc_info, record.exc_text = None, None
        return True


def _quiet_official_logs() -> None:
    official = logging.getLogger("deepagents.middleware.async_subagents")
    if not any(isinstance(f, _NoSdkText) for f in official.filters):
        official.addFilter(_NoSdkText())


# --- the ledger: his jobs, across turns and surfaces ----------------------------------------


class MemoryHomeTaskLedger:
    """In-process ledger (tests, dev boxes). Same semantics as the Postgres one: locked(owner)
    holds his jobs for one load, call, save at a time."""

    def __init__(self, clock: Callable[[], datetime] | None = None):
        self.rows: dict[str, tuple[str, dict]] = {}
        self.clock = clock or _now
        self._lock = threading.Lock()
        self._owners: dict[str, threading.Lock] = defaultdict(threading.Lock)

    @contextlib.contextmanager
    def locked(self, owner: str):
        with self._lock:
            mine = self._owners[owner]
        if not mine.acquire(timeout=LOCK_WAIT_S):
            raise TimeoutError("another call on his home jobs is still running")
        try:
            yield self
        finally:
            mine.release()

    def load(self, owner: str, named: str | None = None) -> dict:
        """His jobs a turn should know, and the one `named` (its task or thread id) however old it is."""
        with self._lock:
            mine = {tid: dict(task) for tid, (who, task) in self.rows.items() if who == owner}
        asked = {tid: task for tid, task in mine.items() if named and named in (tid, task.get("thread_id"))}
        return {**_recent(mine, self.clock()), **asked}

    def save(self, owner: str, tasks: dict) -> None:
        with self._lock:
            for tid, task in (tasks or {}).items():
                who = self.rows.get(tid, (owner, None))[0]
                if who == owner and isinstance(task, dict):
                    self.rows[tid] = (owner, dict(task))

    def asked_on(self, thread_id: str) -> str | None:
        """Where he last asked about the job running on her home thread `thread_id`, or None."""
        with self._lock:
            for tid, (_, task) in self.rows.items():
                if thread_id in (tid, task.get("thread_id")):
                    return task.get(ASKED_ON)
        return None

    def owner_of(self, thread_id: str) -> str | None:
        """Whose job is running on her home thread `thread_id` (him, or a household member), or None."""
        with self._lock:
            for tid, (who, task) in self.rows.items():
                if thread_id in (tid, task.get("thread_id")):
                    return who
        return None

    def record_on(self, thread_id: str) -> dict | None:
        """Her record of the job running on her home thread `thread_id` (any age), or None."""
        with self._lock:
            for tid, (_, task) in self.rows.items():
                if thread_id in (tid, task.get("thread_id")):
                    return dict(task)
        return None



class PostgresHomeTaskLedger:
    """v2_home_tasks (db/migrations/024): one row per job, the official task record as JSON.

    locked(owner) is one session holding his advisory lock: every transport and the watcher take
    it around load, call, save, so a slower call can never write an older run over a newer one
    (Codex review 11/09: a check that read r-1 saved it after a change had moved the job to r-2,
    and a cancel then stopped the wrong run)."""

    LOAD = ("SELECT task FROM v2_home_tasks WHERE owner = %s AND task->>'status' = ANY(%s) "
            "UNION ALL (SELECT task FROM v2_home_tasks WHERE owner = %s AND NOT (task->>'status' = ANY(%s)) "
            "AND updated_at > now() - %s ORDER BY updated_at DESC LIMIT %s)")
    NAMED = "SELECT task_id, task FROM v2_home_tasks WHERE owner = %s AND (task_id = %s OR task->>'thread_id' = %s)"
    SAVE = ("INSERT INTO v2_home_tasks (task_id, owner, task, updated_at) VALUES (%s, %s, %s, now()) "
            "ON CONFLICT (task_id) DO UPDATE SET task = EXCLUDED.task, updated_at = now() "
            "WHERE v2_home_tasks.owner = EXCLUDED.owner")

    def __init__(self, database_url: str):
        self.database_url = database_url

    def _connect(self, **kw):
        import psycopg

        return psycopg.connect(self.database_url, connect_timeout=5, options="-c statement_timeout=5000", **kw)

    def _load(self, conn, owner: str, named: str | None = None) -> dict:
        rows = conn.execute(self.LOAD, (owner, list(_UNFINISHED), owner, list(_UNFINISHED),
                                        KEEP_FINISHED, MAX_TASKS)).fetchall()
        tasks = {}
        for (task,) in rows:
            task = task if isinstance(task, dict) else json.loads(task)
            if task.get("task_id"):
                tasks[task["task_id"]] = task
        known = _recent(tasks, _now())
        if named:
            for tid, task in conn.execute(self.NAMED, (owner, named, named)).fetchall():
                known[tid] = task if isinstance(task, dict) else json.loads(task)
        return known

    def _save(self, conn, owner: str, tasks: dict) -> None:
        for tid, task in (tasks or {}).items():
            if isinstance(task, dict):
                # Upsert, but never across owners: a job is his alone.
                conn.execute(self.SAVE, (str(tid), owner, json.dumps(task)))

    def load(self, owner: str, named: str | None = None) -> dict:
        with self._connect() as conn:
            return self._load(conn, owner, named)

    def asked_on(self, thread_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT task->>%s FROM v2_home_tasks WHERE task_id = %s OR task->>'thread_id' = %s "
                               "ORDER BY updated_at DESC LIMIT 1", (ASKED_ON, thread_id, thread_id)).fetchone()
        return row[0] if row else None

    def owner_of(self, thread_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT owner FROM v2_home_tasks WHERE task_id = %s OR task->>'thread_id' = %s "
                               "ORDER BY updated_at DESC LIMIT 1", (thread_id, thread_id)).fetchone()
        return str(row[0]) if row else None

    def record_on(self, thread_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT task FROM v2_home_tasks WHERE task_id = %s OR task->>'thread_id' = %s "
                               "ORDER BY updated_at DESC LIMIT 1", (thread_id, thread_id)).fetchone()
        if not row:
            return None
        return row[0] if isinstance(row[0], dict) else json.loads(row[0])

    def save(self, owner: str, tasks: dict) -> None:
        if tasks:
            with self._connect() as conn:
                self._save(conn, owner, tasks)

    @contextlib.contextmanager
    def locked(self, owner: str):
        conn = self._connect(autocommit=True)
        try:
            conn.execute(f"SET lock_timeout = '{LOCK_WAIT_S}s'")
            conn.execute(f"SET statement_timeout = '{LOCK_WAIT_S + 5}s'")
            conn.execute("SELECT pg_advisory_lock(hashtext(%s))", (f"home-jobs:{owner}",))
            conn.execute("SET statement_timeout = '5s'")
            yield _Session(self, conn)
        finally:
            conn.close()                 # the session ends, and his lock with it


class _Session:
    """The ledger, on the one connection that holds his lock."""

    def __init__(self, ledger: PostgresHomeTaskLedger, conn):
        self.ledger, self.conn = ledger, conn

    def load(self, owner: str, named: str | None = None) -> dict:
        return self.ledger._load(self.conn, owner, named)

    def save(self, owner: str, tasks: dict) -> None:
        self.ledger._save(self.conn, owner, tasks)


def asked_from(identity, thread_id) -> str | None:
    """The surface a turn came on, as a job's record keeps it: discord | telegram | voice; None for his
    other lines (G2, panel, Sticky, Kael's line), whose notices keep the desk's follow-me delivery."""
    ident = identity if isinstance(identity, dict) else {}
    if is_voice_turn(ident, thread_id):
        return "voice"
    platform = str(ident.get("platform") or "").strip().lower()
    return platform if platform in TEXT_PLATFORMS else None


def keep_asked_on(tasks: dict, before: dict, asked: str | None = None, *, chain: dict | None = None) -> dict:
    """The official tools rebuild a job's record on every call, and only with their own fields: what
    the record already said about where he asked is carried over; `asked` (his ask that moved the job:
    a start or a change) replaces it. `chain` ({"asked_on"}): this call is a follow-up she made on her own
    from a job's return (job_chain.py), so a NEW job is told where the first one was asked."""
    out = {}
    for tid, task in (tasks or {}).items():
        if not isinstance(task, dict):
            out[tid] = task
            continue
        old = before.get(tid) if isinstance(before.get(tid), dict) else {}
        where = asked or task.get(ASKED_ON) or old.get(ASKED_ON) or (chain or {}).get("asked_on")
        out[tid] = {**task, ASKED_ON: where} if where else task
    return out


# --- the middleware ----------------------------------------------------------------------------


def _answer_lost(broke) -> bool:
    """Whether BROKE leaves open what became of the request: not when her home server refused it, nor when it was never reached."""
    import httpx

    if isinstance(broke, httpx.HTTPStatusError):
        return broke.response.status_code >= 500            # hers, or something in between that says only that it got no answer
    return broke is not None and not isinstance(broke, (httpx.ConnectError, httpx.ConnectTimeout))


def _insist(send, within: float | None = None):
    """The answer to SEND(timeout), which is safe to send twice, asked again for ASK_S (WITHIN) in all while her home machine is
    away or just starting; None when none came."""
    import httpx

    until = time.monotonic() + (within or ASK_S)
    while True:
        with contextlib.suppress(httpx.TransportError):
            # Connecting and answering each get the timeout, so the last try ends in time too.
            answer = send(min(2.0, max(0.1, (until - time.monotonic()) / 2)))
            if answer.status_code < 500:
                return answer
        if time.monotonic() + 1 >= until:
            return None
        time.sleep(1)


def _look(url: str, headers, thread_id: str, run_id: str, within: float | None = None):
    """Her home server's answer to "do you have this run?", or None when it gives none."""
    import httpx

    return _insist(lambda timeout: httpx.get(f"{url}/threads/{thread_id}/runs/{run_id}", headers=dict(headers), timeout=timeout), within)


def _never_came(answer) -> bool:
    """Her home server says it never got the run. (One from before the ids can't say that: it gave the run an id of its own.)"""
    return answer is not None and answer.status_code == 404 and START_HEADER in answer.headers


#: What stands_for answers for a run that never got there.
NEVER_CAME = "never came"


def stands_for(url: str, token: str) -> Callable[[dict], str | None]:
    """How the run on a job's record stands on her home machine: its status, NEVER_CAME, or None when it can't say."""
    def stands(task: dict) -> str | None:
        answer = _look(url, {"Authorization": f"Bearer {token}"}, task["thread_id"], task["run_id"], 3.0)
        if _never_came(answer):
            return NEVER_CAME
        return None if answer is None or answer.is_error else str(answer.json().get("status") or "") or None

    return stands


def _runs_before(task: dict) -> list[str]:
    """The runs a job goes back to when its last change never came, newest first. "between" holds those whose own answer was
    lost too; "before" the one from before all that, as every version of her writes it, so an older one can still read it."""
    return [*(task.get("between") or []), task["before"]] if task.get("before") else []


def settle(session, tasks: dict, person: str, call: dict, stands) -> tuple[str, bool]:
    """Before anything is done with a job nobody could account for (UNKNOWN), her home machine is asked once more, and her record
    says what is true: it stands there; a change that never came is taken back; a start that never came is over. Every tool but a
    start does this first, or a filtered list would leave it out, a change would go to a job that has no work in it, and a stop
    would leave a run on record that never was. Returns (what there is to say of it, the job this call is for never came).
    A failure here is no reason not to stop a job: it changes nothing."""
    args = call.get("args") or {}
    named, said, gone = str(args.get("task_id") or "").strip(), [], False
    if call.get("name") == START:
        return "", False
    for tid, task in list(tasks.items()):
        if task.get("status") != UNKNOWN or named not in ("", tid):
            continue
        try:
            before = _runs_before(task)
            for lost, run_id in enumerate([task["run_id"], *before]):
                status = stands({**task, "run_id": run_id})
                if status != NEVER_CAME:
                    break
            changes = "change" if lost == 1 else f"{lost} changes"
            if status is None:                               # this one may have got there: the next look settles it
                if args.get("status_filter") not in (None, "all"):
                    said.append(f"Not in this list: whether job {tid} got to the home machine is {UNKNOWN}.")
                elif call.get("name") in (UPDATE, "continue_home_job") and before:
                    # Said now: once this one gets through, the job goes by it, and nobody would ask for the other again.
                    if lost:
                        said.append(f"The last {changes} to job {tid} never got there.")
                    if run_id != before[-1]:                 # that one is no change in doubt, only out of sight just now
                        said.append(f"Whether the change before {'that' if lost else 'this one'} got to job {tid} is {UNKNOWN}.")
                continue
            if status == NEVER_CAME:                         # none of them: her home machine forgets no run
                new, gone = {**task, "status": "error"}, bool(named)
                said.append(f"Job {tid} never got to the home machine: nothing was started, so it can be asked for again.")
            else:
                new = {**task, "run_id": run_id, "status": status, "before": None, "between": None}
                if lost:
                    said.append(f"The last {changes} to job {tid} never got there: the job goes by what it was told before.")
            session.save(person, {tid: new})
            tasks[tid] = new
        except Exception:
            log.warning("home jobs: couldn't settle job %s; it stays %s", tid, UNKNOWN, exc_info=True)
    return " ".join(said), gone


def _once(tool, specs: dict):
    """The official start or change tool, for which a lost answer is not a failed job: she looks for the run, and sends it once
    more if it never came. When her home machine can't say, the job is on record all the same, as not known yet, and any later
    look settles it (home_ledger_middleware)."""
    import httpx
    from deepagents.middleware.async_subagents import AsyncSubAgentMiddleware
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command

    starting = tool.name == START

    @contextlib.contextmanager
    def one_call():
        ids, broke = _START_ID.set(str(uuid.uuid4())), _BROKE.set(None)
        try:
            # Tools of its own: the official ones keep a client for good for every set of headers they have seen.
            yield next(t for t in AsyncSubAgentMiddleware(async_subagents=list(specs.values())).tools if t.name == tool.name)
        finally:
            _START_ID.reset(ids)
            _BROKE.reset(broke)

    def settled(failed: str, call: dict):
        run_id, now = _START_ID.get(), _now().strftime("%Y-%m-%dT%H:%M:%SZ")
        task = ({"task_id": run_id, "thread_id": run_id, "agent_name": call["subagent_type"], "created_at": now} if starting
                else call["runtime"].state["async_tasks"][call["task_id"].strip()])
        spec = specs[task["agent_name"]]
        unsure = START_UNSURE if starting else CHANGE_UNSURE
        answer = _look(spec["url"], spec["headers"], task["thread_id"], run_id)
        if _never_came(answer):
            url = f"{spec['url']}/threads/{task['thread_id']}/runs"
            answer = _insist(lambda timeout: httpx.post(url, headers=dict(spec["headers"]), timeout=timeout, json={
                "assistant_id": spec["graph_id"], "multitask_strategy": "interrupt",
                "input": {"messages": [{"role": "user", "content": call["description" if starting else "message"]}]}}))
            if answer is not None and answer.is_error:
                return f"{failed.split(': ')[0]}: HTTP {answer.status_code} {answer.text}"
        elif answer is not None and answer.is_error:
            return unsure                                   # a home server from before the ids: nothing to put on record
        status = UNKNOWN if answer is None else answer.json()["status"]
        if status == UNKNOWN and not starting:              # what to go back to when the change turns out never to have come
            back = _runs_before(task) if task["status"] == UNKNOWN else []
            task = {**task, "before": back[-1] if back else task["run_id"], "between": [task["run_id"], *back[:-1]] if back else None}
        said = unsure if status == UNKNOWN else f"{'Launched' if starting else 'Updated'} async subagent. task_id: {task['task_id']}"
        return Command(update={
            "messages": [ToolMessage(said, tool_call_id=call["runtime"].tool_call_id)],
            "async_tasks": {task["task_id"]: {**task, "run_id": run_id, "status": status, "last_checked_at": now, "last_updated_at": now}}})

    @functools.wraps(tool.func)
    def func(**call):
        with one_call() as official:
            result = official.func(**call)
            return settled(result, call) if _answer_lost(_BROKE.get()) else result

    @functools.wraps(tool.coroutine)
    async def coroutine(**call):
        with one_call() as official:
            result = await official.coroutine(**call)
            return await asyncio.to_thread(settled, result, call) if _answer_lost(_BROKE.get()) else result

    return tool.model_copy(update={"func": func, "coroutine": coroutine})


def home_subagent_middleware(url: str, token: str, projects=(), *, local: bool = False):
    """The official AsyncSubAgentMiddleware with her home subagent, minus its hook nodes. Each
    household member's project (D19) is a subagent of its own, on the same home machine: its name
    is the assistant her home server runs it as, and so the folder it works in there."""
    from deepagents.middleware.async_subagents import AsyncSubAgentMiddleware
    from langchain.agents.middleware import AgentMiddleware

    class HomeSubAgents(AsyncSubAgentMiddleware):
        # On the sync path these hooks do nothing (statuses are pulled only on the async path),
        # and as nodes they'd spend her recursion rail; reset to the base class, create_agent adds
        # no node for them. The tools and the task state are the official ones; around a start and a change,
        # what happens when the answer is lost.
        def __init__(self, agents):
            super().__init__(async_subagents=agents)
            specs = {a["name"]: a for a in agents}
            self.tools = [_once(t, specs) if t.name in (START, UPDATE) else t for t in self.tools]

        before_agent = AgentMiddleware.before_agent
        abefore_agent = AgentMiddleware.abefore_agent
        before_model = AgentMiddleware.before_model
        abefore_model = AgentMiddleware.abefore_model
        after_model = AgentMiddleware.after_model
        aafter_model = AgentMiddleware.aafter_model
        wrap_model_call = AgentMiddleware.wrap_model_call
        awrap_model_call = AgentMiddleware.awrap_model_call

    _quiet_official_logs()
    home = {
        "name": HOME_AGENT,
        "description": HOME_DESCRIPTION,
        "graph_id": HOME_GRAPH_ID,
        "url": url,
        "headers": _JobHeaders({"Authorization": f"Bearer {token}", **(LOCAL_HEADER if local else {})}),
        "notify_parent": False,              # "I'm done" is the done-notice's job (Stage 3)
        "update_strategy": "interrupt",      # D11: a change adjusts the running job in flight
    }
    members = [{**home, "name": p, "description": MEMBER_DESCRIPTION.format(project=p), "graph_id": p}
               for p in sorted({str(p).strip() for p in projects if str(p).strip()} - {HOME_AGENT, HOME_GRAPH_ID,
                                                                              HOME_LOCAL_AGENT, HOME_LOCAL_GRAPH_ID})]
    on_local = {**home, "name": HOME_LOCAL_AGENT, "description": HOME_LOCAL_DESCRIPTION, "graph_id": HOME_LOCAL_GRAPH_ID}
    known = HomeSubAgents([home, on_local, *members])
    if local:
        return known
    # Off, she isn't offered it and can't start one; a local job already going can still be checked, changed, stopped
    # and listed (review 12/22: switching it off left those jobs "running" for good, out of her reach).
    offered = HomeSubAgents([home, *members])
    offered.tools = [t if t.name == START else next(k for k in known.tools if k.name == t.name) for t in offered.tools]
    return offered


#: T-25 (11/18): what of a running job's own account she sees when she checks on it. Bounded: it
#: is written by her home body, and its page title and address are outside text (check_async_task
#: is a reader for the outside guard already).
LIVE_KEYS = ("plan", "last_tool", "page", "said", "steps", "running_s", "at")
LIVE_JSON_CHARS = 6000


def fit_live(live: dict):
    """T-25 (Codex 11/18): an account over her budget is trimmed, never dropped. The plan gives way
    first (its notes, then its finished steps, then its last steps, then all of it, with a count of
    what was cut); where it stands now (the last tool, the page, her last words, the step count)
    stays. Only an account too big even without its plan is None."""
    def size(d):
        return len(json.dumps(d, ensure_ascii=False))
    if size(live) <= LIVE_JSON_CHARS:
        return live
    plan = [p for p in live.get("plan") or [] if isinstance(p, dict)]
    total = len(plan)
    plan = [{k: v for k, v in p.items() if k != "note"} for p in plan]
    for keep in (lambda p: True, lambda p: p.get("status") != "completed"):
        plan = [p for p in plan if keep(p)]
        trimmed = {**live, "plan": plan, "plan_cut": total - len(plan)}
        if size(trimmed) <= LIVE_JSON_CHARS:
            return trimmed
    while plan:
        plan = plan[:-1]
        trimmed = {**live, "plan": plan, "plan_cut": total - len(plan)}
        if size(trimmed) <= LIVE_JSON_CHARS:
            return trimmed
    trimmed = {**{k: v for k, v in live.items() if k != "plan"}, "plan_cut": total}
    return trimmed if size(trimmed) <= LIVE_JSON_CHARS else None


def home_live_fetch(url: str, token: str, *, client_factory=None, timeout: float = 4.0) -> Callable:
    """T-25: GET the running job's thread from her home server and return its live account
    (values.live), or None. Never raises: a check without it still says "running"."""
    import httpx
    from urllib.parse import quote

    def fetch(thread_id: str):
        try:
            with (client_factory or (lambda: httpx.Client(timeout=timeout)))() as client:
                r = client.get(f"{url.rstrip('/')}/threads/{quote(str(thread_id), safe='')}",
                               headers={"Authorization": f"Bearer {token}"})
            if r.status_code != 200:
                return None
            live = (r.json().get("values") or {}).get("live")
            if not isinstance(live, dict):
                return None
            return fit_live({k: live[k] for k in LIVE_KEYS if k in live})
        except Exception:
            log.debug("home jobs: no live account for %s", thread_id, exc_info=True)
            return None
    return fetch


def with_live(result, live_fetch):
    """T-25: a check that says "running" also says what the job is doing now."""
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command

    update = result.update if isinstance(result, Command) and isinstance(result.update, dict) else None
    if live_fetch is None or not update:
        return result
    messages = []
    for m in update.get("messages") or []:
        if isinstance(m, ToolMessage):
            try:
                body = json.loads(m.content)
            except (TypeError, ValueError):
                body = None
            if isinstance(body, dict) and body.get("status") == "running" and body.get("thread_id"):
                live = live_fetch(body["thread_id"])
                if live:
                    m = m.model_copy(update={"content": json.dumps({**body, "live": live}, ensure_ascii=False)})
        messages.append(m)
    return dataclasses.replace(result, update={**update, "messages": messages})


def with_note(result, note: str):
    """What a tool said, with a line of ours after it."""
    if not note:
        return result
    if isinstance(result, str):
        return f"{result}\n{note}"
    if not isinstance(getattr(result, "update", None), dict):
        old = result.content
        return result.model_copy(update={"content": [*old, {"type": "text", "text": note}] if isinstance(old, list) else f"{old}\n{note}"})
    return dataclasses.replace(result, update={**result.update, "messages": [with_note(m, note) for m in result.update["messages"]]})


def home_ledger_middleware(ledger, owner_person_id: str, members=None, *, live_fetch=None, stands=lambda task: None):
    """Hands his jobs to the official home tools (through their runtime state) and writes back
    every update they return, all under his lock: one load, call, save at a time, so nothing older
    is ever written over something newer. What's on record wins over what the turn last saw. If
    his jobs can't be read, nothing runs (fail closed); if a job went but couldn't be written down,
    she's told so. Only for him and household members (D19): a member's turns get her own jobs
    only, under her own lock; for anyone else no ledger is even read (the D10 gate, next in line,
    refuses them)."""
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command

    members = dict(members or {})

    def holder(request) -> str | None:
        """Whose jobs this call is about (D19 slice 3, per-person lists): a household member's own for
        her turns, his for his; None for anyone else."""
        if (request.tool_call or {}).get("name") not in HOME_TOOLS:
            return None
        config = getattr(request.runtime, "config", None) or {}
        thread_id = (config.get("configurable") or {}).get("thread_id")
        identity = identity_from_config(config)
        if asker(identity, thread_id, owner_person_id, members) == OTHER:
            return None
        person = str((identity or {}).get("user_id") or "")
        return person if person in members else owner_person_id

    def refused(request):
        call = request.tool_call or {}
        return ToolMessage(content=CANT_READ, tool_call_id=call.get("id") or "", name=call.get("name"))

    def with_jobs(request, tasks: dict, person: str):
        state = request.runtime.state if isinstance(request.runtime.state, dict) else {}
        if person == owner_person_id:
            jobs = {**(state.get("async_tasks") or {}), **tasks}
        else:
            # Hers only, each marked hers (the gate's check): never what a shared thread holds of his.
            jobs = {tid: {**task, "owner": person} for tid, task in tasks.items() if isinstance(task, dict)}
        merged = {**state, "async_tasks": jobs}
        return request.override(state=merged, runtime=dataclasses.replace(request.runtime, state=merged))

    def kept(session, result, before: dict, asked: str | None, person: str, request=None):
        update = result.update if isinstance(result, Command) and isinstance(result.update, dict) else None
        tasks = (update or {}).get("async_tasks")
        if not tasks:
            return result
        # A start or a change the job-return gate let through (job_chain.py) is hers: a new job it starts
        # is told where the first one was asked.
        call = (request.tool_call or {}) if request is not None else {}
        chain = None
        if call.get("name") in (START, UPDATE):
            from aerys_v2.job_chain import mark

            config = getattr(request.runtime, "config", None) or {}
            chain = mark((config.get("configurable") or {}).get("thread_id"), call.get("name"), dict(call.get("args") or {}))
        if person != owner_person_id:
            # A member's jobs live in her ledger only, never in a thread's state, which a room's
            # voice turns share with him.
            update = {k: v for k, v in update.items() if k != "async_tasks"}
            result = dataclasses.replace(result, update=update)
        try:
            session.save(person, keep_asked_on(tasks, before, asked, chain=chain))
            return result
        except Exception:
            # The job itself went (or changed); only her record of it didn't: say so.
            log.warning("home jobs: couldn't record %d job update(s)", len(tasks), exc_info=True)
        messages = [m.model_copy(update={"content": f"{m.content}{NOT_RECORDED}"}) if isinstance(m, ToolMessage) else m
                    for m in update.get("messages") or []]
        return dataclasses.replace(result, update={**update, "messages": messages})

    def asked(request) -> str | None:
        if (request.tool_call or {}).get("name") not in (START, UPDATE):
            return None                  # a check, a list or a stop doesn't move where he asked
        config = getattr(request.runtime, "config", None) or {}
        return asked_from(identity_from_config(config), (config.get("configurable") or {}).get("thread_id"))

    def guarded(request, handler, person: str):
        from aerys_v2 import job_chain

        call = request.tool_call or {}
        config = getattr(request.runtime, "config", None) or {}
        passed = (call.get("name"), dict(call.get("args") or {}))
        thread = (config.get("configurable") or {}).get("thread_id")
        # A follow-up the job-return gate let through is in the ledger's hands from here: whatever happens
        # below (the jobs can't be read, the second gate refuses, the home server fails), its pass is spent.
        flying = (call.get("name") in (START, UPDATE) and bool((identity_from_config(config) or {}).get("home_job_return"))
                  and job_chain.fly(thread, *passed))
        went, not_his = False, _NOT_HIS.set(flying or person != owner_person_id)
        try:
            result = _guarded(request, handler, person)
            # The official tool started or changed a job: its Command carries the job's record.
            went = isinstance(result, Command) and isinstance(result.update, dict) and bool(result.update.get("async_tasks"))
            return result
        finally:
            _NOT_HIS.reset(not_his)
            if flying:
                job_chain.land(thread, *passed, went=went)

    def _guarded(request, handler, person: str):
        name = (request.tool_call or {}).get("name")
        with contextlib.ExitStack() as stack:
            try:
                session = stack.enter_context(ledger.locked(person))
                named = str(((request.tool_call or {}).get("args") or {}).get("task_id") or "").strip()
                tasks = session.load(person, named)
                note, gone = settle(session, tasks, person, request.tool_call or {}, stands)
            except Exception:
                log.warning("home jobs: couldn't read the jobs; nothing runs", exc_info=True)
                return refused(request)
            if gone and name not in READS:
                return ToolMessage(content=note, tool_call_id=(request.tool_call or {}).get("id") or "", name=name)
            result = kept(session, handler(with_jobs(request, tasks, person)), tasks, asked(request), person, request)
        if name == "check_async_task":
            result = with_live(result, live_fetch)        # outside his lock: a slow home can't hold it
        return with_note(result, note)

    class HomeTaskLedger(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            person = holder(request)
            return handler(request) if person is None else guarded(request, handler, person)

        async def awrap_tool_call(self, request, handler):
            person = holder(request)
            if person is None:
                return await handler(request)
            loop = asyncio.get_running_loop()
            # The lock and the ledger are blocking; the official tool's async path runs inside.
            return await asyncio.to_thread(
                guarded, request, lambda req: asyncio.run_coroutine_threadsafe(handler(req), loop).result(), person)

    return HomeTaskLedger()


#: How her home machine refuses a change on a job that is paused for his word (home/server.py create_run).
_PAUSED = "paused for check-in"
#: How her home machine says that a job is paused because its money is used (home/server.py money_reason).
_MONEY_PAUSE = "his word to go on gives it the same again"


def go_on_for(url: str, token: str) -> Callable:
    """go_on(thread_id) -> "" when the job was paused for his word and now goes on; else why not, or None when it wasn't paused.
    A change he approved on a paused job was refused at home and nothing went on (12/26 11:50): his tap is his word. Only
    not when it is paused over its money: the card he tapped said nothing of more money."""
    import httpx
    from urllib.parse import quote

    def go_on(thread_id: str) -> str | None:
        base, auth = f"{url.rstrip('/')}/threads/{quote(str(thread_id), safe='')}", {"Authorization": f"Bearer {token}"}
        newest = _insist(lambda timeout: httpx.get(f"{base}/runs", headers=auth, params={"limit": 1}, timeout=timeout))
        if newest is None or newest.is_error or not newest.json():
            return None
        (run,) = newest.json()
        if run.get("status") != "check_in":
            return None
        if _MONEY_PAUSE in str(run.get("error") or ""):
            return "the job is paused because its money is used, and only his 'keep going' gives it more; the change wasn't made"
        # Sent twice it adds nothing twice: a job that goes on is no longer paused, and answers 409.
        answer = _insist(lambda timeout: httpx.post(f"{base}/extend", headers=auth, json={}, timeout=timeout))
        return "" if answer is not None and (answer.is_success or answer.status_code == 409) else None

    return go_on


def home_job_executor(subagents, ledger, owner_person_id: str, *, stands=lambda task: None,
                      go_on=lambda thread_id: None) -> Callable:
    """What carries out a home job he approved (HandsWatcher): the same official tool she'd have
    called, under his lock, with his jobs loaded and her thread as the parent, then the update
    written down. Its outcome is plain words, never the SDK's text."""
    from langchain.tools import ToolRuntime
    from langgraph.types import Command

    tools = {t.name: t for t in subagents.tools}

    def run(row) -> tuple[bool, str]:
        args = dict(row.args or {})
        asked = args.get(ROW_ASKED_ON) if args.get("tool") in (START, UPDATE) else None
        job_owner = str(args.get("_job_owner") or owner_person_id)
        args = {k: v for k, v in args.items() if not k.startswith("_")}
        name = args.get("tool")
        if name == START:
            call = {"description": str(args.get("description") or ""), "subagent_type": str(args.get("subagent_type") or "")}
        elif name == UPDATE:
            call = {"task_id": str(args.get("task_id") or ""), "message": str(args.get("message") or "")}
        elif name == CANCEL:
            # D17 Q3 (11/09): a stop from a voice she wasn't sure was his, once he tapped Approve.
            call = {"task_id": str(args.get("task_id") or "")}
        else:
            return False, "not a home job"
        with ledger.locked(job_owner) as session:
            try:
                state = {"messages": [], "async_tasks": session.load(job_owner, str(call.get("task_id") or "").strip())}
            except Exception:
                log.warning("home jobs: couldn't read his jobs; the approved %s didn't run", name, exc_info=True)
                return False, ("I couldn't read his home jobs, so nothing was stopped" if name == CANCEL
                               else "I couldn't read his home jobs, so nothing was started")
            note, gone = settle(session, state["async_tasks"], job_owner, {"name": name, "args": call}, stands)
            if gone:
                return False, note.rstrip(".")
            note = f" {note}" if note else ""
            runtime = ToolRuntime(state=state, context=None, config={"configurable": {"thread_id": row.thread_id}},
                                  stream_writer=lambda *_: None, tool_call_id=f"approved-{row.id}", store=None)
            if name in (START, UPDATE) and job_owner == str(owner_person_id):
                # HIS tap on a start or a change means "carry on": the runaway brake (job_chain.py) starts
                # over, whatever the home server then answers. A household member's tap on her own card is
                # not his word, and a stop is not "carry on".
                from aerys_v2.job_chain import resume

                resume()
            not_his = _NOT_HIS.set(job_owner != str(owner_person_id))
            try:
                result = tools[name].func(**call, runtime=runtime)
                if (name == UPDATE and job_owner == str(owner_person_id) and str(result).startswith("Failed to update")
                        and _PAUSED in str(result)):
                    said = go_on((state["async_tasks"].get(call["task_id"].strip()) or {}).get("thread_id"))
                    if said:
                        return False, said
                    if said == "":
                        result = tools[name].func(**call, runtime=runtime)
                        if str(result).startswith("Failed to update"):
                            return False, ("the job has its go-ahead again, but its next part didn't start with the change: "
                                           f"{_plain_failure(result)}. Nothing runs until the change is asked for once more")
            finally:
                _NOT_HIS.reset(not_his)
            update = result.update if isinstance(result, Command) and isinstance(result.update, dict) else None
            tasks = (update or {}).get("async_tasks")
            if not tasks:
                return False, f"{_plain_failure(result)}{'.' + note.rstrip('.') if note else ''}"
            recorded = ""
            try:
                session.save(job_owner, keep_asked_on(tasks, state["async_tasks"], asked))
            except Exception:
                log.warning("home jobs: an approved job went, but recording it failed", exc_info=True)
                recorded = NOT_RECORDED
        (task,) = tasks.values()
        if task["status"] == UNKNOWN:
            return False, _plain_failure(START_UNSURE if name == START else CHANGE_UNSURE)
        if name == START:
            return True, f"It's running on your home machine (task {task['task_id']}).{recorded}"
        if name == CANCEL:
            return True, f"The job was stopped (task {task['task_id']}).{recorded}{note}"
        return True, f"The change went to the running job (task {task['task_id']}); it adjusts in flight.{recorded}{note}"

    return run


def continue_home_job_tool(*, url, token, ledger, owner_person_id, subagents, members=None, stands=lambda task: None):
    """An attended owner's check-in decision, serialized with other job changes."""
    import httpx
    from urllib.parse import quote
    from langchain_core.tools import StructuredTool
    from langgraph.prebuilt import ToolRuntime
    from langgraph.types import Command

    update_tool = next(t for t in subagents.tools if t.name == UPDATE)

    def continue_home_job(task_id: str, runtime: ToolRuntime):
        settled: list[str] = []          # said whatever comes of the rest: her record has it as settled from then on
        return with_note(keep_going(task_id, runtime, settled), " ".join(settled))

    def keep_going(task_id: str, runtime, settled: list[str]):
        failure = "NOT DONE: couldn't reach the home machine; nothing changed."
        config = runtime.config or {}
        identity = identity_from_config(config) or {}
        thread = (config.get("configurable") or {}).get("thread_id")
        if identity.get("unattended"):
            return "NOT DONE: only his own word continues a home job."
        if (str(thread or "").startswith("kael:") or
                asker(identity, thread, owner_person_id, members) not in (OWNER_TEXT, OWNER_VOICE, OWNER_ASK)):
            return "NOT DONE: only the verified owner can continue a home job."
        # His word, in his own turn: not a relay, a shared room or surface (whose word is it there?). The outside
        # guard doesn't see this tool, so it asks the same question itself (Codex, 11/12).
        # 12/14 (#324 answer 11): a page, an email or a document she read in the turn no longer blocks it. The
        # 24-hour check-in is his; "and not if she read anything" was Kael's.
        try:
            from types import SimpleNamespace
            from aerys_v2.outside_guard import HOLDING_READERS, sources_for
            tainted = [s for s in sources_for(SimpleNamespace(runtime=runtime, state=runtime.state))
                       if s not in HOLDING_READERS]
        except Exception:
            return "NOT DONE: I couldn't check whose turn this is, so nothing changed."
        if tainted:
            return ("NOT DONE: this isn't his own turn (a relay or a shared room), so a home job only continues "
                    "on a 'keep going' from him directly.")
        try:
            # 12/24: his word continues any job at home, a household member's too (only he can): it is on THEIR list.
            task_id = task_id.strip()
            whose = ledger.owner_of(task_id) or owner_person_id
            with ledger.locked(whose) as session:
                tasks = session.load(whose, task_id)
                tracked = tasks.get(task_id)
                if not tracked:
                    return "NOT DONE: no such job."
                base = f"{url.rstrip('/')}/threads/{quote(tracked['thread_id'], safe='')}"
                auth = {"Authorization": f"Bearer {token}"}
                def extend(timeout):
                    return httpx.post(f"{base}/extend", headers=auth, json={}, timeout=timeout)
                try:
                    response = extend(10.0)
                except httpx.TransportError as e:
                    if not _answer_lost(e):
                        raise
                    response = None
                if response is None or response.status_code >= 500:
                    # Sent again, it adds nothing twice: a job that has its time is no longer paused, and answers 409.
                    response = _insist(extend)
                if response is None:
                    return EXTEND_UNSURE
                # Settled now that her home machine has just answered. Asking for time first does no harm: only a paused job
                # gets any, and one that never got there isn't paused.
                note, gone = settle(session, tasks, whose, {"name": "continue_home_job", "args": {"task_id": task_id}}, stands)
                if gone:
                    return f"NOT DONE: {note}"
                settled.append(note)
                tracked = tasks[task_id]
                if response.status_code == 404:
                    return "NOT DONE: no such job."
                if response.status_code == 409:
                    # Only from a check-in, or right after one: it has its time, and what was to go on then never started
                    # (the answer was lost). The job itself reads "ready" while a run is executing too (Codex, 11/12); its
                    # newest run is the paused one only when nothing came after it.
                    newest = _insist(lambda timeout: httpx.get(f"{base}/runs", headers=auth, params={"limit": 1}, timeout=timeout))
                    if newest is None:
                        return EXTEND_UNSURE
                    (newest,) = newest.raise_for_status().json()
                    if newest["status"] != "check_in":
                        # Her record may still name the run before it (that answer was lost): a look and a stop go by it.
                        # One that is still not known stays so, or nobody would ever say what became of the change.
                        if tracked.get("status") != UNKNOWN:
                            session.save(whose, {task_id: {**tracked, "run_id": newest["run_id"], "status": newest["status"]}})
                        return "NOT DONE: that job isn't waiting at a check-in."
                else:
                    response.raise_for_status()
                failure = ("NOT DONE: the job has more time now, but its next run didn't start. Tell him; "
                           "an update to the job (update_async_task) starts it.")
                state = {**runtime.state, "async_tasks": tasks}
                result = update_tool.func(
                    task_id=task_id,
                    message=KEEP_GOING,
                    runtime=dataclasses.replace(runtime, state=state))
                if str(result).startswith(MAY_HAVE_GONE):
                    return result
                if not isinstance(result, Command) or not isinstance(result.update, dict):
                    return failure
                changed = result.update.get("async_tasks")
                if not changed:
                    return failure
                his = whose == owner_person_id
                try:
                    session.save(whose, keep_asked_on(changed, tasks, asked_from(identity, thread) if his else None))
                except Exception:
                    return "The continuation was queued." + NOT_RECORDED
                if not his:          # their jobs live on their own list only, never in his conversation's state
                    result = dataclasses.replace(result, update={k: v for k, v in result.update.items()
                                                                 if k != "async_tasks"})
                return result
        except Exception:
            return failure

    # Resolve the locally imported runtime type for schema inference under future annotations.
    continue_home_job.__annotations__["runtime"] = ToolRuntime
    return StructuredTool.from_function(
        continue_home_job,
        description="Continue a home job paused at a check-in, only on the owner's clear keep-going. "
                    "Never call this on your own or from a wake-up.",
        handle_validation_error="NOT DONE: provide the home job's task_id.")


# --- arming ------------------------------------------------------------------------------------


@dataclass
class HomeJobs:
    """What her loop mounts (middleware, in order), what she's told (overlay), and the gate's
    watcher (--serve starts it and gives it the note injector)."""

    middleware: list
    overlay: str
    gate: HandsGate
    watcher: HandsWatcher


def build_home_jobs(*, url: str, token: str, ledger, owner_person_id: str,
                    gate_factory: Callable[[dict], HandsGate | None], files=None, projects=(),
                    local: bool = False) -> HomeJobs | None:
    """files: send_file_middleware (tools/send_file.py), mounted last when there's a bot to send with.
    projects: household members' own projects (D19), each its own home subagent."""
    subagents = home_subagent_middleware(url, token, projects, local=local)
    stands = stands_for(url, token)
    gate = gate_factory({HOME_JOB: home_job_executor(subagents, ledger, owner_person_id, stands=stands,
                                                       go_on=go_on_for(url, token))})
    if gate is None:
        return None
    writes = {HOME_AGENT, HOME_LOCAL_AGENT}
    if writes & gate.read_only_agents:
        # "home" is her whole machine, writes and all: it can never be the read-only exception that
        # lets his voice start a job without his button (Codex review 11/09).
        log.warning("home jobs: HOME_READ_ONLY_AGENTS lists %s, which can write; ignored",
                    ", ".join(sorted(writes & gate.read_only_agents)))
        gate.read_only_agents = gate.read_only_agents - writes
    # Order matters: his jobs are loaded first, so the gate can name the job a change is for;
    # then the gate decides; then the official tools run.
    subagents.tools = [*subagents.tools, continue_home_job_tool(
        url=url, token=token, ledger=ledger, owner_person_id=owner_person_id,
        subagents=subagents, members=gate.members, stands=stands)]
    middleware = [home_ledger_middleware(ledger, owner_person_id, gate.members, live_fetch=home_live_fetch(url, token),
                                         stands=stands),
                  home_job_middleware(gate), subagents]
    if files is not None:
        middleware.append(files)
    return HomeJobs(middleware=middleware, overlay=HOME_JOBS_OVERLAY + (HOME_LOCAL_OVERLAY if local else ""), gate=gate, watcher=HandsWatcher(gate))


def home_jobs_for(settings, *, environ=None) -> HomeJobs | None:
    """None unless armed (see the module doc); each refusal says why in the log."""
    if not getattr(settings, "home_jobs", False):
        return None
    environ = os.environ if environ is None else environ
    token = getattr(settings, "home_api_token", None)
    reasons = []
    if not str(getattr(settings, "home_url", "") or "").strip() or token is None:
        reasons.append("HOME_URL and HOME_API_TOKEN are needed")
    if not getattr(settings, "database_url", None) or getattr(settings, "owner_person_id", None) is None:
        reasons.append("a database and an owner are needed")
    found = [k for k in SDK_KEY_ENV if environ.get(k)]
    if found:
        reasons.append(f"{', '.join(found)} is set, and the LangGraph SDK would send it to her home machine")
    if reasons:
        log.warning("home jobs: not armed: %s", "; ".join(reasons))
        return None
    url = str(settings.home_url).strip().rstrip("/")
    from aerys_v2.config import home_job_member_map

    projects = sorted(set(home_job_member_map(settings).values()))
    files = None
    from aerys_v2.tools.send_file import (PostgresFileSends, build_files_sent_tool, build_send_file_tool,
                                          deliver_for, send_file_middleware)

    deliver = deliver_for(settings)
    if deliver is not None:     # #183: he gets the files her home jobs make, in his DM
        owner = str(settings.owner_person_id)
        sends = PostgresFileSends(settings.database_url)    # #187: the record, and the resend guard
        files = send_file_middleware(build_send_file_tool(home_url=url, home_token=token.get_secret_value(),
                                                          owner_person_id=owner, deliver=deliver, ledger=sends,
                                                          discord_bytes=int(getattr(settings, "discord_file_mb", 20.0) * 1024 * 1024)),
                                     owner, sent_tool=build_files_sent_tool(ledger=sends, owner_person_id=owner))
    jobs = build_home_jobs(url=url, token=token.get_secret_value(),
                           ledger=PostgresHomeTaskLedger(settings.database_url),
                           owner_person_id=str(settings.owner_person_id),
                           gate_factory=lambda executors: hands_gate_for(settings, executors=executors),
                           files=files, projects=projects, local=bool(getattr(settings, "home_job_local", False)))
    if jobs is None:
        log.warning("home jobs: not armed: the D10 gate isn't (HANDS_GATES and the approval button are needed)")
        return None
    from aerys_v2 import job_chain
    from aerys_v2.followups import PostgresFollowupStore

    job_chain.keep_in(PostgresFollowupStore(settings.database_url))     # the runaway brake's count outlives a restart
    log.info("home jobs armed | %s, D10 gate on%s", HOME_AGENT, ", files to him" if files is not None else "")
    if projects:
        log.info("home jobs: %d household project(s) armed", len(projects))
    return jobs
