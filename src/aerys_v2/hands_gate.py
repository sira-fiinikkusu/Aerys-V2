"""What waits for his tap: what her voice may start at home (D10) and her first message to anyone
new (D12). Board #176, Stage 4.

The owner's rulings:
  D10 (2026-11-08): "Voice can start anything text can but requires me to approve via discord
      button. Else read only jobs". His text starts any home job. Since 12/14 (#324) so does his
      voice on a strong match: "if her confidence in my identity is high then she doesnt need my
      tap period, otherwise if its middling then she can do read-only". A voice turn the recognizer
      wasn't sure was him waits for his Approve button. Guests and voices that aren't his are refused.
  D17 (2026-11-09), the details: his typed words and his voice on a strong match stop a job
      directly; a voice it wasn't sure of may check on and list his jobs, but stopping one waits
      for his button ("it could be someone else in the house, and a cancel can end a long job"). His own lines that
      carry his id through /ask (the G2 lens, the panel, Sticky, Kael's line) can't show he typed
      it: starting, changing or stopping a job from them waits for his button instead of a no.
      After he declines, the same request isn't put to him again that day (Eastern) unless he
      raises it himself ("keep it adaptive. She can resurface it later if it makes sense to ask
      again"); from the next day she may.
  D12 (2026-11-09): she may message people he's told her about; the first message to each waits
      for his button, which shows exactly who and where ("Sam · Discord: sam_42"), so his tap
      confirms the person too. An address that matches nobody, or more than one person: she asks
      him first, and nothing is sent.

The button is approvals.py. What it guards is a row in v2_gated_actions (db/migrations/023): the
exact job or message, which the watcher here does once, and only after his Approve. She never
does it herself after the tap (asking again only tells her where it stands), so nothing happens
twice, and a declined, expired or withdrawn request is dropped and she's told.

"Read-only" is never her word for it: it's the home agent she picked, and only agents listed in
home_read_only_agents count, which should list one only once the home body enforces read-only
for it. Since 12/24 nothing reads that list: it is kept for the "middling" half of his 12/14 answer
(where that band begins and ends is still his to say); until then such a voice waits for the button.

Fail closed, everywhere: an asker it can't place is refused; a gate that can't write the request,
or read the answer, says no; a request nothing could carry out (no executor wired for it) is
refused, never queued. The job's words and the message are the private part: never logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

from aerys_v2.own_words import AsItIs
from aerys_v2.approvals import DEFAULT_FOR, approvals_for, person_id_for
from aerys_v2.config import HOME_LOCAL
from aerys_v2.state import VOICE_OWNER_ASSUMED_KEY, identity_from_config, is_desk_surface, is_lens_surface, is_voice_turn

log = logging.getLogger(__name__)

# Who is asking. OWNER_TEXT: him, typing, on Discord or Telegram (the doors that resolve the
# account). OWNER_VOICE: his voice on a strong match. VOICE_UNSURE: a voice turn that is his only by
# default (untagged, or the recognizer unsure). OWNER_ASK: his id through /ask without voice (the
# G2 lens, the panel, Sticky, Kael's line): his own infrastructure, but not proof he typed it.
# OTHER: everyone and everything else.
OWNER_TEXT, OWNER_VOICE, VOICE_UNSURE, OWNER_ASK, OTHER = (
    "owner_text", "owner_voice", "voice_unsure", "owner_ask", "other")
MEMBER, MEMBER_VOICE = "member", "member_voice"
#: Whoever this is, it's him raising it himself: never held by an earlier no (D17 Q5).
HIMSELF = (OWNER_TEXT, OWNER_VOICE)
#: #315: the outside sources that come from WHO was speaking, not from anything she read (outside_guard.origin_sources).
SPEAKER_TAINTS = frozenset({"outside speaker", "unsure voice"})
TEXT_PLATFORMS = ("discord", "telegram")

# deepagents' async-subagent tools (AsyncSubAgentMiddleware): the two that set a home job working
# are gated by D10; stopping one is gated by D17 Q3; checking and listing only read his jobs, so
# they're his any way he asks.
START, UPDATE, CANCEL = "start_async_task", "update_async_task", "cancel_async_task"
READS = ("check_async_task", "list_async_tasks")
HOME_TOOLS = (START, UPDATE, *READS, CANCEL)
EASTERN = ZoneInfo("America/New_York")

HOME_JOB, MESSAGE = "home_job", "message"
PLATFORMS = {"discord": "Discord", "telegram": "Telegram", "email": "email"}
OUTCOME_CHARS = 500
TICK_S = 5

REFUSED_HOME = ("Not done: only Chris can start or change work on my home machine, and this didn't "
                "come from him (a guest, a voice that isn't his, or a line that isn't his own).")
CANT_ASK_HOME = "Not started: I can't put a home job to Chris for his OK yet, so from voice it waits until he types it."
CANT_ASK_MESSAGE = "Not sent: I can't put a first message to Chris for his OK yet, so it waits until I can."
GATE_DOWN = "Not done: I couldn't check whether this needs Chris's OK just now, so nothing happened. Try again in a moment."


@dataclass(frozen=True)
class Verdict:
    go: bool
    text: str = ""
    # The approval system itself failed (approvals unreadable, the button couldn't be raised, a lookup
    # down), as opposed to a wait or a no. Telemetry only: the answer is the same refusal either way.
    infra: bool = False
    # G5: on a go, the branch that let it (message(): to_owner, to_owner_carve_out_D58, confirmed_contact),
    # for the turn's record. Telemetry only.
    basis: str = ""
    # On a go: a card that waited for this same thing was withdrawn for it (_direct).
    retired: bool = False


GO = Verdict(True)
#: Said when the direct call that took a waiting card's place then failed. The card isn't put back: its buttons are gone
#: from the DM within seconds, and one he had already tapped would run by itself after he heard that it failed.
CARD_GONE = (" The card that waited for a tap on this same thing was withdrawn when it was asked for directly, so that "
             "one is gone too. If the connection broke, it may have gone through all the same with only the answer lost: "
             "tell him both before anyone asks for it again.")


@dataclass
class GatedAction:
    id: int
    approval_id: int
    action: str
    base_key: str
    attempt: int
    thread_id: str
    args: dict = field(default_factory=dict)
    status: str = "waiting"
    created_at: datetime | None = None
    finished_at: datetime | None = None
    outcome: str | None = None


def asker(identity, thread_id, owner_person_id, members=None) -> str:
    """Who is asking, from what the doors already decided (never re-judged here)."""
    ident = identity if isinstance(identity, dict) else {}
    person = str(ident.get("user_id") or "")
    if person in (members or {}):
        if is_voice_turn(ident, thread_id):
            speaker = ident.get("speaker") or {}
            strong = (speaker.get("id") not in (None, "", "unknown")
                      and not speaker.get("demoted") and not speaker.get("unsure"))
            return MEMBER_VOICE if strong else VOICE_UNSURE
        return MEMBER if str(ident.get("platform") or "").lower() == "discord" else OTHER
    if not owner_person_id or person != str(owner_person_id):
        return OTHER
    if is_voice_turn(ident, thread_id):
        spk = ident.get("speaker")
        sid = str(spk.get("id") or "").strip().lower() if isinstance(spk, dict) else ""
        strong = (bool(sid) and sid != "unknown" and not spk.get("demoted")
                  and not ident.get(VOICE_OWNER_ASSUMED_KEY) and not spk.get("unsure")
                  and spk.get("band") != "unsure")
        return OWNER_VOICE if strong else VOICE_UNSURE
    if str(ident.get("platform") or "").strip().lower() in TEXT_PLATFORMS:
        return OWNER_TEXT
    if is_desk_surface(ident):
        # The owner, 2026-11-29, on a card raised for a job he typed for in her window on his own desktop:
        # "stuff from this lane shouldnt require me to approve on discord". The desk door has a key of its
        # own, only that door can set this surface, and it is his words typed at his desk: his own typing,
        # as his Discord DM is.
        return OWNER_TEXT
    return OWNER_ASK        # his id, no voice, no Discord/Telegram account: an /ask caller (D17 Q4)


def _line(identity, thread_id) -> str:
    """Which of his own lines an /ask turn came on, in his words, for his button."""
    if str(thread_id or "").startswith("kael:"):
        return "Kael's line"
    if is_lens_surface(identity if isinstance(identity, dict) else None):
        return "the G2 lens"
    if is_desk_surface(identity if isinstance(identity, dict) else None):
        return "your desk"
    return "the panel or Sticky"


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:32]


#: Where he asked, kept on a home job's row (12/24): the watcher starts it later, and "I'm done" goes back there.
ASKED_ON = "_asked_on"
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
_EDGES = " \t\n.,!?;:'\"\u2026"
#: A twin finished this recently is still "in hand": its job was just dispatched and is running at
#: home, so the same words typed now would start it twice (Codex recheck, 11/09).
RECENT_TWIN = timedelta(minutes=10)


def _norm(value, loose=False):
    """The same words however they're dressed: spacing, curly quotes and the punctuation at either end
    don't make a new request (Codex, 11/09: a trailing '.' escaped his no). Case counts (two paths
    that differ only in case are different work) unless `loose`, which his-no uses."""
    if isinstance(value, str):
        text = " ".join(value.translate(_QUOTES).split()).strip(_EDGES)
        return text.casefold() if loose else text
    if isinstance(value, dict):
        return {k: _norm(v, loose) for k, v in value.items()}
    if isinstance(value, list):
        return [_norm(v, loose) for v in value]
    return value


def _request(args, loose=False) -> dict:
    """What was asked, without the gate's own wording ('what'), normalized: two asks for the same
    thing match, from any thread, however they're punctuated (and, `loose`, however they're cased)."""
    return {k: _norm(v, loose) for k, v in dict(args or {}).items() if k not in ("what", "_start_candidates", ASKED_ON)}


def _tasks(state) -> dict:
    tasks = state.get("async_tasks") if isinstance(state, dict) else getattr(state, "async_tasks", None)
    return tasks if isinstance(tasks, dict) else {}


# --- what waits (v2_gated_actions) --------------------------------------------------------


class MemoryGatedActionStore:
    """In-process store (tests, dev boxes). Same semantics as the Postgres one."""

    def __init__(self):
        self.rows: dict[int, GatedAction] = {}
        self._next = 1

    def recent_messages(self, limit):
        return sorted((r for r in self.rows.values() if r.action == MESSAGE),
                      key=lambda r: (r.created_at, r.id), reverse=True)[:limit]

    def attempts(self, base_key):
        return sorted((r for r in self.rows.values() if r.base_key == base_key), key=lambda r: r.attempt)

    def same_request(self, action, args, loose=False):
        """Every row asking for this (the same action and args, from any thread), oldest first."""
        want = _request(args, loose)
        return sorted((r for r in self.rows.values() if r.action == action and _request(r.args, loose) == want),
                      key=lambda r: r.id)

    def add(self, approval_id, action, base_key, attempt, thread_id, args, now):
        for r in self.rows.values():
            if (r.base_key, r.attempt) == (base_key, attempt) or r.approval_id == approval_id:
                return r
        r = GatedAction(self._next, approval_id, action, base_key, attempt, thread_id, dict(args), created_at=now)
        self.rows[r.id] = r
        self._next += 1
        return r

    def waiting(self):
        return sorted((r for r in self.rows.values() if r.status == "waiting"), key=lambda r: r.id)

    def claim(self, action_id):
        r = self.rows.get(action_id)
        if r is None or r.status != "waiting":
            return False
        r.status = "running"
        return True

    def finish(self, action_id, status, outcome, now):
        r = self.rows.get(action_id)
        if r is None or r.status != "running":
            return False
        r.status, r.outcome, r.finished_at = status, outcome, now
        return True

    def running(self):
        return sorted((r for r in self.rows.values() if r.status == "running"), key=lambda r: r.id)

    def interrupt(self, action_id, outcome, now, decided_before):
        """A row cut off mid-run becomes 'failed', only while it's still running. This store holds no
        approvals, so the decision age is the caller's check (HandsWatcher reads it just before)."""
        r = self.rows.get(action_id)
        if r is None or r.status != "running":
            return False
        r.status, r.outcome, r.finished_at = "failed", outcome, now
        return True

    def drop(self, action_id, outcome, now):
        r = self.rows.get(action_id)
        if r is None or r.status != "waiting":
            return False
        r.status, r.outcome, r.finished_at = "dropped", outcome, now
        return True

    def failed_since(self, since):
        """Approved actions that didn't go through, finished since `since` (his notice is owed for each)."""
        return sorted((r for r in self.rows.values() if r.status == "failed" and r.finished_at
                       and r.finished_at >= since), key=lambda r: r.id)


class PostgresGatedActionStore:
    """v2_gated_actions (db/migrations/023). Fresh short connections per call."""

    COLUMNS = "id, approval_id, action, base_key, attempt, thread_id, args, status, created_at, finished_at, outcome"

    def __init__(self, database_url: str):
        self.database_url = database_url

    def _connect(self):
        import psycopg

        return psycopg.connect(self.database_url, connect_timeout=5, options="-c statement_timeout=5000")

    @staticmethod
    def _row(r) -> GatedAction:
        return GatedAction(*r)

    def _one(self, sql, args):
        with self._connect() as conn:
            return conn.execute(sql, args).fetchone()

    def _all(self, sql, args):
        with self._connect() as conn:
            return [self._row(r) for r in conn.execute(sql, args).fetchall()]

    def recent_messages(self, limit):
        return self._all(f"SELECT {self.COLUMNS} FROM v2_gated_actions WHERE action = %s "
                         "ORDER BY created_at DESC, id DESC LIMIT %s", (MESSAGE, limit))

    def attempts(self, base_key):
        return self._all(f"SELECT {self.COLUMNS} FROM v2_gated_actions WHERE base_key = %s ORDER BY attempt",
                         (base_key,))

    def same_request(self, action, args, loose=False):
        """Candidates by action and tool, matched in Python: the match is normalized (_request), which
        a JSONB equality can't do."""
        want = _request(args, loose)
        rows = self._all(f"SELECT {self.COLUMNS} FROM v2_gated_actions WHERE action = %s "
                         "AND (args ->> 'tool') IS NOT DISTINCT FROM %s ORDER BY id",
                         (action, (args or {}).get("tool")))
        return [r for r in rows if _request(r.args, loose) == want]

    def add(self, approval_id, action, base_key, attempt, thread_id, args, now):
        from psycopg.types.json import Jsonb

        with self._connect() as conn:
            row = conn.execute(
                "INSERT INTO v2_gated_actions (approval_id, action, base_key, attempt, thread_id, args, created_at) "
                f"VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING {self.COLUMNS}",
                (approval_id, action, base_key, attempt, thread_id, Jsonb(dict(args)), now)).fetchone()
            if row is None:
                row = conn.execute(f"SELECT {self.COLUMNS} FROM v2_gated_actions WHERE base_key = %s AND attempt = %s",
                                   (base_key, attempt)).fetchone()
        if row is None:
            raise RuntimeError("the gated action was neither written nor found")
        return self._row(row)

    def waiting(self):
        return self._all(f"SELECT {self.COLUMNS} FROM v2_gated_actions WHERE status = 'waiting' ORDER BY id", ())

    def claim(self, action_id):
        """Before it's done: one watcher does it, once (a claim left by a crash is never redone)."""
        return self._one("UPDATE v2_gated_actions SET status = 'running' WHERE id = %s AND status = 'waiting' "
                         "RETURNING id", (action_id,)) is not None

    def finish(self, action_id, status, outcome, now):
        return self._one("UPDATE v2_gated_actions SET status = %s, outcome = %s, finished_at = %s "
                         "WHERE id = %s AND status = 'running' RETURNING id",
                         (status, outcome, now, action_id)) is not None

    def running(self):
        return self._all(f"SELECT {self.COLUMNS} FROM v2_gated_actions WHERE status = 'running' ORDER BY id", ())

    def interrupt(self, action_id, outcome, now, decided_before):
        """G1: one statement, so of several watchers only one marks it, and never a row that finished (or
        was marked) since it was read, nor one whose approval is younger than `decided_before`. The table
        has no claim time (migration 023); his tap's time (v2_approvals.decided_at) is the age here, and
        the watcher also requires having seen it running that long itself (a claim after a long outage)."""
        return self._one("UPDATE v2_gated_actions SET status = 'failed', outcome = %s, finished_at = %s "
                         "WHERE id = %s AND status = 'running' AND approval_id IN "
                         "(SELECT id FROM v2_approvals WHERE decided_at < %s) RETURNING id",
                         (outcome, now, action_id, decided_before)) is not None

    def drop(self, action_id, outcome, now):
        return self._one("UPDATE v2_gated_actions SET status = 'dropped', outcome = %s, finished_at = %s "
                         "WHERE id = %s AND status = 'waiting' RETURNING id", (outcome, now, action_id)) is not None

    def failed_since(self, since):
        return self._all(f"SELECT {self.COLUMNS} FROM v2_gated_actions WHERE status = 'failed' AND finished_at >= %s "
                         "ORDER BY id", (since,))


# --- the gate ------------------------------------------------------------------------------


class HandsGate:
    """home_job() for D10, message() for D12: GO, or the words she gets instead (and, when it's
    his to approve, the button already asked)."""

    def __init__(self, approvals, store, *, owner_person_id, people=None,
                 executors: dict[str, Callable[[GatedAction], tuple[bool, str]]] | None = None,
                 read_only_agents=(), clock: Callable[[], datetime] | None = None,
                 ask_for: timedelta = DEFAULT_FOR, members=None, discord_id=None, lean_send_devices=()):
        self.approvals, self.store, self.owner = approvals, store, owner_person_id
        self.lean_send_devices = frozenset(str(d).strip() for d in lean_send_devices if str(d).strip())
        self.members = dict(members or {})
        self.discord_id = discord_id or (lambda person: None)
        self.people = people
        self.executors = dict(executors or {})
        self.read_only_agents = frozenset(a.strip() for a in read_only_agents if str(a).strip())
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.ask_for = ask_for

    # D10 ---------------------------------------------------------------------------------

    def home_job(self, identity, thread_id, name: str, args: dict, state=None, *, tainted=()) -> Verdict:
        who = asker(identity, thread_id, self.owner, self.members)
        if who == OTHER or name not in HOME_TOOLS:
            return Verdict(False, REFUSED_HOME)
        person = str((identity or {}).get("user_id") or "")
        member = person in self.members
        args = {k: v for k, v in args.items() if not k.startswith("_")}
        approvers = None
        if member:
            if name == START:
                if args.get("subagent_type") != self.members[person]:
                    return Verdict(False, "Not started: use your own home project.")
            elif name == "list_async_tasks":
                # Her own list (slice 3): the ledger hands her turns her jobs only; anything else in
                # sight means it didn't, so nothing is listed.
                if any(not isinstance(t, dict) or t.get("owner") != person for t in _tasks(state).values()):
                    return Verdict(False, "Not done: only your own identified home jobs are accessible.")
            else:
                task = _tasks(state).get(args.get("task_id"))
                if not isinstance(task, dict) or task.get("owner") != person:
                    return Verdict(False, "Not done: only your own identified home jobs are accessible.")
            if name in READS:
                return GO
            args["_job_owner"] = person
            if (who == MEMBER and (not tainted or name == CANCEL)) or (who == MEMBER_VOICE and name == CANCEL):
                return self._direct(name, args)
            recipients = [person]
        else:
            recipients = []
            if name == START and who != VOICE_UNSURE and args.get("subagent_type") in set(self.members.values()):
                # A household member's project is hers (D19 slice 4); an unsure voice's project is
                # whoever taps first, set by the watcher.
                return Verdict(False, "Not started: that's a household member's own project. "
                                      "Chris's jobs go to home.")
            if (name in (START, UPDATE) and isinstance(identity, dict) and identity.get("home_job_return")
                    and str(thread_id or "").startswith("home-return:")):
                # A follow-up the job-return gate already let through on this turn and the ledger now has
                # in hand (job_chain.py): this gate is the second one that call meets, and asking here
                # would raise the card the first one spared. Only a job-return turn can hold such a pass
                # (its identity is made by code, wakeups.return_identity, never taken from a caller), and
                # it is honoured only after the fence above: a household member's project stays hers.
                from aerys_v2 import job_chain

                if job_chain.granted(thread_id, name, args):
                    return GO
                # Anything else of a job-return turn's is decided at its first gate and never reaches this
                # one, except in one race: the turn's time ran out between the two. Nothing runs from it,
                # and no card is raised for a turn he has already been told about.
                from aerys_v2.wakeups import TIME_UP_ANY

                return Verdict(False, TIME_UP_ANY)
        if who == VOICE_UNSURE and name == START and self.members:
            recipients = [self.owner, *self.members]
        if tainted:
            recipients = []  # outside text always needs the owner, never a member tap
        if recipients:
            candidates = {}
            # His tap starts what was asked for: a job for the local model stays on it (#335), never moved to his plan.
            own = HOME_LOCAL if args.get("subagent_type") == HOME_LOCAL else "home"
            for recipient in recipients:
                address = self.discord_id(recipient)
                if address is None or str(address) in candidates:
                    return Verdict(False, "Not done: approval recipients are unavailable or ambiguous.")
                candidates[str(address)] = {"person": recipient,
                    "project": self.members.get(recipient, own)}
            approvers = list(candidates)
            if name == START:
                args["_start_candidates"] = candidates
        if name in READS:
            return GO
        # Chris 12/14 (#324 answer 20): "if her confidence in my identity is high then she doesnt need my tap period".
        # His voice on a strong match (asker: OWNER_VOICE) starts, changes and stops jobs as his typed words do (12/24).
        if who in HIMSELF and (not tainted or name == CANCEL):
            return self._direct(name, args)
        agent = self._agent(name, args, state)
        if tainted:
            how, heard = "asked after reading outside text", ""
        elif who == OWNER_ASK:
            line = _line(identity, thread_id)
            how, heard = f"asked on {line}", f"Asked on {line}, which can't show it was him typing"
        else:
            how, heard = "asked by voice", "Asked by a voice I wasn't sure was his"
        if name == START:
            words = str(args.get("description") or "").strip()
            where = " on the local model" if args.get("subagent_type") == HOME_LOCAL else ""
            summary = f"Start a home job{where}, {how}: {words}"
            what = f"the home job you {how.replace('asked', 'asked for')}"
        elif name == UPDATE:
            words = str(args.get("message") or "").strip()
            summary = f"Change a running home job ({agent or 'unknown job'}), {how}: {words}"
            what = f"the change to the home job you {how.replace('asked', 'asked for')}"
        else:
            task = str(args.get("task_id") or "").strip()
            words = f"Stop task {task or 'unknown'}."
            summary = f"Stop a running home job ({agent or 'unknown job'}), {how}"
            what = f"stopping the home job, {how}"
        if member:
            heard = "Asked by a member voice; approval is required"
        if tainted:
            from aerys_v2.outside_guard import notice
            heard = notice(tainted)
        detail = f"{heard}. Home agent: {agent or 'unknown'}.\n\n{words}"
        if approvers is not None and name == START:
            detail += "\nApproving starts this job in your own home project."
        base_key = f"home:{_key(str(thread_id or ''), name, args)}"
        from aerys_v2.home_jobs import asked_from

        asked = asked_from(identity, thread_id)
        verdict = self._ask(HOME_JOB, base_key, str(thread_id or ""),
                         {"tool": name, **args, "what": what, **({ASKED_ON: asked} if asked else {})},
                         kind="home job", summary=summary, detail=detail, what=what, approvers=approvers)
        if approvers is not None and verdict.text.startswith(("Waiting for", "Still waiting")):
            return Verdict(False, "Waiting for approval on Discord. Nothing has been done; "
                           "the first approval decides whose home project runs the job.")
        return verdict

    def _direct(self, name: str, args: dict) -> Verdict:
        """He asked directly for something that may already be queued for his tap (Codex, 11/09: an
        approved voice start and the same job typed before the watcher ticked both ran). One of
        them runs, never both: a queued twin still waiting is retired atomically (its button
        withdrawn) and this request is the one execution (retired BEFORE it starts, or a tap in between
        would run both; if it then doesn't start, home_job_middleware says the card is gone); a twin the
        watcher already took is in hand, and this one is refused. Unreadable: refused, never run blind."""
        try:
            wanted = {"tool": name, **dict(args or {})}
            twins = self.store.same_request(HOME_JOB, wanted)
            # The same job, waiting for the other engine (#335: at home on his plan, or on the local model): his words now
            # say where, so that card goes too. One already running there is left alone: he may want it here instead.
            other = {"home": HOME_LOCAL, HOME_LOCAL: "home"}.get(wanted.get("subagent_type")) if name == START else None
            if other:
                twins += [r for r in self.store.same_request(HOME_JOB, {**wanted, "subagent_type": other}) if r.status == "waiting"]
        except Exception:
            log.warning("hands gate: couldn't check what's queued for %s; refused", name, exc_info=True)
            return Verdict(False, GATE_DOWN, infra=True)
        now, gone = self.clock(), False
        for row in twins:
            if row.status == "running" or (row.status == "done" and row.finished_at is not None
                                           and now - row.finished_at < RECENT_TWIN):
                return Verdict(False, f"That's already being done ({row.args.get('what') or 'the job he approved'}); "
                                      "it isn't done twice. Check on it instead.")
            if row.status != "waiting":
                continue
            try:
                retired = self.store.drop(row.id, "asked for directly; done that way", now)
            except Exception:
                log.warning("hands gate: couldn't retire queued action %s; refused", row.id, exc_info=True)
                return Verdict(False, GATE_DOWN + (CARD_GONE if gone else ""), infra=True)
            if not retired and other and row.args.get("subagent_type") == other:
                continue                                   # running there by now, or declined: he asked for this one
            if not retired:                                # the watcher took it between the read and now
                return Verdict(False, f"That's already being done ({row.args.get('what') or 'the job he approved'}); "
                                      "it isn't done twice.")
            gone = True
            self.approvals.withdraw(row.approval_id)        # pending: a later tap does nothing
            log.info("hands gate: %s asked for directly; queued action %s retired", name, row.id)
        return Verdict(True, retired=True) if gone else GO

    @staticmethod
    def _agent(name, args, state) -> str:
        if name == START:
            return str(args.get("subagent_type") or "").strip()
        task = _tasks(state).get(str(args.get("task_id") or "").strip()) or {}
        return str(task.get("agent_name") or "").strip() if isinstance(task, dict) else ""

    # D12 ---------------------------------------------------------------------------------

    def message(self, thread_id, platform: str, to: str, text: str, identity=None, *, tainted=(), resolved=None) -> Verdict:
        """Before she messages anyone: GO for him and for anyone he's already confirmed at this
        exact address; otherwise his button (one match) or a question for him (none, or several)."""
        platform = str(platform or "").strip().lower()
        to = str(to or "").strip().lstrip("@")
        if platform not in PLATFORMS or not to:
            return Verdict(False, "Not sent: I need a platform (Discord, Telegram or email) and who it's for. Ask Chris.")
        if self.people is None:
            return Verdict(False, "Not sent: I can't check who that is right now, so nothing went. Ask Chris.", infra=True)
        try:
            found = self.people(platform, to) if resolved is None else resolved
        except Exception:
            log.warning("hands gate: the people lookup failed; nothing sent", exc_info=True)
            return Verdict(False, "Not sent: I can't check who that is right now, so nothing went. Ask Chris.", infra=True)
        # One destination is one person at one address; anything more is his to pick.
        found = [p for p in found or [] if str(p.get("person_id") or "")]
        destinations: dict[tuple[str, str], dict] = {}
        for p in found:
            destinations.setdefault((str(p["person_id"]), str(p.get("address") or "").strip().lower()), p)
        label = PLATFORMS[platform]
        if not destinations:
            return Verdict(False, f"Not sent: I don't know who {label} {to} is. Ask Chris who it is before "
                                  "sending anything.")
        if len(destinations) > 1:
            names = ", ".join(f"{p.get('name') or 'someone'} ({label}: {p.get('handle') or p.get('address')})"
                              for p in destinations.values())
            return Verdict(False, f"Not sent: {to} could be more than one person or address ({names}). Ask "
                                  "Chris which one he means.")
        (p,) = destinations.values()
        pid = str(p["person_id"])
        # D58 (11/15 20:22): to him, outside text changes nothing; his button would only show him these
        # same words ("so it protects nothing"). Discord, the one platform the message tool sends on.
        if pid == str(self.owner) and (not tainted or platform == "discord"):
            return Verdict(True, basis="to_owner_carve_out_D58" if tainted else "to_owner")
        address = str(p.get("address") or "").strip()
        if not address:
            return Verdict(False, f"Not sent: I don't have a {label} address for {p.get('name') or to}. Ask Chris.")
        name, handle = str(p.get("name") or "someone"), str(p.get("handle") or address)
        base_key = f"contact:{pid}:{platform}:{address.lower()}"
        # Who and where ride in the detail, which is always shown whole (the summary may be cut).
        to_line = f"To: {name} · {label}: {handle}" + (f" ({address})" if address != handle else "")
        try:
            rows = self.store.attempts(base_key)
            approved = [r for r in rows if self.approvals.status(r.approval_id) == "approved"]
        except Exception:
            log.warning("hands gate: couldn't read the contact's confirmations; nothing sent", exc_info=True)
            return Verdict(False, GATE_DOWN, infra=True)
        # #315 (owner 12/11 00:33): on the office speaker, his voice on the unsure band that clearly leans him is
        # not outside text for a message to someone he has ALREADY confirmed. Only the speaker taint is lifted:
        # anything she read (a page, an email, a relay) still holds the message, and a first message still waits.
        lean = bool(approved) and self._office_lean(identity, thread_id, tainted)
        if lean:
            tainted = ()
        if tainted:
            from aerys_v2.outside_guard import notice
            what = f"your message to {name} after reading outside text"
            return self._ask(MESSAGE, f"outside:{base_key}:{_key(text)}", str(thread_id or ""),
                             {"platform": platform, "address": address, "person_id": pid,
                              "name": name, "handle": handle, "text": str(text or ""), "what": what},
                             kind="message", summary=f"Message to {name} · {label}: {handle}",
                             detail=f"{notice(tainted)}\n{to_line}\n\n{text}", what=what)
        if approved:
            # Confirmed. The approved first message itself is the watcher's to send, before and
            # after it goes: her asking again never sends it a second time.
            if any(r.status in ("waiting", "running") for r in approved):
                return Verdict(False, f"Chris approved {approved[-1].args.get('what')}; it's being done now. "
                                      "Don't send it again.")
            if any(r.status == "done" and r.args.get("text") == str(text or "") for r in approved):
                return Verdict(False, "That exact message already went when Chris approved it; it isn't sent twice.")
            if any(r.status == "failed" and r.args.get("text") == str(text or "") for r in approved):
                # It may have gone before it failed: sending the same words again is his call.
                what = f"the resend of your message to {name} ({label}: {handle})"
                return self._ask(MESSAGE, base_key, str(thread_id or ""),
                                 {"platform": platform, "address": address, "person_id": pid, "name": name,
                                  "handle": handle, "text": str(text or ""), "what": what},
                                 himself=asker(identity, thread_id, self.owner) in HIMSELF,
                                 kind="message again",
                                 summary=f"Send again to {name} · {label}: {handle} (the last try may have gone through)",
                                 detail=f"{to_line}\nThe last try may have gone through; this sends the same "
                                        f"words again.\n\nWhat she'd send again:\n{text}", what=what)
            return Verdict(True, basis="confirmed_contact_office_lean" if lean else "confirmed_contact")
        what = f"your first message to {name} ({label}: {handle})"
        return self._ask(MESSAGE, base_key, str(thread_id or ""),
                         {"platform": platform, "address": address, "person_id": str(pid), "name": name,
                          "handle": handle, "text": str(text or ""), "what": what},
                         himself=asker(identity, thread_id, self.owner) in HIMSELF,
                         kind="first message", summary=f"First message to {name} · {label}: {handle}",
                         detail=f"{to_line}\n\nWhat she'd send:\n{text}", what=what)

    def _office_lean(self, identity, thread_id, tainted) -> bool:
        """#315: True when the ONLY outside sources are the speaker's own uncertainty, on a device he named, and
        the door marked the clip as his by default AND clearly leaning him. Never for a household or other voice."""
        from aerys_v2.state import SPEAKER_LEANS_OWNER, VOICE_OWNER_ASSUMED_KEY

        if not self.lean_send_devices or not tainted:
            return False
        if not set(tainted) <= SPEAKER_TAINTS:
            return False
        ident = identity if isinstance(identity, dict) else {}
        if str(ident.get("device_id") or "").strip() not in self.lean_send_devices:
            return False
        if asker(ident, thread_id, self.owner, self.members) != VOICE_UNSURE:
            return False
        if str(ident.get("user_id") or "") != str(self.owner):
            return False
        speaker = ident.get("speaker") if isinstance(ident.get("speaker"), dict) else {}
        return bool(ident.get(VOICE_OWNER_ASSUMED_KEY) and speaker.get(SPEAKER_LEANS_OWNER)
                    and not speaker.get("demoted") and not speaker.get("household"))

    # the button --------------------------------------------------------------------------

    def _no_today(self, rows, args) -> str | None:
        """When his latest answer to this same request (the same words, from any thread) was a no
        today (Eastern):
        the time he said it, e.g. "10:42 AM"; else None. Ran out or withdrawn isn't a no. Raises
        when an answer can't be read, so the caller fails closed."""
        same = [r for r in rows if _request(r.args, loose=True) == _request(args, loose=True)]
        for r in reversed(same):
            state = self.approvals.status(r.approval_id)
            if state == "unknown":
                raise RuntimeError("an earlier answer can't be read")
            if state not in ("approved", "declined"):
                continue                                   # unanswered, ran out, or withdrawn: not his word
            if state == "approved":
                return None
            decided = self.approvals.store.get(r.approval_id).decided_at
            today = self.clock().astimezone(EASTERN).date()
            if decided is None or decided.astimezone(EASTERN).date() != today:
                return None
            return decided.astimezone(EASTERN).strftime("%-I:%M %p")
        return None

    def _ask(self, action, base_key, thread_id, args, *, kind, summary, detail, what, himself=False, approvers=None,
             ask_for: timedelta | None = None) -> Verdict:
        if action not in self.executors:
            return Verdict(False, CANT_ASK_HOME if action == HOME_JOB else CANT_ASK_MESSAGE)
        try:
            rows = self.store.attempts(base_key)
            last = rows[-1] if rows else None
            if last is not None:
                state = self.approvals.status(last.approval_id)
                if state == "unknown":
                    return Verdict(False, GATE_DOWN, infra=True)
                if last.status == "waiting" and state == "pending":
                    return Verdict(False, f"Still waiting: Chris hasn't answered the button for {last.args.get('what') or what} "
                                          "yet. Nothing has been done; it goes the moment he taps Approve.")
                if last.status in ("waiting", "running") and state == "approved":
                    return Verdict(False, f"Chris approved {last.args.get('what') or what}; it's being done now. "
                                          "Don't ask again.")
                # 12/24: only while it's fresh, as for his typed words (_direct). It had no end, so a daily job he
                # OK'd once was refused for good. Later the same ask is a new one: a fresh button.
                if (last.status == "done" and action in (HOME_JOB, "outside_action") and last.finished_at is not None
                        and self.clock() - last.finished_at < RECENT_TWIN):
                    return Verdict(False, f"Chris approved that a few minutes ago and it was done ({last.outcome or 'started'}). "
                                          "It isn't done twice in a row; if he wants it again, ask in ten minutes.")
            # The same request from another thread (D17 Q5's "same request"): one live button for it,
            # wherever it was asked, so two approvals can't do it twice (Gemini recheck).
            same = self.store.same_request(action, args)
            for r in same:
                if r.base_key == base_key or r.status not in ("waiting", "running"):
                    continue
                state = self.approvals.status(r.approval_id)
                if state == "unknown":
                    return Verdict(False, GATE_DOWN, infra=True)
                if r.status == "waiting" and state == "pending":
                    return Verdict(False, f"Still waiting: Chris hasn't answered the button for {r.args.get('what') or what} "
                                          "yet (asked from another conversation). Nothing has been done; it goes the "
                                          "moment he taps Approve.")
                if state == "approved":
                    return Verdict(False, f"Chris approved {r.args.get('what') or what}; it's being done now. "
                                          "Don't ask again.")
            if not himself:
                said_no = self._no_today(self.store.same_request(action, args, loose=True), args)
                if said_no is not None:
                    return Verdict(False, f"Chris said no to {what} at {said_no}; I'll leave it for today unless he "
                                          "brings it up himself.")
            attempt = last.attempt + 1 if last is not None else 1
            # The button is keyed by exactly what it shows: two turns asking different things at
            # once get two buttons, and only the one whose row is recorded stays.
            approval_id = self.approvals.request(kind, summary, detail, expires_in=ask_for or self.ask_for,
                                                 key=f"{base_key}:{attempt}:{_key(args)}",
                                                 **({"approvers": approvers} if approvers is not None else {}))
            try:
                row = self.store.add(approval_id, action, base_key, attempt, thread_id, args, self.clock())
            except Exception:
                self.approvals.withdraw(approval_id)    # a button with nothing behind it would be a lie
                raise
            if row.approval_id != approval_id:          # another turn's request got there first
                self.approvals.withdraw(approval_id)
                return Verdict(False, f"Still waiting: Chris hasn't answered the button for {row.args.get('what') or what} "
                                      "yet. Nothing has been done; ask again after he answers.")
        except Exception:
            log.warning("hands gate: couldn't put %s to him; nothing done", action, exc_info=True)
            return Verdict(False, "Not done: I couldn't put this to Chris for his OK just now, so nothing happened.",
                           infra=True)
        log.info("hands gate: %s waits for his button (approval %s)", action, approval_id)
        return Verdict(False, f"Waiting for Chris: I've asked him on Discord (a button, and a notification on his "
                              f"phone) to OK {what}. Nothing has been done; it goes only when he taps Approve. "
                              "Tell him it's waiting on his tap.")


# --- the watcher: does what he approved, once ---------------------------------------------


def partly_or_maybe(outcome: str) -> bool:
    """A send that partly went, or may have (send_message's own words): neither "it failed" nor "it's done" (12/24)."""
    return str(outcome or "").startswith(("Not all sent:", "MAY HAVE GONE:"))


def _note_for(row: GatedAction, status: str, outcome: str = "") -> str:
    what = row.args.get("what") or ("the home job" if row.action == HOME_JOB else "the message")
    if status == "done":
        if row.action == MESSAGE:
            return (f"Chris tapped Approve, and {what} was sent. Later messages to "
                    f"{row.args.get('name') or 'them'} at that address go without asking unless the turn reads outside text.")
        if row.action == "outside_action":
            return f"The owner tapped Approve for {what}. {outcome}".strip()
        return f"Chris tapped Approve, and {what} has started. {outcome}".strip()
    if status == "failed" and partly_or_maybe(outcome):
        return f"Chris approved {what}. {outcome}. Tell him exactly that: not that it failed, and not that it's done."
    if status == "failed":
        return (f"Chris approved {what}, but it didn't go through ({outcome}). It may not have happened; "
                "tell him, and don't say it's done.")
    said = {"declined": "Chris declined", "expired": "Chris didn't answer in time about",
            "withdrawn": "Withdrawn:"}.get(status, "Not approved:")
    return f"{said} {what}, so it wasn't done."


#: how far back a failure after his Approve is still re-offered to the desk (a restart, a desk outage). Codex
#: 11/19: two days could lose one to a longer outage; two weeks outlasts any outage the brain survives. The
#: desk keeps one row per key, so re-offers cost a lookup, never a second message.
FAILED_NOTICE_FOR = timedelta(days=14)

#: G1 (the Nod comparison, 11/24): an approved action claimed ('running') and never finished, because the
#: watcher died mid-run or couldn't record the outcome, used to stay 'running' forever: she was told "it's
#: being done now" and every later message to that contact was held. Once his tap is this old AND a watcher
#: has itself seen the row running this long, it's marked failed and he's told; the action is never run
#: again (it may have gone). Every executor is a few network calls with their own timeouts (seconds, at most
#: minutes), so half an hour is far past any real run.
STUCK_AFTER = timedelta(minutes=30)
INTERRUPTED = "interrupted; may have run (never redone)"


#: The outcomes that say for certain that nothing happened (home_jobs._plain_failure).
SURELY_NOT = re.compile(r"the home machine didn't take the (?:change|job|cancel)\b(?!.*\bmay\b)", re.I | re.S)


def _as_hers(what: str) -> str:
    """WHAT as she says it to him: it is written to her ("your first message to Jo", "the job you asked for on Kael's line"). The
    address in brackets stays as it is."""
    words, bracket, rest = str(what).partition(" (")
    words = words.replace("you asked for by voice", "asked for by voice")       # a voice nobody was sure of, not her
    return re.sub(r"\byour\b", "my", re.sub(r"\byou\b", "I", words)) + bracket + rest


class HandsWatcher:
    """tick(): every waiting action whose button was answered is done (approved, once) or dropped
    (declined, expired, withdrawn); she's told either way. Pending or unreadable: it waits.
    An executor returns (True, what happened) when it went and (False, why) when it didn't;
    anything else, a refusal string included, counts as not done."""

    def __init__(self, gate: HandsGate, *, note: Callable[[str, str], None] | None = None, tick_s: float = TICK_S,
                 owner_notice: Callable[[str, str], None] | None = None):
        self.gate, self.note, self.tick_s = gate, note, tick_s
        # 11/19 (a side agent, fair; the 14:50 home-skill edit): a failure after his Approve was only noted in
        # her thread, so he heard nothing unless she spoke again. owner_notice(key, text) puts it in front of
        # HIM too (the brain wires it to the reach desk as owed, quiet text). None = her thread only.
        self.owner_notice = owner_notice
        self._owner_told: set = set()     # this process already handed these failures to the desk
        # G1: when this watcher first saw each running row (a fresh claim after a long outage has an old tap,
        # so the tap's age alone can't say it was cut off), and the outcomes it couldn't record (retried).
        self._running_since: dict[int, datetime] = {}
        self._unrecorded: dict[int, tuple[str, str]] = {}
        self._stop = threading.Event()

    def _tell(self, row: GatedAction, text: str) -> None:
        if self.note is None or not row.thread_id:
            return
        try:
            self.note(row.thread_id, text)
        except Exception:
            log.warning("hands watcher: couldn't note action %s's outcome in her thread", row.id, exc_info=True)

    def _tell_owner(self, row: GatedAction, outcome: str) -> None:
        """Hand his failure notice to the desk. owner_notice must be idempotent by key (the brain's is the
        desk store's add_new: one row per key, ever) and must never deliver itself (Codex 11/19: delivering
        here would wait on the desk's lock and stall every approval behind it)."""
        if self.owner_notice is None or row.id in self._owner_told:
            return
        what = _as_hers(row.args.get("what") or ("the home job" if row.action == HOME_JOB else "the message"))
        try:
            whose = str(row.args.get("_job_owner") or "")          # a household member's job: their tap, or his
            said = f"{what[:1].upper()}{what[1:]} was approved" if whose and whose != str(self.gate.owner) else f"You approved {what}"
            line = (f"{said}. {outcome}." if partly_or_maybe(outcome) else
                    f"{said}, but it didn't go through ({outcome or 'no clear result'}). It may not have happened.")
            # In her own words only what surely didn't happen: her home machine's own no. "It didn't go out, shall I try again?" said of
            # anything else (a message, an error's bare name, what only his "keep going" does) could make it happen twice.
            sure = row.action == HOME_JOB and SURELY_NOT.match(outcome or "")
            told = self.owner_notice(f"approved-failed:{row.id}", line if sure else AsItIs(line))
            if told is not False:              # False: not on the desk yet (her words are being found); the next pass asks again
                self._owner_told.add(row.id)
        except Exception:
            log.warning("hands watcher: couldn't hand the owner's failure notice for action %s to the desk; "
                        "retried next pass", row.id, exc_info=True)

    def _drain_failures(self, now) -> None:
        """Codex 11/19: a restart between finish() and the notice, or a desk hiccup, must not lose it. Every
        pass re-offers each recent failure; the desk keeps one row per key, so he's told once."""
        if self.owner_notice is None:
            return
        try:
            recent = self.gate.store.failed_since(now - FAILED_NOTICE_FOR)
        except Exception:
            log.warning("hands watcher: couldn't read recent failures for his notices", exc_info=True)
            return
        for row in recent:
            self._tell_owner(row, row.outcome or "")

    def _sweep_running(self, now) -> int:
        """G1: settle approved actions left 'running'. One this watcher ran but couldn't record is recorded
        with what really happened; one cut off mid-run (a crash, a restart) becomes failed, INTERRUPTED,
        once his tap is STUCK_AFTER old and this watcher has seen it running that long; the store's
        compare-and-set means one watcher of several marks it. Never runs the action. Returns how many
        it marked failed."""
        g = self.gate
        try:
            running = g.store.running()
        except Exception:
            log.warning("hands watcher: couldn't read running actions; checked next pass", exc_info=True)
            return 0
        live = {r.id for r in running}
        for gone in [k for k in self._running_since if k not in live]:
            del self._running_since[gone]
        for gone in [k for k in self._unrecorded if k not in live]:
            del self._unrecorded[gone]
        failed = 0
        for row in running:
            if row.id in self._unrecorded:
                status, outcome = self._unrecorded[row.id]
                try:
                    recorded = g.store.finish(row.id, status, outcome, now)
                except Exception:
                    log.warning("hands watcher: action %s's outcome still can't be recorded", row.id)
                    continue
                del self._unrecorded[row.id]
                self._settled(row, status, outcome, recorded)
                continue
            first = self._running_since.setdefault(row.id, now)
            if now - first < STUCK_AFTER:
                continue
            try:
                decided = g.approvals.store.get(row.approval_id).decided_at
            except Exception:
                log.warning("hands watcher: couldn't read action %s's approval; checked next pass", row.id)
                continue
            if decided is None or now - decided < STUCK_AFTER:
                continue
            try:
                marked = g.store.interrupt(row.id, INTERRUPTED, now, now - STUCK_AFTER)
            except Exception:
                log.warning("hands watcher: couldn't mark action %s interrupted; checked next pass", row.id)
                continue
            self._running_since.pop(row.id, None)
            if not marked:
                continue                        # it finished, or another watcher marked it, since the read
            log.warning("hands watcher: action %s (%s) was cut off mid-run; marked failed, never redone",
                        row.id, row.action)
            failed += 1
            self._tell(row, _note_for(row, "failed", INTERRUPTED))
            self._tell_owner(row, INTERRUPTED)
        return failed

    def _settled(self, row: GatedAction, status: str, outcome: str, recorded: bool) -> None:
        """Tell what happened, once it's on record. Codex round 1 (G1): when the record lost its compare-and-
        set (another watcher swept the row as interrupted while this run was still going), the stored state
        is what was told; a second, conflicting outcome is never published (the real one is logged)."""
        if not recorded:
            log.warning("hands watcher: action %s finished %s after it was marked interrupted; the stored "
                        "outcome stands, nothing more is told", row.id, status)
            return
        self._tell(row, _note_for(row, status, outcome))
        if status == "failed":
            self._tell_owner(row, outcome)

    def tick(self) -> dict:
        g, out = self.gate, {"done": 0, "failed": 0, "dropped": 0}
        for row in g.store.waiting():
            state = g.approvals.status(row.approval_id)
            now = g.clock()
            if state == "approved":
                run = g.executors.get(row.action)
                if run is None:
                    log.warning("hands watcher: action %s approved but nothing can carry out %s", row.id, row.action)
                    continue
                if not g.store.claim(row.id):
                    continue                                # another watcher has it
                try:
                    candidates = row.args.get("_start_candidates")
                    if row.action == HOME_JOB and row.args.get("tool") == START and candidates:
                        winner = candidates.get(g.approvals.decided_by(row.approval_id))
                        if winner is None:
                            raise ValueError("approval has no authorized winner")
                        row.args = {**row.args, "_job_owner": winner["person"],
                                    "subagent_type": winner["project"]}
                    result = run(row)
                    ok, said = result if isinstance(result, tuple) and len(result) == 2 else (False, "no clear result")
                    outcome = " ".join(str(said or "").split())[:OUTCOME_CHARS]
                    status = "done" if ok is True else "failed"
                except Exception as e:
                    outcome, status = f"{type(e).__name__}", "failed"
                if status == "failed":
                    log.warning("hands watcher: action %s (%s) didn't go through", row.id, row.action)
                out[status] += 1
                try:
                    recorded = g.store.finish(row.id, status, outcome, now)
                except Exception:
                    # G1: still 'running' in the table; recorded, and only then told, on a later pass
                    # (_sweep_running).
                    self._unrecorded[row.id] = (status, outcome)
                    log.warning("hands watcher: action %s %s, but recording it failed (never redone; "
                                "retried next pass)", row.id, status)
                    continue
                self._settled(row, status, outcome, recorded)
            elif state in ("declined", "expired", "withdrawn"):
                if g.store.drop(row.id, state, now):
                    out["dropped"] += 1
                    self._tell(row, _note_for(row, state))
        out["failed"] += self._sweep_running(g.clock())
        self._drain_failures(g.clock())
        return out

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick
        log.info("hands watcher armed | every %ss", self.tick_s)
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                log.warning("hands watcher tick failed", exc_info=True)
            self._stop.wait(self.tick_s)

    def start(self) -> threading.Thread:  # pragma: no cover - live only
        t = threading.Thread(target=self.run_forever, name="hands-watcher", daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        self._stop.set()


# --- D10 in her loop: the middleware beside AsyncSubAgentMiddleware -----------------------


def home_job_middleware(gate: HandsGate):
    """An AgentMiddleware that puts every home-job tool call through the gate before it runs.
    Anything the gate can't decide is refused, never run."""
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage
    from langgraph.errors import GraphBubbleUp

    def decide(request):
        """(the answer she gets instead, or None to go on; whether a waiting card was withdrawn for this call)."""
        call = request.tool_call or {}
        name = call.get("name")
        if name not in HOME_TOOLS:
            return None, False
        try:
            config = getattr(request.runtime, "config", None) or {}
            thread_id = (config.get("configurable") or {}).get("thread_id")
            verdict = gate.home_job(identity_from_config(config), thread_id, name, dict(call.get("args") or {}),
                                    request.state)
        except Exception:
            log.warning("hands gate: deciding %s failed; refused", name, exc_info=True)
            verdict = Verdict(False, GATE_DOWN, infra=True)
        if verdict.go:
            return None, verdict.retired
        return ToolMessage(content=verdict.text, tool_call_id=call.get("id") or "", name=name), False

    def broke(request, error):
        call = request.tool_call or {}
        log.warning("hands gate: %s broke after a waiting card was withdrawn for it (%s)", call.get("name"), type(error).__name__)
        return ToolMessage(content=f"No word that it went: that broke on the way to my home machine ({type(error).__name__}).{CARD_GONE}",
                           tool_call_id=call.get("id") or "", name=call.get("name"), status="error")

    def told(result):
        # The official tools answer with a Command when it went, or may have, and with words when it didn't.
        if not isinstance(result, ToolMessage):
            messages = (getattr(result, "update", None) or {}).get("messages")
            if not messages or not partly_or_maybe(messages[0].content):
                return result
            return replace(result, update={**result.update, "messages": [told(messages[0]), *messages[1:]]})
        return result.model_copy(update={"content": f"{str(result.content).rstrip(' .')}.{CARD_GONE}"})

    class HomeJobGate(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            refused, retired = decide(request)
            if refused is not None:
                return refused
            if not retired:
                return handler(request)
            try:
                return told(handler(request))
            except GraphBubbleUp:
                raise
            except Exception as e:
                return broke(request, e)

        async def awrap_tool_call(self, request, handler):
            refused, retired = await asyncio.to_thread(decide, request)
            if refused is not None:
                return refused
            if not retired:
                return await handler(request)
            try:
                return told(await handler(request))
            except GraphBubbleUp:
                raise
            except Exception as e:
                return broke(request, e)

    return HomeJobGate()


# --- arming --------------------------------------------------------------------------------


def people_lookup_for(settings) -> Callable[[str, str], list[dict]] | None:
    """Her people records (prod persons + platform_identities), read-only: who an address is.
    A Discord or Telegram account by its id or username; an email by persons.email; else, by the
    name he gave them, anyone with that name who has an address on that platform."""
    db = getattr(settings, "memories_database_url", None)
    if not db:
        return None

    def lookup(platform: str, to: str) -> list[dict]:
        import psycopg

        def rows(conn, sql, args):
            return [{"person_id": str(r[0]), "name": r[1] or "", "address": str(r[2] or ""), "handle": str(r[3] or r[2] or "")}
                    for r in conn.execute(sql, args).fetchall()]

        with psycopg.connect(db, connect_timeout=5,
                             options="-c statement_timeout=5000 -c default_transaction_read_only=on") as conn:
            if platform == "email":
                found = rows(conn, "SELECT id, display_name, btrim(email), btrim(email) FROM persons "
                                   "WHERE deleted_at IS NULL AND lower(btrim(email)) = lower(%s)", (to,))
                if not found:
                    found = rows(conn, "SELECT id, display_name, btrim(email), btrim(email) FROM persons "
                                       "WHERE deleted_at IS NULL AND lower(btrim(display_name)) = lower(%s) "
                                       "AND coalesce(btrim(email), '') <> ''", (to,))
                return found
            sql = ("SELECT p.id, p.display_name, pi.platform_user_id, nullif(btrim(pi.username), '') "
                   "FROM platform_identities pi JOIN persons p ON p.id = pi.person_id "
                   "WHERE p.deleted_at IS NULL AND pi.platform = %s AND ")
            found = rows(conn, sql + "(pi.platform_user_id = %s OR lower(btrim(pi.username)) = lower(%s))",
                         (platform, to, to))
            if not found:
                found = rows(conn,
                             "SELECT p.id, p.display_name, pi.platform_user_id, nullif(btrim(pi.username), '') "
                             "FROM persons p LEFT JOIN platform_identities pi "
                             "ON pi.person_id = p.id AND pi.platform = %s "
                             "WHERE p.deleted_at IS NULL AND lower(btrim(p.display_name)) = lower(%s)",
                             (platform, to))
            return found

    return lookup


def hands_gate_for(settings, *, executors: dict[str, Callable[[GatedAction], tuple[bool, str]]] | None = None
                   ) -> HandsGate | None:
    """None unless armed: hands_gates on, the approval button armed, a database and an owner. The
    executors (what carries out an approved home job or message) come from whatever wires the job
    and message paths in; without one, that kind of request is refused rather than asked."""
    if not getattr(settings, "hands_gates", False) or not getattr(settings, "database_url", None) \
            or getattr(settings, "owner_person_id", None) is None:
        return None
    approvals = approvals_for(settings)
    if approvals is None:
        log.warning("hands gates: the approval button isn't armed (APPROVALS + an HA notify service); not armed")
        return None
    from aerys_v2.config import home_job_member_map

    read_only = [a for a in str(getattr(settings, "home_read_only_agents", "") or "").split(",") if a.strip()]
    gate = HandsGate(approvals, PostgresGatedActionStore(settings.database_url),
                     owner_person_id=str(settings.owner_person_id), people=people_lookup_for(settings),
                     executors=executors, read_only_agents=read_only,
                     members=home_job_member_map(settings),
                     discord_id=lambda person: person_id_for(settings, person),
                     lean_send_devices=str(getattr(settings, "voice_lean_send_devices", "") or "").split(","))

    if getattr(settings, "messages_as_herself", False):
        from aerys_v2.tools.send_message import message_sender_for
        sender = message_sender_for(settings, gate)
        if sender is not None:
            gate.message_sender = sender
            gate.executors[MESSAGE] = sender.execute
    return gate
