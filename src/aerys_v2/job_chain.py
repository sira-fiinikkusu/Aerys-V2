"""Follow-up home jobs she starts on her own when a job reports back (board #276).

Chris, 11/29 16:54: "do we really need a tap for chained jobs?" and 17:02: "chained jobs, yes build that."
Until then every home job started or changed from a job-return turn waited for his Approve tap: he is not
in that turn, and the report is outside text. That left her unable to do anything with a result but say it.

The rule now:
- From a job-return turn she may START or CHANGE a home job with no tap, when the only outside text that
  turn has read is the returned job's own report. That report was screened for instructions before she
  read it (report_screen.py); a turn runs at all only on a clean screen. If the turn has read anything
  else from outside (the web, a page, a job looked up again in full), the tap stays for that turn.
- A ceiling: CHAIN_MAX follow-ups without him, IN TOTAL, for one thing he asked for, whatever their shape
  (a job that comes back and starts two more has used two). The next one raises his card, which says why.
- His own start or change of a job, and his tap on a card, begin a fresh count.
- Anything that reaches other people still waits for his tap. So does "keep going" on a job that has used
  up its time: that is his to give.

Where the count lives: on the job's own record in the ledger (home_jobs.py), so it survives a restart and
is computed by code, never taken from anything she writes. CHAIN_ROOT names the job he asked for;
CHAIN_STEPS is how many untapped follow-ups were made on this record. The count for a root is the sum over
its records.

This module is the turn's working state only: what a job-return turn may still pass, and which calls the
gate let through, so the second gate and the ledger can tell a passed call from any other. It imports
nothing of hers, so the gates and the ledger can all use it.
"""
from __future__ import annotations

import json
import threading

CHAIN_MAX = 3
CHAIN_ROOT, CHAIN_STEPS = "chain_root", "chain_steps"
#: Job-return turns that are open, by their own thread ("home-return:<run>"). Bounded: the newest few.
_OPEN: dict[str, dict] = {}
_KEPT = 200
_LOCK = threading.Lock()


#: Runs whose report the screen passed as clean, set by the notices worker just before her turn: a turn is
#: only opened for one of these. Anything else (no screen, a screen in doubt) keeps every tap.
_CLEAN: dict[str, bool] = {}


def screened_clean(run_id: str) -> None:
    with _LOCK:
        _CLEAN[str(run_id)] = True
        while len(_CLEAN) > _KEPT:
            _CLEAN.pop(next(iter(_CLEAN)))


def take_clean(run_id: str) -> bool:
    """Was this run's report screened clean? Asked once, when its turn opens."""
    with _LOCK:
        return bool(_CLEAN.pop(str(run_id), False))


def limit_note() -> str:
    """Why his card is raised when the count is used up: a code-owned line for the card."""
    return f"she has already started {CHAIN_MAX} follow-ups for this job on her own"


def _key(name: str, args: dict) -> str:
    return json.dumps([name, {k: v for k, v in sorted((args or {}).items()) if not str(k).startswith("_")}],
                      sort_keys=True, default=str)


def open_chain(thread: str, *, root: str, used: int, asked_on: str | None = None) -> None:
    """A job-return turn opens: `root` is the job he asked for, `used` the follow-ups already made for it
    without him (read from the ledger by code). Only a turn whose report screened clean is opened."""
    with _LOCK:
        _OPEN[str(thread)] = {"root": str(root), "used": max(0, int(used)), "asked_on": asked_on, "granted": []}
        while len(_OPEN) > _KEPT:
            _OPEN.pop(next(iter(_OPEN)))


def close_chain(thread: str) -> None:
    with _LOCK:
        _OPEN.pop(str(thread), None)


def left(thread: str) -> int | None:
    """How many follow-ups this turn may still make without him; None when it is not an open return turn."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        return None if chain is None else max(0, CHAIN_MAX - chain["used"])


def grant(thread: str, name: str, args: dict) -> bool:
    """The gate lets this call through and counts it. False when the turn is not open or nothing is left."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        if chain is None or chain["used"] >= CHAIN_MAX:
            return False
        chain["used"] += 1
        chain["granted"].append(_key(name, args))
        return True


def granted(thread: str, name: str, args: dict) -> bool:
    """Did the gate let exactly this call through on this turn (and is it not yet written down)?"""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        return chain is not None and _key(name, args) in chain["granted"]


def take(thread: str, name: str, args: dict) -> dict | None:
    """The ledger writes a passed call down: its mark ({"root", "asked_on"}), once. None for any other call."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        key = _key(name, args)
        if chain is None or key not in chain["granted"]:
            return None
        chain["granted"].remove(key)
        return {"root": chain["root"], "asked_on": chain["asked_on"]}
