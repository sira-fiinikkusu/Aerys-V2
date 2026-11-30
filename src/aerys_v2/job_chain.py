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
- A change goes with no tap only to a job of the same ask: the job he asked for, a follow-up of it, or
  one this turn itself started. A change to any other job of his keeps his tap. A household member's own
  project is never started from here at all.
- His own change of a job, and his tap on a card, begin a fresh count FOR THAT JOB: it is a new ask of it
  (home_jobs.chain_root). What the job had already spent against the ask it came from still counts there
  (CHAIN_SPENT), so his change to one follow-up never hands the others their places back.
- Anything that reaches other people still waits for his tap. So does "keep going" on a job that has used
  up its time: that is his to give.

Where the count lives: on the job's own record in the ledger (home_jobs.py), so it survives a restart and
is computed by code, never taken from anything she writes. CHAIN_ROOT names the job he asked for;
CHAIN_STEPS is how many untapped follow-ups were made on this record. The count for a root is the sum over
its records.

This module is the turn's working state only: what a job-return turn may still pass, and which calls the
gate let through, so the second gate and the ledger can tell a passed call from any other. It imports
nothing of hers, so the gates and the ledger can all use it.

A pass has three states (review of 11/29, eight findings):
- RESERVED: the first gate let the call through and holds a place for it.
- FLYING: the ledger has the call in hand (it is running against the home server).
- gone: written down (the count on the record went up) or released (the call failed, or the turn ended
  before the ledger ever saw it).
A turn that ends drops its reserved passes and keeps the flying ones until they land, so a follow-up still
on the wire when the turn's time ran out is written down as a follow-up, never as his own change. The room
for a root is the ceiling, less what its records say NOW, less every pass not yet landed for that root on
any open turn: two turns for the same ask share one count.

One process: the passes not yet landed live in this module, so the shared count holds for every turn in ONE
process. Job-return turns are run by the notices worker, which only the serving brain starts (cli.py); a
second process running that worker against the same records would need this state in the database.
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


def open_chain(thread: str, *, root: str, used: int, asked_on: str | None = None, ours=(), count=None) -> None:
    """A job-return turn opens: `root` is the job he asked for, `used` the follow-ups already made for it
    without him (read from the ledger by code), `ours` the ids of his records that belong to that ask (the
    only jobs a change may go to), `count` a callable that reads the used count again (so a pass decided
    late in the turn sees what other turns wrote meanwhile). Only a clean-screened report opens a turn."""
    with _LOCK:
        _OPEN[str(thread)] = {"root": str(root), "used": max(0, int(used)), "asked_on": asked_on, "count": count,
                              "ours": {str(t) for t in ours}, "closed": False, "passes": [], "lost": 0}
        for old in [t for t, c in _OPEN.items() if c["closed"] and not c["passes"]]:
            _OPEN.pop(old)
        while len(_OPEN) > _KEPT:
            _OPEN.pop(next(iter(_OPEN)))


def close_chain(thread: str) -> None:
    """The turn is over: nothing more passes. A pass the ledger never took in hand is dropped; one that is
    still running stays until it lands (land), so it is written down as what it was."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        if chain is None:
            return
        chain["closed"] = True
        chain["passes"] = [p for p in chain["passes"] if p["state"] == FLYING]
        if not chain["passes"]:
            _OPEN.pop(str(thread), None)


RESERVED, FLYING = "reserved", "flying"
#: Bumped whenever a pass lands for a root, so a count read just before can be told from one read after.
_LANDED: dict[str, int] = {}


def _pending(root: str) -> int:
    return sum(len(c["passes"]) for c in _OPEN.values() if c["root"] == root)


def _used(chain: dict) -> int:
    """What the records say now for this turn's root; the ceiling when that cannot be read (no pass)."""
    count = chain.get("count")
    if count is None:
        return chain["used"] + chain["lost"]
    try:
        return max(chain["used"], int(count())) + chain["lost"]
    except Exception:  # noqa: BLE001 -- a count that can't be read is a turn with every tap
        return CHAIN_MAX


def _room(thread: str) -> tuple[dict | None, int]:
    """(the open turn, how many passes its root still has), read so that a pass landing meanwhile is never
    missed: the record count is read outside the lock, and read again if anything landed while it was."""
    for _ in range(4):
        with _LOCK:
            chain = _OPEN.get(str(thread))
            if chain is None or chain["closed"]:
                return None, 0
            mark = _LANDED.get(chain["root"], 0)
        used = _used(chain)
        with _LOCK:
            if _OPEN.get(str(thread)) is not chain or chain["closed"]:
                return None, 0
            if _LANDED.get(chain["root"], 0) == mark:
                return chain, max(0, CHAIN_MAX - used - _pending(chain["root"]))
    return chain, 0                                   # it kept moving under us: no pass on a guess


def left(thread: str) -> int | None:
    """How many follow-ups this turn may still make without him; None when it is not an open return turn."""
    chain, room = _room(thread)
    return None if chain is None else room


def ours(thread: str, task_id) -> bool:
    """Is `task_id` one of the jobs of this turn's ask (the job he asked for, its follow-ups, and what this
    turn itself started)? A change to any other job is not a follow-up of this ask: it keeps his tap."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        return bool(chain is not None and not chain["closed"] and isinstance(task_id, str) and task_id in chain["ours"])


def grant(thread: str, name: str, args: dict) -> bool:
    """The first gate reserves a place for this call. False when the turn is not open, nothing is left, or
    the call is a change to a job outside this ask."""
    for _ in range(4):
        with _LOCK:
            chain = _OPEN.get(str(thread))
            if chain is None or chain["closed"]:
                return False
            if "task_id" in (args or {}) and args.get("task_id") not in chain["ours"]:
                return False
            mark = _LANDED.get(chain["root"], 0)
        used = _used(chain)
        with _LOCK:
            if _OPEN.get(str(thread)) is not chain or chain["closed"]:
                return False
            if _LANDED.get(chain["root"], 0) != mark:
                continue
            if used + _pending(chain["root"]) >= CHAIN_MAX:
                return False
            chain["passes"].append({"key": _key(name, args), "state": RESERVED})
            return True
    return False


def _find(chain: dict | None, key: str, state: str) -> dict | None:
    return next((p for p in (chain or {}).get("passes", ()) if p["key"] == key and p["state"] == state), None)


def revoke(thread: str, name: str, args: dict) -> None:
    """The first gate reserved a place and then could not let the call go after all: the place is free."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        found = _find(chain, _key(name, args), RESERVED)
        if found is not None:
            chain["passes"].remove(found)


def fly(thread: str, name: str, args: dict) -> bool:
    """The ledger takes the call in hand. True when the first gate had reserved a place for exactly it."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        found = None if chain is None or chain["closed"] else _find(chain, _key(name, args), RESERVED)
        if found is None:
            return False
        found["state"] = FLYING
        return True


def granted(thread: str, name: str, args: dict) -> bool:
    """Is exactly this call one the first gate let through AND the ledger now has in hand, on a turn that
    is still open? (The second gate's question. A turn that ended meanwhile gets the ordinary answer.)"""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        return bool(chain is not None and not chain["closed"] and _find(chain, _key(name, args), FLYING))


def mark(thread: str, name: str, args: dict) -> dict | None:
    """What the ledger writes on the record of a call in flight ({"root", "asked_on"}); None for any other
    call. It does not land the pass: land() does, once the record is saved or the call has failed."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        if _find(chain, _key(name, args), FLYING) is None:
            return None
        return {"root": chain["root"], "asked_on": chain["asked_on"]}


def land(thread: str, name: str, args: dict, *, wrote=(), lost: bool = False) -> None:
    """The call in flight is over. `wrote`: the ids of the records it was written on (empty = it failed or
    was refused: the place is simply free). `lost`: the job did go but its record could not be saved, so no
    record will ever count it: this turn counts it itself. Only now does the place stop counting as
    pending, so no other turn can see a free place between the save and here."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        found = _find(chain, _key(name, args), FLYING)
        if found is None:
            return
        chain["passes"].remove(found)
        chain["ours"].update(str(t) for t in wrote)
        chain["lost"] += 1 if lost else 0
        _LANDED[chain["root"]] = _LANDED.get(chain["root"], 0) + 1
        while len(_LANDED) > _KEPT:
            _LANDED.pop(next(iter(_LANDED)))
        if chain["closed"] and not chain["passes"]:
            _OPEN.pop(str(thread), None)
