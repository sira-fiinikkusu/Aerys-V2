"""Follow-up home jobs she starts on her own when a job reports back (board #276).

Chris, 11/29 16:54: "do we really need a tap for chained jobs?" and 17:02: "chained jobs, yes build that."
Until then every home job started or changed from a job-return turn waited for his Approve tap: he is not
in that turn, and the report is outside text. That left her unable to do anything with a result but say it.

The rule (his ruling of 11/29 19:28, "parity please": the same rule Kael works under, nothing added):
- From a job-return turn she may START or CHANGE a home job with no tap, when the only outside text that
  turn has read is the returned job's own report. That report was screened for instructions before she
  read it (report_screen.py); a turn runs at all only on a clean screen. If the turn has read anything
  else from outside (the web, a page, a job looked up again in full), the tap stays for that turn.
- There is NO count and NO limit on which of his jobs she may change. A first build had both (three
  follow-ups per ask; only jobs of the same ask); he had asked for neither and removed them. Do not add a
  ceiling, a scope or a brake here without his word.
- One brake, which he asked for (19:32: "you suggested a brake for runaway issues, and you know what i agree
  thats a good idea ... she can be stricter, just not handicapped"): nobody is in the room on these turns,
  so a chain that loops would run until someone noticed. When RUNAWAY follow-ups have gone on her own
  within RUNAWAY_WINDOW_S, the next one raises his ordinary card, which says why; the job does not start
  until he taps, so a loop stops there. His tap means "carry on": the count starts over (resume). It is a
  runaway stop, not a permission: in ordinary use she never meets it. The count lives in this process (a
  restart clears it), which is enough for a brake.
- What stays his, by his earlier rulings and the rest of her stack, not by this module: anything that
  reaches other people, a stop, "keep going" on a job that has used up its time, and a household member's
  own project (never started from here).

This module is the turn's working state only: which turns are open, and which calls the first gate let
through, so the second gate and the ledger can tell a passed call from any other. It imports nothing of
hers, so the gates and the ledger can all use it.

A pass has three states:
- RESERVED: the first gate let the call through.
- FLYING: the ledger has the call in hand (it is running against the home server).
- gone: landed (the call finished, either way) or dropped (the turn ended before the ledger saw it).
A turn that ends drops its reserved passes and keeps the flying ones until they land, so a follow-up still
on the wire when the turn's time ran out is written down as hers.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque

#: Job-return turns that are open, by their own thread ("home-return:<run>"). Bounded: the newest few.
_OPEN: dict[str, dict] = {}
_KEPT = 200
_LOCK = threading.Lock()
RESERVED, FLYING = "reserved", "flying"
#: The runaway brake: this many follow-ups on her own within the window, and the next one asks him.
RUNAWAY, RUNAWAY_WINDOW_S = 20, 24 * 3600
_RAN: deque = deque()                      # when each follow-up that went on her own went
_now = time.time                           # a seam for the tests


def _recent() -> int:
    """How many follow-ups WENT on her own within the window. A call let through and not yet finished is
    not counted (it may fail): calls made at the same moment can take the total a little past RUNAWAY,
    which is fine for a brake and never holds her back before twenty have really gone."""
    edge = _now() - RUNAWAY_WINDOW_S
    while _RAN and _RAN[0] <= edge:
        _RAN.popleft()
    return len(_RAN)


def braked() -> bool:
    """Has the runaway brake tripped (so the next follow-up asks him)?"""
    with _LOCK:
        return _recent() >= RUNAWAY


def brake_note() -> str:
    """Why his card is raised when the brake has tripped: a code-owned line for the card."""
    return (f"she has started {RUNAWAY} follow-up jobs on her own in the last {RUNAWAY_WINDOW_S // 3600} hours; "
            "this one needs you")


def resume() -> None:
    """He tapped a home job's card: carry on. The brake's count starts over."""
    with _LOCK:
        _RAN.clear()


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


def _key(name: str, args: dict) -> str:
    return json.dumps([name, {k: v for k, v in sorted((args or {}).items()) if not str(k).startswith("_")}],
                      sort_keys=True, default=str)


def open_chain(thread: str, *, asked_on: str | None = None) -> None:
    """A job-return turn opens: `asked_on` is where he asked for the job that came back (a follow-up job
    is told the same). Only a turn whose report screened clean is opened."""
    with _LOCK:
        _OPEN[str(thread)] = {"asked_on": asked_on, "closed": False, "passes": []}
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


def is_open(thread: str) -> bool:
    """Is this an open job-return turn (one that may still start or change a home job on its own)?"""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        return chain is not None and not chain["closed"]


def grant(thread: str, name: str, args: dict) -> bool:
    """The first gate lets this call through. False when the turn is not open, or the runaway brake
    has tripped."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        if chain is None or chain["closed"] or _recent() >= RUNAWAY:
            return False
        chain["passes"].append({"key": _key(name, args), "state": RESERVED})
        return True


def _find(chain: dict | None, key: str, state: str) -> dict | None:
    return next((p for p in (chain or {}).get("passes", ()) if p["key"] == key and p["state"] == state), None)


def revoke(thread: str, name: str, args: dict) -> None:
    """The first gate let the call through and then could not let it go after all."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        found = _find(chain, _key(name, args), RESERVED)
        if found is not None:
            chain["passes"].remove(found)


def fly(thread: str, name: str, args: dict) -> bool:
    """The ledger takes the call in hand. True when the first gate had let exactly it through."""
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
    """What the ledger writes on the record of a call in flight ({"asked_on"}); None for any other call.
    It does not land the pass: land() does, once the call is over."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        if _find(chain, _key(name, args), FLYING) is None:
            return None
        return {"asked_on": chain["asked_on"]}


def land(thread: str, name: str, args: dict, *, went: bool = False) -> None:
    """The call in flight is over: its pass is spent. `went`: the job did start or change (it counts
    toward the runaway brake); a call that failed or was refused does not."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        found = _find(chain, _key(name, args), FLYING)
        if found is None:
            return
        chain["passes"].remove(found)
        if went:
            _RAN.append(_now())
        if chain["closed"] and not chain["passes"]:
            _OPEN.pop(str(thread), None)
