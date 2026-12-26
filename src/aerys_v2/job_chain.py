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
  runaway stop, not a permission: in ordinary use she never meets it. The count is written down (keep_in)
  and survives a restart. Until 12/26 it lived in this process alone: every restart set it back to zero, while
  Chris had been told what the brake would hold her spending to (an outside check found it). A follow-up is written
  BEFORE it goes, and when the count can't be read or written, the next one asks him: not knowing is not zero.
- What stays his, by his earlier rulings and the rest of her stack, not by this module: anything that
  reaches other people, a stop, "keep going" on a job that has used up its time, and a household member's
  own project (never started from here).

Beside that count this module is the turn's working state only: which turns are open, and which calls the first
gate let through, so the second gate and the ledger can tell a passed call from any other. It imports nothing of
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
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone

log = logging.getLogger(__name__)

#: Job-return turns that are open, by their own thread ("home-return:<run>"). Bounded: the newest few.
_OPEN: dict[str, dict] = {}
_KEPT = 200
_LOCK = threading.Lock()
RESERVED, FLYING = "reserved", "flying"
#: The runaway brake: this many follow-ups on her own within the window, and the next one asks him.
RUNAWAY, RUNAWAY_WINDOW_S = 20, 24 * 3600
_RAN: deque = deque()                      # when each follow-up that went on her own went
_AIR: list = []                            # when each one that is on the wire now left
_now = time.time                           # a seam for the tests
COUNT = "follow_ups_on_her_own"            # v2_followup_state: the count, as a list of times
_STORE = None                              # get_state(key), set_state(key, value, now); None: this process only (tests)
_READ = _WRITTEN = True                    # what is written has been read; what is known has been written


def keep_in(store) -> None:
    """Keep the brake's count in STORE from here on, so a restart doesn't clear it."""
    global _STORE, _READ, _WRITTEN
    with _LOCK:
        _STORE, _READ, _WRITTEN = store, store is None, True


def _write() -> bool:
    """The count as it is now, those on the wire included: one the brain dies on has probably gone."""
    global _WRITTEN
    if _STORE is None:
        return True
    try:
        _STORE.set_state(COUNT, json.dumps(sorted([*_RAN, *_AIR])), datetime.now(timezone.utc))
        _WRITTEN = True
    except Exception as e:  # noqa: BLE001
        _WRITTEN = False
        log.warning("follow-up jobs: the count of her own couldn't be written (%s); the next one asks him", type(e).__name__)
    return _WRITTEN


def _known() -> bool:
    """Is the count known, and written down? Tried again on every question until it is."""
    global _READ
    if not _READ:
        try:
            went = [float(t) for t in json.loads(_STORE.get_state(COUNT) or "[]")]
        except Exception as e:  # noqa: BLE001 -- down, or not a list of times: his tap starts it afresh (resume)
            log.warning("follow-up jobs: the count of her own couldn't be read (%s); the next one asks him", type(e).__name__)
            return False
        known = sorted({*_RAN, *went} - set(_AIR))            # her stack can be built again in the same process
        _RAN.clear()
        _RAN.extend(known)
        _READ = True
    return _WRITTEN or _write()


def _recent() -> int:
    """How many follow-ups WENT on her own within the window. A call let through and not yet finished is
    not counted (it may fail): calls made at the same moment can take the total a little past RUNAWAY,
    which is fine for a brake and never holds her back before twenty have really gone."""
    edge = _now() - RUNAWAY_WINDOW_S
    while _RAN and _RAN[0] <= edge:
        _RAN.popleft()
    return len(_RAN)


def _tripped() -> bool:
    return not _known() or _recent() >= RUNAWAY


def braked() -> bool:
    """Has the runaway brake tripped, or can't the count be known (so the next follow-up asks him)?"""
    with _LOCK:
        return _tripped()


def brake_note() -> str:
    """Why his card is raised when the brake has tripped: a code-owned line for the card."""
    with _LOCK:
        if _recent() < RUNAWAY:
            return (f"how many follow-up jobs she has started on her own in the last {RUNAWAY_WINDOW_S // 3600} hours "
                    "can't be looked up right now; this one needs you")
    return (f"she has started {RUNAWAY} follow-up jobs on her own in the last {RUNAWAY_WINDOW_S // 3600} hours; "
            "this one needs you")


def resume() -> None:
    """He tapped a home job's card: carry on. The brake's count starts over."""
    global _READ
    with _LOCK:
        _RAN.clear()
        _READ = True
        _write()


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
        if chain is None or chain["closed"] or _tripped():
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
    """The ledger takes the call in hand. True when the first gate had let exactly it through. It is written down as gone
    before it goes; when that fails its pass is taken back, and the second gate asks him."""
    with _LOCK:
        chain = _OPEN.get(str(thread))
        found = None if chain is None or chain["closed"] else _find(chain, _key(name, args), RESERVED)
        if found is None:
            return False
        left = _now()
        _AIR.append(left)
        if not _write():
            _AIR.remove(left)
            chain["passes"].remove(found)
            return False
        found.update(state=FLYING, left=left)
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
        _AIR.remove(found["left"])
        if went:
            _RAN.append(found["left"])
        _write()
        if chain["closed"] and not chain["passes"]:
            _OPEN.pop(str(thread), None)
