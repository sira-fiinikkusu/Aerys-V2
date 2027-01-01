"""house_routines: she builds her own routines in the house (#323).

The owner, 12/13: "is there a reason she cant be a HA user, like a sub admin? she can build routines
etc but has to go through you for deletions or updates etc?", and on this shape, "fine your tool plan
makes sense, we will likely revisit this though" (his reservation: "another tool instead of access").

So this is a thin door onto Home Assistant's own editor for automations, scripts and scenes, the same
REST calls its web editor makes, with her own admin account. Home Assistant has no in-between role
(admin, user, read-only), so the one line he drew lives here:

  she reads every routine in the house; she makes, changes, switches and removes HER OWN;
  a routine that is not hers is read-only for her, and a change to it goes through Kael.

"Hers" is an id this tool gives: OWN_PREFIX plus a slug of the name she chose. It is never read from
what she sends, and no routine that existed before this tool carries it. Home Assistant's save is an
upsert, so the id she ends up with is checked here first: a create can never land on someone else's.

One of his earlier rulings carries over, because a routine acts with nobody there (D54, 11/15: the
alarm, locks and the garage are never hers to work on her own, "a list of items she cant mess with on
her own"): a routine that names one of those is refused, with his own list (autonomy_blocked). The check
reads every string in the routine, so it is best effort: a template that builds an entity name at run
time is not seen. Nothing else is decided for her: Home Assistant validates the routine and its error
comes back to her as it is.

Every change is written to the outbox first (what, which id), like every other house write.
Everything is injectable, as in home_control: tests pass an httpx.Client on a MockTransport.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Callable

import httpx
from langchain_core.tools import tool

log = logging.getLogger(__name__)

KINDS = ("automation", "script", "scene")
OWN_PREFIX = "by_aerys_"
#: The only prefix a change that happened returns (home_control's word, so the same checks read it).
WRITE_OK_PREFIX = "Done:"
_TOKEN = re.compile(r"[a-z_]+\.[a-z0-9_]+")
#: An id that may reach a URL: Home Assistant's own shape, and nothing a path could be built from
#: (review 1: "by_aerys_/../someone_elses" passed the prefix test and httpx folded the dots away).
_ID = re.compile(r"[a-z0-9_]+\Z")
#: Reading someone else's routine: Home Assistant's editor also gives ids with capitals and hyphens.
#: Still one segment, nothing a path could be built from.
_READ_ID = re.compile(r"[A-Za-z0-9_-]+\Z")
_OWN = re.compile(r"by_aerys_[a-z0-9_]+\Z")
BAD_ID = "Not done: an id is lower-case letters, digits and underscores only (list shows them). Nothing was changed."
READ_CHARS = 12000
LOAD_BUDGET_S, LOAD_WAIT_S, LOAD_POLL_TIMEOUT_S = 6.0, 0.5, 3.0     # about six seconds, whatever HA does
LOAD_LOOKS = 13                                                    # and never more looks than fit in them
#: What may hold the things a routine WORKS: its actions. A trigger or a condition only reads (a routine
#: that turns the hall light on when the front door unlocks touches no lock).
ACTION_KEYS = ("actions", "action", "sequence", "entities", "use_blueprint")
#: Inside the actions, the parts that only look: an if's test, a choose's conditions, a wait, a loop's
#: test, and the words of a message.
LOOK_KEYS = ("if", "conditions", "wait_for_trigger", "wait_template", "while", "until", "message", "title")
#: What can open or unlock something by being switched, pressed or run.
ACTING = ("cover", "switch", "button", "input_button", "input_boolean", "script", "scene", "automation")
MAY_HAVE_GONE = "MAY HAVE GONE: the connection"      # service.MAY_HAVE_GONE and turns' failure signal read this


def own_id(name: str) -> str:
    """The id of a routine of hers called `name`: the prefix and a slug. '' when nothing is left."""
    raw = str(name or "").strip().lower()
    if raw.startswith(OWN_PREFIX):
        raw = raw[len(OWN_PREFIX):]
    slug = re.sub(r"[^a-z0-9]+", "_", raw)[:60].strip("_")
    return OWN_PREFIX + slug if slug else ""


def is_own(routine_id: object) -> bool:
    return bool(_OWN.match(str(routine_id or "")))


def routine_blocked(token: str, extra: tuple[str, ...] = ()) -> bool:
    """Is this entity or service one of the things his D54 ruling keeps from anything acting with nobody
    there: the alarm, a lock, the garage door or a gate, or a word he added to his own list. Read by
    what the thing IS: its domain, and for the things that act by being switched, pressed or run, whole
    words of its name. So a garage light, a gate light, a wall clock, a gateway and a phone's next-alarm
    reading are not caught by letters inside their names."""
    token = str(token or "").lower()
    domain, _, name = token.partition(".")
    if domain in ("lock", "alarm_control_panel"):
        return True
    parts = set(name.split("_"))
    if domain in ACTING:
        if parts & {"gate", "gates", "lock", "locks", "unlock", "alarm", "alarms", "disarm"}:
            return True
        if "garage" in parts and (domain == "cover" or parts & {"door", "doors", "opener", "relay", "button",
                                                                 "open", "close", "toggle"}):
            return True
    return any(word and word in token for word in extra)


def _worked(value, inside: bool = False, blueprint: bool = False):
    """Every string a routine's actions would work with, at any depth. A part that only looks (LOOK_KEYS,
    and a condition standing as a step) is left out."""
    if isinstance(value, dict):
        if inside and not blueprint and isinstance(value.get("condition"), str):
            return                                # a condition as a step: it reads, it works nothing
        if inside and str(value.get("domain") or "").lower() in ("lock", "alarm_control_panel"):
            yield f"{str(value['domain']).lower()}.device"       # a device action names its domain apart
        service = value.get("action") if isinstance(value.get("action"), str) else value.get("service")
        if inside and isinstance(service, str) and service.lower().startswith("cover."):
            # "open the cover in the garage": for a cover, the area or the label stands where the name would
            for holder in (value, value.get("target"), value.get("data")):
                for key in ("area_id", "label_id"):
                    areas = holder.get(key) if isinstance(holder, dict) else None
                    for area in (areas if isinstance(areas, list) else [areas] if areas else []):
                        yield f"cover.{str(area).lower()}"
        for k, v in value.items():
            if inside and not blueprint and str(k) in LOOK_KEYS:
                continue                          # a blueprint's inputs are read whole: any of them may act
            under = inside or str(k) in ACTION_KEYS
            if under:
                yield str(k)
            yield from _worked(v, under, blueprint or str(k) == "use_blueprint")
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _worked(v, inside, blueprint)
    elif inside and isinstance(value, str):
        yield value


def never_on_her_own(config, blocked: Callable[[str], bool]) -> list[str]:
    """The things a routine would WORK that his D54 list keeps from anything running with nobody there.
    Only its actions are read; what it merely watches is hers to watch. Best effort: a name built by a
    template, a device named only by its registry id, or a plainly named script that works one of
    them inside is not seen."""
    hits: list[str] = []
    for s in _worked(config):
        for token in _TOKEN.findall(s.lower()):
            if blocked(token) and token not in hits:
                hits.append(token)
    return hits


def build_house_routines_tool(*, base_url: str, token: str, client: httpx.Client | None = None,
                              conn_factory=None, blocked: Callable[[str], bool] | None = None,
                              sleep: Callable[[float], None] | None = None,
                              clock: Callable[[], float] | None = None):
    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    http = client or httpx.Client(timeout=15.0)
    is_blocked = blocked or routine_blocked
    nap = sleep or time.sleep
    clock = clock or time.monotonic

    def _sent(e: Exception) -> bool:
        """Could the request have reached Home Assistant? Only a failure to connect says it did not."""
        return not isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout))

    def _outbox(payload: dict) -> int | None:
        if conn_factory is None:
            return None
        try:
            with conn_factory() as conn, conn.cursor() as cur:
                cur.execute("INSERT INTO v2_outbox (kind, payload, idempotency_key, status) "
                            "VALUES ('ha_write', %s::jsonb, %s, 'executing') RETURNING id",
                            (json.dumps(payload), str(uuid.uuid4())))
                return cur.fetchone()[0]
        except Exception:
            log.warning("house_routines: outbox insert failed; the change goes on unrecorded", exc_info=True)
            return None

    def _outbox_done(row: int | None, status: str, error: str | None = None) -> None:
        if row is None:
            return
        try:
            with conn_factory() as conn, conn.cursor() as cur:
                cur.execute("UPDATE v2_outbox SET status = %s, last_error = %s, attempts = attempts + 1, "
                            "updated_at = now() WHERE id = %s", (status, error, row))
        except Exception:
            log.warning("house_routines: outbox update failed for row %s", row, exc_info=True)

    def _url(kind: str, routine_id: str) -> str:
        return f"{base}/api/config/{kind}/config/{routine_id}"

    def _error(r: httpx.Response) -> str:
        try:
            return str(r.json().get("message") or r.text)[:600]
        except Exception:
            return r.text[:600]

    def _rows(kind: str, timeout: float | None = None) -> list | int:
        """The routines of a kind, or the status Home Assistant answered with when it gave no list."""
        r = (http.get(f"{base}/api/states", headers=headers) if timeout is None
             else http.get(f"{base}/api/states", headers=headers, timeout=timeout))
        if r.status_code != 200:
            return r.status_code
        rows = []
        for s in r.json():
            entity = str(s.get("entity_id") or "")
            if not entity.startswith(kind + "."):
                continue
            attrs = s.get("attributes") or {}
            # An automation and a scene carry their id; a script's id is its entity name.
            rid = str(attrs.get("id") or entity.split(".", 1)[1])
            rows.append({"id": rid, "name": attrs.get("friendly_name") or rid, "entity": entity,
                         "state": s.get("state"), "yours": is_own(rid)})
        return rows

    def _list(kind: str) -> str:
        rows = _rows(kind)
        if isinstance(rows, int):
            return f"Not available: listing them FAILED — Home Assistant answered {rows}."
        rows.sort(key=lambda x: (not x["yours"], str(x["name"]).lower()))
        mine = sum(1 for x in rows if x["yours"])
        return json.dumps({"kind": kind, "count": len(rows), "yours": mine, "routines": rows})

    def _loaded(kind: str, routine_id: str) -> bool:
        """Has Home Assistant brought a NEW routine it just saved to life? The save answers before the
        reload it starts has finished (the live proof of 12/13: a script and a scene were saved, readable,
        and not yet in the list), so "loaded" is looked for before it is said: for about LOAD_BUDGET_S
        seconds and LOAD_LOOKS looks at most, however slowly Home Assistant answers."""
        until = clock() + LOAD_BUDGET_S
        for _ in range(LOAD_LOOKS):               # a count as well as a clock: it ends whatever the clock does
            left = until - clock()
            if left <= 0:
                return False
            try:
                rows = _rows(kind, timeout=min(LOAD_POLL_TIMEOUT_S, max(left, 0.1)))
            except Exception:
                rows = 0
            if isinstance(rows, list) and any(r["id"] == routine_id for r in rows):
                return True
            if until - clock() <= LOAD_WAIT_S:
                return False
            nap(LOAD_WAIT_S)
        return False

    def _read(kind: str, routine_id: str) -> str:
        routine_id = routine_id.removeprefix(kind + ".")
        if not _READ_ID.match(routine_id):
            return BAD_ID
        r = http.get(_url(kind, routine_id), headers=headers)
        if r.status_code == 404:
            # Her search names a routine by its entity (automation.cookbook_by_voice), the editor by another id
            # (aerys_cook_voice): she was told two routines didn't exist that she had just found (12/31, #364).
            rows = _rows(kind)
            other = next((x["id"] for x in rows if x["entity"] == f"{kind}.{routine_id}"), None) if isinstance(rows, list) else None
            if other and other != routine_id and _READ_ID.match(other):
                routine_id = other
                r = http.get(_url(kind, routine_id), headers=headers)
        if r.status_code == 404:
            return f"Not found: there is no {kind} with the id \"{routine_id}\" in Home Assistant's editor."
        if r.status_code != 200:
            return f"Not available: reading it FAILED — Home Assistant answered {r.status_code}: {_error(r)}"
        text = json.dumps({"id": routine_id, "yours": is_own(routine_id), "config": r.json()})
        if len(text) > READ_CHARS:
            return text[:READ_CHARS] + f"... [cut: {len(text) - READ_CHARS} more characters]"
        return text

    def _not_yours(kind: str, routine_id: str, what: str) -> str:
        return (f"Not done: the {kind} \"{routine_id}\" is not one of yours, so you can read it but not {what} "
                "it. Nothing was changed. Ask Kael to make that change (message_kael), or make your own "
                "routine beside it.")

    def _save(kind: str, name: str, routine_id: str, config) -> str:
        if not isinstance(config, dict) or not config:
            return "Not done: routine must be an object, the way Home Assistant's editor stores it."
        if routine_id and not _ID.match(routine_id):
            return BAD_ID
        if routine_id and not is_own(routine_id):
            return _not_yours(kind, routine_id, "change")
        rid = routine_id or own_id(name)          # one of hers is used as it is: never slugged a second time
        if not rid:
            return "Not done: give the routine a name (letters or digits), so it can have an id."
        hits = never_on_her_own(config, is_blocked)
        if hits:
            return ("Not done: this routine's actions name " + ", ".join(hits[:6]) + ". The alarm, locks, the "
                    "garage door and anything he has added to that list are never worked with nobody there "
                    "(his ruling), and a routine runs with nobody there. Nothing was saved. Watching one of "
                    "them as a trigger is fine; leave it out of the actions, or ask him.")
        body = dict(config)
        body.pop("id", None)                      # the id is this tool's, never hers to set
        if kind != "script":
            body["id"] = rid
        body.setdefault("alias" if kind != "scene" else "name", name or rid[len(OWN_PREFIX):].replace("_", " "))
        before = http.get(_url(kind, rid), headers=headers)
        existed = before.status_code == 200
        row = _outbox({"op": "routine_save", "kind": kind, "id": rid, "existed": existed})
        try:
            r = http.post(_url(kind, rid), headers=headers, json=body)
        except Exception as e:
            _outbox_done(row, "failed", type(e).__name__)
            if _sent(e):
                return (f"{MAY_HAVE_GONE} to Home Assistant broke ({type(e).__name__}) after the {kind} "
                        f"\"{rid}\" was sent, so it may or may not have been saved. Read it to see before "
                        "saying either.")
            return f"Not done: Home Assistant is unreachable right now ({type(e).__name__}). Nothing was saved."
        if r.status_code != 200:
            _outbox_done(row, "failed", f"{r.status_code}")
            return (f"Not done: Home Assistant refused the {kind} ({r.status_code}): {_error(r)} "
                    "Nothing was saved. Fix that and save again.")
        _outbox_done(row, "succeeded")
        if existed:
            # The one already listed is the one from before the change: nothing to look for that would
            # tell the two apart, so "loaded" is not said.
            how = "changed and saved; Home Assistant takes up the change as it reloads, within moments"
        elif _loaded(kind, rid):
            how = "created and loaded"
        else:
            how = ("created and saved; Home Assistant had not finished loading it when I looked, so list "
                   "them in a moment to see it running")
        return (f"{WRITE_OK_PREFIX} {kind} \"{rid}\" {how}. "
                "It is yours: you can change, switch or remove it. Tell him what it does.")

    def _remove(kind: str, routine_id: str) -> str:
        if not _ID.match(routine_id):
            return BAD_ID
        if not is_own(routine_id):
            return _not_yours(kind, routine_id, "remove")
        row = _outbox({"op": "routine_remove", "kind": kind, "id": routine_id})
        try:
            r = http.delete(_url(kind, routine_id), headers=headers)
        except Exception as e:
            _outbox_done(row, "failed", type(e).__name__)
            if _sent(e):
                return (f"{MAY_HAVE_GONE} to Home Assistant broke ({type(e).__name__}) after the removal of "
                        f"the {kind} \"{routine_id}\" was sent, so it may or may not be gone. List them to "
                        "see before saying either.")
            return f"Not done: Home Assistant is unreachable right now ({type(e).__name__}). Nothing was removed."
        if r.status_code == 404 or (r.status_code == 400 and "not found" in r.text.lower()):
            _outbox_done(row, "failed", "not found")
            return f"Not found: there is no {kind} \"{routine_id}\" to remove."
        if r.status_code != 200:
            _outbox_done(row, "failed", f"{r.status_code}")
            return f"Not done: Home Assistant refused ({r.status_code}): {_error(r)} Nothing was removed."
        _outbox_done(row, "succeeded")
        return f"{WRITE_OK_PREFIX} your {kind} \"{routine_id}\" is removed."

    def _switch(kind: str, routine_id: str, on: bool) -> str:
        if kind != "automation":
            return "Not done: only an automation is switched on or off; a script or a scene just exists."
        if not _ID.match(routine_id):
            return BAD_ID
        if not is_own(routine_id):
            return _not_yours(kind, routine_id, "switch")
        r = http.get(f"{base}/api/states", headers=headers)
        if r.status_code != 200:
            return f"Not available: that FAILED — Home Assistant answered {r.status_code}. Nothing was changed."
        found = next((st for st in r.json() if str(st.get("entity_id", "")).startswith("automation.")
                      and (st.get("attributes") or {}).get("id") == routine_id), None)
        if found is None:
            return f"Not found: there is no automation \"{routine_id}\"."
        want = "on" if on else "off"
        if found.get("state") == want:
            return f"Already {want}: your automation \"{routine_id}\" was {want} before this. Nothing changed."
        row = _outbox({"op": "routine_switch", "id": routine_id, "on": on})
        try:
            r = http.post(f"{base}/api/services/automation/turn_{want}", headers=headers,
                          json={"entity_id": found["entity_id"]})
        except Exception as e:
            _outbox_done(row, "failed", type(e).__name__)
            if _sent(e):
                return (f"{MAY_HAVE_GONE} to Home Assistant broke ({type(e).__name__}) after the switch was "
                        f"sent, so your automation \"{routine_id}\" may or may not be {want}. List them to see.")
            return f"Not done: Home Assistant is unreachable right now ({type(e).__name__}). Nothing was changed."
        if r.status_code != 200:
            _outbox_done(row, "failed", f"{r.status_code}")
            return f"Not done: Home Assistant refused ({r.status_code}): {_error(r)}"
        _outbox_done(row, "succeeded")
        return f"{WRITE_OK_PREFIX} your automation \"{routine_id}\" is switched {want}."

    @tool
    def house_routines(action: str, kind: str = "automation", id: str = "", name: str = "",
                       routine: dict | None = None) -> str:
        """Your own routines in the house: automations, scripts and scenes in Home Assistant. This is
        Home Assistant's own editor, with your own account. Build one when something should happen on
        its own in the house: a trigger and what follows, a set of steps to run, a set of states to
        recall.

        action: "list" (every routine of that kind in the house, yours marked), "read" (one routine's
          full config, anyone's: read others to learn how the house is wired and to avoid making a
          second one of something), "save" (make one of yours, or replace one of yours),
          "remove" (one of yours), "on" / "off" (switch an automation of yours).
        kind: "automation", "script" or "scene".
        id: which routine, for read, remove, on, off, and for save when you are replacing one of yours.
        name: for save, when it is new: what to call it. Its id is made from the name.
        routine: for save: the routine as Home Assistant stores it. An automation has "triggers",
          "conditions", "actions", and may have "description" and "mode"; a script has "sequence";
          a scene has "entities". Read an existing one first if you are unsure of the shape. Home
          Assistant checks it and its error comes back to you as it is.

        Yours are the ones this tool made (their id starts with "by_aerys_"). Anyone else's you can
        read; to change one of those, ask Kael. A routine's actions can't work the alarm, a lock or
        the garage door: those are never worked with nobody there. Watching one as a trigger is fine.
        When you make or change one, tell him what it does.
        """
        act, k = (action or "").strip().lower(), (kind or "automation").strip().lower()
        if k not in KINDS:
            return f"Not done: kind must be one of {', '.join(KINDS)}."
        rid = str(id or "").strip()
        if _OWN.match(rid.lower()):
            rid = rid.lower()                     # hers are lower-case; anyone else's id is read as written
        try:
            if act == "list":
                return _list(k)
            if act == "read":
                return _read(k, rid) if rid else "Not done: read needs an id (list shows them)."
            if act == "save":
                return _save(k, str(name or "").strip(), rid, routine)
            if act == "remove":
                return _remove(k, rid) if rid else "Not done: remove needs an id."
            if act in ("on", "off"):
                return _switch(k, rid, act == "on") if rid else "Not done: give the automation's id."
        except httpx.HTTPError as e:
            return f"Not available: Home Assistant is unreachable right now ({type(e).__name__})."
        except Exception as e:                    # never raise out of a tool: it would end her turn
            log.warning("house_routines failed", exc_info=True)
            return f"Not done: something went wrong here ({type(e).__name__}). Nothing more was changed."
        return 'Not done: action must be "list", "read", "save", "remove", "on" or "off".'

    return house_routines
