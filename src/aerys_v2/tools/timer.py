"""timer — the TIMER TOOL: start/check/change/cancel a NATIVE Home Assistant assist timer on
the ORIGINATING voice device, so the satellite's LED wheel spins and it rings
locally — identical UX to asking the Voice PE directly.

Why this exists (the honest gap Aerys flagged out loud, on voice, 2026-07-04):
the Voice PE satellite runs HA's native timer intent LOCALLY — ask it "set a 5
minute timer" and it acks, spins its LED wheel, and rings on-device. But the
Aerys brain INTERCEPTS the conversation (ha_custom_components/aerys_conversation
→ /ask) BEFORE HA's built-in intent handler ever sees the turn, so the brain had
no way to set a timer at all. She noticed the wall and said so. This tool is the
fix: it calls back into HA to start a native timer on the SAME device the user
spoke to.

n8n mapping: there is none — V1 never had a timer capability. This is net-new,
the first tool that reproduces a built-in HA voice behavior from the brain side.

How the LED wheel gets to spin (HA 2026.7 contract, confirmed read-only against
HA Green): HA's `POST /api/intent/handle` accepts a `device_id` and forwards it
into the intent, and the `HassStartTimer` handler REFUSES (TimersNotSupportedError)
unless that device_id is a registered timer device — i.e. exactly a satellite that
shows the ring. So targeting the originating device_id is both what makes the
wheel spin AND a built-in honesty gate: a non-satellite device_id fails loudly,
never silently pretends. The device_id rides the per-call identity that the
aerys_conversation component already threads through /ask (state.Identity.device_id),
and this tool reads it via RunnableConfig injection — hidden from the model, so
the model never has to (and never can) guess which device it's on.

Contracts every tool here obeys (same as tools/home_control.py, tools/web_search.py):

1. HONEST FAILURE — every error path returns a plain STRING the model must relay.
   NEVER raise out of a tool: an exception inside a ToolNode kills the whole
   action turn (the V1 failed-webhook-kills-execution outage mode). HA
   unreachable, an error IntentResponse, an unparseable duration — all come back
   as honest strings.
   A request that left and got no answer is "MAY HAVE GONE", never a failure.
2. FEEDBACK BY DEVICE — a successful CANCEL returns a string leading with
   WRITE_OK_PREFIX ("Done:"), the same signal home_control uses, so service.py's
   silent-success rule skips a redundant spoken follow-up. A successful START does
   NOT: the LED ring is VPE-only, so on every other satellite a silent success is
   zero feedback — START confirms the duration OUT LOUD (which also lets a
   mis-heard number be caught by ear), the only fleet-wide feedback channel.
3. GRACEFUL DEGRADE — on the text/DM path there is no originating satellite
   (device_id absent). The tool can't show a ring there and says so honestly; if
   an ha_timer_fallback_entity is configured it starts that generic (non-visual)
   timer helper as a best-effort fallback and is honest that it won't ring on a
   speaker or show a light.
"""

import logging
import re
from typing import Callable

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from aerys_v2.state import identity_from_config
from aerys_v2.tools.home_control import LOOK_TIMEOUT_S, MAY_HAVE_GONE, WRITE_OK_PREFIX, may_have_gone

log = logging.getLogger(__name__)

# A timer intent call is quick; a hung HA must fail the turn, never stall the
# caller (same safety-rail reasoning as home_control's 10s client timeout).
TIMER_TIMEOUT_S = 10.0

# The native intents. HassStartTimer starts a device-scoped assist timer (LED
# wheel); the others find a running one the way Home Assistant's own voice does: by its
# name, else the only one there is, else the one on the device that asked (12/24).
INTENT_START = "HassStartTimer"
INTENT_CANCEL = "HassCancelTimer"
INTENT_STATUS = "HassTimerStatus"
INTENT_CHANGE = {"more": "HassIncreaseTimer", "less": "HassDecreaseTimer",
                 "pause": "HassPauseTimer", "resume": "HassUnpauseTimer"}
#: Other words she may use for the same action.
_SAME_ACTION = {"add": "more", "extend": "more", "increase": "more", "decrease": "less", "shorten": "less",
                "unpause": "resume", "continue": "resume", "check": "status", "list": "status", "stop": "cancel"}

# --- reading a length -------------------------------------------------------------------------------
# 12/24: the old reader added up what it knew and dropped the rest, so "an hour and a quarter" rang after an hour and
# "1/2 hour" set two. Now every word has to be accounted for; anything left over and the length is asked for again.
_ONES = {w: n for n, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen".split(), 1)}
_TENS = {w: n * 10 for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_NUMBER_WORD = re.compile(
    rf"\b(?:({'|'.join(_TENS)})(?:\s+({'|'.join(list(_ONES)[:9])}))?|({'|'.join(_ONES)}))\b")
_FRACTION = r"(?:1/2|1/4|3/4|3\s+quarters|(?:an?\s+|1\s+)?(?:half|quarter))"
_UNIT = r"(?P<unit{0}>hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)(?![a-z])"
# One amount and its unit: "5 minutes", "1h", "an hour", "half an hour", "3/4 of an hour", "2 1/2 hours",
# "two and a half hours"; then a fraction of that same unit said after it: "an hour and a quarter".
_PART = re.compile(
    rf"(?:(?P<only>{_FRACTION})|(?P<whole>\d+(?:\.\d+)?|an?\b)(?:\s+(?:and\s+)?(?P<frac>{_FRACTION}))?)"
    rf"(?:\s+of)?(?:\s+an?)?\s*{_UNIT.format('')}"
    rf"(?:\s+and\s+(?P<tail>{_FRACTION})(?!\s*(?:of\s+)?(?:an?\s+)?{_UNIT.format('2')}))?")
_JOIN = re.compile(r"(?:[\s,]+|and\b)+")
_FILLER = re.compile(r"\b(?:for|about|timer|please|in|more|extra|another(?=\s+\d))\b")


def _fraction(text: str | None) -> float:
    if not text:
        return 0.0
    if "3" in text:
        return 0.75
    return 0.25 if "4" in text or "quarter" in text else 0.5


def parse_duration(text: str) -> int | None:
    """Natural-language duration → whole seconds (>0), or None when any of it isn't understood.

    Handles '5 minutes', '5-minute', 'twenty minutes', '1h30m', '1.5 hours', 'an hour and fifteen minutes', halves
    and quarters said or written before or after the unit, '1 hour 30', and a bare number (read as minutes — the
    common 'set a 5 minute timer' shorthand). Anything left over is None, never a guess: the caller asks again.
    """
    t = (text or "").strip().lower().replace("½", " 1/2").replace("¼", " 1/4").replace("¾", " 3/4").replace("-", " ")
    t = _NUMBER_WORD.sub(lambda m: str(_TENS.get(m[1], 0) + _ONES.get(m[2] or m[3], 0)), t)
    t = re.sub(r"\.(?!\d)", " ", t)                                             # "10 min. 30 sec."
    t = re.sub(r"\banother\b", "a", _FILLER.sub(" ", t)).strip(" !?")
    t = re.sub(r"^an?\s+(?=\d)", "", t)                                        # "a 5 minute timer"
    if not t:
        return None
    total, at, last = 0.0, 0, ""
    while at < len(t):
        gap = _JOIN.match(t, at)
        if gap:
            at = gap.end()
            continue
        part = _PART.match(t, at)
        if part is None:
            bare = re.fullmatch(r"(\d+(?:\.\d+)?)", t[at:])
            if bare is None or last not in ("", "h"):
                return None
            total += float(bare[1]) * 60       # a bare number is minutes, alone or after the hours
            break
        whole = part["whole"]
        amount = (1.0 if whole in ("a", "an") else float(whole or 0)) + _fraction(part["frac"] or part["only"])
        amount += _fraction(part["tail"])
        last = part["unit"][0]
        total += amount * {"h": 3600, "m": 60, "s": 1}[last]
        at = part.end()
    secs = int(round(total))
    return secs if secs > 0 else None


def _hms(total: int) -> tuple[int, int, int]:
    """seconds → (hours, minutes, seconds)."""
    return total // 3600, (total % 3600) // 60, total % 60


def describe_duration(total: int) -> str:
    """Human 'X hour(s) Y minute(s) Z second(s)' for confirmation strings."""
    h, m, s = _hms(total)
    parts = []
    if h:
        parts.append(f"{h} hour" + ("s" if h != 1 else ""))
    if m:
        parts.append(f"{m} minute" + ("s" if m != 1 else ""))
    if s:
        parts.append(f"{s} second" + ("s" if s != 1 else ""))
    return " ".join(parts) if parts else "0 second"


def _intent_error_message(resp: object) -> str | None:
    """None if the IntentResponse succeeded; an honest message if it's an error.

    /api/intent/handle returns the bare IntentResponse.as_dict(): a top-level
    `response_type` ('action_done'/'query_answer'/'error'), the spoken text at
    speech.plain.speech, and (on errors) a code at data.code. HA catches
    IntentHandleError/MatchFailedError and returns them as an error response with
    HTTP 200, so a non-2xx never fires for those — we read the envelope."""
    if not isinstance(resp, dict):
        # A 200 whose body isn't a JSON object (a bare list, or literal null)
        # can't be a valid IntentResponse. Return an honest failure string rather
        # than let resp.get(...) raise AttributeError out of the tool — contract
        # #1: NEVER raise inside a ToolNode (it would kill the whole action turn).
        return "Home Assistant returned an unexpected response."
    if resp.get("response_type") != "error":
        return None
    speech = (((resp.get("speech") or {}).get("plain") or {}).get("speech") or "").strip()
    code = (resp.get("data") or {}).get("code")
    return speech or code or "the timer intent could not be handled"


def build_timer_tool(
    *,
    base_url: str,
    token: str,
    client: httpx.Client | None = None,
    fallback_entity: str | None = None,
    strip_push: Callable[[int | None, str, str, str], None] | None = None,
    mirror: Callable[[str | None, int | None, str], None] | None = None,
    speakers: dict[str, str] | None = None,
    room_of: Callable[[str], str | None] | None = None,
):
    """Close over the HA config and return the LangChain timer tool.

    Everything injectable, same seam as build_home_control_tool: tests pass an
    httpx.Client on a MockTransport; the factory passes settings.ha_base_url /
    ha_token (reused from the home-control half — the timer needs the same HA
    door). fallback_entity is an optional generic `timer.*` helper for the
    no-device (text/DM) path; None = honest refusal there instead.

    strip_push (panel.TimerStrip) mirrors the timer onto the desk panel's top
    strip: (seconds, desc, label, device) on a successful start, (None, "", label,
    device) on a successful cancel. Optional and fail-open — a dark panel costs nothing.

    mirror (timer_mirror.build_timer_mirror) writes a DEVICE timer where a wall
    screen can read it: (device_id, seconds, label) on a successful start,
    (device_id, None, label) on a successful cancel. It decides itself which
    devices count. Optional and fail-open, and never called for the no-device
    fallback (that one rings nowhere, so a wall showing it would mislead).

    speakers (device_id -> satellite entity, HA_SATELLITE_MAP) and room_of (device_id -> its room's name in Home
    Assistant) let a room name stand for its speaker, for someone who types (12/24).
    """
    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    http = client or httpx.Client(timeout=TIMER_TIMEOUT_S)

    def _strip(seconds: int | None, desc: str = "", label: str = "", device: str = "") -> None:
        if strip_push is None:
            return
        try:
            strip_push(seconds, desc, label, device)
        except Exception:  # never let the panel cost a timer turn
            log.debug("timer strip push failed (harmless)", exc_info=True)

    def _mirror(device_id: str | None, seconds: int | None, label: str = "") -> None:
        if mirror is None:
            return
        try:
            mirror(device_id, seconds, label)
        except Exception:  # never let a wall screen cost a timer turn
            log.debug("timer mirror failed (harmless)", exc_info=True)

    def _intent(intent_name: str, data: dict, device_id: str | None, timeout: float = TIMER_TIMEOUT_S):
        """POST a native timer intent: (the answer, an honest error string or None, the break when it may have gone).
        Never raises — httpx failures become strings."""
        body = {"name": intent_name, "data": data}
        if device_id:
            body["device_id"] = device_id
        try:
            r = http.post(f"{base}/api/intent/handle", headers=headers, json=body, timeout=timeout)
            r.raise_for_status()
            resp = r.json()
        except (httpx.HTTPError, ValueError) as e:
            broke = type(e).__name__ if isinstance(e, httpx.HTTPError) and may_have_gone(e) else ""
            return None, f"Home Assistant is unreachable right now ({e}).", broke
        return resp, _intent_error_message(resp), ""

    def _running() -> list[dict] | None:
        """Every timer in the house, as Home Assistant counts them now; None when it doesn't say."""
        resp, err, _ = _intent(INTENT_STATUS, {}, None, timeout=LOOK_TIMEOUT_S)
        rows = ((resp or {}).get("speech_slots") or {}).get("timers") if not err and isinstance(resp, dict) else None
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else None

    def _room(device_id: str) -> str:
        """What a speaker is called: its room in Home Assistant, else the words of its entity id."""
        named = room_of(device_id) if room_of else None
        return named or (speakers or {}).get(device_id, "").split(".", 1)[-1].replace("_", " ")

    def _speaker(device_id: str) -> str:
        name = _room(device_id)
        return name if re.search(r"speaker|satellite", name) else f"{name} speaker"

    def _speaker_in(room: str) -> tuple[str | None, str | None]:
        """(the speaker's device id, None) for a room he named, or (None, what to tell him)."""
        words = {w for w in re.findall(r"\w+", room.lower())} - {"the", "speaker", "room's", "in", "on"}
        names = {d: _room(d) for d in speakers or {}}
        hits = [d for d, n in names.items() if words and words <= set(re.findall(r"\w+", n.lower()))]
        if len(hits) == 1:
            return hits[0], None
        listed = ", ".join(sorted(n for d, n in names.items() if n and (not hits or d in hits))) or "none are set up"
        if hits:
            return None, f"More than one speaker fits '{room}' ({listed}); which one?"
        return None, f"I don't know a speaker in '{room}'. The ones I can set a timer on: {listed}."

    def _named(row: dict) -> str:
        return f"'{row['name']}' timer" if row.get("name") else "timer"

    def _left(row: dict) -> int:
        try:
            return max(0, int(row.get("total_seconds_left")))
        except (TypeError, ValueError):
            return 0

    def _say(rows: list[dict], here: str | None) -> str:
        """The running timers, one after the other: which, where, how long."""
        out = []
        for row in rows:
            device = str(row.get("device_id") or "")
            place = " on this speaker" if here and device == here else (
                f" on the {_speaker(device)}" if device and _room(device) else "")
            paused = "" if row.get("is_active", True) else ", paused"
            out.append(f"{_named(row)}{place}: {describe_duration(_left(row))} left{paused}")
        return "; ".join(out)

    def _which(rows: list[dict] | None, label: str, device: str | None) -> list[dict]:
        """The rows a name, or else a speaker, picks out."""
        rows = rows or []
        if label:
            return [r for r in rows if str(r.get("name") or "").strip().casefold() == label.casefold()]
        return [r for r in rows if device and r.get("device_id") == device] or rows

    def _meant(rows: list[dict] | None, label: str, device: str | None, act: str) -> dict | None:
        """The one timer an act will reach, by Home Assistant's own rules (its name, then the only one that fits, then the
        one on the asking speaker), or None when that can't be told from here."""
        fits = [r for r in rows or [] if not label or str(r.get("name") or "").strip().casefold() == label.casefold()]
        if act in ("pause", "resume"):
            fits = [r for r in fits if bool(r.get("is_active", True)) == (act == "pause")] or (fits if label else [])
        if len(fits) != 1:
            fits = [r for r in fits if device and r.get("device_id") == device]
        return fits[0] if len(fits) == 1 else None

    def _again(target: dict, rows: list[dict]) -> dict | None:
        """The same timer in a newer list: by Home Assistant's id for it, else its name and speaker."""
        for key in (("id",), ("name", "device_id")):
            if all(k in target for k in key):
                return next((r for r in rows if all(r.get(k) == target[k] for k in key)), None)
        return None

    def _didnt(what: str, err: str, here: str | None) -> str:
        """An act Home Assistant answered no to. "Not found" and "more than one" are answers, not failures: they come
        with what is running; anything else says FAILED, the word turns.py records (12/24)."""
        if err.startswith("Home Assistant is unreachable"):
            return f"I couldn't {what} — {err}"
        if re.search(r"not found|multiple|no timers?\b", err, re.I):
            rows = _running()
            now = "" if rows is None else (f" Running now: {_say(rows, here)}." if rows else " No timers are running.")
            return f"I couldn't {what} — Home Assistant said: {err}.{now}"
        return f"I couldn't {what}: that FAILED — Home Assistant said: {err}"

    def _maybe(broke: str, what: str, here: str | None) -> str:
        """Sent, no answer: a maybe, with what is running now so she needn't guess."""
        rows = _running()
        now = ("I can't see the running timers either" if rows is None
               else f"running now: {_say(rows, here)}" if rows else "no timer shows as running")
        return (f"{MAY_HAVE_GONE} to Home Assistant broke ({broke}) after {what} was sent; {now}. Say that, and look "
                "with status before sending it again.")

    def _fallback_service(service: str, body: dict) -> str | None:
        """Best-effort generic timer helper (no LED wheel). Honest error string
        or None on success; never raises."""
        try:
            r = http.post(
                f"{base}/api/services/timer/{service}", headers=headers, json=body
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            return f"Home Assistant is unreachable right now ({e})."
        return None

    @tool
    def timer(
        action: str,
        duration: str = "",
        name: str = "",
        room: str = "",
        config: RunnableConfig = None,
    ) -> str:
        """Start, check, change or cancel a kitchen/countdown TIMER on a voice speaker.

        CALL THIS TOOL whenever the user asks to set, start, or cancel a timer, how
        long is left on one, or to add time — e.g. "set a 5 minute timer", "start a
        timer for 10 minutes", "how long is left on the pasta?", "add five minutes",
        "pause the timer", "cancel my timer". This is a real device timer: it shows
        the ring/LED on the voice satellite and rings there when it's done, exactly
        like asking the speaker directly.

        action: "start", "status" (every running timer and the time left), "more"
        (add time), "less" (take time off), "pause", "resume" or "cancel".
        duration: for start, more and less, the length in plain words — "5 minutes",
        "90 seconds", "1 hour 30 minutes", "an hour". Leave empty otherwise.
        name: optional label the user gave the timer, e.g. "pasta" or "laundry".
        room: only when the user names a room ("on the kitchen speaker"): that
        room's speaker is used.

        Without a room the tool targets the speaker the user is talking to — NEVER
        ask which device, and NEVER pass a device or entity id. Someone typing has no
        speaker: a new timer then needs a room; the other actions find the timer by
        themselves. Relay what the tool says; don't claim a timer is running unless
        it says so.
        """
        act = action.strip().lower()
        act = _SAME_ACTION.get(act, act)
        label = name.strip()
        device_id = here = identity_from_config(config).get("device_id")

        if act not in ("start", "cancel", "status", *INTENT_CHANGE):
            return (
                f"Unknown timer action {action!r}. Valid actions: start, status, more, less, pause, resume, cancel."
            )
        if room.strip():
            device_id, problem = _speaker_in(room)
            if problem:
                return problem

        total = None
        if act in ("start", "more", "less"):
            total = parse_duration(duration)
            if total is None:
                return (
                    "I couldn't tell how long to set the timer for — say a duration "
                    "like '5 minutes', '90 seconds', or '1 hour 30 minutes'."
                )
        desc = describe_duration(total) if total else ""
        h, m, s = _hms(total or 0)
        named = f" '{label}'" if label else ""

        # ---- STATUS ---------------------------------------------------------
        if act == "status":
            rows = _running()
            if rows is None:
                return "Reading the timers FAILED — Home Assistant didn't say which are running, so I can't see the time left."
            if room.strip():
                rows = [r for r in rows if r.get("device_id") == device_id]
            found = _which(rows, label, None)
            if label and rows and not found:
                return f"No timer called '{label}' is running. Running: {_say(rows, here)}."
            if not found:
                return "No timers are running" + (f" on the {_speaker(device_id)}." if room.strip() else ".")
            return f"Running: {_say(found, here)}."

        # ---- START ----------------------------------------------------------
        slots = {k: v for k, v in (("hours", h), ("minutes", m), ("seconds", s)) if v}
        if label:
            slots["name"] = label
        if act == "start":
            if device_id:
                _, err, broke = _intent(INTENT_START, slots, device_id)
                on = f" on the {_speaker(device_id)}" if room.strip() else ""
                if broke:
                    # 12/24: no answer isn't no timer (a second ask set a second one). The list says which.
                    started = [r for r in _which(_running(), label, device_id)
                               if r.get("device_id") == device_id and total - 30 <= _left(r) <= total]
                    if not started:
                        return _maybe(broke, f"the {desc}{named} timer", here)
                elif err:
                    # Includes the "device does not support timers" case (a
                    # non-satellite device_id) — relayed honestly, never faked.
                    return _didnt(f"start the{named} timer", err, here)
                _strip(total, desc, label, device_id)
                _mirror(device_id, total, label)
                # NO WRITE_OK_PREFIX on START: a timer has no universal visual — the
                # LED ring is VPE-only, so on every other satellite a silent success
                # is zero feedback. START confirms OUT LOUD, duration included, so a
                # mis-heard "15" vs "50" is catchable by ear. (Cancel stays silent on
                # success — nothing ambiguous to hear-check there.)
                return f"Timer set for {desc}{named}{on} — starting now."

            # No originating device (text/DM/CLI): best-effort, and honest.
            if fallback_entity:
                err = _fallback_service(
                    "start",
                    {"entity_id": fallback_entity, "duration": f"{h:02d}:{m:02d}:{s:02d}"},
                )
                if err:
                    return f"I couldn't start the fallback timer — {err}"
                _strip(total, desc, label)
                return (
                    f"Heads up — I don't know which voice device you're on, so I "
                    f"can't set a timer that rings on a speaker or shows a light. I "
                    f"started a background {desc} timer instead; you'll only see it "
                    f"in Home Assistant."
                )
            rooms = ", ".join(sorted(filter(None, (_room(d) for d in speakers or {}))))
            return (
                "I can only set a timer that rings on a voice device, and from here "
                "I can't tell which device you're on — "
                + (f"name a room ({rooms}) and it rings there, or " if rooms else "")
                + "ask me out loud on a voice satellite and the timer will show and ring there."
            )

        # ---- CANCEL, MORE, LESS, PAUSE, RESUME ------------------------------
        # Look first (12/24): which timer this reaches decides whose wall and strip change and what is said, and it may
        # run in another room than the one he speaks in.
        rows = _running()
        if room.strip() or not device_id:
            # A room he named must be the room it happens in (Home Assistant would take the only timer in the house),
            # and someone typing has no speaker of his own.
            if room.strip() and rows is not None and not _which(
                    [r for r in rows if r.get("device_id") == device_id], label, None):
                return (f"There's no{named} timer on the {_speaker(device_id)}. "
                        + (f"Running: {_say(rows, here)}." if rows else "No timers are running."))
            if not device_id and not rows:
                if act == "cancel" and fallback_entity:
                    err = _fallback_service("cancel", {"entity_id": fallback_entity})
                    if err:
                        return f"I couldn't cancel the fallback timer — {err}"
                    _strip(None)
                    return "Cancelled the background timer in Home Assistant."
                if rows is None:
                    return (
                        "I can't tell which voice device you're on from here, so there's no "
                        "device timer for me to change — ask me on the satellite the timer is "
                        "running on."
                    )
                return "No timers are running."
        target = _meant(rows, label, device_id, act)
        ran_on = str((target or {}).get("device_id") or "") or device_id
        elsewhere = f" on the {_speaker(ran_on)}" if ran_on and _room(ran_on) and (
            room.strip() or (here and ran_on != here)) else ""

        verb = {"cancel": "cancel", "more": f"add {desc} to", "less": f"take {desc} off", "pause": "pause",
                "resume": "resume"}[act]
        _, err, broke = _intent(INTENT_CHANGE.get(act, INTENT_CANCEL), slots, device_id)
        if broke:
            return _maybe(broke, f"the ask to {verb} the{named} timer", here)
        if err:
            return _didnt(f"{verb} the{named} timer", err, here)
        if act == "cancel":
            _strip(None, "", label, ran_on or "")
            _mirror(ran_on, None, label)
            where = elsewhere or (" on your device" if here and ran_on == here else "")
            return f"{WRITE_OK_PREFIX} cancelled the{named} timer{where}."
        # What the timer says now, so the time left is read, never worked out.
        after = _running() if target else None
        row = _again(target, after) if after is not None else None
        if act == "less" and after is not None and row is None:
            own = str(target.get("name") or "")
            _strip(None, "", own, ran_on or "")
            _mirror(ran_on, None, own)
            return f"{WRITE_OK_PREFIX} {desc} taken off, and that was all it had left: the{f' {own!r}' if own else ''} timer{elsewhere} has ended."
        left = describe_duration(_left(row)) if row else ""
        if row:
            own, on_device = str(row.get("name") or ""), str(row.get("device_id") or device_id or "")
            named = f" '{own}'" if own else named
            for tell in (lambda secs: _strip(secs, left if secs else "", own, on_device),
                         lambda secs: _mirror(on_device, secs, own)):
                tell(None)
                if row.get("is_active", True) and _left(row):
                    tell(_left(row))
        if act in ("more", "less"):
            changed = f"{desc} {'added' if act == 'more' else 'taken off'}"
            return (f"Timer set for {left} from now{named}{elsewhere}, with {changed}." if left
                    else f"{WRITE_OK_PREFIX} {changed}, on the{named} timer.")
        state = "paused" if act == "pause" else "running again"
        return f"{WRITE_OK_PREFIX} the{named} timer{elsewhere} is {state}" + (f", {left} left." if left else ".")

    return timer


# Type alias kept parallel with home_control.ConnFactory for readers wiring the
# factory (the timer needs no DB seam — no outbox: a timer is HA-durable, not a
# brain write, and HA already owns the countdown state).
TimerBuilder = Callable[..., object]
