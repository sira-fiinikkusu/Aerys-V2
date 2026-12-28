"""When the plan cannot answer her: the API key, up to a monthly amount (Chris, 2026-12-22).

"this would only happen if oauth went down?" -- yes: only when the plan's sign-in fails or its usage limit is
reached. A slow reply, a crashed CLI process or an outage of the API itself never comes here (the key could not
answer in an outage either): those go to the local models, as before. Off unless PLAN_KEY_MONTHLY_USD is set.

What it has used is counted per day in v2_model_usage (tier USED, in thousandths of a dollar), shared by every
container. When the count cannot be read, or the month's amount is used, the key is not asked: she goes to the
local models, exactly as she would without this module.

Only a turn where someone is talking to her may use it (Chris, the same evening: "i really dont wanna do more than we
need to on API"): her sleep, briefs, sittings, wake-ups and notices never do.
"""

import logging
import math
import re
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

LIMIT, SIGN_IN, BUSY = "limit", "sign_in", "busy"
FLAG = "plan_key_fallback"              # in v2_turns.degraded: this turn was answered on the key
USED, TOLD = "plan_key_mills", "plan_key_told"
HIS_DAY = ZoneInfo("America/New_York")
RECHECK_LIMIT_S, RECHECK_SIGN_IN_S, RECHECK_BUSY_S = 1800, 600, 120      # how long before the plan is asked again

#: US dollars per million tokens: (input, 5-minute cache write, cache read, output). Anthropic's price list, 2026-12-22.
PRICES = {
    "claude-sonnet-5-5": (2.0, 2.5, 0.10, 10.0),
    "claude-sonnet-5-6": (2.0, 2.5, 0.10, 10.0),
    "claude-opus-5-5": (4.0, 5.0, 0.20, 20.0),
    "claude-opus-5-6": (4.0, 5.0, 0.20, 20.0),
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),
}
#: Haiku 5.5 costs five times as much for a prompt over this many tokens.
LONG_PROMPT, LONG_FACTOR = {"claude-haiku-5-5": 100_000}, 5
#: A model this list does not know is counted at the dearest price, so the amount is never passed by surprise.
DEAREST = (10.0, 20.0, 1.0, 50.0)

_SIGN_IN = re.compile(r"failed to authenticate|not logged in|invalid (?:bearer token|api key)|"
                      r"oauth token (?:has )?(?:expired|been revoked|revoked)|api error: 401\b|"
                      r"oauth authentication is (?:currently )?not (?:allowed|supported)", re.I)
#: The CLI's words for a passing hiccup: "Server is temporarily limiting requests (not your usage limit)".
_NOT_THE_LIMIT = re.compile(r"\(?not your usage limit\)?", re.I)
_BUSY = re.compile(r"temporarily limiting requests|api error: 429\b|rate_limit_error", re.I)
#: A used-up plan, in the CLI's own words (read out of 2.1.292). "<model> requires usage credits" is not one: that model
#: was never in the plan.
_LIMIT = re.compile(r"(?:hit|reached) your [\w' -]*(?:limit|budget)|out of (?:extra )?usage\b|"
                    r"(?:session|usage|weekly) limit reached|usage limit", re.I)


def says_used_up(text: str) -> bool:
    """TEXT holds the CLI's words for a used-up plan."""
    return bool(_LIMIT.search(text or ""))


def someone_is_talking() -> bool:
    """True inside service.ask(), the one door a person's turn comes in by; its flags are set nowhere else."""
    from aerys_v2.factory import TURN_FLAGS

    return TURN_FLAGS.get() is not None


def refusal_kind(detail: str, *, status: int | None = None, meter: dict | None = None) -> str | None:
    """LIMIT, SIGN_IN, BUSY (a bare "too many requests": the plan won't take her now, but nothing says it is used up),
    or None for anything else. Read from the CLI's own error result, never from her words."""
    detail, passing = _NOT_THE_LIMIT.subn("", detail or "")
    if status == 401 or _SIGN_IN.search(detail):
        return SIGN_IN
    if _LIMIT.search(detail):
        return LIMIT
    if passing:
        return BUSY             # in so many words, whatever the meter says
    # The meter also says "rejected" while the plan still answers on extra usage, and an overloaded API is an
    # outage whatever the meter says (review of 052ff11).
    meter = meter or {}
    outage = (status or 0) >= 500 or re.search(r"api error: 5\d\d\b", detail, re.I)
    if meter.get("status") == "rejected" and not outage and not str(meter.get("overage_status") or "").startswith("allowed"):
        return LIMIT
    if status == 429 or (not outage and _BUSY.search(detail)):
        return BUSY
    return None


def cost_mills(model: str, usage: dict | None) -> int:
    """One call's price in thousandths of a dollar, rounded up. usage = LangChain's usage_metadata."""
    fresh, write, read, out = PRICES.get(model, DEAREST)
    usage = usage or {}
    detail = usage.get("input_token_details") or {}
    cached = int(detail.get("cache_read") or 0)
    written = max(int(detail.get("cache_creation") or 0),
                  sum(int(detail.get(k) or 0) for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")))
    prompt = int(usage.get("input_tokens") or 0)
    plain = max(0, prompt - cached - written)
    usd = (plain * fresh + written * write + cached * read + int(usage.get("output_tokens") or 0) * out) / 1e6
    if prompt > LONG_PROMPT.get(model, math.inf):
        usd *= LONG_FACTOR
    return math.ceil(usd * 1000)


def guessed_usage(messages: list, said: str) -> dict:
    """For a call that broke off before its usage came: about three characters a token, on the high side, the whole
    prompt counted as written to the cache."""
    prompt = sum(len(str(getattr(m, "content", m))) for m in messages) // 3
    return {"input_tokens": prompt, "output_tokens": len(said) // 3, "input_token_details": {"cache_creation": prompt}}


def cycle_start(today: date, day: int) -> date:
    """The first day of the credit's current month: the last DAY-of-the-month on or before today."""
    if today.day >= day:
        return today.replace(day=day)
    return (today.replace(day=1) - timedelta(days=1)).replace(day=day)


class Ledger:
    """The month's count, in the brain's own database."""

    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self):
        import psycopg
        return psycopg.connect(self.dsn, connect_timeout=3, options="-c statement_timeout=3000")

    def used(self, since: date) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT COALESCE(SUM(call_count), 0) FROM v2_model_usage WHERE tier = %s AND day >= %s",
                        (USED, since))
            return int(cur.fetchone()[0])

    def add(self, day: date, mills: int) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("INSERT INTO v2_model_usage (day, tier, call_count) VALUES (%s, %s, %s) "
                        "ON CONFLICT (day, tier) DO UPDATE SET "
                        "call_count = v2_model_usage.call_count + EXCLUDED.call_count, updated_at = now()",
                        (day, USED, mills))

    def first_today(self, day: date, kind: str) -> bool:
        """True for the one container that gets to tell him about this kind of no today."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("INSERT INTO v2_model_usage (day, tier, call_count) VALUES (%s, %s, 1) "
                        "ON CONFLICT (day, tier) DO UPDATE SET call_count = 1, updated_at = now() "
                        "WHERE v2_model_usage.call_count = 0 RETURNING day", (day, f"{TOLD}_{kind}"))
            return cur.fetchone() is not None

    def not_told(self, day: date, kind: str) -> None:
        """The message did not go out: the next turn may try again."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("UPDATE v2_model_usage SET call_count = 0 WHERE day = %s AND tier = %s", (day, f"{TOLD}_{kind}"))


@dataclass
class PlanKey:
    """Whether the key may answer now, what it has used, and which models the plan is refusing."""

    ledger: Any
    monthly_usd: float
    cycle_day: int = 7
    build: Callable[[str], Any] = None          # model name -> the metered chat model
    tell: Callable[[str], None] | None = None   # one line to Chris
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    _out: dict = field(default_factory=dict)    # model -> (when to ask the plan again, the kind of no)
    _unwritten: int = 0                         # used, but not yet in the database
    _used_up: bool = False                      # why room() last said no: the amount, not an unreadable count
    _lock: Any = field(default_factory=threading.Lock)
    _writing: Any = field(default_factory=threading.Lock)

    def plan_is_out(self, model: str) -> str | None:
        """The kind of no the plan gave a moment ago, while it still stands; None = ask the plan."""
        until, kind = self._out.get(model, (None, None))
        return kind if until is not None and self.now() < until else None

    def refused(self, model: str, kind: str, resets_at: Any = None) -> None:
        """The plan said no. Later calls skip it until it may be back, instead of waiting on a no each time."""
        wait = self.now() + timedelta(seconds={SIGN_IN: RECHECK_SIGN_IN_S, BUSY: RECHECK_BUSY_S}.get(kind, RECHECK_LIMIT_S))
        try:
            back = datetime.fromtimestamp(float(resets_at), timezone.utc)
        except (TypeError, ValueError, OverflowError, OSError):
            back = None
        self._out[model] = (min(wait, back) if back is not None and kind == LIMIT else wait, kind)

    def answered(self, model: str) -> None:
        self._out.pop(model, None)

    def room(self) -> bool:
        """May the key be asked? No whenever that cannot be known."""
        self._used_up = False
        try:
            used = self.ledger.used(cycle_start(self.now().date(), self.cycle_day)) + self._unwritten
        except Exception as exc:  # noqa: BLE001 - an unreadable count means no
            log.warning("plan_key: this month's count could not be read (%s); not using the key", type(exc).__name__)
            return False
        if used >= self.monthly_usd * 1000:
            log.warning("plan_key: this month's $%.2f is used; not using the key", self.monthly_usd)
            self._used_up = True
            return False
        return True

    def spent(self, model: str, usage: dict | None) -> None:
        """Counted at once (room() sees it), written off the turn's own thread: a slow database never holds her up."""
        with self._lock:
            self._unwritten += cost_mills(model, usage)
        self._aside(self._write)

    def _write(self) -> None:
        with self._writing:
            owed = self._unwritten
            if not owed:
                return
            try:
                self.ledger.add(self.now().date(), owed)
            except Exception as exc:  # noqa: BLE001 - kept, counted by room(), and written with the next one
                log.warning("plan_key: %d thousandths of a dollar not written yet (%s)", owed, type(exc).__name__)
                return
            with self._lock:
                self._unwritten -= owed

    @staticmethod
    def _aside(work: Callable, *args: Any) -> None:
        threading.Thread(target=work, args=args, name="plan-key", daemon=True).start()

    def note(self, model: str, kind: str) -> None:
        """The key answered this turn: mark its record, and tell him once a day."""
        from aerys_v2.factory import TURN_FLAGS

        log.warning("plan_key: the plan cannot answer (%s); %s answered on the API key", kind, model)
        flags = TURN_FLAGS.get()
        if flags is not None:
            flags.add(FLAG)
        if self.tell is not None and kind != BUSY:          # a passing "too many requests" is nothing he must know
            self._aside(self._tell, kind)

    def no_room(self, kind: str) -> None:
        """The plan has just said no in this very turn and room() said no too: tell him, if it's the amount that is used.
        Never for a passing "too many requests", nor before the plan was asked (it may be back)."""
        if self._used_up and kind != BUSY and self.tell is not None:
            self._aside(self._tell_used_up, kind)

    def _tell_used_up(self, kind: str) -> None:
        """Once a month for each kind: she is on the small local models meanwhile, and a sign-in is his to fix."""
        start = cycle_start(self.now().date(), self.cycle_day)
        again = cycle_start(start + timedelta(days=31), self.cycle_day)
        why = ("The Claude plan has hit its usage limit" if kind == LIMIT
               else "My sign-in to the Claude plan stopped working (that one needs you)")
        self._say(start, f"used_up_{kind}", f"{why}, and this month's ${self.monthly_usd:.0f} for the API key is used. Until "
                  f"the plan works again I'm on the small local models: house controls and simple talk. The amount "
                  f"starts again {again:%B} {again.day}.")

    def _say(self, day: date, kind: str, text: str) -> None:
        """TEXT to him, once for (day, kind) whichever container gets there first; tried again if it didn't go out."""
        try:
            if not self.ledger.first_today(day, kind):
                return
            try:
                self.tell(text)
            except Exception:
                self.ledger.not_told(day, kind)
                raise
        except Exception:  # noqa: BLE001 - a notice never costs her a turn
            log.warning("plan_key: could not tell him", exc_info=True)

    def _tell(self, kind: str) -> None:
        try:
            used = (self.ledger.used(cycle_start(self.now().date(), self.cycle_day)) + self._unwritten) / 1000
            why = ("The Claude plan has hit its usage limit" if kind == LIMIT
                   else "My sign-in to the Claude plan stopped working")
        except Exception:  # noqa: BLE001 - a notice never costs her a turn
            log.warning("plan_key: this month's count could not be read for the notice", exc_info=True)
            return
        self._say(self.now().astimezone(HIS_DAY).date(), kind,
                  f"{why}, so I'm answering on the API key for now. I go back to the plan by myself once it works again. "
                  f"Used so far this month: ${used:.2f} of ${self.monthly_usd:.0f}.")


_ONE: dict[tuple, PlanKey] = {}
_ONE_LOCK = threading.Lock()


def plan_key_for(settings) -> PlanKey | None:
    """The process's one PlanKey, or None when it is off."""
    usd = float(getattr(settings, "plan_key_monthly_usd", 0) or 0)
    dsn = getattr(settings, "database_url", None)
    if usd <= 0:
        return None
    if not dsn:
        log.warning("plan_key: PLAN_KEY_MONTHLY_USD is set but there is no DATABASE_URL to count in; staying off")
        return None
    dsn = dsn.get_secret_value() if hasattr(dsn, "get_secret_value") else str(dsn)
    with _ONE_LOCK:
        made = _ONE.get((dsn, usd, settings.plan_key_cycle_day))
        if made is None:
            from aerys_v2.anthropic_model import build_metered_model
            from aerys_v2.factory import discord_dm_notify_for

            def build(model: str):
                return build_metered_model(settings, model=model, api_key=settings.anthropic_api_key, max_tokens=8192,
                                           timeout=60.0, max_retries=1, cache_prefix=True)

            tell = discord_dm_notify_for(settings)
            if tell is None:
                log.warning("plan_key: no Discord token or owner id here, so he is not told from this process")
            made = _ONE[(dsn, usd, settings.plan_key_cycle_day)] = PlanKey(
                Ledger(dsn), usd, settings.plan_key_cycle_day, build=build, tell=tell)
        return made
