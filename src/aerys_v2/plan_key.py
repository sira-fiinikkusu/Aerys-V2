"""When the plan cannot answer her: the API key, up to a monthly amount (Chris, 2026-12-22).

"this would only happen if oauth went down?" -- yes: only when the plan's sign-in fails or its usage limit is
reached. A slow reply, a crashed CLI process or an outage of the API itself never comes here (the key could not
answer in an outage either): those go to the local models, as before. Off unless PLAN_KEY_MONTHLY_USD is set.

What it has used is counted per day in v2_model_usage (tier USED, in thousandths of a dollar), shared by every
container. When the count cannot be read, or the month's amount is used, the key is not asked: she goes to the
local models, exactly as she would without this module.
"""

import logging
import math
import re
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

log = logging.getLogger(__name__)

LIMIT, SIGN_IN = "limit", "sign_in"
FLAG = "plan_key_fallback"              # in v2_turns.degraded: this turn was answered on the key
USED, TOLD = "plan_key_mills", "plan_key_told"
RECHECK_LIMIT_S, RECHECK_SIGN_IN_S = 1800, 600      # how long before the plan is asked again

#: US dollars per million tokens: (input, 5-minute cache write, cache read, output). Anthropic's price list, 2026-12-22.
PRICES = {
    "claude-sonnet-5-5": (2.0, 2.5, 0.10, 10.0),
    "claude-sonnet-5-6": (2.0, 2.5, 0.10, 10.0),
    "claude-opus-5-5": (4.0, 5.0, 0.20, 20.0),
    "claude-opus-5-6": (4.0, 5.0, 0.20, 20.0),
}
#: A model this list does not know is counted at the dearest price, so the amount is never passed by surprise.
DEAREST = (10.0, 20.0, 1.0, 50.0)

_SIGN_IN = re.compile(r"failed to authenticate|not logged in|invalid (?:bearer token|api key)|"
                      r"oauth token (?:has )?(?:expired|been revoked|revoked)|api error: 40[13]\b|"
                      r"oauth authentication is (?:currently )?not (?:allowed|supported)", re.I)
_LIMIT = re.compile(r"hit your [\w ]*limit|(?:session|usage|weekly) limit reached|usage limit", re.I)


def refusal_kind(detail: str, *, status: int | None = None, meter: dict | None = None) -> str | None:
    """LIMIT, SIGN_IN, or None for anything else. Read from the CLI's own error result, never from her words."""
    if status in (401, 403) or _SIGN_IN.search(detail or ""):
        return SIGN_IN
    if (meter or {}).get("status") == "rejected" or _LIMIT.search(detail or ""):
        return LIMIT
    return None


def cost_mills(model: str, usage: dict | None) -> int:
    """One call's price in thousandths of a dollar, rounded up. usage = LangChain's usage_metadata."""
    fresh, write, read, out = PRICES.get(model, DEAREST)
    usage = usage or {}
    detail = usage.get("input_token_details") or {}
    cached = int(detail.get("cache_read") or 0)
    written = max(int(detail.get("cache_creation") or 0),
                  sum(int(detail.get(k) or 0) for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")))
    plain = max(0, int(usage.get("input_tokens") or 0) - cached - written)
    usd = (plain * fresh + written * write + cached * read + int(usage.get("output_tokens") or 0) * out) / 1e6
    return math.ceil(usd * 1000)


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
        return psycopg.connect(self.dsn, connect_timeout=3)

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

    def first_today(self, day: date) -> bool:
        """True for the one container that gets to tell him today."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("INSERT INTO v2_model_usage (day, tier, call_count) VALUES (%s, %s, 1) "
                        "ON CONFLICT (day, tier) DO NOTHING RETURNING day", (day, TOLD))
            return cur.fetchone() is not None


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
    _lock: Any = field(default_factory=threading.Lock)

    def plan_is_out(self, model: str) -> str | None:
        """The kind of no the plan gave a moment ago, while it still stands; None = ask the plan."""
        until, kind = self._out.get(model, (None, None))
        return kind if until is not None and self.now() < until else None

    def refused(self, model: str, kind: str, resets_at: Any = None) -> None:
        """The plan said no. Later calls skip it until it may be back, instead of waiting on a no each time."""
        wait = self.now() + timedelta(seconds=RECHECK_SIGN_IN_S if kind == SIGN_IN else RECHECK_LIMIT_S)
        try:
            back = datetime.fromtimestamp(float(resets_at), timezone.utc)
        except (TypeError, ValueError, OverflowError, OSError):
            back = None
        self._out[model] = (min(wait, back) if back is not None and kind == LIMIT else wait, kind)

    def answered(self, model: str) -> None:
        self._out.pop(model, None)

    def room(self) -> bool:
        """May the key be asked? No whenever that cannot be known."""
        try:
            used = self.ledger.used(cycle_start(self.now().date(), self.cycle_day)) + self._unwritten
        except Exception as exc:  # noqa: BLE001 - an unreadable count means no
            log.warning("plan_key: this month's count could not be read (%s); not using the key", type(exc).__name__)
            return False
        if used >= self.monthly_usd * 1000:
            log.warning("plan_key: this month's $%.2f is used; not using the key", self.monthly_usd)
            return False
        return True

    def spent(self, model: str, usage: dict | None) -> None:
        with self._lock:
            self._unwritten += cost_mills(model, usage)
            owed = self._unwritten
            try:
                self.ledger.add(self.now().date(), owed)
            except Exception as exc:  # noqa: BLE001 - kept, counted by room(), and written with the next one
                log.warning("plan_key: %d thousandths of a dollar not written yet (%s)", owed, type(exc).__name__)
                return
            self._unwritten -= owed

    def note(self, model: str, kind: str) -> None:
        """This turn is on the key: mark its record, and tell him once a day, off the turn's own thread."""
        from aerys_v2.factory import TURN_FLAGS

        log.warning("plan_key: the plan cannot answer (%s); %s is answering on the API key", kind, model)
        flags = TURN_FLAGS.get()
        if flags is not None:
            flags.add(FLAG)
        if self.tell is not None:
            threading.Thread(target=self._tell, args=(kind,), name="plan-key-tell", daemon=True).start()

    def _tell(self, kind: str) -> None:
        try:
            today = self.now().date()
            if not self.ledger.first_today(today):
                return
            used = self.ledger.used(cycle_start(today, self.cycle_day)) / 1000
            why = ("The Claude plan has hit its usage limit" if kind == LIMIT
                   else "My sign-in to the Claude plan stopped working")
            self.tell(f"{why}, so I'm answering on the API key for now. I go back to the plan by myself once it "
                      f"works again. Used so far this month: ${used:.2f} of ${self.monthly_usd:.0f}.")
        except Exception:  # noqa: BLE001 - a notice never costs her a turn
            log.warning("plan_key: could not tell him", exc_info=True)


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
                return build_metered_model(settings, model=model, api_key=settings.anthropic_api_key, max_tokens=4096,
                                           timeout=60.0, max_retries=1, cache_prefix=True)

            made = _ONE[(dsn, usd, settings.plan_key_cycle_day)] = PlanKey(
                Ledger(dsn), usd, settings.plan_key_cycle_day, build=build, tell=discord_dm_notify_for(settings))
        return made
