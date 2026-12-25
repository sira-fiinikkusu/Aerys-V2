"""Worker entrypoint — the batch jobs that run beside the Brain, not inside a turn.

Subcommands:
  extraction [--once] [--live]  — memory extraction (n8n 04-02 port; shadow/live)
  gaps-mine  [--once]           — capability-request miner (self-iteration, Phase A)
  email-watch [--once]          — her-inbox arrival pings (n8n 05-03 Gmail Trigger, IMAP rebuild)
  gaps       [--status] [--limit] — the owner READ path for mined gaps (/gaps)
  signals    [--window] [--quiet] — invariants over real traffic; the checks that
                                    would have caught the week of 2026-09-13
  gap-board                       — publish her own filed gaps to the shared board

n8n mapping: the Schedule Trigger node. `--once` is a manual "Execute Workflow"
click (one pass, exit code says whether anything landed); without it, APScheduler
runs the same pass on an interval — this is the process a future worker container
runs as PID 1, separate from the Brain's serve loop.

`--live` (extraction only) swaps the write target from shadow staging
(v2_memories_staging) to prod `memories`, via run_live_extraction()'s triage
(insert/update/replace) instead of run_extraction()'s append-only insert. Default
(no --live) is UNCHANGED shadow mode — this flag opt-INS into the two hard gates
(n8n-inactive, writer-lease held by 'brain'), never opts out of anything.

Wiring rule (matches factory.py): connections are opened HERE and injected — the
worker logic in extraction.py / capability_requests.py never connects on its own,
which is why their tests run offline. Fresh short connections per pass, same "pool
is a drop-in later" stance as the memory-context seam.
"""

import argparse
import json
import logging
import sys
from typing import Callable

from ..config import BootConfigError, Settings, run_boot_assertions
from ..services.memory import openrouter_embedder
from ..test_bodies import patterns_for as test_body_patterns
from .capability_requests import (
    GapMiningRefused,
    format_gaps,
    read_gaps,
    run_gap_mining,
)
from .extraction import anthropic_chat, openrouter_chat, run_extraction, run_live_extraction

log = logging.getLogger("aerys_v2.workers")


def _add_interval_job(scheduler, func, *, minutes: int):
    """Add ``func`` to ``scheduler`` on a fixed interval — scheduled, never paused.

    APScheduler v3 treats an EXPLICIT ``next_run_time=None`` as "add this job
    PAUSED" (BaseScheduler.add_job docstring: "pass ``None`` to add the job as
    paused"). A paused interval job never fires: empirically the worker ran ONE
    startup pass and then sat idle for 22h, silently killing both memory
    extraction and the gaps-miner cadence. The fix is to OMIT the kwarg entirely
    so the interval trigger computes the first fire at now+interval. Each caller
    still does one manual pass right before ``scheduler.start()`` for the
    immediate T0 run — so the net cadence is: immediate pass + every-interval
    passes, with no double-run at T0.

    Kept as a tiny seam so a unit test can prove the job lands SCHEDULED
    (next_run_time is not None) rather than paused.
    """
    return scheduler.add_job(func, "interval", minutes=minutes)


def extraction_llm(settings):
    """The extraction model: the Anthropic API by default (covered by the plan's
    monthly API credit since 2026-10-07), OpenRouter when EXTRACTION_BACKEND says so.
    Embeddings stay on OpenRouter either way; Anthropic has no embedding model."""
    if settings.extraction_backend == "anthropic":
        return anthropic_chat(settings.anthropic_api_key.get_secret_value(),
                              model=settings.extraction_anthropic_model)
    return openrouter_chat(
        settings.embeddings_api_key.get_secret_value(),
        model=settings.extraction_model,
        base_url=settings.embeddings_base_url,
    )


def stated_check(settings):
    """M1: the Jev check that lets a fact he states inside a question be kept. None (the old rule:
    nothing from a question line) without the TypeSafe key or with EXTRACTION_FACTS_IN_QUESTIONS off."""
    from .extraction import jev_stated_check

    key = getattr(settings, "typesafe_api_key", None)
    if not key or not getattr(settings, "extraction_facts_in_questions", True):
        return None
    return jev_stated_check(key.get_secret_value())


def _household_args(settings: Settings) -> dict:
    """#344: the household shelf's roster for the live writer, only when HOUSEHOLD_SHELF is on ({} = as before)."""
    if not getattr(settings, "household_shelf", False):
        return {}
    from aerys_v2.services.household import configure

    return {"household": configure(settings)}


_broken_passes = 0


def _pass_that_speaks(settings: Settings, *, live: bool) -> None:
    """One pass of the loop. The stall alarm sits at the end of a pass that FINISHES; one that broke (credit used up, a
    key refused, one odd group) was a line in a log, hour after hour, while nothing new was remembered (12/24)."""
    global _broken_passes
    try:
        _run_once(settings, live=live)
        _broken_passes = 0
    except Exception as e:
        _broken_passes += 1
        log.error("extraction pass broke (%d in a row)", _broken_passes, exc_info=True)
        if _stall_alarm is not None and _broken_passes in (STALL_PASSES, STALL_PASSES * 4, STALL_PASSES * 8):
            _stall_alarm(f"[aerys-extractor] her memory pass broke {_broken_passes} times in a row ({type(e).__name__}); "
                         "nothing new is remembered until it runs again.")


def _run_once(settings: Settings, *, live: bool = False) -> dict:
    """One pass: shadow staging by default, or prod triage when --live."""
    import psycopg

    llm = extraction_llm(settings)
    embedder = openrouter_embedder(settings.embeddings_api_key.get_secret_value())

    # prod aerys (READ-ONLY — the same belt-and-braces as factory's memory-context
    # connection) + aerys_v2 (v2_turns reads and every write). `with` commits the
    # staging transaction on clean exit, rolls back if the pass blew up mid-batch.
    # Turns said in a sealed room extract as private, always (extraction.seal_rows).
    sealed_rooms = frozenset(
        c.strip() for c in settings.discord_sealed_channel_ids.split(",") if c.strip()
    )
    bounded = {"connect_timeout": 10, "options": "-c statement_timeout=120000"}     # a hung read blocked every later pass
    with psycopg.connect(settings.memories_database_url, **bounded) as source_conn:
        source_conn.read_only = True
        with psycopg.connect(settings.database_url, **bounded) as staging_conn:
            if live:
                # A THIRD connection to the SAME url as source_conn — read_only
                # is a per-connection posture, so writing to prod `memories`
                # needs its own connection object, never source_conn itself.
                with psycopg.connect(settings.memories_database_url, **bounded) as prod_write_conn:
                    summary = run_live_extraction(
                        source_conn,
                        staging_conn,
                        prod_write_conn,
                        llm,
                        embedder,
                        lookback_hours=settings.extraction_lookback_hours,
                        batch_limit=settings.extraction_batch_limit,
                        sealed_rooms=sealed_rooms,
                        test_bodies=test_body_patterns(settings),
                        stated=stated_check(settings),
                        owner_person_id=settings.owner_person_id,
                        **_household_args(settings),
                    )
            else:
                summary = run_extraction(
                    source_conn,
                    staging_conn,
                    llm,
                    embedder,
                    lookback_hours=settings.extraction_lookback_hours,
                    batch_limit=settings.extraction_batch_limit,
                    sealed_rooms=sealed_rooms,
                    test_bodies=test_body_patterns(settings),
                    stated=stated_check(settings),
                    owner_person_id=settings.owner_person_id,
                )
    log.info("extraction pass (%s): %s", "live" if live else "shadow", json.dumps(summary))
    _check_stalled(summary)
    _check_rejections(summary)
    return summary


#: Consecutive passes that read rows and stored nothing before we say so out loud.
#: 3 (hourly loop) = ~3h, long enough that a run of genuinely unmemorable chatter
#: doesn't cry wolf, short enough to catch a stall the same day.
STALL_PASSES = 3

#: Module-level because the scheduler calls _run_once repeatedly in one process.
_zero_insert_streak = 0
#: Set by main() from KAEL_DESK_URL/TOKEN: the stall line ALSO goes to Kael's live
#: session. 2026-09-20: the WARNING below fired for 11 hours into a log nobody
#: reads while memory formation was stopped — a repeat of the 7/29 lesson at a
#: smaller scale. A log line is not a voice.
_stall_alarm: Callable[[str], None] | None = None
#: Each source's watermark after the previous pass: a stall is a line that stopped moving.
_last_watermarks: dict = {}


def kael_desk_alarm_for(settings: Settings) -> Callable[[str], None] | None:
    if not settings.kael_desk_url or settings.kael_desk_token is None:
        return None
    import httpx

    url, token = settings.kael_desk_url, settings.kael_desk_token.get_secret_value()

    def alarm(text: str) -> None:
        try:
            httpx.post(url, json={"message": text[:1800]}, headers={"Authorization": f"Bearer {token}"}, timeout=5.0)
        except Exception:
            log.warning("stall alarm delivery failed", exc_info=True)

    return alarm


def _check_stalled(summary: dict) -> None:
    """Say it OUT LOUD when the worker is reading rows and storing nothing.

    The 2026-07-29 outage was not really a parse bug. The parse bug cost 24 days
    because `inserted_total: 0`, pass after pass, existed ONLY in a log line
    nobody was reading — every container reported healthy, the brain stayed up,
    and the watermark guard was working exactly as designed while memory formation
    was completely stopped. Absence of writes is a signal; it needs a voice.

    Fires on the PATTERN, never a single quiet hour: a window with no rows is a
    genuinely idle interval, not a stall. WARNING (not INFO) so it separates from
    the routine pass log, and it carries the watermarks + parse_failures so the
    first question ("what is it stuck behind?") is answered in the line itself.
    """
    global _zero_insert_streak, _last_watermarks
    sources = summary.get("sources") or {}
    had_rows = any((s or {}).get("rows") for s in sources.values())
    watermarks = {n: (s or {}).get("watermark") for n, s in sources.items()}
    previous, _last_watermarks = _last_watermarks, watermarks
    # #324: a conversation held at the same place pass after pass is a stall, whatever was written elsewhere meanwhile.
    held_in_place = any((s or {}).get("held") and n in previous and watermarks.get(n) == previous.get(n)
                        for n, s in sources.items())
    if (summary.get("inserted_total") and not held_in_place) or not had_rows:
        _zero_insert_streak = 0
        return
    # 2026-10-04 (Chris chose it): rows that MOVE the line and simply hold nothing worth
    # remembering -- test chatter, light commands, a goodnight -- are not a stall; that
    # false alarm fired on an evening of ember verify turns. A stall is rows that fail to
    # parse, or a line that does not move: the 7/29 outage re-read the same ~190 rows
    # every hour behind a pinned watermark with no parse failure counted at all. A source
    # never seen before counts as not moving, so a line pinned from startup still alarms.
    stuck = any((s or {}).get("rows") and ((s or {}).get("parse_failures") or watermarks.get(n) is None
                                           or n not in previous or watermarks.get(n) == previous.get(n))
                for n, s in sources.items())
    if not stuck:
        _zero_insert_streak = 0
        return
    _zero_insert_streak += 1
    if _zero_insert_streak < STALL_PASSES:
        return
    detail = json.dumps({
        "consecutive_passes": _zero_insert_streak,
        "rows_read": {n: (s or {}).get("rows") for n, s in sources.items()},
        "parse_failures": {n: (s or {}).get("parse_failures") for n, s in sources.items()},
        "held": {n: (s or {}).get("held") for n, s in sources.items()},
        "watermarks": {n: (s or {}).get("watermark") for n, s in sources.items()},
    })
    if _stall_alarm is not None and _zero_insert_streak in (STALL_PASSES, STALL_PASSES * 4, STALL_PASSES * 8):
        _stall_alarm(f"[aerys-extractor] extraction stalled: {detail}")  # first, then ~12 h and ~24 h in
    log.warning(
        "extraction stalled: %s",
        detail,
    )


#: Consecutive passes that refused most of what the model proposed, before the desk hears.
REJECT_PASSES = 3
#: Below this many proposals a pass is too small to judge: it neither counts nor resets.
REJECT_MIN_CANDIDATES = 2
_reject_streak = 0


def _rejection_counts(summary: dict) -> tuple[int, int, dict]:
    """(proposed, lost, by_source): what the model proposed, and how much of it was
    refused for a reason that can hide a real fact: a question-shaped value, context or
    quote, a quote not found in his messages, or a "did he state it?" check that gave no
    answer or can't read the message (#324). Location, secret and test refusals are
    intended and are not counted as lost."""
    proposed = lost = 0
    by_source = {}
    for name, s in (summary.get("sources") or {}).items():
        s = s or {}
        refused = s.get("rejected") or {}
        source_lost = refused.get("question", 0) + s.get("unquoted", 0)
        source_lost += s.get("stated_unavailable", 0) + s.get("stated_unreadable", 0)
        source_proposed = s.get("observations", 0) + sum(refused.values())
        proposed, lost = proposed + source_proposed, lost + source_lost
        by_source[name] = {"proposed": source_proposed, "lost": source_lost}
    return proposed, lost, by_source


def _check_rejections(summary: dict) -> None:
    """Say it when the extractor keeps throwing away most of what it finds.

    Codex review round 1 (2026-11-24): _check_stalled resets whenever the watermark moves,
    and a refused fact moves it, so a model that paraphrased every quote would stop memory
    formation with nothing louder than per-pass log lines. This is its own streak: every
    pass that loses more than half its proposals logs a WARNING (counts only, never the
    facts), and a run of REJECT_PASSES goes to Kael's desk, then at ~12 h and ~24 h in,
    like the stall alarm. A pass with fewer than REJECT_MIN_CANDIDATES proposals is idle.
    """
    global _reject_streak
    proposed, lost, by_source = _rejection_counts(summary)
    if proposed < REJECT_MIN_CANDIDATES:
        return
    if lost * 2 <= proposed:
        _reject_streak = 0
        return
    _reject_streak += 1
    detail = json.dumps({"consecutive_passes": _reject_streak, "candidates": proposed, "rejected": lost,
                         "by_source": by_source})
    log.warning("extraction rejected most candidates: %s", detail)
    if _stall_alarm is not None and _reject_streak in (REJECT_PASSES, REJECT_PASSES * 4, REJECT_PASSES * 8):
        _stall_alarm(f"[aerys-extractor] extraction rejecting most candidates: {detail}")


def _extraction_main(settings: Settings, args: argparse.Namespace) -> int:
    """`extraction [--once] [--live]` — unchanged from before subcommands existed."""
    # Same arming pattern as every optional transport: missing config = the worker
    # refuses loudly at startup, not quietly mid-pass.
    missing = [
        name
        for name, value in (
            ("DATABASE_URL", settings.database_url),
            ("MEMORIES_DATABASE_URL", settings.memories_database_url),
            ("EMBEDDINGS_API_KEY", settings.embeddings_api_key),
        )
        if not value
    ]
    if missing:
        print(f"extraction worker needs: {', '.join(missing)}", file=sys.stderr)
        return 2

    # Same env-scare gate as --serve/--discord/--telegram: this worker WRITES to
    # database_url (staging + watermark), so a URL aimed at prod `aerys`
    # must refuse to run, not fail halfway through a pass.
    try:
        run_boot_assertions(settings)
    except BootConfigError as e:
        print(f"extraction worker refusing to start: {e}", file=sys.stderr)
        return 2
    if not getattr(settings, "owner_person_id", None):
        # 12/14 (item 23): no behaviour change, just said out loud once.
        log.warning("extraction worker: no owner configured (OWNER_PERSON_ID): nobody's turn counts as his, "
                    "so places stay blocked")

    if args.once:
        summary = _run_once(settings, live=args.live)
        print(json.dumps(summary, indent=2))
        return 0

    # Loop mode — the future container's steady state. Imported lazily so the
    # scheduler is a loop-mode-only dependency (tests and --once never touch it).
    from apscheduler.schedulers.blocking import BlockingScheduler

    scheduler = BlockingScheduler(timezone="UTC")
    _add_interval_job(
        scheduler,
        lambda: _pass_that_speaks(settings, live=args.live),
        minutes=settings.extraction_interval_minutes,
    )
    log.info("extraction loop armed (%s): every %s min",
              "live" if args.live else "shadow", settings.extraction_interval_minutes)
    _pass_that_speaks(settings, live=args.live)  # fire immediately, then settle into the interval
    scheduler.start()  # blocks until SIGINT/SIGTERM
    return 0


def _mine_gaps_once(settings: Settings, allowlist) -> dict:
    """One capability-mining pass over the brain's OWN aerys_v2 database.

    ONE connection — the miner reads v2_turns and writes the two capability tables
    + the watermark, all in aerys_v2 (unlike extraction, no prod aerys connection).
    `with` commits on clean exit, rolls back if the pass blew up mid-batch."""
    import psycopg

    # Loop-mode self-defense (cross-review). The miner is OFFLINE, so a wedged NAS
    # Postgres can never crash a live turn — but in loop mode it would hang the
    # BlockingScheduler's single job thread. Bound the connect, and cap any single
    # statement, so a stuck connect/query surfaces as a caught error and the next
    # interval retries instead of the pass blocking forever. run_gap_mining holds ONE
    # transaction across the batch, so the SET is a per-STATEMENT ceiling (each SELECT/
    # INSERT/watermark write), not a whole-pass one — enough to unstick a hung DB.
    # The SET also guarantees a transaction is open before the per-turn SAVEPOINTs,
    # reinforcing the non-autocommit invariant run_gap_mining now asserts.
    with psycopg.connect(settings.database_url, connect_timeout=10) as conn:
        conn.execute("SET statement_timeout = '120s'")
        summary = run_gap_mining(
            conn,
            allowlist=allowlist,
            lookback_hours=settings.extraction_lookback_hours,
            batch_limit=settings.extraction_batch_limit,
            test_bodies=test_body_patterns(settings),
        )
    log.info("gaps mining pass: %s", json.dumps(summary))
    return summary


def _gaps_mine_main(settings: Settings, args: argparse.Namespace) -> int:
    """`gaps-mine [--once]` — the self-iteration miner (Phase A)."""
    # Owner scope is a HARD requirement (the design's None-defeatable caveat made a
    # boot assertion): action_allowlist_for is None when no owner is configured, and
    # mining without an owner scope is exactly what H2 forbids. Refuse loudly. Imported
    # lazily (the codebase's CLI-branch convention) so the lean `gaps` read path never
    # pulls in the factory/langchain stack just to print a table.
    from ..factory import action_allowlist_for

    allow = action_allowlist_for(settings)
    missing = [n for n, v in (("DATABASE_URL", settings.database_url),) if not v]
    if allow is None:
        missing.append("OWNER_PERSON_ID")
    if missing:
        print(f"gaps miner needs: {', '.join(missing)}", file=sys.stderr)
        return 2

    # Same env-scare gate as extraction: this worker WRITES to database_url, so a
    # URL aimed at prod `aerys` must refuse to run, not fail halfway through.
    try:
        run_boot_assertions(settings)
    except BootConfigError as e:
        print(f"gaps miner refusing to start: {e}", file=sys.stderr)
        return 2

    if args.once:
        # The parity gate / empty-allowlist gate raise GapMiningRefused — a --once
        # run surfaces that as a distinct nonzero exit, not a stack trace.
        try:
            summary = _mine_gaps_once(settings, allow)
        except GapMiningRefused as e:
            print(f"gaps miner refused: {e}", file=sys.stderr)
            return 3
        print(json.dumps(summary, indent=2))
        return 0

    # Loop mode — a GapMiningRefused (e.g. the writer not yet landed, or a
    # momentarily empty table) is logged and the pass SKIPPED, so the loop keeps
    # retrying every interval instead of dying; the writer may land later.
    from apscheduler.schedulers.blocking import BlockingScheduler

    def _safe_pass() -> None:
        try:
            _mine_gaps_once(settings, allow)
        except GapMiningRefused as e:
            log.warning("gaps mining pass skipped: %s", e)

    scheduler = BlockingScheduler(timezone="UTC")
    _add_interval_job(scheduler, _safe_pass, minutes=settings.extraction_interval_minutes)
    log.info("gaps miner loop armed: every %s min", settings.extraction_interval_minutes)
    _safe_pass()  # fire immediately, then settle into the interval
    scheduler.start()  # blocks until SIGINT/SIGTERM
    return 0


def _email_watch_once(settings: Settings, notify_fn) -> dict:
    """One watch pass over her inbox. AUTOCOMMIT connection on purpose: the
    watcher saves the watermark PER pinged message, and that durability story
    (module docstring) only holds if each save lands as it happens — a deferred
    commit would roll back every earlier save when a mid-burst failure aborts
    the transaction."""
    import psycopg

    from .email_watch import imap_login_factory, quiet_senders, run_once

    imap_factory = imap_login_factory(
        settings.email_imap_host,
        settings.email_address,
        settings.email_app_password.get_secret_value(),
    )
    with psycopg.connect(settings.database_url, connect_timeout=10,
                         autocommit=True) as conn:
        conn.execute("SET statement_timeout = '30s'")
        stats = run_once(conn, imap_factory, notify_fn,
                         quiet=quiet_senders(getattr(settings, "email_watch_quiet_senders", "")))
    log.info("email watch pass: %s", json.dumps(stats))
    return stats


#: Kael hears after an hour of failed checks, then about twice a day (one check is EMAIL_POLL_SECONDS, 3 minutes).
MAIL_FAILS = (20, 240, 480)
_mail_fails = 0


def _email_watch_tick(settings: Settings, notify_fn, alarm: Callable[[str], None] | None) -> None:
    """One check that never fails in silence (12/24 read-through): a refused password or a dead line was one log
    warning every 3 minutes, and "new mail" simply stopped."""
    global _mail_fails
    try:
        stats = _email_watch_once(settings, notify_fn)
        ok, why = stats.get("ok") is not False, str(stats.get("error") or "")
    except Exception as e:
        log.warning("email watch: the check itself failed", exc_info=True)
        ok, why = False, type(e).__name__
    if ok:
        if _mail_fails >= MAIL_FAILS[0] and alarm is not None:
            alarm(f"[aerys-email] her mail watcher works again, after {_mail_fails} failed checks.")
        _mail_fails = 0
        return
    _mail_fails += 1
    if _mail_fails in MAIL_FAILS and alarm is not None:
        alarm(f"[aerys-email] her mail watcher has failed {_mail_fails} checks in a row, so new mail isn't announced: {why[:200]}")


def _email_notify_for(settings: Settings):
    """Through the reach-out desk when the owner's switch is on (board #176), else the
    direct DM as before. A switch that can't be honoured (no owner) says so and DMs."""
    from ..factory import discord_dm_notify_for
    from .email_watch import reach_notify_for

    notify_fn = reach_notify_for(settings) if settings.reach_email_via_desk else None
    if settings.reach_email_via_desk and notify_fn is None:
        log.warning("email watch: REACH_EMAIL_VIA_DESK is on but there's no ledger/owner; DMing directly")
    return notify_fn or discord_dm_notify_for(settings)


def _email_watch_main(settings: Settings, args: argparse.Namespace) -> int:
    """`email-watch [--once]` — her-inbox arrival pings (the notification half
    of n8n 05-03 Gmail Trigger, rebuilt on IMAP; scope decided 2026-07-11)."""
    notify_fn = _email_notify_for(settings)
    missing = [
        name
        for name, value in (
            ("DATABASE_URL", settings.database_url),
            ("EMAIL_ADDRESS", settings.email_address),
            ("EMAIL_APP_PASSWORD", settings.email_app_password),
        )
        if not value
    ]
    if notify_fn is None:
        missing.append("DISCORD_BOT_TOKEN + EMAIL_NOTIFY_DISCORD_USER_ID")
    if missing:
        print(f"email watcher needs: {', '.join(missing)}", file=sys.stderr)
        return 2

    # Same env-scare gate as the other workers: this one WRITES the watermark
    # to database_url, so a URL aimed at prod `aerys` must refuse to run.
    try:
        run_boot_assertions(settings)
    except BootConfigError as e:
        print(f"email watcher refusing to start: {e}", file=sys.stderr)
        return 2

    if args.once:
        stats = _email_watch_once(settings, notify_fn)
        print(json.dumps(stats, indent=2))
        return 0 if stats.get("ok") else 1

    from apscheduler.schedulers.blocking import BlockingScheduler

    scheduler = BlockingScheduler(timezone="UTC")
    # Seconds cadence (not the minutes seam) — mail pings want the 3-minute
    # default, and run_once already catches everything, so a failed pass just
    # waits for the next tick. Same no-next_run_time rule as _add_interval_job.
    alarm = kael_desk_alarm_for(settings)
    scheduler.add_job(lambda: _email_watch_tick(settings, notify_fn, alarm),
                      "interval", seconds=settings.email_poll_seconds)
    log.info("email watch loop armed: every %ss on %s",
             settings.email_poll_seconds, settings.email_address)
    _email_watch_tick(settings, notify_fn, alarm)  # immediate T0 pass, then the interval
    scheduler.start()  # blocks until SIGINT/SIGTERM
    return 0


def _gaps_read_main(settings: Settings, args: argparse.Namespace) -> int:
    """`gaps [--status] [--limit]` — the owner READ path (/gaps). Read-only."""
    if not settings.database_url:
        print("gaps read needs: DATABASE_URL", file=sys.stderr)
        return 2
    try:
        run_boot_assertions(settings)
    except BootConfigError as e:
        print(f"gaps read refusing to start: {e}", file=sys.stderr)
        return 2
    import psycopg

    with psycopg.connect(settings.database_url) as conn:
        # Belt-and-braces: the /gaps surface never writes; the DB refuses one too.
        conn.read_only = True
        rows = read_gaps(conn, status=args.status, limit=args.limit)
    print(format_gaps(rows))
    return 0


def _reflex_report_main(settings: Settings, args: argparse.Namespace) -> int:
    if not settings.database_url:
        print("reflex-report needs: DATABASE_URL", file=sys.stderr)
        return 2
    try:
        run_boot_assertions(settings)
    except BootConfigError as e:
        print(f"reflex-report refusing to start: {e}", file=sys.stderr)
        return 2
    import psycopg

    from .reflex_report import format_report, read_reflex_rows

    with psycopg.connect(settings.database_url, connect_timeout=10) as conn:
        conn.read_only = True
        conn.execute("SET statement_timeout = '30s'")
        rows = read_reflex_rows(conn, args.window)
    print(format_report(rows))
    return 0


def _privacy_report_main(settings: Settings, args: argparse.Namespace) -> int:
    if not settings.database_url:
        print("privacy-report needs: DATABASE_URL", file=sys.stderr)
        return 2
    import psycopg

    from .privacy_report import format_report, read_rows

    with psycopg.connect(settings.database_url, connect_timeout=10) as conn:
        conn.read_only = True
        conn.execute("SET statement_timeout = '30s'")
        rows = read_rows(conn, args.window)
    print(format_report(rows, vote_below=settings.reflex_privacy_vote_below))
    return 0


def _signals_main(settings: Settings, args: argparse.Namespace) -> int:
    """`signals [--window] [--quiet]` — invariants over the traffic that happened.

    READ-ONLY, by design and by connection. It plants nothing: a plant-and-ask probe
    has to write a synthetic turn into his thread and junk into her memory, so testing
    the real path would mean polluting it. Exit 1 when a signal fails, so a scheduler
    or a cron can treat this like any other check.
    """
    if not settings.database_url:
        print("signals needs: DATABASE_URL", file=sys.stderr)
        return 2
    try:
        run_boot_assertions(settings)
    except BootConfigError as e:
        print(f"signals refusing to start: {e}", file=sys.stderr)
        return 2
    import psycopg

    from .signals import format_report, run_signals, should_speak

    # The names his own account answers to on a platform. If a room line carries one
    # of these as a speaker, identity resolution was bypassed somewhere. None typed: run_signals reads his own.
    aliases = args.alias or []

    with psycopg.connect(settings.database_url) as turns_conn:
        turns_conn.read_only = True
        memories_conn = None
        try:
            if settings.memories_database_url:
                memories_conn = psycopg.connect(settings.memories_database_url)
                memories_conn.read_only = True
            results = run_signals(
                turns_conn=turns_conn, memories_conn=memories_conn,
                person_id=settings.owner_person_id, aliases=aliases, window=args.window,
                retired_openings=[r.strip() for r
                                  in (settings.signal_retired_openings or "").split(",")
                                  if r.strip()],
                portable_limit=settings.portable_context_limit,
                portable_max_age_days=int(getattr(settings, 'portable_context_max_age_days', 0) or 0),
                test_bodies=test_body_patterns(settings))
        finally:
            if memories_conn is not None:
                memories_conn.close()

    report = format_report(results)
    if should_speak(results) or not args.quiet:
        print(report)
    return 1 if should_speak(results) else 0


def _gap_board_main(settings: Settings, args: argparse.Namespace) -> int:
    """`gap-board [--once]` — put her unpublished open gaps on the shared board.

    The table stays the source of truth; this is the pass that makes a gap WORKABLE
    by putting it where comments, labels and closes happen. Idempotent by the
    board_issue column (migration 011), bounded per run, private repo only, and
    anything credential-shaped is held back rather than redacted and sent.
    """
    if not settings.database_url:
        print("gap-board needs: DATABASE_URL", file=sys.stderr)
        return 2
    if not (settings.board_repo and settings.board_token):
        print("gap-board needs: BOARD_REPO and BOARD_TOKEN (her GitHub identity)",
              file=sys.stderr)
        return 2
    try:
        run_boot_assertions(settings)
    except BootConfigError as e:
        print(f"gap-board refusing to start: {e}", file=sys.stderr)
        return 2
    import psycopg

    from .gap_board import GitHubBoard, run_publish

    board = GitHubBoard(repo=settings.board_repo, token=settings.board_token,
                        private=True)
    with psycopg.connect(settings.database_url) as conn:
        filed = run_publish(conn, board=board)
    print(f"filed {filed} gap(s) on {settings.board_repo}")
    return 0


def _sleep_apply_main(settings: Settings, args) -> int:
    """D100: Kael applies what Chris approved. Every row is re-checked; a changed one marks the proposal stale."""
    from aerys_v2.sleep import _connector, apply_approved

    results = apply_approved(_connector(settings.database_url), _connector(settings.memories_database_url),
                             dry_run=args.dry_run)
    for r in results:
        print(f"{r['id']} {r['kind']}: {r['status']}" + (f" ({len(r['retired'])} retired)" if r["retired"] else ""))
    print(f"{len(results)} approved proposal(s){' (dry run)' if args.dry_run else ''}")
    return 0


def _sleep_main(settings: Settings, args) -> int:
    """D100 by hand: the Tidy pass and/or her note for one day. --dry-run saves nothing (a replay)."""
    from datetime import date, datetime

    from aerys_v2.reach import EASTERN
    from aerys_v2.sleep import _connector, day_turns, judge_for, reflector_for, run_tidy, tidy, transcript

    owner = str(settings.owner_person_id or "")
    v2_db, mem_db = _connector(settings.database_url), _connector(settings.memories_database_url)
    today = datetime.now(EASTERN).date()
    if args.tidy:
        judge = judge_for(settings)
        if judge is None:
            print("tidy: no TYPESAFE_API_KEY")
            return 1
        if args.dry_run:
            with mem_db() as mem:
                mem.read_only = True
                found = tidy(mem, owner, judge, known={}, busy=set(), today=today)
            for p in found:
                if p.status == "proposed":
                    print(f"[{p.kind}{' CAREFUL' if p.careful else ''}] p={p.score:.2f} retire={p.retire_ids} keep={p.keep_ids} :: "
                          + " || ".join(f"{k[:8]} {v}" for k, v in p.snapshot.items()))
            print(f"tidy (dry run): {sum(p.status == 'proposed' for p in found)} proposed, "
                  f"{sum(p.status == 'clear' for p in found)} clear, {judge.asked} asked, {judge.over} over the cap")
        else:
            print(run_tidy(v2_db, mem_db, owner, judge, today))
    if args.reflect:
        day = date.fromisoformat(args.reflect)
        from aerys_v2.factory import build_model, load_soul
        from aerys_v2.services.recall_search import sealed_ids_from
        from aerys_v2.test_bodies import patterns_for

        kw = dict(test_bodies=patterns_for(settings), sealed_ids=sealed_ids_from(settings.discord_sealed_channel_ids))
        if args.dry_run:
            from langchain_core.messages import HumanMessage, SystemMessage

            from aerys_v2.service import _reply_text
            from aerys_v2.sleep import PREVIOUS_NOTES, PREVIOUS_SQL, REFLECT_PROMPT

            with v2_db() as v2:
                turns = day_turns(v2, owner, day, **kw)
                has_notes = v2.execute("SELECT to_regclass('public.v2_reflections')").fetchone()[0] is not None
                previous = (v2.execute(PREVIOUS_SQL, {"person_id": owner, "day": day, "n": PREVIOUS_NOTES}).fetchall()
                            if has_notes else [])          # before migration 034: no notes yet
            if not turns:
                print(f"no turns on {day}")
                return 0
            reply = build_model(settings).invoke([SystemMessage(content=load_soul(settings.soul_file_path) + REFLECT_PROMPT),
                                                  HumanMessage(content=transcript(turns, previous))])
            print(f"--- her note for {day} (dry run, {len(turns)} turns) ---\n{_reply_text(reply).strip()}")
        else:
            print(reflector_for(settings, v2_db, mem_db)(day))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="python -m aerys_v2.workers")
    sub = parser.add_subparsers(dest="worker", required=True)

    extraction = sub.add_parser("extraction", help="shadow memory extraction")
    extraction.add_argument("--once", action="store_true", help="single pass, then exit")
    extraction.add_argument(
        "--live",
        action="store_true",
        help="write triaged memories to PROD instead of shadow staging "
             "(refuses unless the writer lease is held by 'brain')",
    )

    gaps_mine = sub.add_parser(
        "gaps-mine", help="mine v2_turns for capability gaps (self-iteration, Phase A)"
    )
    gaps_mine.add_argument("--once", action="store_true", help="single pass, then exit")

    email_watch = sub.add_parser(
        "email-watch", help="poll her Gmail inbox over IMAP, ping the owner on new mail"
    )
    email_watch.add_argument("--once", action="store_true", help="single pass, then exit")

    gaps = sub.add_parser("gaps", help="read the mined capability gaps (owner /gaps path)")
    gaps.add_argument(
        "--status", default=None,
        help="filter to one status (open|surfaced|diagnosing|proposed|approved|"
             "building|built|rejected|wont_fix); default: all",
    )
    gaps.add_argument("--limit", type=int, default=50, help="max rows (default 50)")

    privacy_report = sub.add_parser("privacy-report", help="Phase 3 shadow: Jev vs the metered privacy judge")
    privacy_report.add_argument("--window", default="24 hours")
    reflex_report = sub.add_parser("reflex-report", help="read Jev shadow agreement")
    reflex_report.add_argument("--window", default="24 hours",
                               help="lookback as a Postgres interval (default 24 hours)")

    signals = sub.add_parser(
        "signals", help="check invariants over recent real traffic (read-only)")
    signals.add_argument("--window", default="24 hours",
                         help="how far back to look, as a Postgres interval (default 24 hours)")
    signals.add_argument("--alias", action="append", default=None,
                         help="a display name his own account answers to (repeatable); "
                              "a room line speaking as one means identity resolution was skipped")
    signals.add_argument("--quiet", action="store_true",
                         help="print only when something failed — a green run says nothing")

    sub.add_parser(
        "gap-board",
        help="put her unpublished open gaps on the shared board (private repo only)")

    sleep_apply = sub.add_parser(
        "sleep-apply", help="D100: retire what Chris approved on the dashboard (re-checks every row first)")
    sleep_apply.add_argument("--dry-run", action="store_true", help="re-check and report, change nothing")
    sleep_run = sub.add_parser(
        "sleep", help="D100: run her sleep now (tidy proposals and/or her reflection note)")
    sleep_run.add_argument("--tidy", action="store_true", help="run the Tidy pass")
    sleep_run.add_argument("--reflect", default="", help="write her note for this day (YYYY-MM-DD)")
    sleep_run.add_argument("--dry-run", action="store_true",
                           help="print what Tidy would propose and the note she would write; save nothing")

    world_sit = sub.add_parser(
        "world-sit", help="WorldWeave shadow (#302): gather a snapshot and let her write her paragraph (saved, used by nothing)")
    world_sit.add_argument("--sitting", required=True, choices=("morning", "midday", "evening", "notes"),
                           help="'notes' is her own time with his vault (#306), its own event")
    world_sit.add_argument("--dry-run", action="store_true", help="print the snapshot and her paragraph; save nothing")

    args = parser.parse_args(argv)
    settings = Settings()
    from ..services.secret_guard import install_said_check
    if install_said_check(settings):
        log.info("said-secret check armed (Jev)")
    from ..thread_lock import set_lock_database      # #209
    set_lock_database(getattr(settings, "database_url", None))

    if args.worker == "world-sit":
        from ..worldweave import render, run_sitting

        out = run_sitting(settings, args.sitting, dry_run=args.dry_run)
        if out.get("status") == "dry":
            print(render(out["snapshot"]), "\n\n--- her paragraph ---\n" + out["paragraph"],
                  "\n--- would tell him ---\n" + (out["would_tell"] or "(nothing)"),
                  "\n--- looked at ---\n" + json.dumps(out["reads"]),
                  "\n--- what she said at each step ---\n" + "\n---\n".join(out.get("steps") or ["(one step)"]), sep="\n")
        else:
            print(json.dumps(out))
        return 0
    if args.worker == "extraction":
        global _stall_alarm
        _stall_alarm = kael_desk_alarm_for(settings)
        return _extraction_main(settings, args)
    if args.worker == "gaps-mine":
        return _gaps_mine_main(settings, args)
    if args.worker == "email-watch":
        return _email_watch_main(settings, args)
    if args.worker == "gaps":
        return _gaps_read_main(settings, args)
    if args.worker == "reflex-report":
        return _reflex_report_main(settings, args)
    if args.worker == "privacy-report":
        return _privacy_report_main(settings, args)
    if args.worker == "signals":
        return _signals_main(settings, args)
    if args.worker == "gap-board":
        return _gap_board_main(settings, args)
    if args.worker == "sleep-apply":
        return _sleep_apply_main(settings, args)
    if args.worker == "sleep":
        return _sleep_main(settings, args)
    return 2  # unreachable: subparsers is required=True


if __name__ == "__main__":
    sys.exit(main())
