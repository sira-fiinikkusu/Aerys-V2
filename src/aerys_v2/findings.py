"""What she finds in her own time, brought to him (#302 + #306).

Her sittings (worldweave.py) can end with a line "For Chris: ...". It was only ever saved. Chris, 12/13: "she brings him
what she finds; what she reads in his vault stays between them"; 12/24, asked whether she may bring these to him: "sure".

The sittings run in a one-off worker, and the desk (reach.py) lives in the --serve process, so this small watcher there
picks up each new line. She wrote it to herself about him: here she says it to him in her own words, or decides it's no
longer worth it. Then it goes through the desk like every message she starts herself.

What the desk is told, and why:
  routine, not owed   nobody asked for it, so it is one of her spontaneous messages: his daily number, his mutes, the
                      night and a nap hold for it, and a meeting makes it quiet text.
  text only           it can rest on his own notes: written to him, never said into a room, nor by a spoken brief.

The desk's own record (one key per line, for good) says what was handed over; the watermark is only where to read on
from. So a crash between the two never brings a line twice. A failed send is the desk's to retry; when her words or the
desk itself fail, the watermark stays and the line is tried again next pass.

What she found is the private part: never logged (ids and statuses only).
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from aerys_v2.followups import _HOLD, PostgresFollowupStore, _her_words, _local
from aerys_v2.reach import ReachEvent

log = logging.getLogger(__name__)

TICK_S = 300
SOURCE, TOPIC = "finding", "finds"
STATE = "her_findings"                    # v2_followup_state: the last v2_world id looked at
HELD = "she no longer thought it worth bringing"
WORDLESS = "her words for it never came"
TRIES = 3                                 # a line her model answers with nothing this often is let go, so the ones behind it aren't stuck
OLD = timedelta(days=2)                   # found before a long gap (switched off, a long outage): its moment is over, and a pile helps nobody
LATELY = timedelta(days=3)                # what she brought him in the last days is shown to her: the same closure isn't news every morning
#: "HOLD - its moment has passed" is a HOLD too; "Hold on, the bridge is open" is not.
_HELD = re.compile(r"^\W*HOLD(?:\W|$)")

FINDING_PROMPT = (
    "\n\n[Something you found for Chris] Earlier, in your own time, you wrote down a line for him. Now bring it to him: "
    "say it to him directly, briefly, warm, first person, your own voice. Use only what's below, never add to it. He may "
    "not see it until later, so where it matters name the day or the time. If it's no longer worth bringing (its moment "
    "has passed, or what you've already brought him covers it), reply with exactly HOLD. No lists, no markdown. "
    "Reply with ONLY the message, or HOLD."
)

NEWEST_SQL = "SELECT COALESCE(max(id), 0) FROM v2_world"
NEW_SQL = ("SELECT id, sitting, taken_at, would_tell FROM v2_world WHERE person_id = %s::uuid AND id > %s "
           "AND btrim(would_tell) <> '' ORDER BY id")
#: What of hers has reached him lately, or is on its way: only she can tell whether another line still matters.
TOLD_SQL = ("SELECT headline FROM v2_reachouts WHERE source = %s AND status IN ('sent', 'queued', 'folded') "
            "AND (status = 'queued' OR COALESCE(delivered_at, created_at) >= %s) ORDER BY id")


@dataclass
class Finding:
    id: int
    sitting: str                          # morning | midday | evening | notes
    found_at: datetime
    line: str


class Findings:
    """tick() -> how many went to the desk. Every leg is injected (tests; production wires them in findings_for)."""

    def __init__(self, desk, store, *, newest: Callable[[], int], read: Callable[[int], list],
                 told: Callable[[datetime], list], say: Callable[[Finding, list, datetime], str],
                 clock: Callable[[], datetime] | None = None):
        self.desk, self.store = desk, store
        self.newest, self.read, self.told, self.say = newest, read, told, say
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.wordless: dict[int, int] = {}

    def _bring(self, f: Finding, now: datetime) -> str:
        key = f"finding:{f.id}"
        if self.desk.store.statuses(key):
            return "already with the desk"            # handed over (or held) before a restart
        if now - f.found_at > OLD:
            return self._let_go(f, key, "found before a long gap")
        text = (self.say(f, self.told(now - LATELY), now) or "").strip()
        if not text:
            self.wordless[f.id] = self.wordless.get(f.id, 0) + 1
            if self.wordless[f.id] >= TRIES:
                return self._let_go(f, key, WORDLESS)
            raise ValueError("no words came back")
        if _HOLD.match(text) or _HELD.match(text):
            return self._let_go(f, key, HELD)
        event = ReachEvent(source=SOURCE, topic=TOPIC, headline=text, text_only=True, dedupe_key=key)
        return self.desk.reach_out(event)

    def _let_go(self, f: Finding, key: str, why: str) -> str:
        """On the desk's record as dropped, with her own line and why: never silent."""
        self.desk.record_held(ReachEvent(source=SOURCE, topic=TOPIC, headline=f.line, text_only=True, dedupe_key=key), why)
        return f"let go: {why}"

    def tick(self) -> int:
        """Never raises: nothing here may touch the rest of the serve process."""
        brought, at = 0, None
        try:
            now = self.clock()
            mark = self.store.get_state(STATE)
            if mark is None:
                newest = self.newest()
                self.store.set_state(STATE, str(newest), now)
                log.info("her findings: starting after sitting #%s (older lines are not brought)", newest)
                return 0
            for f in self.read(int(mark)):
                at = f.id
                outcome = self._bring(f, now)
                brought += outcome in ("sent", "queued")
                log.info("her findings: sitting #%s: %s", f.id, outcome)
                self.store.set_state(STATE, str(f.id), now)
        except Exception as e:  # noqa: BLE001 -- the type only: the words can sit in the text
            log.warning("her findings: this pass stopped at sitting #%s (%s); tried again next pass", at, type(e).__name__)
        return brought

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick()
        log.info("her findings armed | every %d s", TICK_S)
        pause = threading.Event()
        while True:
            self.tick()
            pause.wait(TICK_S)


def start_findings(runner: "Findings | None") -> threading.Thread | None:
    if runner is None:
        return None
    thread = threading.Thread(target=runner.run_forever, daemon=True, name="her-findings")
    thread.start()
    return thread


def finding_text(f: Finding, told: list, now: datetime) -> str:
    """The line as she reads it back: fenced, because it can repeat a headline or a note."""
    from aerys_v2.outside_guard import wrap_outside

    where = "your time with his notes" if f.sitting == "notes" else f"your {f.sitting} sitting"
    text = (f"Now: {_local(now)}\nWhen you wrote it: {_local(f.found_at)}, in {where}\n"
            f"Your line:\n{wrap_outside(f.line)}")
    if told:
        text += ("\n\nWhat you've already brought him from your own time lately:\n"
                 + wrap_outside("\n".join(f"- {' '.join(str(t).split())}" for t in told)))
    return text


def findings_for(settings, desk) -> Findings | None:
    """None unless armed: worldweave_tells on, a desk, a database and an owner."""
    url, owner = getattr(settings, "database_url", None), getattr(settings, "owner_person_id", None)
    if not getattr(settings, "worldweave_tells", False) or desk is None or not url or not owner:
        return None

    def rows(sql: str, params: tuple = ()) -> list:
        import psycopg

        with psycopg.connect(url, connect_timeout=5, options="-c statement_timeout=5000") as conn:
            conn.read_only = True
            return conn.execute(sql, params).fetchall()

    words = _her_words(settings, FINDING_PROMPT)
    return Findings(desk, PostgresFollowupStore(url),
                    newest=lambda: rows(NEWEST_SQL)[0][0],
                    read=lambda after: [Finding(*r) for r in rows(NEW_SQL, (str(owner), after))],
                    told=lambda since: [r[0] for r in rows(TOLD_SQL, (SOURCE, since))],
                    say=lambda f, told, now: words(finding_text(f, told, now)))
