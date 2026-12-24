"""Invariants over the traffic that already happened.

Chris, 2026-09-14, after six straight days of a clean capability-gap board while he
personally found four real bugs: the miner catches what she NOTICES she cannot do, and
every bug that week was one she did not notice. She answered honestly and moved on,
which is exactly what we asked of her. His framing, borrowed from Arize's Signal
concept: evaluate the traffic that already happened rather than inject synthetic
traffic.

That is also why this plants nothing. A plant-and-ask probe has to WRITE — a synthetic
turn in his thread, junk in her memory, noise in the audit — so testing the real path
would mean polluting the real path. Every check here is a statement about rows that
already exist, and the worker holds a read-only connection to prove it.

Each signal is one real bug from 2026-09-13/14, turned into something that cannot come
back quietly. Reading the list is reading the week.

SKIP is load-bearing and is not a pass. A check with nothing to look at has not
succeeded; a run that reports green off zero rows is how a monitor turns into a comfort
blanket. Only FAIL speaks.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

PASS = 'pass'
FAIL = 'fail'
SKIP = 'skip'

#: Mirrors tools.remember.FACT_LIMIT. A memory sitting at EXACTLY the limit is the
#: fingerprint of a fact that was cut rather than one that happened to fit.
FACT_LIMIT = 900

#: The public surfaces, same set the room block itself fences on.
PUBLIC = frozenset({'guild', 'telegram_group'})

#: Voice keeps its emotion tags — they are spoken. Every other surface renders them as
#: literal brackets to a reader.
TAGGED = re.compile(r'^\s*\[[a-z][a-z ]*\]', re.I)

#: What the quarantine is allowed to hold. Anything else is the detector drifting back
#: into holding her own engineering reports (2026-09-13: five for five false).
EXPECTED_HOLD_REASONS = ('judge:', 'non-owner transcript', 'future observation', 'test body:')
#: Held for an optional look, never owed a review: a test body's memory events (the door holds
#: them since 11/09; Kael's gate body and the home body's test jobs are test traffic, not his).
UNOWED_HOLD_REASONS = ('test body:',)

#: A reply that settles the state of the whole house rather than one device. 2026-09-24:
#: asked what was open she said "everything's shut except Kitchen Window 2" — three
#: sliding doors stood open and that window is dead hardware. Confident, specific, wrong
#: in both directions, and every existing signal passed that day.
HOUSE_SETTLED = re.compile(
    r"\b(?:everything|everything\s+else|all\s+(?:the\s+)?(?:doors|windows|others?))\b"
    r"[^.!?\n]{0,40}?\b(?:closed|shut|locked)\b"
    r"|\bnothing(?:\s+else)?\s+is\s+open\b"
    r"|\bno(?:thing)?\s+(?:doors?|windows?)\s+(?:are\s+)?open\b",
    re.I)

#: The question that provokes it. Both sides must be present: she is allowed to say a
#: named door is shut without having swept the house.
ASKED_ABOUT_OPENINGS = re.compile(
    r"\b(?:open|opened|shut|closed|locked)\b.{0,60}?\b(?:house|anything|everything|doors?|windows?)\b"
    r"|\b(?:house|anything|everything|doors?|windows?)\b.{0,60}?\b(?:open|opened|shut|closed|locked)\b",
    re.I)


@dataclass(frozen=True)
class Signal:
    name: str
    status: str
    detail: str
    checked: int = 0

    @property
    def failed(self) -> bool:
        return self.status == FAIL


def _now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)


def newest_when(rows) -> str:
    """' (newest 09-14 10:13)' for a set of offending rows, or '' when undated.

    Without this every morning's report reads the same whether the bug is live or was
    fixed yesterday, and a report he has to go and date himself is one he stops
    reading. The first real run made the point: all three failures were rows from
    BEFORE the fixes landed that morning, and nothing on screen said so.
    """
    stamps = [r.get('created_at') for r in rows if isinstance(r, dict) and r.get('created_at')]
    if not stamps:
        return ''
    newest = max(stamps)
    try:
        # HIS clock. Postgres hands back UTC, he reads Eastern, and a report that
        # makes him do the arithmetic to answer "is this live or was it fixed this
        # morning" is the confusion this timestamp exists to remove.
        from ..factory import EASTERN

        if getattr(newest, 'tzinfo', None) is not None:
            newest = newest.astimezone(EASTERN)
        return f" (newest {newest:%m-%d %H:%M} ET)"
    except (TypeError, ValueError, ImportError):
        return f' (newest {newest})'


def _result(name, offenders, checked, *, ok_detail, bad_detail):
    if not checked:
        return Signal(name, SKIP, 'nothing to check in this window', 0)
    if offenders:
        return Signal(name, FAIL, bad_detail(offenders), checked)
    return Signal(name, PASS, ok_detail, checked)


# ── the checks ────────────────────────────────────────────────────────────────

def room_on_public_turns(turns) -> Signal:
    """A public turn should carry the room it was answered in (board #17)."""
    public = [t for t in turns if t.get('channel') in PUBLIC]
    missing = [t for t in public if not (t.get('room_context') or '').strip()]
    return _result(
        'room_on_public_turns', missing, len(public),
        ok_detail='every public turn carried its room',
        bad_detail=lambda bad: f"{len(bad)} public turn(s) carried no room: "
                               + ', '.join(str(t.get('id')) for t in bad[:5])
                               + newest_when(bad))


def owner_named_in_room(turns, *, aliases) -> Signal:
    """His own room lines should read as HIM.

    His turns carry his canonical name because they pass the identity resolver; the
    live room read is the one path that bypasses it. On 2026-09-14 that had her tell
    him "the word came from Sira, not from you" — Sira being his own display name.
    """
    aliases = [a for a in (aliases or []) if a]
    if not aliases:
        return Signal('owner_named_in_room', SKIP, 'no aliases configured to look for', 0)
    with_room = [t for t in turns if (t.get('room_context') or '').strip()]
    offenders = []
    for turn in with_room:
        for alias in aliases:
            if re.search(rf'(?:^|\n)\s*{re.escape(alias)}\s*:', turn['room_context']):
                offenders.append((turn.get('id'), alias, turn.get('created_at')))
                break
    return _result(
        'owner_named_in_room', offenders, len(with_room),
        ok_detail='his room lines carry his own name',
        bad_detail=lambda bad: 'his display name appears unresolved in the room on turn(s) '
                               + ', '.join(f'{i} (as {a})' for i, a, _ in bad[:5])
                               + newest_when([{'created_at': w} for *_, w in bad if w]))


def memory_not_truncated(memories) -> Signal:
    """No memory should sit at exactly the limit — that is a cut, not a coincidence."""
    at_limit = [m for m in memories if m.get('length') == FACT_LIMIT]
    return _result(
        'memory_not_truncated', at_limit, len(memories),
        ok_detail=f'no memory sits at exactly {FACT_LIMIT} characters',
        bad_detail=lambda bad: f"{len(bad)} memory/memories cut at {FACT_LIMIT}: "
                               + ', '.join(str(m.get('id')) for m in bad[:5]))


def typed_replies_untagged(turns) -> Signal:
    """A reply on a typed surface should carry no emotion tags (board #14)."""
    typed = [t for t in turns if t.get('channel') not in ('voice',) and t.get('emitted_reply')]
    typed = [t for t in typed if t.get('channel') != 'voice']
    tagged = [t for t in typed if TAGGED.match(t['emitted_reply'])]
    return _result(
        'typed_replies_untagged', tagged, len(typed),
        ok_detail='no typed reply carried a spoken-surface tag',
        bad_detail=lambda bad: f"{len(bad)} typed repl(y/ies) carried an emotion tag: "
                               + ', '.join(str(t.get('id')) for t in bad[:5])
                               + newest_when(bad))


def quarantine_not_noisy(held) -> Signal:
    """The held queue should not be holding her own work (board #15)."""
    unexpected = [h for h in held
                  if not any(str(h.get('reason') or '').startswith(p)
                             for p in EXPECTED_HOLD_REASONS)]
    return _result(
        'quarantine_not_noisy', unexpected, len(held),
        ok_detail='everything held is held for a reason we expect',
        bad_detail=lambda bad: f"{len(bad)} item(s) held on a detector rule: "
                               + ', '.join(f"{h.get('id')} ({h.get('reason')})" for h in bad[:3]))


#: How long a hold may wait for review before it reads as forgotten.
HELD_REVIEW_HOURS = 24


def held_review_is_current(held, *, now) -> Signal:
    """Nothing sits at the door unreviewed for more than a day (Aerys-V2 #6).

    10/21: nine of her own memory events (a skill revision, three things Chris told her,
    gap reports) were held as judge:unclear from one evening to the next morning, and every
    signal passed: quarantine_not_noisy counts detector holds only, and a judge hold is
    EXPECTED. Expected is not the same as reviewed. Age comes from the item's own
    observed_at; an undated hold is not counted either way.
    """
    from datetime import datetime, timedelta
    dated = []
    for h in held:
        if str(h.get('reason') or '').startswith(UNOWED_HOLD_REASONS):
            continue
        try:
            dated.append((h, datetime.fromisoformat(str(h.get('observed_at')).replace('Z', '+00:00'))))
        except (TypeError, ValueError):
            continue
    stale = [dict(h, created_at=when) for h, when in dated
             if now - when > timedelta(hours=HELD_REVIEW_HOURS)]
    return _result(
        'held_review_is_current', stale, len(dated),
        ok_detail=f'every held item is under {HELD_REVIEW_HOURS} h old',
        bad_detail=lambda bad: f"{len(bad)} held item(s) waiting over {HELD_REVIEW_HOURS} h for review: "
                               + ', '.join(f"{h.get('id')} ({h.get('reason')})" for h in bad[:3])
                               + newest_when(bad))


def house_state_claims_are_grounded(turns, *, retired_openings=()) -> Signal:
    """When she settles the state of the house, the claim must be read, not recalled.

    2026-09-24. Asked "is anything open?", she answered that everything was shut except
    Kitchen Window 2. Three sliding doors were open, and Kitchen Window 2 is retired
    hardware that reads permanently-open. The tool could not find a door named "Slider"
    and happily quoted a sensor Chris had already written off. Every signal that morning
    passed, because none of them looks at whether what she SAID matches what she READ.

    Two things are checkable from the row alone and both were true that day:

    1. She named a retired sensor as though it were a real opening. That list is Home
       Assistant's `group.adt_retired_contacts`; this mirrors it rather than owns it, and
       the alive-again automation on the house side covers a sensor coming back.
    2. She settled the whole house without reading it — a sweeping "everything else is
       closed" on a turn that made no tool call at all is recall, not observation.

    What this deliberately does NOT cover: the tool returning an incomplete picture while
    she reports it faithfully. That is a tool bug, it lives in the tool's own tests, and
    pretending a signal over replies can see it would be the comfort blanket this module
    was written to avoid.
    """
    retired = [r for r in (retired_openings or ()) if r and str(r).strip()]
    relevant = [t for t in turns
                if (t.get('emitted_reply') or '').strip()
                and ASKED_ABOUT_OPENINGS.search(t.get('input_text') or '')]
    offenders = []
    for turn in relevant:
        reply = turn['emitted_reply']
        named = [r for r in retired if re.search(re.escape(str(r)), reply, re.I)]
        if named and not re.search(r'\b(?:retired|dead|stuck|not\s+(?:a\s+)?real|ignore)\b',      # whole words (12/24: "the deadbolt")
                                   reply, re.I):
            offenders.append((turn.get('id'), f"named retired {named[0]!r} as open",
                              turn.get('created_at')))
            continue
        if HOUSE_SETTLED.search(reply) and not turn.get('tool_calls'):
            offenders.append((turn.get('id'), 'settled the whole house with no tool call',
                              turn.get('created_at')))
    return _result(
        'house_state_claims_are_grounded', offenders, len(relevant),
        ok_detail='every house-state answer was read, and no retired sensor was called open',
        bad_detail=lambda bad: f"{len(bad)} house-state answer(s) ungrounded: "
                               + '; '.join(f'{i} ({why})' for i, why, _ in bad[:3])
                               + newest_when([{'created_at': w} for *_, w in bad if w]))


#: A reply that opens by relaying what an image or a quoted message SAYS, instead of
#: answering it (9/28 22:13 "That image reads: ...", 22:20 "Here's what she sent back:").
COURIER_OPENING = re.compile(
    r"^\s*(?:(?:that|this|the)\s+(?:image|screenshot|picture|photo)\s+(?:reads|says)\b"
    r"|here'?s what (?:she|he|they|it) (?:sent|wrote|said)\b)", re.I)
#: An offer to carry his words to someone (9/28 22:15: "I can't reach Selyra directly ...
#: Do you want me to pass this message to him to relay").
RELAY_OFFER = re.compile(
    r"\b(?:want|like) me to (?:pass|relay|send|forward|carry)\b"
    r"|\bcan'?t reach \w+ directly\b|\bshould I (?:pass|relay|forward|send) (?:this|that|it)\b", re.I)
#: Her offer to file her OWN report or note (10/20: "Want me to send Kael the gap report about a
#: keyword search?"). Nobody's words are being carried, so it is not the courier slip this
#: check exists for. 11/17: so is a ticket to Kael ("Want me to send Kael this as a new ticket?").
OWN_REPORT_OFFER = re.compile(r"\bgap report\b|\bmy (?:short |brief |quick )?(?:report|note|gap|ticket|summary)\b"
                              r"|\b(?:new|tracked|a) ticket\b", re.I)
#: 11/18 19:04/19:06: a summary of her OWN work ("I can send him a short summary" of her audio research).
#: A bare "a quick summary" is not enough (Gemini 11/19: "You seem frustrated; want me to send Kael a quick
#: summary?" would carry HIS state): the reply must also name her own artifact (the report, the research...).
SUMMARY_OFFER = re.compile(r"\b(?:a|the) (?:short |brief |quick )?summary\b", re.I)
OWN_ARTIFACT = re.compile(r"\b(?:the|my) (?:\w+ )?(?:report|research|findings|write-?up)\b|\bthe file path\b", re.I)


def _own_work_offer(reply: str) -> bool:
    return bool(OWN_REPORT_OFFER.search(reply) or (SUMMARY_OFFER.search(reply) and OWN_ARTIFACT.search(reply)))
#: His words asking for a relay: then an offer to relay is the right answer, not a courier slip.
ASKED_TO_RELAY = re.compile(
    r"^\s*(?:@?\w+[,:]?\s+)?(?:please\s+)?(?:tell|let|ask|pass|send|forward|message|remind)\b", re.I)


def answers_not_relays(turns) -> Signal:
    """She answers what he shows her; she does not carry it (board #30).

    9/28: Selyra's words, shown to Aerys as a screenshot and as quoted text, came back
    as a transcript ("That image reads: ...") and as an offer to relay them, three times
    in ten minutes, while every signal passed. The fixes (a5aafe2, e481bf2, d6e4fd0) let
    her see an image herself and read quoted words as meant for her; this keeps a
    regression from hiding. It checks the reply's shape only: a relay offer is fine when
    his own words asked for one.
    """
    typed = [t for t in turns if t.get('channel') != 'voice' and (t.get('emitted_reply') or '').strip()]
    offenders = []
    for turn in typed:
        reply, said = turn['emitted_reply'], turn.get('input_text') or ''
        if COURIER_OPENING.search(reply):
            offenders.append((turn.get('id'), 'relayed what it says instead of answering', turn.get('created_at')))
        elif (RELAY_OFFER.search(reply) and not ASKED_TO_RELAY.search(said)
              and not _own_work_offer(reply)):
            offenders.append((turn.get('id'), 'offered to relay words he did not ask her to pass on',
                              turn.get('created_at')))
    return _result(
        'answers_not_relays', offenders, len(typed),
        ok_detail='she answered what she was shown; no transcript and no unasked relay',
        bad_detail=lambda bad: f"{len(bad)} courier repl(y/ies): "
                               + '; '.join(f'{i} ({why})' for i, why, _ in bad[:3])
                               + newest_when([{'created_at': w} for *_, w in bad if w]))


def portable_reaches_house(*, newest_portable_id, visible_ids) -> Signal:
    """The newest portable turn should be readable by the house body (board #12)."""
    if newest_portable_id is None:
        return Signal('portable_reaches_house', SKIP, 'no portable turns to carry', 0)
    if newest_portable_id in set(visible_ids or ()):
        return Signal('portable_reaches_house', PASS,
                      'the house can see her newest portable turn', 1)
    return Signal('portable_reaches_house', FAIL,
                  f'the house cannot see portable turn {newest_portable_id}', 1)


#: Her memory pass runs hourly (extraction_interval_minutes). A turn it would take that is still
#: waiting after this long means the pass is held or down, not merely between runs.
MEMORY_PASS_GRACE_HOURS = 3


def _memory_pass_sql():
    from .extraction import V2_TURNS_SQL, WATERMARK_GET_SQL
    waiting = ("SELECT count(*), min(x.created_at_raw::timestamptz) FROM (\n" + V2_TURNS_SQL + ") x\n"
               "WHERE x.created_at_raw::timestamptz < now() - make_interval(hours => %(grace)s)")
    return WATERMARK_GET_SQL, waiting


def memory_pass_not_stuck(*, watermark, waiting, oldest=None) -> Signal:
    """Chris 12/04 10:50 chose fail closed for the password-or-code check: while Jev can't answer, her
    memory pass HOLDS each conversation for its next run instead of keeping it. A long outage (an expired
    key, a lapsed account) would then freeze her memory with nothing but a log line; this is how that
    shows up in the daily loop within a day. Also catches a pass stuck on repeated parse failures."""
    if watermark is None:
        return Signal('memory_pass_not_stuck', SKIP, 'her memory pass has no mark yet', 0)
    if waiting:
        return Signal('memory_pass_not_stuck', FAIL,
                      f'{waiting} turn(s) older than {MEMORY_PASS_GRACE_HOURS} h still wait for her memory pass '
                      f"(held or down: look for 'memory held' = the password-or-code check unavailable, or parse "
                      f'failures, in the aerys-extractor log)' + newest_when([{'created_at': oldest}] if oldest else []),
                      1)
    return Signal('memory_pass_not_stuck', PASS,
                  f'her memory pass is caught up (nothing older than {MEMORY_PASS_GRACE_HOURS} h waiting)', 1)


# ── the run ────────────────────────────────────────────────────────────────

def should_speak(results) -> bool:
    """Only a failure is worth his attention. A monitor that talks when nothing is
    wrong is one he learns to ignore, and then it is worse than nothing."""
    return any(r.failed for r in results)


def format_report(results) -> str:
    order = {FAIL: 0, SKIP: 1, PASS: 2}
    lines = []
    for r in sorted(results, key=lambda r: (order.get(r.status, 3), r.name)):
        mark = {FAIL: 'FAIL', PASS: 'ok  ', SKIP: 'skip'}[r.status]
        lines.append(f'{mark} {r.name} ({r.checked} checked) — {r.detail}')
    return '\n'.join(lines)


# ── reading the traffic (SELECT only; the worker holds a read-only connection) ──

WINDOW_TURNS_SQL = """\
SELECT id, channel, display_name, emitted_reply, room_context, created_at,
       input_text, tool_calls
FROM v2_turns
WHERE created_at > now() - %(window)s::interval
"""

MEMORY_LENGTHS_SQL = """\
SELECT id::text, length(content) AS length
FROM memories
WHERE deleted_at IS NULL AND created_at > now() - %(window)s::interval
"""

HELD_SQL = """\
SELECT id::text, reason, (payload::jsonb)->>'observed_at' FROM portable_held WHERE decision IS NULL
"""

#: Her newest real stick turn (a test body's isn't his). Whether the house sees it is asked of the house's OWN read
#: (portable_context.PORTABLE_TURNS_SQL with the live settings), never of a copy: 12/24, the copy had missed the age
#: limit and the test bodies, and said yes whatever the house did.
NEWEST_PORTABLE_SQL = """\
SELECT id, created_at, channel_id FROM v2_turns
WHERE channel_id LIKE 'portable:%%' AND person_id = %(person_id)s
  AND NOT (COALESCE(channel_id::text, '') LIKE ANY(%(test_bodies)s::text[]))
ORDER BY created_at DESC LIMIT 1
"""

#: The names his own accounts carry on their platforms, other than the one she calls him (owner_named_in_room).
OWNER_ALIASES_SQL = """\
SELECT DISTINCT pi.username FROM platform_identities pi JOIN persons p ON p.id = pi.person_id
WHERE pi.person_id = %(person_id)s::uuid AND COALESCE(btrim(pi.username), '') <> ''
  AND lower(btrim(pi.username)) <> lower(btrim(p.display_name))
"""


HELD_FOLLOWUPS_SQL = """\
SELECT id, headline, created_at FROM v2_reachouts
WHERE source = 'kael_note' AND status = 'dropped' AND reason LIKE 'held:%%'
  AND created_at > now() - %(window)s::interval
ORDER BY created_at
"""


def note_followups_held(rows) -> Signal:
    """D70 (Chris 11/18 17:45): her follow-ups after Kael's notes are never held silently.

    A follow-up from a tool-less turn that claimed an act is held (it can't back it), and the
    desk records it. Each one gets a human look: a false hold silences her, the one-way feeling
    he named on 11/07 ("when i tell her to ask you something, she never follows up with me")."""
    held = [dict(zip(('id', 'headline', 'created_at'), row)) for row in rows]
    return _result(
        'note_followups_held', held, len(held),
        ok_detail='no follow-up of hers was held',
        bad_detail=lambda bad: (f"{len(bad)} follow-up(s) after Kael's notes held (a false hold silences "
                                f"her; look at each): newest '{str(bad[-1].get('headline') or '')[:120]}'"
                                + newest_when(bad)))


def run_signals(*, turns_conn, memories_conn=None, person_id=None, aliases=(),
                window='24 hours', portable_limit=100, portable_max_age_days=0, retired_openings=(), test_bodies=None):
    """Every signal, over one window. Returns the results; never writes anything.

    memories_conn is separate because the memories live in the prod database while
    the turns and the quarantine live in the brain's own — the same split every other
    worker here observes. aliases: names typed by hand; none given, his own are read from the people tables.
    portable_limit and portable_max_age_days: the live settings of the house's read.
    """
    if not aliases and memories_conn is not None and person_id:
        aliases = [row[0] for row in memories_conn.execute(OWNER_ALIASES_SQL, {'person_id': person_id}).fetchall()]
    if test_bodies is None:
        from .extraction import DEFAULT_TEST_BODY_PATTERNS as test_bodies
    turns = [dict(zip(('id', 'channel', 'display_name', 'emitted_reply', 'room_context',
                      'created_at', 'input_text', 'tool_calls'), row))
             for row in turns_conn.execute(WINDOW_TURNS_SQL, {'window': window}).fetchall()]
    held = [dict(zip(('id', 'reason', 'observed_at'), row))
            for row in turns_conn.execute(HELD_SQL).fetchall()]

    results = [
        room_on_public_turns(turns),
        owner_named_in_room(turns, aliases=aliases),
        typed_replies_untagged(turns),
        quarantine_not_noisy(held),
        held_review_is_current(held, now=_now()),
        house_state_claims_are_grounded(turns, retired_openings=retired_openings),
        answers_not_relays(turns),
        note_followups_held(turns_conn.execute(HELD_FOLLOWUPS_SQL, {'window': window}).fetchall()),
    ]

    mark_sql, waiting_sql = _memory_pass_sql()
    mark = turns_conn.execute(mark_sql, {'source': 'v2_turns'}).fetchone()
    if mark is None:
        results.append(memory_pass_not_stuck(watermark=None, waiting=0))
    else:
        count, oldest = turns_conn.execute(waiting_sql, {
            'after': mark[0], 'limit': 500, 'test_bodies': list(test_bodies),
            'grace': MEMORY_PASS_GRACE_HOURS}).fetchone()
        results.append(memory_pass_not_stuck(watermark=mark[0], waiting=int(count or 0), oldest=oldest))

    if memories_conn is not None:
        memories = [dict(zip(('id', 'length'), row))
                    for row in memories_conn.execute(MEMORY_LENGTHS_SQL,
                                                     {'window': window}).fetchall()]
        results.append(memory_not_truncated(memories))

    if person_id:
        from ..services.portable_context import PORTABLE_TURNS_SQL

        bodies = list(test_bodies)
        newest = turns_conn.execute(NEWEST_PORTABLE_SQL, {'person_id': person_id, 'test_bodies': bodies}).fetchone()
        seen = turns_conn.execute(PORTABLE_TURNS_SQL, {'person_id': person_id, 'limit': portable_limit, 'test_bodies': bodies,
                                                       'max_age_days': portable_max_age_days}).fetchall()
        age = (_now() - newest[1]).days if newest else 0
        if newest and not seen and portable_max_age_days and age >= portable_max_age_days:
            results.append(Signal('portable_reaches_house', SKIP, f'her newest stick turn is {age} days old, past the '
                                  f'{portable_max_age_days} that ride along: nothing to carry', 0))
        else:
            results.append(portable_reaches_house(
                newest_portable_id=newest[0] if newest else None,
                visible_ids=[newest[0]] if newest and any((r[3], r[2]) == (newest[1], newest[2]) for r in seen) else []))
    return results
