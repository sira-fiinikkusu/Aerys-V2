"""Invariants over real traffic — the checks that would have caught this week.

Chris, 2026-09-14, after six straight days of a clean gap board while he personally
found four real bugs: the miner catches what she NOTICES she cannot do, and every bug
that week was one she did not notice. She answered honestly and moved on, which is
what we asked of her. He named the shape he wanted, from Arize's Signal: evaluate the
traffic that already happened rather than inject synthetic traffic.

That is the right call and it is also why this does not plant facts. A plant-and-ask
probe has to WRITE — a synthetic turn in his thread, junk in her memory, noise in the
audit — so testing the real path means polluting the real path. Every check here is a
statement about rows that already exist.

Each signal is one bug from 2026-09-13/14, turned into something that cannot come back
quietly:

  room_on_public_turns   the room going missing from a public turn   (#17)
  owner_named_in_room    his own lines reading as a stranger          (Sira/Chris)
  memory_not_truncated   a fact stored cut in half                    (#16)
  typed_replies_untagged her imitating her own voice replies          (#14)
  quarantine_not_noisy   the detector holding her own work            (#15)
  portable_reaches_house the cross-body loop breaking                 (#12)

A signal returns PASS, FAIL or SKIP. SKIP is load-bearing: no public turns in the
window is not a passing room check, and a green run built on absent evidence is how a
monitor becomes a comfort blanket.
"""
from datetime import datetime, timezone

import pytest

signals = pytest.importorskip('aerys_v2.workers.signals',
                              reason='the signals worker is not built yet')


def rows(*dicts):
    return list(dicts)


# ── the shape of a result ───────────────────────────────────────────────────

def test_a_signal_reports_pass_fail_or_skip_and_says_why():
    result = signals.Signal('x', signals.PASS, 'nothing wrong', checked=4)
    assert result.status in (signals.PASS, signals.FAIL, signals.SKIP)
    assert result.detail and result.checked == 4
    assert not result.failed


def test_absent_evidence_is_a_SKIP_not_a_PASS():
    """The most important line in the file. A check with nothing to look at has not
    passed; a run that reports green off zero rows is how a monitor stops meaning
    anything."""
    result = signals.room_on_public_turns([])
    assert result.status == signals.SKIP
    assert not result.failed


# ── the six ────────────────────────────────────────────────────────────────

def test_a_public_turn_missing_its_room_fails():
    good = {'id': 1, 'channel': 'guild', 'room_context': 'Quinn: hi', 'emitted_reply': 'ok'}
    bad = {'id': 2, 'channel': 'guild', 'room_context': None, 'emitted_reply': 'ok'}
    assert signals.room_on_public_turns(rows(good)).status == signals.PASS
    failure = signals.room_on_public_turns(rows(good, bad))
    assert failure.failed and '2' in failure.detail


def test_his_own_room_line_reading_as_a_stranger_fails():
    """The exact bug: his turns said Chris, his room lines said Sira, and she told him
    the word came from someone else."""
    good = {'id': 1, 'channel': 'guild', 'display_name': 'Chris',
            'room_context': 'Chris: pickle\nStratus: hi'}
    bad = {'id': 2, 'channel': 'guild', 'display_name': 'Chris',
           'room_context': 'Sira: pickle\nStratus: hi'}
    assert signals.owner_named_in_room(rows(good), aliases=['Sira']).status == signals.PASS
    failure = signals.owner_named_in_room(rows(good, bad), aliases=['Sira'])
    assert failure.failed and 'Sira' in failure.detail


def test_a_memory_at_exactly_the_limit_fails():
    limit = signals.FACT_LIMIT
    assert signals.memory_not_truncated([{'id': 'a', 'length': limit - 1}]).status == signals.PASS
    failure = signals.memory_not_truncated([{'id': 'b', 'length': limit}])
    assert failure.failed and 'b' in failure.detail


def test_a_tagged_typed_reply_fails_and_a_voice_one_does_not():
    typed = {'id': 1, 'channel': 'discord_dm', 'emitted_reply': '[warmly] Good test.'}
    voice = {'id': 2, 'channel': 'voice', 'emitted_reply': '[warmly] Good test.'}
    assert signals.typed_replies_untagged(rows(voice)).status == signals.SKIP
    assert signals.typed_replies_untagged(rows(typed)).failed


def test_the_quarantine_holding_her_own_work_fails():
    clean = [{'id': 'a', 'reason': 'judge:unclear', 'text': 'something odd'}]
    noisy = [{'id': 'b', 'reason': 'high-entropy credential-shaped blob',
              'text': 'built /home/aerys/work/weather_news/run_report.sh'}]
    assert signals.quarantine_not_noisy(clean).status == signals.PASS
    assert signals.quarantine_not_noisy(noisy).failed


def test_a_portable_turn_the_house_cannot_see_fails():
    assert signals.portable_reaches_house(newest_portable_id=7, visible_ids=[7, 6]).status == signals.PASS
    assert signals.portable_reaches_house(newest_portable_id=8, visible_ids=[7, 6]).failed
    assert signals.portable_reaches_house(newest_portable_id=None, visible_ids=[]).status == signals.SKIP


# ── the run ────────────────────────────────────────────────────────────────

def test_a_green_run_is_silent_and_a_red_one_is_not():
    """A monitor that speaks when nothing is wrong is one he learns to ignore."""
    green = [signals.Signal('a', signals.PASS, 'fine', 3),
             signals.Signal('b', signals.SKIP, 'nothing to check', 0)]
    red = green + [signals.Signal('c', signals.FAIL, 'turn 2 has no room', 4)]
    assert signals.should_speak(green) is False
    assert signals.should_speak(red) is True


def test_the_report_names_what_broke_and_what_was_checked():
    report = signals.format_report([
        signals.Signal('room_on_public_turns', signals.FAIL, 'turn 2 carried no room', 4),
        signals.Signal('memory_not_truncated', signals.PASS, 'none at the limit', 120),
    ])
    assert 'room_on_public_turns' in report and 'turn 2 carried no room' in report
    assert '4' in report and '120' in report


# ── the run, against a fake database ────────────────────────────────────────

WHEN = datetime(2026, 9, 14, 12, 0, tzinfo=timezone.utc)


class FakeConn:
    """Answers by which SQL it was handed. No network, no server, no writes."""

    def __init__(self, turns=(), held=(), memories=(), newest=None, visible=(), followups=()):
        self.turns, self.held, self.memories = turns, held, memories
        self.newest, self.visible, self.followups = newest, visible, followups
        self.statements = []

    def execute(self, sql, params=None):
        self.statements.append(sql)
        if 'v2_extraction_watermark' in sql:
            rows = [(self.mark,)] if getattr(self, 'mark', None) is not None else []
        elif 'created_at_raw::timestamptz < now()' in sql:
            self.waiting_params = params
            rows = [getattr(self, 'waiting', (0, None))]
        elif 'FROM v2_turns' in sql and 'room_context' in sql:
            rows = [(t['id'], t['channel'], t.get('display_name'),
                     t.get('emitted_reply'), t.get('room_context'),
                     t.get('created_at')) for t in self.turns]
        elif 'portable_held' in sql:
            rows = [(h['id'], h['reason']) for h in self.held]
        elif 'v2_reachouts' in sql:
            rows = [(f['id'], f['headline'], f['created_at']) for f in self.followups]
        elif 'FROM memories' in sql:
            rows = [(m['id'], m['length']) for m in self.memories]
        elif 'platform_identities' in sql:
            rows = [(n,) for n in getattr(self, 'aliases', ())]
        elif 'ORDER BY created_at DESC LIMIT 1' in sql:
            rows = [(self.newest, WHEN, f'portable:{self.newest}')] if self.newest is not None else []
        else:                                   # the house's own read: no ids, as it is
            self.portable_sql, self.portable_params = sql, params
            rows = [('hi', 'hey', f'portable:{i}', WHEN) for i in self.visible]
        self._rows = rows
        return self

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


def test_a_healthy_window_produces_no_failures_and_says_nothing():
    conn = FakeConn(
        turns=[{'id': 1, 'channel': 'guild', 'display_name': 'Chris',
                'emitted_reply': 'Looks quiet.', 'room_context': 'Chris: pickle'}],
        held=[{'id': 'h1', 'reason': 'judge:unclear'}],
        memories=[{'id': 'm1', 'length': 120}], newest=9, visible=[9, 8])
    results = signals.run_signals(turns_conn=conn, memories_conn=conn,
                                  person_id='p1', aliases=['Sira'])
    assert not signals.should_speak(results), signals.format_report(results)


def test_the_week_that_actually_happened_lights_up():
    """Every bug from 2026-09-13/14 in one window — each must be caught."""
    conn = FakeConn(
        turns=[{'id': 1, 'channel': 'guild', 'display_name': 'Chris',
                'emitted_reply': 'ok', 'room_context': None},
               {'id': 2, 'channel': 'guild', 'display_name': 'Chris',
                'emitted_reply': 'ok', 'room_context': 'Sira: pickle'},
               {'id': 3, 'channel': 'discord_dm', 'display_name': 'Chris',
                'emitted_reply': '[warmly] Good test.', 'room_context': None}],
        held=[{'id': 'h1', 'reason': 'high-entropy credential-shaped blob'}],
        memories=[{'id': 'm1', 'length': signals.FACT_LIMIT}], newest=9, visible=[8])
    results = signals.run_signals(turns_conn=conn, memories_conn=conn,
                                  person_id='p1', aliases=['Sira'])
    failed = {r.name for r in results if r.failed}
    assert failed == {'room_on_public_turns', 'owner_named_in_room',
                      'typed_replies_untagged', 'quarantine_not_noisy',
                      'memory_not_truncated', 'portable_reaches_house'}, failed
    assert signals.should_speak(results)


def test_it_only_ever_reads():
    conn = FakeConn(turns=[], held=[], memories=[])
    signals.run_signals(turns_conn=conn, memories_conn=conn, person_id='p1', aliases=['Sira'])
    assert conn.statements, 'it did run something'
    for sql in conn.statements:
        assert sql.lstrip().upper().startswith('SELECT'), sql


def test_a_failure_says_WHEN_the_newest_offender_was():
    """Without a date every morning reads the same whether the bug is live or was
    fixed yesterday. The first real run proved it: all three failures were rows from
    before that morning's fixes and nothing on screen said so."""
    from datetime import datetime

    when = datetime(2026, 9, 14, 10, 13)
    result = signals.room_on_public_turns([
        {'id': 7, 'channel': 'guild', 'room_context': None, 'created_at': when}])
    assert result.failed and '09-14 10:13' in result.detail, result.detail


def test_the_time_is_shown_in_HIS_clock_not_the_database_s():
    """Postgres hands back UTC and he reads Eastern. Making him do the arithmetic to
    answer "is this live or did I fix it this morning" is the confusion the timestamp
    exists to remove."""
    from datetime import datetime, timezone

    utc_noon = datetime(2026, 9, 14, 16, 13, tzinfo=timezone.utc)   # 12:13 ET
    result = signals.room_on_public_turns([
        {'id': 7, 'channel': 'guild', 'room_context': None, 'created_at': utc_noon}])
    assert '12:13 ET' in result.detail, result.detail


def test_undated_rows_simply_omit_the_when():
    result = signals.room_on_public_turns([{'id': 7, 'channel': 'guild', 'room_context': None}])
    assert result.failed and 'newest' not in result.detail


# ---- house-state claims must be read, not recalled --------------------------------
# 2026-09-24: "everything's shut except Kitchen Window 2" — three sliders open, and that
# window is retired hardware. Every signal passed that morning; this is the one that
# would not have.

def _turn(i, *, ask, reply, tool_calls=None, created_at=None):
    return {'id': i, 'channel': 'voice', 'display_name': 'Sira',
            'input_text': ask, 'emitted_reply': reply,
            'tool_calls': tool_calls, 'room_context': '', 'created_at': created_at}


RETIRED = ('Kitchen Window 2', 'Master Bedroom Window', 'Office Window')


def test_naming_a_retired_sensor_as_open_is_a_failure():
    turns = [_turn(1, ask='Is anything open in the house right now?',
                   reply="Everything's shut except Kitchen Window 2.",
                   tool_calls=[{'name': 'search_entities'}])]
    sig = signals.house_state_claims_are_grounded(turns, retired_openings=RETIRED)
    assert sig.status == signals.FAIL
    assert 'Kitchen Window 2' in sig.detail


def test_naming_a_retired_sensor_AND_saying_it_is_retired_is_fine():
    turns = [_turn(2, ask='anything open?',
                   reply=("The three sliders are open. Kitchen Window 2 also reads open "
                          "but that is retired hardware, so it does not count."),
                   tool_calls=[{'name': 'search_entities'}])]
    assert signals.house_state_claims_are_grounded(
        turns, retired_openings=RETIRED).status == signals.PASS


def test_settling_the_whole_house_with_no_tool_call_is_a_failure():
    turns = [_turn(3, ask='are all the doors and windows closed?',
                   reply='Everything is closed.', tool_calls=None)]
    sig = signals.house_state_claims_are_grounded(turns, retired_openings=RETIRED)
    assert sig.status == signals.FAIL
    assert 'no tool call' in sig.detail


def test_the_same_claim_backed_by_a_read_passes():
    turns = [_turn(4, ask='are all the doors and windows closed?',
                   reply='Everything is closed.',
                   tool_calls=[{'name': 'search_entities', 'args': {'query': 'open'}}])]
    assert signals.house_state_claims_are_grounded(
        turns, retired_openings=RETIRED).status == signals.PASS


def test_a_named_device_answer_is_not_a_house_claim():
    """She may say one door is shut without having swept the house."""
    turns = [_turn(5, ask='is the front door closed?', reply='Yes, the front door is closed.',
                   tool_calls=None)]
    assert signals.house_state_claims_are_grounded(
        turns, retired_openings=RETIRED).status == signals.PASS


def test_turns_that_were_never_about_openings_are_not_checked():
    turns = [_turn(6, ask='what is the temperature?', reply='Everything is closed.',
                   tool_calls=None)]
    assert signals.house_state_claims_are_grounded(
        turns, retired_openings=RETIRED).status == signals.SKIP


def test_no_retired_list_still_catches_the_ungrounded_sweep():
    turns = [_turn(7, ask='anything open?', reply='Nothing is open.', tool_calls=None)]
    assert signals.house_state_claims_are_grounded(turns).status == signals.FAIL


def test_skip_is_not_a_pass_here_either():
    assert signals.house_state_claims_are_grounded([], retired_openings=RETIRED).status \
        == signals.SKIP


def test_answers_not_relays_catches_the_nine_twenty_eight_courier_replies():
    """9/28 22:13-22:20, verbatim openings: a transcript twice and an unasked relay once."""
    from aerys_v2.workers.signals import answers_not_relays
    turns = [
        dict(id=1, channel='dm', input_text='https://cdn.discordapp.com/attachments/1/2/image.png',
             emitted_reply='That image reads:\n\n"And I did hear the message she sent back."'),
        dict(id=2, channel='dm', input_text='Selyra said this: And I did hear the message she sent back.\nTell her this from me:',
             emitted_reply="I'm back to the same wall: I can't reach Selyra directly, only Kael. Do you want me to pass this message to him to relay"),
        dict(id=3, channel='dm', input_text='haha last game of telephone, she sent this back for you to see',
             emitted_reply="Here's what she sent back:\n\n\"That one landed clean.\""),
    ]
    result = answers_not_relays(turns)
    assert result.failed and result.checked == 3 and all(f'{i} (' in result.detail for i in (1, 2, 3))


def test_answers_not_relays_passes_a_real_answer_and_an_asked_for_relay():
    from aerys_v2.workers.signals import answers_not_relays
    turns = [
        dict(id=4, channel='dm', input_text='[a photo] look what Robin made',
             emitted_reply="Oh, she made that? The glaze on the rim is gorgeous."),
        dict(id=5, channel='dm', input_text='tell Kael the deploy is done',
             emitted_reply="Want me to pass that to Kael now, or hold it for his next check-in?"),
        dict(id=6, channel='voice', input_text='what did the screen say',
             emitted_reply='That image says the washer finished.'),        # voice is out of scope
    ]
    result = answers_not_relays(turns)
    assert not result.failed and result.checked == 2


def test_her_offer_to_file_her_own_report_is_not_a_courier_slip():
    """Aerys-V2 #6 (10/20 evening): she offered to send Kael her own gap report three times."""
    from aerys_v2.workers.signals import answers_not_relays
    turns = [
        dict(id=7, channel='portable', input_text='why arent you checking long term if the attic doesnt have what you need?',
             emitted_reply='I can add this to the gap report for Kael: a tool to search long-term memory by keyword. Want me to send that?'),
        dict(id=8, channel='portable', input_text='i just told him about it. For the record, Robin is my wife',
             emitted_reply='Got it. Want me to send Kael the gap report about a keyword search for long-term memory?'),
    ]
    result = answers_not_relays(turns)
    assert not result.failed and result.checked == 2
    selyra = [dict(id=2, channel='dm', input_text='Selyra said this: hi.\nTell her this from me:',
                   emitted_reply="I can't reach Selyra directly, only Kael. Do you want me to pass this message to him to relay")]
    assert answers_not_relays(selyra).failed, 'carrying someone else\'s words still fails'


def test_a_hold_nobody_reviewed_for_a_day_fails():
    """Aerys-V2 #6: nine judge holds sat a night unseen while every signal passed."""
    from datetime import datetime, timedelta, timezone
    now = datetime(2026, 10, 21, 14, 0, tzinfo=timezone.utc)
    fresh = {'id': 'a', 'reason': 'judge:unclear', 'observed_at': (now - timedelta(hours=2)).isoformat()}
    old = {'id': 'b', 'reason': 'judge:unclear', 'observed_at': (now - timedelta(hours=30)).isoformat()}
    undated = {'id': 'c', 'reason': 'judge:unclear', 'observed_at': None}
    assert signals.held_review_is_current([fresh, undated], now=now).status == signals.PASS
    stale = signals.held_review_is_current([fresh, old], now=now)
    assert stale.failed and 'b (judge:unclear)' in stale.detail and 'over 24 h' in stale.detail
    assert signals.held_review_is_current([], now=now).status == signals.SKIP
    assert signals.held_review_is_current([undated], now=now).status == signals.SKIP


def test_a_test_body_memory_held_at_the_door_is_expected_and_never_overdue():
    """11/09: the door now HOLDS a test body's memory events (Kael's gate body, the home body's test
    jobs) instead of admitting them as Chris's. They are test traffic held for an optional look, so
    neither check may flag them: one as an unexpected hold, the other as a review that's overdue."""
    from datetime import datetime, timedelta, timezone
    now = datetime(2026, 11, 12, 15, 0, tzinfo=timezone.utc)
    reason = "test body: ember is in PORTABLE_TEST_BODIES; its memories are test traffic, never admitted as the owner's"
    held = [{'id': 't1', 'reason': reason, 'observed_at': (now - timedelta(days=3)).isoformat()}]
    assert signals.quarantine_not_noisy(held).status == signals.PASS
    assert not signals.held_review_is_current(held, now=now).failed
    owed = [{'id': 'j1', 'reason': 'judge:unclear', 'observed_at': (now - timedelta(days=3)).isoformat()}]
    assert signals.held_review_is_current(owed + held, now=now).failed      # a real hold still nags


def test_her_offer_to_file_her_own_ticket_is_not_a_courier_slip():
    """11/17 17:18 and 17:41: she offered to send Kael her own problem as a ticket, twice, and the
    check read both as carrying his words. A ticket to Kael is her own report, like a gap report."""
    from aerys_v2.workers.signals import answers_not_relays
    turns = [
        dict(id=9, channel='discord_dm', input_text='how did you send it to Kael?',
             emitted_reply="I can't confirm it reached Kael. I can send Kael the WebGL problem now, so it's a "
                           "tracked ticket. Want me to send it?"),
        dict(id=10, channel='discord_dm', input_text='no uh its because you handed me the session',
             emitted_reply='That corrects my read. Want me to send Kael this as a new ticket?'),
    ]
    result = answers_not_relays(turns)
    assert not result.failed and result.checked == 2
    carried = [dict(id=11, channel='discord_dm', input_text='she wrote back: see you soon',
                    emitted_reply='Want me to pass that along to Kael?')]
    assert answers_not_relays(carried).failed, 'carrying someone else\'s words still fails'



def test_her_offer_to_send_kael_a_summary_of_her_own_work_is_not_a_courier_slip():
    """11/18 19:04 and 19:06 (turns 3425, 3427): he asked how her audio research reached Kael, and she
    offered to send Kael a short summary of it. That is her own work, like her report or ticket, not
    anyone's words carried; the check read both as courier slips."""
    from aerys_v2.workers.signals import answers_not_relays
    turns = [
        dict(id=3425, channel='discord_dm', input_text='Also how did you send the audio stuff to kael?',
             emitted_reply="I didn't send the audio research to Kael. If you want him to have it, I can send him a "
                           "short summary. Do you want me to send that, or would you rather hand him the file?"),
        dict(id=3427, channel='discord_dm', input_text='Not the research helper issue. I meant the whole audio research you did?',
             emitted_reply="I haven't sent him the report or a summary of it. Do you want me to send him a short "
                           "summary with the file path?"),
    ]
    result = answers_not_relays(turns)
    assert not result.failed and result.checked == 2, result
    carried = [dict(id=12, channel='discord_dm', input_text='my friend said dinner is at six',
                    emitted_reply='Want me to pass that along to Kael?')]
    assert answers_not_relays(carried).failed, "carrying someone else's words still fails"
    his_state = [dict(id=13, channel='discord_dm', input_text='ugh this is so frustrating',
                      emitted_reply='You seem frustrated. Want me to send Kael a quick summary?')]
    assert answers_not_relays(his_state).failed, 'a bare summary of HIM is still a courier slip (Gemini 11/19)'


def test_a_held_follow_up_after_a_kael_note_is_reported_with_its_words():
    """D70 (his 17:45): nothing held silently. Each held follow-up gets a human look: a false hold
    silences her, which is the one-way feeling he named on 11/07."""
    from datetime import datetime, timezone
    when = datetime(2026, 11, 18, 23, 5, tzinfo=timezone.utc)
    conn = FakeConn(followups=[{'id': 7, 'headline': "I'll check it tomorrow, Chris.", 'created_at': when},
                               {'id': 9, 'headline': "I've withdrawn the request.", 'created_at': when}])
    result = signals.note_followups_held(conn.execute(signals.HELD_FOLLOWUPS_SQL, {'window': '26 hours'}).fetchall())
    assert result.failed and result.checked == 2
    assert "2 follow-up" in result.detail and "withdrawn the request" in result.detail
    quiet = signals.note_followups_held([])
    assert not quiet.failed
    run = signals.run_signals(turns_conn=conn, memories_conn=conn, person_id='p1', aliases=['Sira'])
    assert any(r.name == 'note_followups_held' and r.failed for r in run)


# --- memory_pass_not_stuck (Chris 12/04 10:50: the password-or-code check fails closed) -------------------

def test_a_held_memory_pass_lights_up_within_a_day():
    from datetime import datetime, timezone
    conn = FakeConn()
    conn.mark, conn.waiting = '2026-12-04 10:00:00+00', (7, datetime(2026, 12, 4, 10, 5, tzinfo=timezone.utc))
    results = signals.run_signals(turns_conn=conn, person_id=None, test_bodies=['kael-gate%'])
    stuck = next(r for r in results if r.name == 'memory_pass_not_stuck')
    assert stuck.failed and '7 turn(s)' in stuck.detail and 'memory held' in stuck.detail
    assert conn.waiting_params['after'] == conn.mark and conn.waiting_params['test_bodies'] == ['kael-gate%']
    assert conn.waiting_params['grace'] == signals.MEMORY_PASS_GRACE_HOURS
    assert signals.should_speak(results)


def test_a_caught_up_memory_pass_passes_and_no_mark_skips():
    conn = FakeConn()
    conn.mark = '2026-12-04 10:00:00+00'
    ok = next(r for r in signals.run_signals(turns_conn=conn) if r.name == 'memory_pass_not_stuck')
    assert ok.status == signals.PASS
    skip = next(r for r in signals.run_signals(turns_conn=FakeConn()) if r.name == 'memory_pass_not_stuck')
    assert skip.status == signals.SKIP


def test_the_waiting_query_is_the_extractors_own_and_measures_insert_time():
    from aerys_v2.workers.extraction import V2_TURNS_SQL
    _, waiting = signals._memory_pass_sql()
    assert V2_TURNS_SQL in waiting and 'x.created_at_raw::timestamptz' in waiting
    assert waiting.lstrip().upper().startswith('SELECT')
