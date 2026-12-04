"""G3 (#257, Chris 12/03 19:49 "go with your picks"; Nod review item 7): on a turn with no outside text, an email
goes only as the newest draft she showed in this thread, after his plain yes in a NEWER message, claimed once.
Through the real outside guard, with an in-memory draft table."""
import asyncio
import itertools
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from aerys_v2 import email_drafts as ed
from aerys_v2.outside_guard import outside_guard, outside_middleware

MAIL = {'to': 'bob@example.com', 'subject': 'Friday  plans', 'body': ' See you at 6. '}


class Drafts:
    """v2_email_drafts in memory, same contract as email_drafts.EmailDrafts."""
    def __init__(self, fresh=True):
        self.rows, self.ids, self.fresh = [], itertools.count(1), fresh

    def record(self, thread, digest, human_id):
        self.rows.append({'id': next(self.ids), 'thread': thread, 'digest': digest, 'human': human_id, 'state': 'shown'})

    def newest(self, thread):
        rows = [r for r in self.rows if r['thread'] == thread]
        if not rows:
            return None
        r = rows[-1]
        return (r['id'], r['digest'], r['human'], r['state'], self.fresh)

    def claim(self, draft_id, thread):
        r = next(r for r in self.rows if r['id'] == draft_id)
        newest = max(x['id'] for x in self.rows if x['thread'] == thread)
        if r['state'] != 'shown' or r['id'] != newest:
            return False
        r['state'] = 'sending'
        return True

    def finish(self, draft_id, state):
        r = next(r for r in self.rows if r['id'] == draft_id)
        if r['state'] == 'sending':
            r['state'] = state


def gate_with(drafts):
    """G3 is per process: install the store (or none: off) and hand the guard no approval gate."""
    ed.install(drafts, required=drafts is not None)
    return None


def req(messages, name, args, thread='discord:1'):
    return SimpleNamespace(state={'messages': messages}, tool_call={'name': name, 'args': args, 'id': 'c1'},
                           runtime=SimpleNamespace(config={'configurable': {'outside_text': {}, 'thread_id': thread}}))


ASK = HumanMessage(content='email Bob that I will see him Friday at 6', id='h1')
SHOWN = AIMessage(content='Here is the draft: ... Send it?', id='a1')


def draft_tool(r):
    return ToolMessage(content='DRAFT (not sent):\nTo: bob@example.com\n...', tool_call_id='c1', name='draft_email')


def sent_tool(r):
    return ToolMessage(content="Sent: email to bob@example.com — subject 'Friday plans'.", tool_call_id='c1', name='send_email')


def drafted(drafts, mail=MAIL, thread='discord:1'):
    outside_guard(req([ASK], 'draft_email', mail, thread), draft_tool, gate=gate_with(drafts))


def send(drafts, yes='yes send it', mail=MAIL, thread='discord:1', tool=sent_tool, human_id='h2'):
    msgs = [ASK, SHOWN, HumanMessage(content=yes, id=human_id)]
    return outside_guard(req(msgs, 'send_email', {**mail, 'confirmed': True}, thread), tool, gate=gate_with(drafts))


def test_the_draft_he_was_shown_goes_after_his_yes_once():
    d = Drafts()
    drafted(d)
    assert d.rows[0]['human'] == 'h1' and 'See you' not in str(d.rows)           # a digest, never the words
    out = send(d)
    assert out.content.startswith('Sent:') and d.rows[0]['state'] == 'sent'
    assert out.response_metadata.get('basis', '').endswith(ed.CONFIRMED_DRAFT)
    again = send(d)
    assert again.content == ed.ALREADY


def test_a_changed_mail_is_not_the_draft_he_saw():
    d = Drafts()
    drafted(d)
    for change in ({'body': 'See you at 7.'}, {'to': 'eve@example.com'}, {'subject': 'Saturday'}):
        assert send(d, mail={**MAIL, **change}, tool=lambda r: pytest.fail('sent')).content == ed.NOT_SHOWN


def test_whitespace_is_the_same_mail_as_send_email_sends_it():
    d = Drafts()
    drafted(d)
    assert send(d, mail={**MAIL, 'subject': 'Friday plans', 'body': 'See you at 6.'}).content.startswith('Sent:')


def test_no_draft_no_send():
    assert send(Drafts(), tool=lambda r: pytest.fail('sent')).content == ed.NOT_SHOWN


def test_drafted_and_sent_in_the_same_turn_is_refused():
    d = Drafts()
    drafted(d)
    out = outside_guard(req([ASK], 'send_email', {**MAIL, 'confirmed': True}), lambda r: pytest.fail('sent'),
                        gate=gate_with(d))
    assert out.content == ed.NO_YES


@pytest.mark.parametrize('words', ['change the subject first', 'yes but make it 7', 'send it to Eve instead', 'not yet'])
def test_anything_but_a_plain_yes_is_a_question_back(words):
    d = Drafts()
    drafted(d)
    assert send(d, yes=words, tool=lambda r: pytest.fail('sent')).content == ed.NO_YES
    assert d.rows[0]['state'] == 'shown'


def test_only_the_newest_draft_counts():
    d = Drafts()
    drafted(d)
    drafted(d, mail={**MAIL, 'body': 'Actually 7.'})
    assert send(d, tool=lambda r: pytest.fail('sent')).content == ed.NOT_SHOWN


def test_another_threads_draft_does_not_count():
    d = Drafts()
    drafted(d, thread='telegram:9')
    assert send(d, tool=lambda r: pytest.fail('sent')).content == ed.NOT_SHOWN


def test_an_old_draft_is_shown_again_first():
    d = Drafts(fresh=False)
    drafted(d)
    assert send(d, tool=lambda r: pytest.fail('sent')).content == ed.TOO_OLD


def test_a_definite_refusal_puts_it_back_and_anything_else_fails_it():
    d = Drafts()
    drafted(d)
    send(d, tool=lambda r: ToolMessage(content='NOT SENT: the mail server is unreachable right now (x).',
                                       tool_call_id='c1', name='send_email'))
    assert d.rows[0]['state'] == 'shown'
    with pytest.raises(RuntimeError):
        send(d, human_id='h3', tool=lambda r: (_ for _ in ()).throw(RuntimeError('boom')))
    assert d.rows[0]['state'] == 'failed'
    assert send(d, human_id='h4', tool=lambda r: pytest.fail('sent')).content == ed.ALREADY


def test_a_failed_draft_store_sends_nothing():
    class Down(Drafts):
        def newest(self, thread):
            raise RuntimeError('nas down')
    assert send(Down(), tool=lambda r: pytest.fail('sent')).content == ed.DOWN


def test_after_outside_text_his_button_still_decides():
    d = Drafts()
    drafted(d)
    msgs = [ASK, ToolMessage(content='an email', name='read_email', tool_call_id='r'), SHOWN,
            HumanMessage(content='yes', id='h2')]
    out = outside_guard(req(msgs, 'send_email', {**MAIL, 'confirmed': True}), lambda r: pytest.fail('sent'),
                        gate=gate_with(d))
    assert out.content.startswith('Not ') and d.rows[0]['state'] == 'shown'   # the button path (or fail-closed), never G3


def test_without_a_draft_store_nothing_changes():
    out = send(None)
    assert out.content.startswith('Sent:')


def test_switched_on_but_no_table_refuses_a_clean_send():
    ed.install(None, required=True)
    msgs = [ASK, SHOWN, HumanMessage(content='yes', id='h2')]
    out = outside_guard(req(msgs, 'send_email', {**MAIL, 'confirmed': True}), lambda r: pytest.fail('sent'), gate=None)
    assert out.content == ed.DOWN


@pytest.mark.parametrize('words', ['thanks', 'please', 'now', 'thank you', 'goodgood', 'looks good', 'perfect',
                                   'great thanks', 'nice', 'ok but change it', 'yes and cc Robin', 'yesterday'])
def test_courtesy_or_praise_alone_is_not_a_yes(words):
    assert not ed.plain_yes(words)


@pytest.mark.parametrize('words', ['yes', 'Yes!', 'send it', 'go ahead', 'looks good, send it', 'yes please',
                                   'perfect, send it please', 'ok', 'yep go ahead thanks', 'do it now'])
def test_a_yes_is_a_yes(words):
    assert ed.plain_yes(words)


def test_a_break_mid_send_fails_the_draft_and_it_never_goes_again():
    d = Drafts()
    drafted(d)
    send(d, tool=lambda r: ToolMessage(content='MAY HAVE GONE: the connection to the mail server broke while sending (timeout).',
                                       tool_call_id='c1', name='send_email'))
    assert d.rows[0]['state'] == 'failed'
    assert send(d, human_id='h3', tool=lambda r: pytest.fail('sent twice')).content == ed.ALREADY


def test_a_server_refusal_reopens_only_when_certain():
    for words, state in (('NOT SENT: the mail server refused the message (550 no).', 'shown'),
                         ('NOT SENT: something new nobody listed', 'failed')):
        d = Drafts()
        drafted(d)
        send(d, tool=lambda r, w=words: ToolMessage(content=w, tool_call_id='c1', name='send_email'))
        assert d.rows[0]['state'] == state


def test_a_draft_recorded_between_the_read_and_the_claim_wins():
    d = Drafts()
    drafted(d)
    real_newest = d.newest

    def newest_then_new_draft(thread):
        row = real_newest(thread)
        d.record(thread, 'another', 'h2')                    # a newer draft lands before the claim
        return row
    d.newest = newest_then_new_draft
    assert send(d, tool=lambda r: pytest.fail('sent the older draft')).content == ed.ALREADY


def test_the_async_path_is_the_same_gate():
    d = Drafts()
    drafted(d)
    mw = outside_middleware(gate_with(d))
    msgs = [ASK, SHOWN, HumanMessage(content='go ahead', id='h2')]

    async def handler(r):
        return sent_tool(r)
    out = asyncio.run(mw.awrap_tool_call(req(msgs, 'send_email', {**MAIL, 'confirmed': True}), handler))
    assert out.content.startswith('Sent:') and d.rows[0]['state'] == 'sent'
    out = asyncio.run(mw.awrap_tool_call(req(msgs, 'send_email', {**MAIL, 'confirmed': True}), handler))
    assert out.content == ed.ALREADY


def test_the_digest_matches_send_emails_own_cleanup():
    assert ed.digest('Bob@Example.com', ' Friday   plans ', '\nSee you at 6.\n') == ed.digest('bob@example.com', 'Friday plans', 'See you at 6.')


def test_his_messages_carry_ids_in_graph_state():
    # G3 tells "a newer message from him" by message id: the graph's own reducer gives every message one.
    from langgraph.graph.message import add_messages
    state = add_messages([], [HumanMessage(content='email Bob')])
    state = add_messages(state, [AIMessage(content='draft...'), HumanMessage(content='yes')])
    ids = [m.id for m in state if isinstance(m, HumanMessage)]
    assert all(ids) and ids[0] != ids[1]


def test_the_real_table_contract_with_a_recording_connection():
    calls = []

    class Cur:
        def __init__(self, row): self.row = row
        def fetchone(self): return self.row

    class Conn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=()):
            calls.append((" ".join(sql.split()), params))
            return Cur((7,) if "RETURNING" in sql else (1, 'd', 'h1', 'shown', True))

    store = ed.EmailDrafts("postgresql://x/y", connect=lambda url, connect_timeout: Conn())
    store.record('t', 'd', 'h1')
    assert store.newest('t') == (1, 'd', 'h1', 'shown', True)
    assert store.claim(1, 't') is True
    store.finish(1, 'sent')
    sql = [c[0] for c in calls]
    assert sql[0].startswith('SELECT pg_advisory_xact_lock') and sql[1].startswith('INSERT INTO v2_email_drafts')
    assert "state = 'failed'" in sql[2] and "state = 'sending' AND state_at <" in sql[2]      # stale claims fail
    assert sql[4].startswith('SELECT pg_advisory_xact_lock') and calls[4][1] == calls[0][1]   # same thread lock
    assert "id = (SELECT max(id) FROM v2_email_drafts WHERE thread_id" in sql[5]              # only the newest
    assert "AND state = 'sending'" in sql[6]


# --- Codex review of eeb651d: a send that MAY have gone is never lost downstream --------------------------------
MAYBE = "MAY HAVE GONE: the connection to the mail server broke while sending (timeout). Don't send it again; tell him it may or may not have arrived."


def _receipts():
    from aerys_v2.service import _one_loop_receipts
    return _one_loop_receipts([
        HumanMessage(content='yes', id='h2'),
        AIMessage(content='', tool_calls=[{'id': 's1', 'name': 'send_email', 'args': {**MAIL, 'confirmed': True}}]),
        ToolMessage(content=MAYBE, tool_call_id='s1', name='send_email')])


def test_one_loop_keeps_it_uncertain_and_never_done():
    (r,) = _receipts()
    assert r['outcome'] == 'uncertain' and not r['done'] and not r['ok']


def test_a_failed_turn_still_says_the_email_may_have_gone():
    from aerys_v2.service import _one_loop_with_evidence
    out = _one_loop_with_evidence("Something went wrong.", _receipts())
    assert out.startswith("Something went wrong.") and "the email may have gone out" in out
    assert "Check it before asking me again" in out


def test_the_honesty_judge_hears_it_may_have_arrived():
    from aerys_v2.honesty_judge import this_turn
    (e,) = this_turn(_receipts())
    assert e['outcome'] == 'failed' and 'may or may not have arrived' in e['did']


def test_a_long_subject_never_cuts_the_judges_warning_off():
    from aerys_v2.honesty_judge import this_turn
    from aerys_v2.service import _one_loop_receipts
    rs = _one_loop_receipts([
        HumanMessage(content='yes', id='h2'),
        AIMessage(content='', tool_calls=[{'id': 's1', 'name': 'send_email',
                                           'args': {'to': 'sam@example.com', 'subject': 'x' * 300, 'body': 'b'}}]),
        ToolMessage(content=MAYBE, tool_call_id='s1', name='send_email')])
    (e,) = this_turn(rs)
    assert 'may or may not have arrived' in e['did']


def test_the_turn_record_and_her_reflection_say_it_may_have_gone():
    from aerys_v2.turns import extract_tool_calls
    calls = extract_tool_calls([
        AIMessage(content='', tool_calls=[{'id': 's1', 'name': 'send_email', 'args': {}}]),
        ToolMessage(content=MAYBE, tool_call_id='s1', name='send_email')])
    (c,) = calls
    assert c.get('uncertain') is True
    from datetime import datetime, timezone
    from aerys_v2.sleep import transcript
    turn = {"said_at": datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc), "channel": "discord",
            "input_text": "yes send it", "emitted_reply": "It may have gone.", "tool_calls": calls}
    out = transcript([turn], [])
    assert "send_email (may have gone: the connection broke while sending)" in out and "send_email (ok)" not in out


def test_a_mid_send_break_is_a_gap_signal_and_still_only_may_have_gone():
    from aerys_v2.turns import extract_tool_calls
    from aerys_v2.workers.capability_requests import _error_signals
    (c,) = extract_tool_calls([
        AIMessage(content='', tool_calls=[{'id': 's1', 'name': 'send_email', 'args': {}}]),
        ToolMessage(content=MAYBE, tool_call_id='s1', name='send_email')])
    assert c['ok'] is False and c['error_class'] == 'connection_broke_mid_send' and c['uncertain'] is True
    sigs = _error_signals({'tool_calls': [c], 'degraded': []})
    assert any(s.fingerprint == 'tool_error::send_email::connection_broke_mid_send' for s in sigs)


def test_a_brain_correction_after_his_yes_is_not_his_message():
    # The brain appends its own corrections as HumanMessages (no said-at stamp); his turns carry one.
    from aerys_v2.services.said_when import SAID_AT_KEY
    d = Drafts()
    ask = HumanMessage(content='email Bob', id='h1', additional_kwargs={SAID_AT_KEY: '2026-12-04T09:00:00-05:00'})
    outside_guard(req([ask], 'draft_email', MAIL), draft_tool, gate=gate_with(d))
    yes = HumanMessage(content='yes send it', id='h2', additional_kwargs={SAID_AT_KEY: '2026-12-04T09:01:00-05:00'})
    fix = HumanMessage(content='You said you did something but called no tool. Call the tool now.')
    out = outside_guard(req([ask, SHOWN, yes, AIMessage(content='sent!'), fix], 'send_email', {**MAIL, 'confirmed': True}),
                        sent_tool, gate=gate_with(d))
    assert out.content.startswith('Sent:') and d.rows[0]['state'] == 'sent'


# --- the real action graph, two turns on one thread (review of 278068f: hand-built requests aren't enough) ---------
def test_draft_then_his_yes_through_the_real_action_graph():
    pytest.importorskip("langchain.agents")
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import MemorySaver
    from test_action_loop_agent import Rec
    from aerys_v2.action_loop import AgentToolModels, build_agent_action_graph
    from aerys_v2.service import _human_turn

    sent = []

    @tool
    def draft_email(to: str, subject: str, body: str) -> str:
        """Draft an email."""
        return f"DRAFT (not sent):\nTo: {to}\nSubject: {subject}\n\n{body}"

    @tool
    def send_email(to: str, subject: str, body: str, confirmed: bool = False) -> str:
        """Send an email."""
        sent.append((to, subject, body))
        return f"Sent: email to {to} — subject {subject!r}."

    script = [AIMessage(content="", tool_calls=[{"id": "d1", "name": "draft_email", "args": dict(MAIL)}]),
              AIMessage(content="Here's the draft. Send it?"),
              AIMessage(content="", tool_calls=[{"id": "s1", "name": "send_email", "args": {**MAIL, "confirmed": True}}]),
              AIMessage(content="Sent.")]
    log = []
    models = AgentToolModels(*(Rec(label=n, script=script, log=log) for n in ("conv",)),
                             (Rec(label="std", script=script, log=log), True), (Rec(label="fast", script=script, log=log), True))
    graph = build_agent_action_graph(models, "SOUL", [draft_email, send_email], checkpointer=MemorySaver())
    d = Drafts()
    ed.install(d, required=True)
    conf = {"configurable": {"thread_id": "person:u1", "identity": {"user_id": "u1", "display_name": "Chris"}},
            "recursion_limit": 10}
    graph.invoke({"messages": [_human_turn("email Bob that I'll see him Friday at 6", "private", "h-1")]}, conf)
    assert [r["thread"] for r in d.rows] == ["person:u1"] and d.rows[0]["human"] == "h-1"
    out = graph.invoke({"messages": [_human_turn("yes send it", "private", "h-2")]}, conf)
    receipts = [m for m in out["messages"] if m.type == "tool" and m.name == "send_email"]
    assert receipts[-1].content.startswith("Sent:") and sent and d.rows[0]["state"] == "sent"
