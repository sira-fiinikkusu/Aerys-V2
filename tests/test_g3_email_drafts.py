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

    def claim(self, draft_id):
        r = next(r for r in self.rows if r['id'] == draft_id)
        if r['state'] != 'shown':
            return False
        r['state'] = 'sending'
        return True

    def finish(self, draft_id, state):
        r = next(r for r in self.rows if r['id'] == draft_id)
        if r['state'] == 'sending':
            r['state'] = state


def gate_with(drafts):
    return SimpleNamespace(email_drafts=drafts)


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
    assert store.claim(1) is True
    store.finish(1, 'sent')
    assert calls[0][0].startswith('INSERT INTO v2_email_drafts') and "state = 'shown' RETURNING id" in calls[2][0]
    assert "AND state = 'sending'" in calls[3][0]
