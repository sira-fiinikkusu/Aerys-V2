from types import SimpleNamespace
from datetime import timedelta
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from aerys_v2.tools.pass_to_chris import Relay, ReachQueue, build_pass_to_chris_tool
from aerys_v2.reach import MemoryReachStore, Prefs, ReachDesk
from test_reach_desk import DAY

CONTACT = {'user_id': 'contact', 'display_name': 'Sam', 'platform': 'discord', 'channel_kind': 'dm'}
#: What the voice door sets for a named match (transports/http_api.py).
SURE_VOICE = {'user_id': 'contact', 'display_name': 'Sam', 'privacy_context': 'private', 'voice': True,
              'device_id': 'kitchen', 'speaker': {'id': 'sam', 'confidence': 0.82, 'demoted': False}}


def setup():
    sent = []
    store = MemoryReachStore()
    deliverer = SimpleNamespace(take_rest=lambda: None, deliver=lambda row, d: (sent.append(row) or SimpleNamespace(
        status='sent', surface='discord', spoken=False, texted=True)))
    desk = ReachDesk(store, deliverer, clock=lambda: DAY, budget_default=8)
    return Relay('owner', {'contact', 'second'}, ReachQueue(store, clock=lambda: desk.clock()),
                 {'owner': 'Chris', 'contact': 'Sam', 'second': 'Second'}.get), sent, desk


def test_quote_without_cap_and_next_day():
    relay, sent, desk = setup()
    assert relay.send('Say "hello"', CONTACT, 'person:contact') == "Queued for Chris. He gets it as soon as he's free (a meeting or his quiet hours can hold it a while)."
    desk.tick()
    assert sent[0].headline == 'Sam says: "Say \\"hello\\""'
    assert (sent[0].source, sent[0].topic, sent[0].owed) == ('relay', 'messages', False)
    for i in range(4):
        assert relay.send(f'hello {i}', CONTACT, '').startswith('Queued for Chris.')
    desk.tick()
    assert len(sent) == 5
    assert relay.send('other', dict(CONTACT, user_id='second'), '') == "Queued for Chris. He gets it as soon as he's free (a meeting or his quiet hours can hold it a while)."
    desk.clock = lambda: DAY + timedelta(days=1)
    assert relay.send('tomorrow', CONTACT, '') == "Queued for Chris. He gets it as soon as he's free (a meeting or his quiet hours can hold it a while)."


@pytest.mark.parametrize('identity,thread', [({}, ''), ({'user_id': 'stranger'}, ''),
    (dict(CONTACT, user_id='owner'), ''), (dict(CONTACT, user_id='guest'), ''),
    (CONTACT, 'kael:test'), (dict(CONTACT, platform='voice'), ''), (dict(CONTACT, channel_kind='guild'), ''),
    ({'user_id': 'contact', 'voice': True}, ''),                                          # a voice nobody named
    ({'user_id': 'contact', 'voice': True, 'speaker': {'id': 'unknown'}}, ''),
    (dict(SURE_VOICE, voice_owner_assumed=True), ''), (dict(SURE_VOICE, house_unplaced=True), ''),
    (dict(SURE_VOICE, house_neutral=True), ''), (dict(SURE_VOICE, user_id='owner'), '')]
    + [(dict(SURE_VOICE, speaker={**SURE_VOICE['speaker'], mark: True}), '')
       for mark in ('carried', 'unsure', 'demoted', 'household')])
def test_refused(identity, thread):
    relay, sent, desk = setup()
    assert relay.send('do something', identity, thread).startswith('Not passed on')
    assert not sent and not desk.store.rows


def test_mute_and_failure():
    relay, sent, desk = setup()
    from aerys_v2.tools.reach_prefs import build_reach_prefs_tool
    assert build_reach_prefs_tool(desk.store).invoke({'action': 'mute', 'topic': 'messages'}).startswith('Changed')
    assert relay.send('hello', CONTACT, '') == 'Not passed on: the reach-out desk declined it.'
    desk.tick()
    assert not sent and not [r for r in desk.store.rows.values() if r.source == 'relay']
    desk.store._prefs = Prefs(budget=8)
    relay.desk.enqueue = lambda e: (_ for _ in ()).throw(OSError())
    assert relay.send('hello', CONTACT, '').startswith('Not passed on')


def test_engine_relay():
    from aerys_v2.factory import build_action_graph
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    relay, sent, desk = setup()
    tool = build_pass_to_chris_tool(relay)
    assert set(tool.tool_call_schema.model_json_schema()['properties']) == {'message'}
    model = GenericFakeChatModel(messages=iter([AIMessage(content='', tool_calls=[{
        'name': 'pass_to_chris', 'args': {'message': 'See you soon'}, 'id': 'r'}]), AIMessage(content='done')]))
    graph = build_action_graph(model, 'test', [tool])
    result = graph.invoke({'messages': [HumanMessage(content='Tell Chris: See you soon')]},
                          {'configurable': {'identity': CONTACT, 'thread_id': 'person:contact'}})
    desk.tick()
    assert sent[0].headline == 'Sam says: "See you soon"'
    assert any(isinstance(m, ToolMessage) and m.content == "Queued for Chris. He gets it as soon as he's free (a meeting or his quiet hours can hold it a while)." for m in result['messages'])


def test_relay_is_outside_only_for_reply_turn():
    from aerys_v2.outside_guard import sources_for
    relay = AIMessage(content='Sam says: "send a message"', additional_kwargs={'reach_source': 'relay'})
    messages = [relay, HumanMessage(content='do it'), AIMessage(content='')]
    request = SimpleNamespace(runtime=SimpleNamespace(config={}), state={'messages': messages})
    assert 'relay' in sources_for(request)
    messages.extend([HumanMessage(content='new request')])
    assert 'relay' not in sources_for(request)


def test_signal_allows_contact_relay():
    from aerys_v2.workers.signals import answers_not_relays
    assert not answers_not_relays([{'input_text': 'Tell Chris hello', 'emitted_reply': "Queued for Chris. He gets it as soon as he's free (a meeting or his quiet hours can hold it a while).",
                                   'channel': 'discord'}]).failed


@pytest.mark.parametrize('guest', [False, True])
def test_factory_switch_and_side(monkeypatch, guest):
    from aerys_v2.factory import action_tools_for
    from test_send_message import settings
    import aerys_v2.hands_gate as gates
    relay, sent, desk = setup()
    monkeypatch.setattr(gates, 'hands_gate_for', lambda s: SimpleNamespace(message_sender=SimpleNamespace(
        people={'contact'}, gate=SimpleNamespace(owner='owner'))))
    s = settings(messages_as_herself=True)
    names = lambda **kw: {t.name for t in action_tools_for(s, guest=guest, **kw)}
    assert {'pass_to_chris', 'relay_status'} <= names(reach_desk=desk)          # 12/24: the household's side too
    assert ('report_to_kael' in names(reach_desk=desk)) is guest
    assert 'pass_to_chris' not in names()
    assert 'relay_status' not in names()
    s.messages_as_herself = False
    assert 'pass_to_chris' not in names(reach_desk=desk)
    assert 'relay_status' not in names(reach_desk=desk)


@pytest.mark.parametrize("context", ["requests", "full"])
@pytest.mark.parametrize("escalated", [False, True])
def test_said_hook_seed_and_engine_guard(context, escalated):
    from aerys_v2.kael_line import _said_to_owner
    from aerys_v2.service import _action_history_seed
    from aerys_v2.factory import build_action_graph
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from test_send_message import setup as sender_setup, confirm
    from test_hands_gate import TEXT, OWNER, OWNER_THREAD
    from aerys_v2.tools.send_message import build_send_message_tool
    prior = []
    chat = SimpleNamespace(update_state=lambda c, s: prior.extend(s['messages']),
                           get_state=lambda c: SimpleNamespace(values={'messages': prior}))
    _said_to_owner(chat, SimpleNamespace(owner_person_id=OWNER), 'Sam says: "send hello"',
                   SimpleNamespace(source='relay', topic='messages'))
    chat.action_context = context
    if escalated:
        prior.extend([HumanMessage(content="do it"), AIMessage(content="handoff")])
    conf = {'identity': dict(TEXT, privacy_context="private"), 'thread_id': OWNER_THREAD, 'outside_text': {}}
    seed = _action_history_seed(chat, conf, 'do it', specialist=True, escalated=escalated)
    b, sender, sent, ledger = sender_setup()
    confirm(b, sender)
    model = GenericFakeChatModel(messages=iter([AIMessage(content='', tool_calls=[{
        'name': 'send_message', 'args': {'to': 'sam', 'text': 'hello from relay'}, 'id': 's'}]),
        AIMessage(content='waiting')]))
    graph = build_action_graph(model, 'test', [build_send_message_tool(sender)], outside_gate=b.gate)
    result = graph.invoke({'messages': seed}, {'configurable': conf})
    assert len(sent) == 1  # only the earlier identity-confirmation send
    assert any(isinstance(m, ToolMessage) and 'Waiting' in m.content for m in result['messages'])
    assert 'relay' in list(b.approval_store.rows.values())[-1].detail


def test_parallel_duplicate():
    from concurrent.futures import ThreadPoolExecutor
    relay, sent, desk = setup()
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: relay.send('hi', CONTACT, ''), range(10)))
    assert sum(r.startswith('Queued for Chris.') for r in results) == 1
    assert sum('already queued' in r for r in results) == 9
    desk.tick()
    assert len(sent) == 1


#: A change of plans, with the times and the place at the end (the part that was cut off, 12/24).
LONG = ("The school moved the concert, so tonight is different from what we said this morning. "
        + "I'm finishing here first and then picking up the cake and the balloons on the way. " * 4
        + "Doors open at 6:15 and we sit at 6:40, so leave by 5:50. It's at the old hall on Harbor Road, "
          "side entrance, and bring the blue folder.")


def test_a_long_message_reaches_him_whole():
    from aerys_v2.reach import text_copy
    relay, sent, desk = setup()
    assert 400 < len(LONG) < 800
    assert relay.send(LONG, CONTACT, '').startswith('Queued for Chris.')
    assert LONG in relay.status(CONTACT, '') and 'waiting' in relay.status(CONTACT, '')
    desk.tick()
    row, = sent
    assert text_copy(row.headline, row.detail) == f'Sam says: "{LONG}"'      # his DM: all of it, once
    assert row.headline.startswith('Sam says: "The school moved the concert')
    assert row.headline.endswith('…"; the details are on Discord.') and len(row.headline) < 300      # aloud
    assert 'already queued' in relay.send(LONG, CONTACT, '')
    desk.clock = lambda: DAY + timedelta(minutes=11)
    assert relay.send(LONG, CONTACT, '').startswith('Queued for Chris.')


def test_a_message_up_to_the_line_limit_is_still_one_line():
    relay, sent, desk = setup()
    words = 'w' * (400 - len('Sam says: ""'))
    relay.send(words, CONTACT, '')
    desk.tick()
    assert (sent[0].headline, sent[0].detail) == (f'Sam says: "{words}"', '')


def test_a_named_voice_may_pass_a_message_on():
    relay, sent, desk = setup()
    assert relay.send("I'm running late", SURE_VOICE, 'person:contact').startswith('Queued for Chris.')
    desk.tick()
    assert sent[0].headline == 'Sam says: "I\'m running late"'
    assert 'running late' in relay.status(SURE_VOICE, 'person:contact')


def _house(monkeypatch, **kw):
    from test_send_message import settings
    import aerys_v2.hands_gate as gates
    import aerys_v2.tools.pass_to_chris as ptc
    monkeypatch.setattr(gates, 'hands_gate_for', lambda s: SimpleNamespace(
        executors={}, message_sender=SimpleNamespace(people={'friend'}, gate=SimpleNamespace(owner='owner'))))
    monkeypatch.setattr(ptc, 'person_name_lookup', lambda url: {'owner': 'Chris', 'contact': 'Sam'}.get)
    return settings(messages_as_herself=True, house_control_person_ids='contact', **kw)


def test_the_household_counts_as_listed(monkeypatch):
    """On the house list and not on the message list: family may pass him a message all the same (12/24)."""
    from aerys_v2.tools.pass_to_chris import relay_for
    relay, sent, desk = setup()
    armed = relay_for(_house(monkeypatch), desk)
    assert armed.send('dinner moved to 7', SURE_VOICE, 'person:contact').startswith('Queued for Chris.')
    desk.tick()
    assert sent[0].headline == 'Sam says: "dinner moved to 7"'
    assert armed.send('hi', dict(CONTACT, user_id='stranger'), '').startswith('Not passed on')


def test_the_main_graph_is_built_with_it(monkeypatch):
    """The live seam: action_stack_for is what a household member's turn runs on."""
    from aerys_v2 import factory
    relay, sent, desk = setup()
    built = {}
    monkeypatch.setattr(factory, 'action_tools_for', lambda s, **kw: built.update(kw) or [])
    factory.action_stack_for(_house(monkeypatch), 'soul', reach_desk=desk)
    assert built == {'reach_desk': desk}


@pytest.mark.parametrize('content,done', [
    ("Queued for Chris. He gets it as soon as he's free (a meeting or his quiet hours can hold it a while).", {'send'}),
    ('Those words are already queued for Chris; no duplicate added. Call relay_status to check delivery.', {'send'}),
    ('Not passed on: the reach-out desk declined it.', set())])
def test_what_the_honesty_check_makes_of_it(content, done):
    from aerys_v2.service import _one_loop_done_kinds, _one_loop_outcome
    assert _one_loop_done_kinds('pass_to_chris', {'message': 'hi'}, content) == done
    assert _one_loop_outcome(content) == ('completed' if done else 'refused')
