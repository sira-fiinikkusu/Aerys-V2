"""#304: her introduction opens on HIS own sure turn saying "introduce yourself", rides his turns for a few minutes,
and reaches the real prompt. It adds no limit of its own; the words are her wishes and his picks."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from aerys_v2 import intro as I

OWNER = "11111111-1111-4111-8111-111111111111"
GUEST = "22222222-2222-4222-8222-222222222222"


@pytest.fixture(autouse=True)
def _clean():
    I._open.clear(); I._told.clear(); I._device.clear(); I.set_desk_url(None); I.set_ha(None)
    yield
    I._open.clear(); I._told.clear(); I._device.clear(); I.set_desk_url(None); I.set_ha(None)


def voice(user=OWNER, **extra):
    return {"user_id": user, "privacy_context": "private", "voice": True,
            "speaker": {"id": "chris", "confidence": 0.93}, **extra}


def dm(user=OWNER):
    return {"user_id": user, "privacy_context": "private", "platform": "discord", "channel_kind": "dm"}


def say(text):
    return [HumanMessage(content=text, id="h")]


def test_his_words_open_it_and_it_rides_his_next_turns_for_a_few_minutes():
    assert I.intro_block(voice(), "person:x", say("Aerys, introduce yourself"), OWNER, now=0) == I.INTRO_BLOCK + I.INTRO_RESTART
    assert I.intro_block(voice(), "person:x", say("turn on the light"), OWNER, now=60) == I.INTRO_BLOCK
    assert I.intro_block(voice(), "person:x", say("and now?"), OWNER, now=I.INTRO_MINUTES * 60 + 1) == ""
    assert I.intro_block(voice(), "person:x", say("and now?"), OWNER, now=I.INTRO_MINUTES * 60 + 2) == ""


def test_typed_works_too_and_only_on_that_thread():
    assert I.intro_block(dm(), "person:x", say("introduce   YOURSELF please"), OWNER, now=0) == I.INTRO_BLOCK + I.INTRO_RESTART
    assert I.intro_block(dm(), "person:y", say("hi"), OWNER, now=1) == ""


@pytest.mark.parametrize("identity", [
    voice(GUEST),                                                    # not him
    voice(speaker={"id": "unknown"}),                                # a voice the house isn't sure of
    voice(speaker={"id": "chris", "unsure": True}),
    {"user_id": OWNER, "privacy_context": "public", "platform": "discord", "channel_kind": "guild"},
    voice(unattended=True),                                          # a wake-up
    voice(surface="lens"),                                           # his glasses' lens (glasses are out, 12/09)
])
def test_never_opened_by_anyone_or_anything_but_his_sure_turn(identity):
    assert I.intro_block(identity, "person:x", say("Aerys, introduce yourself"), OWNER, now=0) == ""
    assert I._open == {}


def test_without_his_words_nothing_opens():
    assert I.intro_block(voice(), "person:x", say("what's the weather"), OWNER, now=0) == ""
    assert I.intro_block(voice(), "person:x", say("Aerys, introduce yourself"), None, now=0) == "", "no owner set"


def test_the_words_are_hers_and_his_and_add_no_limit_of_their_own():
    b = I.INTRO_BLOCK
    for part in ("you're Aerys and Chris built you", "not an app he opens", "you tell the truth about what you did",
                 "friends and acquaintances", "never family or health", "present, not perfect",
                 "if you have recap_recent, call it first", "say so then and there",
                 "stop there and let him answer", "not a clarifying question", "if your recap is done",
                 "Keep listening is already on", "don't spend a tool call on it", "end each beat with"):
        assert part in b, part
    assert "guess" not in b.lower()


def test_the_real_action_graph_carries_it_on_his_turn():
    from aerys_v2.factory import build_action_graph, set_owner_id

    class Recorder:
        def __init__(self):
            self.prompts = []

        def bind_tools(self, *a, **kw):
            return self

        def invoke(self, messages, *a, **kw):
            self.prompts.append(messages)
            return AIMessage(content="Hi, I'm Aerys.")

    set_owner_id(OWNER)
    try:
        model = Recorder()
        graph = build_action_graph(model, "SOUL", [], overlay="")
        graph.invoke({"messages": say("Aerys, introduce yourself")},
                     {"configurable": {"thread_id": "person:intro", "identity": voice()}})
        assert I.INTRO_BLOCK.strip() in model.prompts[0][0].content
        model2 = Recorder()
        build_action_graph(model2, "SOUL", [], overlay="").invoke(
            {"messages": say("Aerys, introduce yourself")},
            {"configurable": {"thread_id": "person:guest", "identity": voice(GUEST)}})
        assert I.INTRO_BLOCK.strip() not in model2.prompts[0][0].content
    finally:
        set_owner_id(None)


def test_his_earlier_requests_folded_into_a_voice_turn_never_reopen_it():
    """Review 12/12: a voice action turn folds his last few requests ahead of the current one; only the current
    request's words count, so an old "introduce yourself" can't reopen it hours later."""
    folded = ("Earlier requests in this conversation (context only):\n- Aerys, introduce yourself\n\n"
              "The request to carry out now:\nturn off the office light")
    assert I.intro_block(voice(), "person:x", say(folded), OWNER, now=0) == ""
    assert I._open == {}
    now_folded = folded.replace("turn off the office light", "okay, introduce yourself")
    assert I.intro_block(voice(), "person:x", say(now_folded), OWNER, now=0) == I.INTRO_BLOCK + I.INTRO_RESTART


def test_his_ask_tells_her_desk_once_and_nothing_else_does(monkeypatch):
    """piece79: the desk plays its opener when his own turn opens the intro; once per ask (the prompt is rebuilt on
    every tool pass); never for a follow-up turn, a guest, or with no desk configured."""
    import threading
    posts = []
    monkeypatch.setattr("httpx.post", lambda url, **kw: posts.append((url, kw.get("json"))))
    monkeypatch.setattr(threading, "Thread", lambda target, **kw: type("T", (), {"start": lambda self: target()})())
    I.intro_block(voice(), "person:x", say("Aerys, introduce yourself"), OWNER, now=0)
    assert posts == [], "no desk configured: nothing sent"
    I.set_desk_url("http://desk.example:8377/state")
    I._told.clear()
    for k in range(3):                                   # three tool passes of the same turn
        I.intro_block(voice(), "person:x", say("Aerys, introduce yourself"), OWNER, now=k)
    I.intro_block(voice(), "person:x", say("the office light, please"), OWNER, now=10)
    I.intro_block(voice(GUEST), "person:g", say("Aerys, introduce yourself"), OWNER, now=11)
    assert posts == [("http://desk.example:8377/state", {"intro": True})]
    I.intro_block(voice(), "person:x", say("Aerys, introduce yourself"), OWNER, now=200)
    assert len(posts) == 2, "asked again later: the opener plays again"


# --- 12/13 dry run: 38 s first beat (tool pass first), "hang on, I'm looking that up", the mic stayed shut --------
def _ha():
    from types import SimpleNamespace
    return SimpleNamespace(ha_base_url="http://ha.example", ha_token=SimpleNamespace(get_secret_value=lambda: "t"))


def test_his_ask_switches_keep_listening_on_in_code_once_per_ask(monkeypatch):
    import threading
    posts = []

    class R:
        def raise_for_status(self):
            return None
    monkeypatch.setattr("httpx.post", lambda url, **kw: posts.append((url, kw.get("json"))) or R())
    monkeypatch.setattr(threading, "Thread", lambda target, **kw: type("T", (), {"start": lambda self: target()})())
    I.intro_block(voice(), "person:x", say("Aerys, introduce yourself"), OWNER, now=0)
    assert posts == [], "no Home Assistant configured: nothing sent"
    I.set_ha(_ha()); I._told.clear()
    for k in range(3):                                   # three tool passes of the same turn
        I.intro_block(voice(), "person:x", say("Aerys, introduce yourself"), OWNER, now=k)
    I.intro_block(voice(), "person:x", say("the office light, please"), OWNER, now=10)
    I.intro_block(voice(GUEST), "person:g", say("Aerys, introduce yourself"), OWNER, now=11)
    assert posts == [("http://ha.example/api/services/input_boolean/turn_on",
                      {"entity_id": "input_boolean.aerys_keep_listening"})]


def test_is_on_follows_his_intro_window():
    assert not I.is_on("person:x", now=0) and not I.is_on(now=0)
    I.intro_block(voice(), "person:x", say("Aerys, introduce yourself"), OWNER, now=0)
    assert I.is_on("person:x", now=1) and I.is_on(now=1) and not I.is_on("person:other", now=1)
    assert not I.is_on("person:x", now=I.INTRO_MINUTES * 60 + 1) and not I.is_on(now=I.INTRO_MINUTES * 60 + 1)


def test_a_late_intro_beat_says_nothing_while_the_desk_plays():
    assert I.INTRO_HANDOFF_LINE == ""


def test_the_intro_mic_is_only_on_the_satellite_it_started_on():
    I.intro_block(voice(device_id="office-sat"), "person:x", say("Aerys, introduce yourself"), OWNER, now=0)
    assert I.mic_for("office-sat", now=1) and not I.mic_for("kitchen-sat", now=1) and not I.mic_for(None, now=1)
    assert not I.mic_for("office-sat", now=I.INTRO_MINUTES * 60 + 1)
    I._open.clear(); I._device.clear()
    I.intro_block(dm(), "person:x", say("introduce yourself"), OWNER, now=0)       # typed: no satellite, no mic
    assert not I.mic_for("office-sat", now=1)


def test_asked_again_she_starts_from_the_top_and_later_beats_carry_on():
    """12/13 take 2: take 1's intro was in the conversation, so she carried on at beat 2. His words now restart it."""
    first = I.intro_block(voice(), "person:x", say("Aerys, introduce yourself"), OWNER, now=0)
    assert first.endswith(I.INTRO_RESTART) and "start from the top" in first
    later = I.intro_block(voice(), "person:x", say("the office screen, please"), OWNER, now=5)
    assert later == I.INTRO_BLOCK and "start from the top" not in later
    again = I.intro_block(voice(), "person:x", say("okay, introduce yourself"), OWNER, now=30)
    assert again.endswith(I.INTRO_RESTART)
