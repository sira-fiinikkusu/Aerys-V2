"""#361 (Chris 1/1/2027, his watch: "follow ups dont seem to work", "it does carry the emotion tagging"): a device that
can't be announced on gets her late answer down the channel he asked on, and her words without tags."""

import json
import queue
import threading
import time

import pytest
from fastapi.testclient import TestClient

from aerys_v2 import answer_here
from aerys_v2.answer_here import HERE, Here, devices_from, plain
from aerys_v2.config import Settings
from aerys_v2.service import (FOLLOWUP_SENT, FOLLOWUP_UNLISTENED, VOICE_STREAM_SINK, _deliver_followup, ask)
from aerys_v2.state import NobodyListening
from aerys_v2.transports.http_api import build_app

WATCH = "watch-1"
AUTH = {"Authorization": "Bearer sekrit"}


def settings(**kw):
    return Settings(_env_file=None, anthropic_api_key="placeholder", voice_answer_here_devices=f"other, {WATCH}", **kw)


@pytest.fixture(autouse=True)
def mic(monkeypatch):
    on = {"on": True}
    monkeypatch.setattr("aerys_v2.keep_listening.ToggleReader.enabled", lambda self: on["on"])
    monkeypatch.setattr(answer_here, "BEAT_S", 0.05)
    monkeypatch.setattr("aerys_v2.transports.http_api.BEAT_S", 0.05)
    return on


def post(ask_fn, device=WATCH, voice=True, conf=None):
    app = build_app(ask_fn, "sekrit", settings=conf or settings())
    r = TestClient(app).post("/ask/stream", json={"text": "lights off", "voice": voice, "thread_id": "t", "device_id": device},
                             headers=AUTH)
    assert r.status_code == 200
    return [json.loads(x) for x in r.text.splitlines() if x.strip()]


def later(words, took=0.15, results=None):
    """A background part of the turn, the way service.py runs one."""
    def work():
        time.sleep(took)
        if words is not None:
            ok = HERE.get() is not None and HERE.get().say(words, WATCH)
            if results is not None:
                results.append(ok)
    import contextvars
    fn = answer_here.watched(work)
    threading.Thread(target=contextvars.copy_context().run, args=(fn,), daemon=True).start()


def spoken(lines):
    return "".join(x.get("say", "") for x in lines).strip()


def test_the_outcome_of_an_action_comes_back_on_the_same_channel_without_tags():
    results = []

    def act(text, identity, thread_id):
        later("[warmly] The office lights are off, Chris.", results=results)
        return ""                                   # a light is its own answer: nothing is said at once

    got = post(act)
    assert spoken(got) == "The office lights are off, Chris." and results == [True]
    assert got[-1]["end"] is True and got[-1]["streamed"] is True and got[-1]["reply"] == "The office lights are off, Chris."
    assert {"wait": True} in got, "Home Assistant gives up after 20 s without a line"


def test_her_short_line_first_then_the_outcome():
    def act(text, identity, thread_id):
        later("All set.")
        return "[softly] On it."

    got = post(act)
    assert [x["say"] for x in got if "say" in x] == ["On it.", " All set."]


def test_streamed_words_lose_their_tags_and_keep_their_spaces():
    def talk(text, identity, thread_id):
        VOICE_STREAM_SINK.get()("[warmly] Morning. ")
        VOICE_STREAM_SINK.get()("It may rain. ")
        VOICE_STREAM_SINK.get()("[playfully] Take a coat.")
        return "[warmly] Morning. It may rain. [playfully] Take a coat."

    got = post(talk)
    assert spoken(got) == "Morning. It may rain. Take a coat." == got[-1]["reply"]


@pytest.mark.parametrize("on,heard", [(True, True), (False, False)])
def test_a_late_question_opens_his_microphone_only_when_that_is_on(mic, on, heard):
    mic["on"] = on

    def act(text, identity, thread_id):
        later("Which lamp do you mean?")
        return ""

    assert post(act)[-1]["keep_listening"] is heard


def test_an_answer_after_a_question_closes_it():
    def act(text, identity, thread_id):
        later("Found it, never mind.")
        return "Which one?"

    assert post(act)[-1]["keep_listening"] is False


def test_an_ordinary_turn_ends_at_once():
    began = time.monotonic()
    got = post(lambda *a: "[warmly] Loud and clear. What do you need?")
    assert got == [{"say": "Loud and clear. What do you need?"},
                   {"end": True, "reply": "Loud and clear. What do you need?", "thread_id": got[-1]["thread_id"], "keep_listening": True,
                    "streamed": True}]
    assert time.monotonic() - began < 2


def test_nothing_to_say_stays_nothing():
    def act(text, identity, thread_id):
        later(None)
        return ""

    got = post(act)
    assert spoken(got) == "" and got[-1]["reply"] == "" and got[-1]["keep_listening"] is False


def test_a_background_part_that_breaks_still_ends_the_turn():
    def act(text, identity, thread_id):
        import contextvars

        def broke():
            raise RuntimeError("fell over")
        threading.Thread(target=contextvars.copy_context().run, args=(answer_here.watched(broke),), daemon=True).start()
        return "On it."

    assert post(act)[-1]["end"] is True


@pytest.mark.parametrize("device,voice", [("office", True), (None, True), (WATCH, False)])
def test_every_other_device_is_as_it_was(device, voice):
    seen = []

    def act(text, identity, thread_id):
        seen.append(HERE.get())
        return "[warmly] Hi."

    got = post(act, device=device, voice=voice)
    assert seen == [None]
    if voice:
        assert got == [{"end": True, "reply": "[warmly] Hi.", "thread_id": got[-1]["thread_id"], "keep_listening": False,
                        "streamed": False}]


def test_a_turn_that_takes_too_long_gives_the_channel_up(monkeypatch):
    monkeypatch.setattr("aerys_v2.transports.http_api.HOLD_S", 0.2)
    results = []

    def act(text, identity, thread_id):
        later("Too late.", took=0.8, results=results)
        return "On it."

    got = post(act)
    assert spoken(got) == "On it." and got[-1]["end"] is True
    time.sleep(0.8)
    assert results == [False], "so the answer goes the way it always went"


# ---- review 1/1 ----------------------------------------------------------------------------------------------------

def test_home_assistant_gets_a_first_piece_before_the_wait():
    """Until it has one it keeps the stream open for an app that is gone, and her answer goes to nobody."""
    def act(text, identity, thread_id):
        later("All done.")
        return ""

    got = post(act)
    assert got[0] == {"say": " "} and [x["say"] for x in got if "say" in x] == [" ", "All done."]


def test_the_turn_is_over_once_her_answer_is_taken_whatever_still_runs():
    import contextvars

    def act(text, identity, thread_id):
        def work():
            HERE.get().say("All done. Anything else?", WATCH)
            time.sleep(3)                           # the thread write, waiting behind another talk of his
        threading.Thread(target=contextvars.copy_context().run, args=(answer_here.watched(work),), daemon=True).start()
        return ""

    began = time.monotonic()
    got = post(act)
    assert time.monotonic() - began < 2 and got[-1]["keep_listening"] is True


def test_one_space_between_her_first_words_and_the_rest():
    def talk(text, identity, thread_id):
        VOICE_STREAM_SINK.get()("Let me look. ")
        later("It is four.")
        return "Let me look."

    assert spoken(post(talk)) == "Let me look. It is four."


def test_a_tag_behind_the_question_mark_does_not_keep_his_microphone_shut():
    def act(text, identity, thread_id):
        later("Which lamp? [curiously]")
        return ""

    got = post(act)
    assert got[-1]["keep_listening"] is True and spoken(got) == "Which lamp?"


def test_a_door_that_fails_closes_the_channel():
    seen = []

    def boom(text, identity, thread_id):
        seen.append(HERE.get())
        raise RuntimeError("store is down")

    with pytest.raises(RuntimeError):
        post(boom)
    assert seen[0].say("Hello.", WATCH) is False and seen[0].events.empty()


# ---- a real turn through the real door -------------------------------------------------------------------------------

def real_turn(monkeypatch, stub, router, handoff_s=9.0):
    """The door, service.ask and its own background threads; only the models and Home Assistant are stand-ins."""
    import aerys_v2.service as service
    from aerys_v2.factory import build_graph
    from test_action_orchestration import CHRIS, fake_model

    monkeypatch.setattr(service, "VOICE_HANDOFF_S", handoff_s)
    graph, elsewhere, turns = build_graph(fake_model("never spoken"), soul="s"), [], []

    def ask_fn(text, identity, thread_id):
        return ask(graph, text, identity={**CHRIS, **identity, "voice": True}, thread_id="voice:watch", router=router,
                   action_graph=stub, confirm_writes=True, record_turn=turns.append,
                   followup_router=lambda text, device: elsewhere.append((text, device)))

    return post(ask_fn), graph, elsewhere, turns


def test_a_real_action_answers_on_the_watch(monkeypatch):
    from test_action_orchestration import StubActionGraph, action_router, wait_for_messages

    got, graph, elsewhere, turns = real_turn(monkeypatch, StubActionGraph("[warmly] The office lights are off, Chris."),
                                             action_router)
    assert spoken(got) == "The office lights are off, Chris.", "a light is its own first answer"
    assert elsewhere == [], "nothing goes looking for a speaker, and nothing to Discord"
    assert wait_for_messages(graph, "voice:watch", 2)[-1].content.endswith("The office lights are off, Chris.")
    deadline = time.monotonic() + 3
    while not turns and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not [m for m in (turns[-1].get("degraded") or []) if m.startswith("followup_unsaid")]


def test_a_real_slow_answer_comes_back_on_the_watch(monkeypatch):
    from aerys_v2.service import VOICE_HANDOFF_LINES
    from test_action_orchestration import SlowStubActionGraph, chat_router

    class Slow(SlowStubActionGraph):
        def stream(self, inp, config, stream_mode=None):        # the streaming door's way in
            yield "values", self.invoke(inp, config)

    got, _graph, elsewhere, _turns = real_turn(monkeypatch, Slow("You were at the fair."), chat_router, 0.2)
    said = [x["say"] for x in got if "say" in x]
    assert said[0] in [plain(line) for line in VOICE_HANDOFF_LINES] and said[1] == " You were at the fair." and elsewhere == []


# ---- the channel -------------------------------------------------------------------------------------------------

def test_words_nobody_takes_are_given_back(monkeypatch):
    monkeypatch.setattr(answer_here, "TAKEN_S", 0.05)
    here = Here(WATCH, queue.Queue())
    assert here.say("Hello.", WATCH) is False
    kind, said = here.events.get_nowait()
    assert kind == "late" and here.take(said) is False, "the door must not say them as well"


def test_a_closed_channel_and_another_device_take_nothing():
    here = Here(WATCH, queue.Queue())
    assert here.say("Hello.", "office") is False and here.say("  ", WATCH) is False
    here.close()
    assert here.say("Hello.", WATCH) is False and here.events.empty()


def test_the_devices_and_the_plain_words():
    assert devices_from(settings()) == {"other", WATCH} and devices_from(None) == frozenset()
    assert devices_from(Settings(_env_file=None, anthropic_api_key="placeholder")) == frozenset()
    assert plain("[warmly] Hi. ") == "Hi. " and plain(" [softly] so") == " so" and plain("[July] is a word") == "[July] is a word"
    assert plain("[warmly]") == ""


# ---- the turn ----------------------------------------------------------------------------------------------------

def test_a_follow_up_takes_the_open_channel_before_any_speaker():
    asked = []
    here = Here(WATCH, queue.Queue())
    here.say = lambda text, device: asked.append((text, device)) or True
    token = HERE.set(here)
    try:
        assert _deliver_followup("Done.", WATCH, lambda *a: pytest.fail("no speaker"), None, None) == FOLLOWUP_SENT
    finally:
        HERE.reset(token)
    assert asked == [("Done.", WATCH)]


def test_when_the_channel_is_gone_it_goes_the_old_way():
    here = Here(WATCH, queue.Queue())
    here.close()
    token = HERE.set(here)

    def router(text, device):
        raise NobodyListening("no app")
    try:
        assert _deliver_followup("Done.", WATCH, router, None, None) == FOLLOWUP_UNLISTENED
    finally:
        HERE.reset(token)


def test_the_written_way_carries_no_tags():
    from aerys_v2.reach import unheard_for

    told = []
    bring = unheard_for(type("S", (), {"owner_person_id": "him"})(), None, tell_member=lambda p, t, q: told.append(t))
    assert bring({"user_id": "her"}, "[warmly] The lights are off.") is True
    assert told[0].endswith("\n\nThe lights are off.") and "[" not in told[0]
    assert bring({"user_id": "her"}, "[warmly]") is False
