"""#330 (Chris 12/18): a satellite listening WITHOUT a wake word. His terms: mute wins (the firmware), "office for now",
and nothing kept that isn't for her. The door decides before the turn exists: a skipped sentence reaches no model, no
thread, no turn record, and the log keeps the decision and a score, never the words. Placeholder ids and text only."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aerys_v2.addressed_check import SKIP_BELOW, AddressedCheck
from aerys_v2.ambient import QUESTION_ID, QUESTIONS, AmbientGate, decide, names_her
from aerys_v2.transports.http_api import build_app

OWNER = "11111111-1111-1111-1111-111111111111"
ROBIN = "22222222-2222-2222-2222-222222222222"
OFFICE = "office-device"
HIM = {"id": "chris", "confidence": 0.8, "scores": {"chris": 0.8, "robin": 0.1}}
HER_VOICE = {"id": "robin", "confidence": 0.8, "scores": {"chris": 0.1, "robin": 0.8}}


def settings(**kw):
    from aerys_v2.config import Settings
    return Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER,
                    voice_speaker_persons=f"chris={OWNER},robin={ROBIN}", **kw)


class Check:
    """A stand-in for the Jev look: answers p (or raises), and records what it was shown."""

    def __init__(self, p):
        self.p, self.seen = p, []

    def __call__(self, heard, she_said, he_said_before):
        self.seen.append((heard, she_said, he_said_before))
        if isinstance(self.p, BaseException):
            raise self.p
        return self.p


class Door:
    def __init__(self, p=0.9, reply="Sure.", gate=True, **kw):
        self.now = {"t": 1000.0}
        self.asked = []
        self.check = Check(p)
        self.reply = reply

        def ask(text, identity, thread_id):
            self.asked.append((text, dict(identity), thread_id))
            return self.reply

        self.gate = AmbientGate(self.check, clock=lambda: self.now["t"]) if gate else None
        self.c = TestClient(build_app(ask, "sekrit", owner_person_id=OWNER, settings=settings(**kw),
                                      guest_clock=lambda: self.now["t"], ambient_gate=self.gate))

    def say(self, text="what's the weather tomorrow", ambient=True, speaker=HIM, device=OFFICE, voice=True,
            after=0):
        self.now["t"] += after
        body = {"text": text, "thread_id": "voice:beta", "voice": voice, "display_name": "Chris (Voice)",
                "device_id": device}
        if ambient is not None:
            body["ambient"] = ambient
        if speaker is not None:
            body["speaker"] = speaker
        return self.c.post("/ask", json=body, headers={"Authorization": "Bearer sekrit"})


# ── the decision, in code ─────────────────────────────────────────────────────────────────────────────────────────

def test_a_cold_sentence_needs_a_fairly_sure_judge_and_less_with_her_name():
    kw = dict(follow_up=False, answer_at=0.6, answer_named_at=0.35)
    assert decide(0.7, named=False, **kw).answer
    assert not decide(0.5, named=False, **kw).answer
    assert decide(0.5, named=True, **kw).answer
    assert not decide(0.2, named=True, **kw).answer


def test_in_doubt_a_cold_sentence_is_answered_only_with_her_name():
    kw = dict(follow_up=False, answer_at=0.6, answer_named_at=0.35)
    assert not decide(None, named=False, **kw).answer
    assert decide(None, named=True, **kw).answer


def test_a_follow_up_is_lenient_like_d90():
    kw = dict(follow_up=True, named=False, answer_at=0.6, answer_named_at=0.35)
    assert decide(SKIP_BELOW, **kw).answer
    assert decide(0.3, **kw).answer
    assert not decide(SKIP_BELOW - 0.01, **kw).answer


def test_in_doubt_a_follow_up_also_needs_her_name():
    # Neon 12/18: with Jev down, answering every sentence in the window would renew it with each reply.
    kw = dict(follow_up=True, answer_at=0.6, answer_named_at=0.35)
    assert not decide(None, named=False, **kw).answer
    assert decide(None, named=True, **kw).answer


@pytest.mark.parametrize("text", ["Aerys, lights off", "hey aries what time is it", "Iris?", "okay harris",
                                  "Aerith, did you hear the news?", "Ayres what time is it"])
def test_her_name_as_speech_to_text_writes_it(text):
    assert names_her(text)


@pytest.mark.parametrize("text", ["the series finale", "I said various things", "arrest him", "",
                                  "arithmetic homework", "Aristotle said"])
def test_words_that_only_contain_her_name_do_not_count(text):
    assert not names_her(text)


# ── the door ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_sentence_not_for_her_never_becomes_a_turn():
    d = Door(p=0.1)
    r = d.say("did you feed the cats")
    assert r.status_code == 200 and r.json()["reply"] == "" and r.json()["keep_listening"] is False
    assert d.asked == []                                # no model, no thread, no turn record
    assert d.check.seen == [("did you feed the cats", "", "")]


def test_a_sentence_for_her_is_an_ordinary_turn():
    d = Door(p=0.9)
    r = d.say("what's the weather tomorrow")
    assert r.json()["reply"] == "Sure."
    assert len(d.asked) == 1 and d.asked[0][0] == "what's the weather tomorrow"


def test_only_his_voice_is_judged_at_all():
    d = Door(p=0.99)
    r = d.say("what's on my calendar", speaker=HER_VOICE)
    assert r.json()["reply"] == "" and d.asked == []
    assert d.check.seen == []                           # her words never left the house: no outside judge


def test_a_voice_placed_nowhere_is_not_judged_either():
    d = Door(p=0.99)
    r = d.say("turn it up", speaker={"id": "unknown", "confidence": 0.05, "scores": {"chris": 0.05, "robin": 0.04}})
    assert r.json()["reply"] == "" and d.asked == [] and d.check.seen == []


def test_after_she_answers_a_reply_to_her_gets_the_lenient_bar():
    d = Door(p=0.9, reply="It'll be sunny. Want the hourly?")
    d.say("what's the weather tomorrow")
    d.check.p = 0.3                                     # cold this would be skipped (bar 0.6)
    r = d.say("yeah go on", after=10)
    assert r.json()["reply"] and len(d.asked) == 2
    assert d.check.seen[-1][1] == "It'll be sunny. Want the hourly?"


def test_the_follow_up_window_closes():
    d = Door(p=0.9)
    d.say("what's the weather tomorrow")
    d.check.p = 0.3
    r = d.say("yeah go on", after=61)
    assert r.json()["reply"] == "" and len(d.asked) == 1


def test_her_own_reply_coming_back_through_the_mic_is_dropped_without_a_judge():
    d = Door(p=0.9, reply="It will be sunny and seventy two degrees tomorrow afternoon.")
    d.say("what's the weather tomorrow")
    seen = len(d.check.seen)
    r = d.say("it will be sunny and seventy two degrees tomorrow afternoon", after=3)
    assert r.json()["reply"] == "" and len(d.asked) == 1 and len(d.check.seen) == seen


def test_a_broken_judge_is_no_answer_never_a_crash():
    d = Door(p=RuntimeError("down"))
    assert d.say("what's the weather tomorrow").json()["reply"] == ""
    assert d.say("Aerys, what's the weather tomorrow").json()["reply"] == "Sure."


def test_a_turn_with_its_wake_word_is_not_gated():
    d = Door(p=0.0)
    r = d.say("what's the weather tomorrow", ambient=False)
    assert r.json()["reply"] == "Sure." and d.check.seen == []


def test_ambient_is_for_voice_only():
    d = Door()
    r = d.c.post("/ask", json={"text": "hi", "thread_id": "http:default", "ambient": True},
                 headers={"Authorization": "Bearer sekrit"})
    assert r.status_code == 422 and d.asked == []


def test_the_log_keeps_the_decision_never_the_words(caplog):
    d = Door(p=0.1)
    with caplog.at_level(logging.DEBUG):
        d.say("the secret word is pineapple")
        d.say("pineapple again", speaker=HER_VOICE)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "pineapple" not in text
    assert "ambient on office-device skipped (not said to her, p=0.10, 5 words)" in text
    assert "ambient on office-device skipped (not surely an approved voice" in text


def test_a_skipped_sentence_does_not_start_a_turn(monkeypatch):
    from aerys_v2 import speaker_redirect

    started = []
    monkeypatch.setattr(speaker_redirect, "turn_started", lambda device=None, at=None: started.append((device, at)))
    d = Door(p=0.1)
    d.say("talking to someone else")
    assert started == []                                # a hush guard keeps holding
    d.check.p = 0.9
    d.now["t"]  # (the door's own wall clock dates the turn)
    import time as _t
    before = _t.time()
    d.say("what's the weather tomorrow")
    assert len(started) == 1 and started[0][0] == OFFICE
    assert started[0][1] is not None and started[0][1] <= _t.time() and started[0][1] >= before - 1


def test_without_a_wired_gate_the_door_still_gates_by_her_name():
    d = Door(gate=False)
    assert d.say("what's the weather tomorrow").json()["reply"] == ""
    assert d.say("Aerys, what's the weather tomorrow").json()["reply"] == "Sure."


def test_the_stream_door_gates_too():
    d = Door(p=0.1)
    r = d.c.post("/ask/stream", json={"text": "not for her", "voice": True, "thread_id": "voice:beta",
                                      "device_id": OFFICE, "ambient": True, "speaker": HIM},
                 headers={"Authorization": "Bearer sekrit"})
    assert r.status_code == 200 and '"reply": ""' in r.text and d.asked == []


# ── the Jev question and the HA side ──────────────────────────────────────────────────────────────────────────────

def test_the_ambient_question_rides_the_same_bounded_call():
    class Client:
        def __init__(self):
            self.questions = None

        def system_one(self, *, state, questions, model):
            self.questions = questions

            class A:
                noul = 0.42
            return type("R", (), {"answers": {QUESTION_ID: A}})()

    client = Client()
    check = AddressedCheck(client, questions=QUESTIONS, question_id=QUESTION_ID, timeout_s=2.0)
    assert check("heard", "she said", "") == 0.42
    assert client.questions is QUESTIONS


def test_ha_sends_the_switch_with_every_voice_turn():
    src = (Path(__file__).resolve().parents[1] / "ha_custom_components" / "aerys_conversation"
           / "conversation.py").read_text()
    assert src.count('"ambient": self._ambient(user_input.device_id)') == 1          # the streaming agent's body
    assert src.count('ambient = self._ambient(user_input.device_id)') == 1           # the usual agent, read once
    assert 'AMBIENT_SWITCH_SUFFIX = "_listen_without_wake_word"' in src


def test_an_ambient_sentence_never_speaks_unreachable_while_her_brain_restarts():
    # Chris 12/20: "the speaker pass HA disconnect errors when her brain is rebooting". Source-level: the HA
    # component can't be imported outside HA. Both agents stay silent for an ambient turn; a wake-word turn still
    # hears the failure.
    src = (Path(__file__).resolve().parents[1] / "ha_custom_components" / "aerys_conversation"
           / "conversation.py").read_text()
    assert src.count("stayed silent") == 2
    plain = src[src.index("except Exception as err:  # never crash the pipeline — speak the failure"):]
    plain = plain[:plain.index("return ConversationResult(")]
    assert plain.index("if ambient:") < plain.index("async_set_error")
    stream = src[src.index("def failed(why: str)"):]
    stream = stream[:stream.index("return ConversationResult(")]
    assert stream.index('if body["ambient"]:') < stream.index("async_set_error")


def test_a_clip_that_is_his_only_by_the_d43_carry_is_not_judged():
    d = Door(p=0.99)
    d.say("what's the weather tomorrow")                     # his, named: answered (and the window is his)
    seen = len(d.check.seen)
    r = d.say("sure", speaker={"id": "unknown", "confidence": 0.3, "scores": {"chris": 0.2, "robin": 0.22}},
              after=2)
    assert r.json()["reply"] == "" and len(d.asked) == 1 and len(d.check.seen) == seen


def test_an_unscored_clip_is_not_judged():
    d = Door(p=0.99)
    r = d.say("what's the weather tomorrow", speaker=None)
    assert r.json()["reply"] == "" and d.asked == [] and d.check.seen == []


def test_a_skipped_sentence_does_not_renew_his_carry_window():
    d = Door(p=0.0)
    d.say("talking to someone else")                          # his voice, skipped: no D43 renewal
    d.check.p = 0.99
    r = d.say("what's that", ambient=False, speaker={"id": "unknown", "confidence": 0.1,
                                                      "scores": {"chris": 0.1, "robin": 0.1}}, after=2)
    assert d.asked and d.asked[-1][1]["user_id"] != OWNER   # not carried onto him by a sentence she never took


@pytest.mark.parametrize("heard", ["want me to check the hourly", "want me to check the hourly forecast",
                                   "it'll be sunny want me to check"])
def test_her_own_short_reply_or_question_coming_back_is_dropped(heard):
    d = Door(p=0.9, reply="It'll be sunny. Want me to check the hourly forecast?")
    d.say("what's the weather tomorrow")
    seen = len(d.check.seen)
    r = d.say(heard, after=2)
    assert r.json()["reply"] == "" and len(d.asked) == 1 and len(d.check.seen) == seen


def test_a_real_answer_to_her_is_not_taken_for_her_echo():
    d = Door(p=0.9, reply="It'll be sunny. Want me to check the hourly forecast?")
    d.say("what's the weather tomorrow")
    r = d.say("yes please do that for the afternoon", after=2)
    assert r.json()["reply"] and len(d.asked) == 2


# (the switch found by its firmware name, and its grace after off: test_330_called_by_name.py, where the method itself runs)


# ── round 2 (Neon 12/18) ──────────────────────────────────────────────────────────────────────────────────────────

def test_an_unsure_clip_that_only_leans_him_is_not_judged():
    # a man on a call or in a video can lean him too: only a named match of his own voice goes on
    d = Door(p=0.99)
    r = d.say("what's the weather tomorrow", speaker={"id": "unknown", "confidence": 0.35,
                                                       "scores": {"chris": 0.35, "robin": 0.10}})
    assert r.json()["reply"] == "" and d.asked == [] and d.check.seen == []


def test_his_short_answer_is_not_taken_for_her_echo_just_because_she_used_those_words():
    long_reply = ("Yes, I can check the lights. I'd do that one first, then the kitchen. It is not too late, and "
                  "what time is it for you? The office light is off.")
    d = Door(p=0.9, reply=long_reply)
    d.say("what's the weather tomorrow")
    for heard in ("yes do that", "no not that one", "turn the office light on"):
        r = d.say(heard, after=2)
        assert r.json()["reply"], heard
    assert len(d.asked) == 4


def test_her_old_reply_is_not_an_echo_once_the_window_has_passed():
    d = Door(p=0.9, reply="It'll be sunny. Want me to check the hourly forecast?")
    d.say("what's the weather tomorrow")
    seen = len(d.check.seen)
    r = d.say("want me to check the hourly forecast", after=120)     # him quoting her, much later
    assert len(d.check.seen) == seen + 1                               # judged, not dropped as her voice


def test_a_late_let_in_turn_never_moves_the_turn_time_backwards():
    from aerys_v2 import speaker_redirect as sr

    sr.turn_started("dev-x")
    newer = sr.last_turn("dev-x")
    sr.turn_started("dev-x", at=newer - 5)
    assert sr.last_turn("dev-x") == newer



# ── independent review (Claude sub-agent, 12/18) ─────────────────────────────────────────────────────────────────

def test_a_listening_device_without_the_mark_counts_as_ambient():
    d = Door(p=0.05, voice_ambient_devices=OFFICE)
    assert d.say("did you feed the cats", ambient=None).json()["reply"] == "" and d.asked == []
    assert d.say("did you feed the cats", ambient=False).json()["reply"] == "Sure."   # switch off: honoured


def test_another_device_without_the_mark_is_unchanged():
    d = Door(p=0.0, voice_ambient_devices="some-other-device")
    assert d.say("did you feed the cats", ambient=None).json()["reply"] == "Sure." and d.check.seen == []


def test_right_after_her_answer_his_next_sentence_needs_only_the_middle_bar():
    # Chris 12/18 20:22: "im having to say aerys each time" (0.34 and 0.52 were skipped at the cold 0.6)
    d = Door(p=0.9, reply="It'll be sunny tomorrow.")
    d.say("what's the weather tomorrow")
    d.check.p = 0.34
    assert d.say("what about saturday", after=5).json()["reply"] and len(d.asked) == 2
    d.check.p = 0.2                                     # below the middle bar: skipped (she asked nothing)
    assert d.say("uh huh", after=5).json()["reply"] == "" and len(d.asked) == 2
    d.check.p = 0.34                                    # the window has passed: the cold bar again
    assert d.say("what about sunday", after=120).json()["reply"] == "" and len(d.asked) == 2


def test_her_name_in_his_voice_is_an_ordinary_turn_with_no_outside_judge():
    d = Door(p=0.0)
    r = d.say("Aerys, lights off")
    assert r.json()["reply"] == "Sure." and d.check.seen == []


def test_her_name_in_anyone_elses_voice_is_skipped_unjudged():
    # Chris 12/18 19:54, option 2: "your voice only" until the household agrees; a TV "Iris" is dropped too
    d = Door(p=0.99)
    for spk in (HER_VOICE, {"id": "unknown", "confidence": 0.05, "scores": {"chris": 0.05, "robin": 0.04}}, None):
        r = d.say("Iris, lights off", speaker=spk)
        assert r.json()["reply"] == ""
    assert d.asked == [] and d.check.seen == []


def test_saying_stop_over_her_is_not_taken_for_her_echo():
    d = Door(p=0.9, reply="It will be sunny and seventy two degrees tomorrow afternoon with a light breeze.")
    d.say("what's the weather tomorrow")
    d.check.p = 0.9
    r = d.say("sunny and seventy two degrees tomorrow afternoon with a light stop", after=2)
    assert len(d.asked) == 2                              # not dropped as her own voice


def test_the_follow_up_window_counts_from_when_she_stops_talking():
    # 12/18 trial: a long spoken answer ate the window; the 30 s start once she has finished saying it
    long = " ".join(["word"] * 50) + ". Anything else?"          # ~22 s aloud
    d = Door(p=0.9, reply=long)
    d.say("what's the weather tomorrow")
    d.check.p = 0.4                                     # cold this is skipped (bar 0.6); a follow-up passes (0.3)
    r = d.say("yeah turn the other one on too", after=45)  # 45 s after the words were ready, ~22 s after she stopped
    assert r.json()["reply"] and len(d.asked) == 2


def test_speaking_time_is_bounded():
    from aerys_v2.ambient import speaking_s
    assert speaking_s("") == 0.0
    assert 2.0 < speaking_s("It will be sunny.") < 4.0
    assert speaking_s("word " * 5000) == 90.0


# ── #330 item 4: her local gate in shadow (asked beside Jev, logged, never acted on) ──────────────────────────────
def _shadow_gate(jev_p, local, clock=None):
    from aerys_v2.ambient import AmbientGate
    t = {"now": 1000.0}
    seen = []

    def shadow(heard, she_said):
        seen.append((heard, she_said))
        if isinstance(local, Exception):
            raise local
        return local
    g = AmbientGate(lambda h, s, b: jev_p, clock=lambda: t["now"], shadow=shadow)
    return g, seen, t


def _wait_shadow():
    import threading, time
    for _ in range(100):
        if not [th for th in threading.enumerate() if th.name == "ambient-shadow"]:
            return
        time.sleep(0.01)


def test_the_shadow_never_changes_a_verdict(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="aerys_v2.ambient")
    g, seen, _ = _shadow_gate(0.2, 0.99)
    v = g.judge("office", "turn the lights off")
    _wait_shadow()
    assert v.answer is False and v.p == 0.2                         # Jev decides; the local yes is only logged
    lines = [r.getMessage() for r in caplog.records if "shadow" in r.getMessage()]
    assert lines == ["voice: ambient shadow on office: jev=0.20 (skip) local=0.99 (answer) -> DIFFER"]
    assert "lights" not in lines[0]                                 # numbers only, never his words


def test_the_shadow_gets_her_last_words_only_inside_the_window():
    g, seen, t = _shadow_gate(0.9, 0.9)
    g.replied("office", "It's 72 in here. Want it cooler?")
    t["now"] += 5
    g.judge("office", "yeah a bit")
    t["now"] += 500
    g.judge("office", "what's for dinner")
    _wait_shadow()
    assert seen[0][1] == "It's 72 in here. Want it cooler?" and seen[1][1] == ""


@pytest.mark.parametrize("local,cause", [(None, "no answer"), (RuntimeError("card busy"), "RuntimeError")])
def test_a_lost_shadow_answer_is_harmless_and_counted_by_cause(caplog, local, cause):
    import logging
    caplog.set_level(logging.INFO, logger="aerys_v2.ambient")
    g, _, _ = _shadow_gate(0.9, local)
    assert g.judge("office", "turn the lights off").answer is True
    _wait_shadow()
    lines = [r.getMessage() for r in caplog.records if "shadow" in r.getMessage()]
    assert lines == [f"voice: ambient shadow on office: jev=0.90 local lost ({cause})"]


def test_a_newer_jev_listens_beside_the_old_one_and_decides_nothing(caplog):
    """1/2: 1.16 let half as many wrong lines through on the labelled set. Before it decides anything, its scores are kept
    beside the real ones."""
    import logging
    from aerys_v2.ambient import AmbientGate
    caplog.set_level(logging.INFO, logger="aerys_v2.ambient")
    seen, t = [], {"now": 1000.0}
    g = AmbientGate(lambda h, s, b: seen.append(("decides", h, s)) or 0.63, clock=lambda: t["now"], shadow=lambda h, s: 0.1,
                    newer=lambda h, s: seen.append(("newer", h, s)) or 0.2)
    g.replied("office", "It is 72 in here.")
    t["now"] += 500                                                 # long after: both still get her last words
    v = g.judge("office", "send me that spreadsheet when you can")
    _wait_shadow()
    assert v.answer is True and v.p == 0.63
    assert sorted(seen) == [(who, "send me that spreadsheet when you can", "It is 72 in here.") for who in ("decides", "newer")]
    lines = sorted(r.getMessage() for r in caplog.records if "shadow" in r.getMessage())
    assert lines == ["voice: ambient shadow on office: jev=0.63 (answer) local=0.10 (skip) -> DIFFER",
                     "voice: ambient shadow on office: jev=0.63 (answer) newer=0.20 (skip) -> DIFFER"]
    g = AmbientGate(lambda h, s, b: 0.9, newer=lambda h, s: 1 / 0)
    assert g.judge("office", "turn the lights off").answer is True


def test_the_newer_jev_is_asked_by_its_own_name_and_can_be_switched_off(monkeypatch):
    from types import SimpleNamespace
    from aerys_v2 import ambient

    asked = []

    class Client:
        def system_one(self, *, state, questions, model):
            asked.append(model)
            return SimpleNamespace(answers={ambient.QUESTION_ID: SimpleNamespace(noul=0.9)}, model=model)
    monkeypatch.setattr(ambient, "client_for", lambda settings, **kw: Client())
    base = dict(voice_ambient_follow_up_s=30.0, voice_ambient_answer_at=0.4, voice_ambient_answer_named_at=0.35,
                voice_ambient_follow_up_at=0.3, voice_ambient_guest_answer_at=0.6)
    assert ambient.gate_for(SimpleNamespace(**base, voice_ambient_newer_model="jev-1.16.0")).judge("office", "lights off").answer
    _wait_shadow()
    assert sorted(asked) == [ambient.MODEL, "jev-1.16.0"]
    assert ambient.gate_for(SimpleNamespace(**base, voice_ambient_newer_model="")).newer is None


def test_a_shadow_that_cannot_even_start_costs_nothing(monkeypatch):
    import threading
    g, _, _ = _shadow_gate(0.9, 0.9)
    monkeypatch.setattr(threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("no threads")))
    assert g.judge("office", "turn the lights off").answer is True


def test_the_local_gate_client_never_raises_and_rejects_odd_answers():
    import httpx
    from aerys_v2.ambient import LocalGate

    def handler(req):
        assert req.headers["Authorization"] == "Bearer t0k"
        body = __import__("json").loads(req.content)
        return httpx.Response(200, json={"p": {"a": 0.7, "b": 1.7}[body["heard"]]})
    ok = LocalGate("http://lev:8094", "t0k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert ok("a", "") == 0.7 and ok("b", "") is None and ok.last_error == "odd answer"
    hair = LocalGate("http://lev:8094", "t0k", client=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"p": 1.0000000298}))))
    assert hair("a", "") == 1.0                                     # a float sum just past 1.0 still counts
    busy = LocalGate("http://lev:8094", "t0k", client=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(503))))
    assert busy("a", "") is None and busy.last_error == "http 503"
    down = LocalGate("http://lev:8094", "t0k", client=httpx.Client(transport=httpx.MockTransport(
        lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")))))
    assert down("a", "") is None


def test_gate_for_asks_the_local_gate_only_with_both_settings():
    from types import SimpleNamespace
    from pydantic import SecretStr
    from aerys_v2.ambient import LocalGate, gate_for
    base = dict(typesafe_api_key=None, voice_ambient_follow_up_s=30.0, voice_ambient_answer_at=0.6,
                voice_ambient_answer_named_at=0.35, voice_ambient_follow_up_at=0.3, voice_ambient_guest_answer_at=0.6)
    assert gate_for(SimpleNamespace(**base, voice_ambient_local_gate_url="", voice_ambient_local_gate_token=None)).shadow is None
    assert gate_for(SimpleNamespace(**base, voice_ambient_local_gate_url="http://x", voice_ambient_local_gate_token=None)).shadow is None
    g = gate_for(SimpleNamespace(**base, voice_ambient_local_gate_url="http://x", voice_ambient_local_gate_token=SecretStr("t")))
    assert isinstance(g.shadow, LocalGate)


# ── 12/19: a household voice he approved for the room (voice_ambient_people), under exactly his rules ─────────────
def test_an_approved_household_voice_is_judged_like_his():
    d = Door(p=0.9, voice_ambient_people="robin")
    r = d.say("what's the weather tomorrow", speaker=HER_VOICE)
    assert r.json()["reply"] == "Sure." and d.asked[-1][1].get("user_id") == ROBIN       # her own turn, as herself
    d.check.p = 0.2
    assert d.say("did you see my keys", speaker=HER_VOICE, after=120).json()["reply"] == ""   # the same Jev bar


def test_an_approved_voice_saying_her_name_needs_no_judge():
    d = Door(p=0.0, voice_ambient_people="robin")
    assert d.say("Aerys, turn the lights off", speaker=HER_VOICE).json()["reply"] == "Sure."
    assert d.check.seen == []


def test_a_voice_he_has_not_approved_still_stops_before_any_outside_call():
    d = Door(p=0.9)                                                    # no voice_ambient_people: only him
    assert d.say(speaker=HER_VOICE).json()["reply"] == "" and d.check.seen == [] and d.asked == []
    d2 = Door(p=0.9, voice_ambient_people="someone-not-enrolled")
    assert d2.say(speaker=HER_VOICE).json()["reply"] == "" and d2.check.seen == []


def test_an_approved_voice_that_is_only_unsure_does_not_pass():
    d = Door(p=0.9, voice_ambient_people="robin")
    # the recognizer named no one; the scores only lean her (the door marks it unsure): not her named voice
    unsure = {"id": "unknown", "confidence": 0.3, "scores": {"chris": 0.05, "robin": 0.3}}
    r = d.say(speaker=unsure)
    assert r.json()["reply"] == "" and d.check.seen == [] and d.asked == []


# ── 12/20 (Chris, option B): anyone else reaches her by calling her by her REAL name, and is still judged ──────────
STRANGER = {"id": "unknown", "confidence": 0.05, "scores": {"chris": 0.05, "robin": 0.04}}


def test_a_stranger_who_says_her_real_name_is_judged_and_answered_as_a_guest():
    d = Door(p=0.9)
    r = d.say("Aerys, what's the weather tomorrow", speaker=STRANGER)
    assert r.json()["reply"] == "Sure." and len(d.check.seen) == 1
    assert d.asked[-1][1].get("user_id") != OWNER                     # never as him


def test_a_stranger_talking_about_her_is_judged_and_not_answered():
    d = Door(p=0.1)
    r = d.say("did you ask Aerys about the party", speaker=STRANGER)
    assert r.json()["reply"] == "" and len(d.check.seen) == 1 and d.asked == []


def test_the_spelling_whisper_actually_writes_counts_for_a_guest():
    d = Door(p=0.9)                                    # 12/20 office test: "Hey, Aeris, what's the weather tomorrow?"
    assert d.say("Hey, Aeris, what's the weather tomorrow?", speaker=STRANGER).json()["reply"] == "Sure."


@pytest.mark.parametrize("said", ["Harris, lights off", "Aerith, lights off", "Iris lights off", "what's the weather"])
def test_a_stranger_without_her_real_name_never_reaches_the_judge(said):
    d = Door(p=0.99)
    assert d.say(said, speaker=STRANGER).json()["reply"] == "" and d.check.seen == [] and d.asked == []


def test_an_unscored_clip_with_her_name_is_not_let_in_as_his():
    # No score means it would count as his by default (D43): it stays out, name or not.
    d = Door(p=0.99)
    assert d.say("Aerys, unlock the door", speaker=None).json()["reply"] == "" and d.asked == []


def test_a_stranger_named_turn_never_renews_his_carry_window():
    d = Door(p=0.9)
    d.say("Aerys, what's the weather tomorrow", speaker=STRANGER)
    # Review 12/20: tested on a wake-word turn (not gated), where the D43 carry would make an unknown clip his.
    d.say("and tomorrow?", speaker=STRANGER, ambient=False, after=5)
    assert d.asked[-1][1].get("user_id") != OWNER


def test_a_guest_talking_about_her_is_not_answered_when_jev_is_down():
    d = Door(p=None)
    assert d.say("did you ask Aerys about the party", speaker=STRANGER).json()["reply"] == "" and d.asked == []


def test_a_guest_gets_the_cold_bar_not_the_name_discount():
    d = Door(p=0.45)                                  # above the 0.35 name bar, below the 0.6 cold bar
    assert d.say("Aerys, what's the weather", speaker=STRANGER).json()["reply"] == "" and d.asked == []


def test_a_guest_gets_no_follow_up_leniency_even_after_she_asked_him_something():
    d = Door(p=0.9, reply="How long should the timer be?")
    d.say("set a timer")                                                   # his turn; she asks back
    d.check.p = 0.2                                                        # would pass his 0.15 follow-up bar
    assert d.say("Aerys is so funny", speaker=STRANGER, after=3).json()["reply"] == ""


def test_an_unsure_clip_leaning_a_household_member_is_answered_as_a_guest_not_as_them():
    d = Door(p=0.9)
    leaning = {"id": "unknown", "confidence": 0.3, "scores": {"chris": 0.05, "robin": 0.3}}
    r = d.say("Aerys, what's the weather", speaker=leaning)
    assert r.json()["reply"] == "Sure." and d.asked[-1][1].get("user_id") not in (ROBIN, OWNER)


def test_a_guest_answer_never_opens_the_mic():
    d = Door(p=0.9, reply="Which room?")
    r = d.say("Aerys, turn the lights on", speaker=STRANGER)
    assert r.json()["reply"] == "Which room?" and r.json()["keep_listening"] is False



# ── 12/20: the layered design relaxes Jev for the approved voices, never for a guest ───────────────────────────────
def test_the_cold_bar_is_relaxed_to_0_4_and_the_guest_bar_stays_0_6():
    from aerys_v2.config import Settings
    s = Settings(_env_file=None, anthropic_api_key="x")
    assert s.voice_ambient_answer_at == 0.4 and s.voice_ambient_guest_answer_at == 0.6


def _gate_from_settings(p):
    from types import SimpleNamespace
    from aerys_v2.ambient import gate_for
    g = gate_for(SimpleNamespace(typesafe_api_key=None, voice_ambient_follow_up_s=30.0, voice_ambient_answer_at=0.4,
                                 voice_ambient_answer_named_at=0.35, voice_ambient_follow_up_at=0.3,
                                 voice_ambient_guest_answer_at=0.6, voice_ambient_local_gate_url="",
                                 voice_ambient_local_gate_token=None))
    g.check = Check(p)
    return g


def test_his_cold_sentence_at_0_45_is_now_answered():
    # The 12/20 office miss: "could you turn the fan on" scored 0.43 and was skipped at 0.6.
    assert _gate_from_settings(0.45).judge(OFFICE, "could you turn the fan on").answer is True
    assert _gate_from_settings(0.35).judge(OFFICE, "did you feed the cats").answer is False


def test_a_guest_at_0_45_is_still_not_answered():
    assert _gate_from_settings(0.45).judge(OFFICE, "Aerys, what's the weather", strict=True).answer is False
    assert _gate_from_settings(0.65).judge(OFFICE, "Aerys, what's the weather", strict=True).answer is True


# ── 12/20: a transcript that is only her name is the speech-to-text's hint answering a noise ─────────────────────
@pytest.mark.parametrize("heard", ["Aerys.", "Aeris?", "hey Aerys", " aerys ", "Aerys.  Aerys.  Aerys.  Aerys.  Aerys.", "Aerys, Aeris"])
def test_only_her_name_with_nothing_else_is_noise_at_the_door(heard):
    d = Door(p=0.99)
    r = d.say(heard)
    assert r.json()["reply"] == "" and d.asked == [] and d.check.seen == []


def test_her_name_with_more_words_still_reaches_her():
    d = Door(p=0.0)
    assert d.say("Aerys, what's the weather tomorrow").json()["reply"] == "Sure."


def test_only_her_name_right_after_she_spoke_still_reaches_her():
    d = Door(p=0.9, reply="Do you want the long version?")
    d.say("what's the weather tomorrow")
    r = d.say("Aerys.", after=3)
    assert r.json()["reply"] == "Do you want the long version?" and len(d.asked) == 2


def test_a_wake_word_turn_that_is_only_her_name_is_unchanged():
    d = Door(p=0.0)
    assert d.say("Aerys.", ambient=False).json()["reply"] == "Sure."


# ── one sentence, two rooms (12/29, 12/30) ────────────────────────────────────────────────────────────────────────

KITCHEN = "kitchen-device"


def test_the_kitchen_does_not_answer_what_he_asked_the_living_room():
    door = Door(p=0.9)
    assert door.say("start the music", ambient=False, device=OFFICE).json()["reply"] == "Sure."
    assert door.say("Thank you, Aerys", device=KITCHEN, after=1).json()["reply"] == ""          # her name in his voice, as on 12/29
    assert door.say("start the music", device=KITCHEN, after=1).json()["reply"] == ""
    assert len(door.asked) == 1 and door.check.seen == []                                        # nor is it judged by anybody


def test_a_few_seconds_later_the_kitchen_listens_again():
    door = Door(p=0.9)
    door.say("start the music", ambient=False, device=OFFICE)
    assert door.say("what's for dinner", device=KITCHEN, after=5).json()["reply"] == "Sure."


def test_the_wake_word_always_works_in_the_other_room():
    door = Door(p=0.9)
    door.say("start the music", ambient=False, device=OFFICE)
    assert door.say("what's for dinner", ambient=False, device=KITCHEN, after=1).json()["reply"] == "Sure."


def test_somebody_else_in_the_kitchen_is_not_him():
    door = Door(p=0.9, voice_ambient_people="robin")
    door.say("start the music", ambient=False, device=OFFICE)
    assert door.say("Aerys, what's for dinner", speaker=HER_VOICE, device=KITCHEN, after=1).json()["reply"] == "Sure."


def test_going_on_in_the_same_room_is_never_the_same_sentence():
    door = Door(p=0.9)
    door.say("start the music", ambient=False, device=OFFICE)
    assert door.say("a bit louder", device=OFFICE, after=1).json()["reply"] == "Sure."


def test_the_other_rooms_turn_arriving_while_the_gate_judges_wins():
    door = Door(p=0.9)

    class Late(Check):
        def __call__(self, *a):
            door.say("start the music", ambient=False, device=OFFICE)      # the wake word's turn comes in meanwhile
            return super().__call__(*a)
    door.gate.check = Late(0.9)
    assert door.say("start the music", device=KITCHEN).json()["reply"] == ""
    assert [who["device_id"] for _, who, _ in door.asked] == [OFFICE]


def test_two_open_microphones_the_first_one_answers():
    door = Door(p=0.9)
    assert door.say("start the music", device=OFFICE).json()["reply"] == "Sure."
    assert door.say("start the music", device=KITCHEN, after=1).json()["reply"] == ""


def test_a_skipped_sentence_does_not_hold_the_other_room_back():
    door = Door(p=0.05)
    door.say("he said it was fine", device=OFFICE)
    door.check.p = 0.9
    assert door.say("start the music", device=KITCHEN, after=1).json()["reply"] == "Sure."


GUEST = {"id": "unknown", "confidence": 0.2, "scores": {"chris": 0.2, "robin": 0.1}}


def test_he_is_too_far_from_the_kitchen_to_be_recognized_there():
    door = Door(p=0.95)
    door.say("start the music", ambient=False, device=OFFICE)
    assert door.say("Aerys, start the music", speaker=GUEST, device=KITCHEN, after=1).json()["reply"] == "" and len(door.asked) == 1


def test_a_wake_word_turn_nobody_was_recognized_in_counts_too():
    door = Door(p=0.95)
    door.say("start the music", ambient=False, speaker=None, device=OFFICE)
    assert door.say("Aerys, start the music", device=KITCHEN, after=1).json()["reply"] == "" and len(door.asked) == 1


def test_two_microphones_asking_at_the_same_moment_cannot_both_have_it():
    from aerys_v2.ambient import OneRoom
    rooms = OneRoom(lambda: 5.0)
    assert rooms.claim(OFFICE, OWNER, True) and not rooms.claim(KITCHEN, OWNER, True) and rooms.claim(OFFICE, OWNER, True)
    assert rooms.claim(KITCHEN, ROBIN, True)                                 # two people, both recognized: two sentences


def test_without_a_device_or_a_person_nothing_is_the_same_sentence():
    from aerys_v2.ambient import OneRoom
    rooms = OneRoom(lambda: 5.0)
    rooms.took_turn("", OWNER, True), rooms.took_turn(OFFICE, None, True)
    assert not rooms.same_sentence(KITCHEN, OWNER, True) and not rooms.same_sentence("", OWNER, True) and rooms.claim(KITCHEN, None, True)
