"""#330 heard cue (12/20): the moment a no-wake-word sentence is let in, the satellite is told she heard it.

Fire-and-forget: the light is never part of the turn. These pin when it fires (an answered sentence, judged or
by her name in his voice), when it does not (a skip, a transcript that is only her name, her own echo, a wake-word
turn, an unmapped device, an empty map), and that a failing or slow Home Assistant never touches her reply."""
from __future__ import annotations

import logging
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from aerys_v2.ambient import AmbientGate
from aerys_v2.config import heard_cue_map
from aerys_v2.heard_cue import TIMEOUT_S, heard_cue_for
from aerys_v2.transports.http_api import build_app

OWNER = "11111111-1111-1111-1111-111111111111"
ROBIN = "22222222-2222-2222-2222-222222222222"
OFFICE = "office-device"
KITCHEN = "kitchen-device"
HIM = {"id": "chris", "confidence": 0.8, "scores": {"chris": 0.8, "robin": 0.1}}
CUE_MAP = f"{OFFICE}=esphome.office_satellite_heard_cue"


def settings(**kw):
    from aerys_v2.config import Settings
    return Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER,
                    voice_speaker_persons=f"chris={OWNER},robin={ROBIN}", **kw)


class Post:
    """The HTTP seam: records each call; can raise, sleep, or answer an HTTP error."""

    def __init__(self, fail=None, sleep=0.0, status=200):
        self.calls, self.fail, self.sleep, self.status = [], fail, sleep, status
        self.done = threading.Event()

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        try:
            if self.sleep:
                time.sleep(self.sleep)
            if self.fail is not None:
                raise self.fail
            return _Resp(self.status)
        finally:
            self.done.set()


class _Resp:
    def __init__(self, status):
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class Door:
    """The /ask door with a fake judge, a fake model, and the heard cue wired the way production wires it
    (from settings), with only the HTTP call replaced."""

    def __init__(self, p=0.9, reply="Sure.", cue_map=CUE_MAP, ha_token="tok", post=None, ask=None,
                 speaker_redirect=None, **kw):
        self.now = {"t": 1000.0}
        self.asked = []
        self.reply = reply
        self.post = post if post is not None else Post()
        self.p = p

        def default_ask(text, identity, thread_id):
            self.asked.append((text, dict(identity), thread_id))
            return self.reply

        s = settings(voice_heard_cue_map=cue_map, ha_token=ha_token, ha_base_url="http://ha.test:8123", **kw)
        self.cue = heard_cue_for(s, post=self.post)
        self.fired = []

        def cue(device_id):
            self.fired.append(device_id)
            return self.cue(device_id) if self.cue is not None else False

        gate = AmbientGate(lambda heard, she_said, before: self.p, clock=lambda: self.now["t"])
        self.c = TestClient(build_app(ask or default_ask, "sekrit", owner_person_id=OWNER, settings=s,
                                      guest_clock=lambda: self.now["t"], ambient_gate=gate,
                                      speaker_redirect=speaker_redirect,
                                      heard_cue_fn=cue if self.cue is not None else None))

    def say(self, text="what's the weather tomorrow", ambient=True, speaker=HIM, device=OFFICE, after=0):
        self.now["t"] += after
        body = {"text": text, "thread_id": "voice:beta", "voice": True, "display_name": "Chris (Voice)",
                "device_id": device, "speaker": speaker}
        if ambient is not None:
            body["ambient"] = ambient
        return self.c.post("/ask", json=body, headers={"Authorization": "Bearer sekrit"})

    def wait_cue(self):
        assert self.post.done.wait(3), "the cue was never sent"


# ── the map ───────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_map_parses_device_to_service():
    s = settings(voice_heard_cue_map=" a1=esphome.office_satellite_heard_cue , b2=esphome.aerys_satellite_heard_cue,")
    assert heard_cue_map(s) == {"a1": ("esphome", "office_satellite_heard_cue"),
                                "b2": ("esphome", "aerys_satellite_heard_cue")}


@pytest.mark.parametrize("bad", ["a1", "a1=", "=esphome.x", "a1=esphome", "a1=esphome.", "a1=.x",
                                 "a1=esphome.x/../y", "a1=esphome.x y", "a1=light.turn_on", "a1=lock.unlock",
                                 "a1=script.anything", "a1=ESPHOME.x", "a1=esphome.x?", "a1=esphome.x?effect",
                                 "a1=esphome.x?effect=", "a1=esphome.x?=Pulse", "a1=esphome.x?effect=a/b",
                                 "a1=light.x?effect=Pulse"])
def test_a_malformed_entry_is_skipped_never_fatal(bad, caplog):
    s = settings(voice_heard_cue_map=f"{bad},ok=esphome.fine_heard_cue")
    with caplog.at_level(logging.WARNING):
        assert heard_cue_map(s) == {"ok": ("esphome", "fine_heard_cue")}
    assert "voice_heard_cue_map" in caplog.text


def test_an_entry_may_say_what_to_call_it_with():
    s = settings(voice_heard_cue_map=f"{OFFICE}=esphome.den_voice_effect?effect=Ice Comet,b2=esphome.plain_heard_cue")
    assert heard_cue_map(s) == {OFFICE: ("esphome", "den_voice_effect", {"effect": "Ice Comet"}),
                                "b2": ("esphome", "plain_heard_cue")}
    d = Door(cue_map=f"{OFFICE}=esphome.den_voice_effect?effect=Pulse")
    d.say()
    d.wait_cue()
    call = d.post.calls[0]
    assert call["url"].endswith("/api/services/esphome/den_voice_effect") and call["json"] == {"effect": "Pulse"}


def test_a_device_listed_twice_warns_and_keeps_the_last(caplog):
    s = settings(voice_heard_cue_map="a1=esphome.first_heard_cue,a1=esphome.second_heard_cue")
    with caplog.at_level(logging.WARNING):
        assert heard_cue_map(s) == {"a1": ("esphome", "second_heard_cue")}
    assert "listed twice" in caplog.text


def test_the_map_is_empty_by_default_and_nothing_is_armed():
    assert settings().voice_heard_cue_map == ""
    assert heard_cue_map(settings()) == {} and heard_cue_map(None) == {}
    assert heard_cue_for(settings(ha_token="tok")) is None
    assert heard_cue_for(None) is None


def test_without_ha_token_nothing_is_armed():
    assert heard_cue_for(settings(voice_heard_cue_map=CUE_MAP)) is None


# ── when it fires ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_cue_fires_when_the_judge_lets_a_sentence_in():
    d = Door(p=0.9)
    r = d.say("what's the weather tomorrow")
    assert r.json()["reply"] == "Sure."
    d.wait_cue()
    assert d.fired == [OFFICE]
    (call,) = d.post.calls
    assert call["url"] == "http://ha.test:8123/api/services/esphome/office_satellite_heard_cue"
    assert call["headers"] == {"Authorization": "Bearer tok"} and call["json"] == {}
    t = call["timeout"]
    assert isinstance(t, httpx.Timeout) and TIMEOUT_S <= 1.5
    assert t.connect == t.read == t.write == t.pool == TIMEOUT_S


def test_the_cue_fires_on_her_name_in_his_voice_with_no_judge():
    d = Door(p=0.0)
    assert d.say("Aerys, lights off").json()["reply"] == "Sure."
    d.wait_cue()
    assert d.fired == [OFFICE] and len(d.post.calls) == 1


def test_the_cue_fires_before_she_is_asked():
    order = []

    class Recording(Post):
        def __call__(self, *a, **k):
            order.append("cue")
            return super().__call__(*a, **k)

    post = Recording()

    def ask(text, identity, thread_id):
        assert post.done.wait(3)
        order.append("ask")
        return "Sure."

    d = Door(p=0.9, post=post, ask=ask)
    assert d.say("what's the weather tomorrow").json()["reply"] == "Sure."
    assert order == ["cue", "ask"]


def test_no_cue_for_a_sentence_the_judge_skips():
    d = Door(p=0.1)
    assert d.say("did you feed the cats").json()["reply"] == ""
    assert d.fired == [] and d.post.calls == [] and d.asked == []


@pytest.mark.parametrize("heard", ["Aerys.", "hey Aerys", "Aerys, Aeris"])
def test_no_cue_for_a_transcript_that_is_only_her_name(heard):
    d = Door(p=0.99)
    assert d.say(heard).json()["reply"] == ""
    assert d.fired == [] and d.post.calls == []


def test_no_cue_for_her_own_voice_coming_back():
    d = Door(p=0.9, reply="It will be sunny and seventy two degrees tomorrow afternoon.")
    d.say("what's the weather tomorrow")
    d.wait_cue()
    assert d.fired == [OFFICE]
    r = d.say("it will be sunny and seventy two degrees tomorrow afternoon", after=3)
    assert r.json()["reply"] == "" and len(d.asked) == 1
    assert d.fired == [OFFICE] and len(d.post.calls) == 1


# A sentence the gate let in can still end before it is a turn: a "stop" said over her, her own voice coming back
# while she plays on the desk speakers, a "stop" that closes an open mic. None of those may light the ring.
SAID = ("I couldn't find a story about the FAA grounding lights, Chris. Here's what did come up: a business "
        "jet, Executive Jet Flight 146, reported bright lights moving around and randomly appearing and "
        "disappearing. Air traffic control logged it.")


class Playing:
    """Her voice playing on the redirect speaker for OFFICE (the barge-in path)."""

    def __init__(self):
        self.stops = []

    def handles(self, device_id):
        return device_id == OFFICE

    def quick_playing(self, device_id):
        return True

    def playing(self, device_id, timeout=1.5):
        return True

    def stop(self, device_id, hush_at=None):
        self.stops.append(device_id)
        return True

    def say(self, device_id, text, then=None):
        pass


@pytest.fixture
def she_is_talking():
    from aerys_v2 import speaker_redirect as sr
    sr._HUSH_AT.clear()
    sr._SAID.clear()
    sr.note_said(OFFICE, SAID)
    yield Playing()
    sr._HUSH_AT.clear()
    sr._SAID.clear()


@pytest.mark.parametrize("heard", [
    "Jet Flight 146 reported bright lights moving around and randomly appearing and disappearing. "
    "Air traffic control stop.",
    "Aerys, stop!"])
def test_no_cue_when_he_says_stop_over_her(she_is_talking, heard):
    d = Door(p=0.9, speaker_redirect=she_is_talking)
    r = d.say(heard)
    assert r.json()["reply"] == "" and d.asked == [] and she_is_talking.stops == [OFFICE]
    assert d.fired == [] and d.post.calls == []


def test_no_cue_when_the_mic_hears_only_her_voice_playing(she_is_talking):
    d = Door(p=0.9, speaker_redirect=she_is_talking)
    r = d.say("Jet Flight 146 reported bright lights moving around and randomly appearing")
    assert r.json()["reply"] == "" and d.asked == [] and she_is_talking.stops == []
    assert d.fired == [] and d.post.calls == []


def test_his_new_question_over_her_still_gets_the_cue(she_is_talking):
    d = Door(p=0.9, speaker_redirect=she_is_talking)
    assert d.say("what's the weather tomorrow").json()["reply"] == "Sure."
    d.wait_cue()
    assert she_is_talking.stops == [OFFICE] and d.fired == [OFFICE]


def test_no_cue_when_stop_closes_an_open_mic(monkeypatch):
    from aerys_v2 import keep_listening as kl

    monkeypatch.setattr(kl.ToggleReader, "enabled", lambda self: True)
    d = Door(p=0.9)
    kl.mark_opened(OFFICE)
    try:
        r = d.say("never mind")
    finally:
        kl.opened_mic.pop(OFFICE, None)
    assert r.json()["reply"] == "" and d.asked == []
    assert d.fired == [] and d.post.calls == []


def test_no_cue_for_a_voice_he_has_not_approved():
    d = Door(p=0.99)
    stranger = {"id": "unknown", "confidence": 0.05, "scores": {"chris": 0.05, "robin": 0.04}}
    assert d.say("what's the weather tomorrow", speaker=stranger).json()["reply"] == ""
    assert d.fired == [] and d.post.calls == []


def test_no_cue_on_a_wake_word_turn():
    # the satellite shows its own thinking light after the wake word
    d = Door(p=0.0)
    assert d.say("what's the weather tomorrow", ambient=False).json()["reply"] == "Sure."
    assert d.fired == [] and d.post.calls == []


def test_an_unmapped_device_calls_nothing():
    d = Door(p=0.9)
    assert d.say("what's the weather tomorrow", device=KITCHEN, ambient=True).json()["reply"] == "Sure."
    assert d.fired == [KITCHEN] and d.post.calls == []


def test_an_empty_map_calls_nothing():
    d = Door(p=0.9, cue_map="")
    assert d.cue is None
    assert d.say("what's the weather tomorrow").json()["reply"] == "Sure."
    assert d.say("Aerys, lights off").json()["reply"] == "Sure."
    assert d.post.calls == []


def test_the_wired_door_builds_its_own_cue_from_settings(monkeypatch):
    """build_app with no heard_cue_fn arms itself from settings (the production path)."""
    import httpx

    seen = []
    done = threading.Event()

    def fake_post(url, **kw):
        seen.append(url)
        done.set()
        return _Resp(200)

    monkeypatch.setattr(httpx, "post", fake_post)
    s = settings(voice_heard_cue_map=CUE_MAP, ha_token="tok", ha_base_url="http://ha.test:8123")
    gate = AmbientGate(lambda *a: 0.9, clock=lambda: 1000.0)
    c = TestClient(build_app(lambda *a: "Sure.", "sekrit", owner_person_id=OWNER, settings=s,
                             guest_clock=lambda: 1000.0, ambient_gate=gate))
    r = c.post("/ask", json={"text": "what's the weather tomorrow", "voice": True, "device_id": OFFICE,
                             "ambient": True, "speaker": HIM, "display_name": "Chris (Voice)"},
               headers={"Authorization": "Bearer sekrit"})
    assert r.json()["reply"] == "Sure."
    assert done.wait(3) and seen == ["http://ha.test:8123/api/services/esphome/office_satellite_heard_cue"]


# ── it never touches the turn ─────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("fail", [RuntimeError("boom"), TimeoutError("read timed out"), OSError("unreachable")])
def test_a_failing_ha_never_affects_the_reply(fail, caplog):
    d = Door(p=0.9, post=Post(fail=fail))
    with caplog.at_level(logging.INFO, logger="aerys_v2.heard_cue"):
        r = d.say("what's the weather tomorrow")
        d.wait_cue()
        deadline = time.monotonic() + 3
        while "heard cue on" not in caplog.text and time.monotonic() < deadline:
            time.sleep(0.01)
    assert r.status_code == 200 and r.json()["reply"] == "Sure." and len(d.asked) == 1
    assert f"heard cue on {OFFICE} not sent" in caplog.text and type(fail).__name__ in caplog.text


def test_an_http_error_from_ha_never_affects_the_reply(caplog):
    d = Door(p=0.9, post=Post(status=500))
    with caplog.at_level(logging.INFO, logger="aerys_v2.heard_cue"):
        r = d.say("Aerys, lights off")
        d.wait_cue()
        deadline = time.monotonic() + 3
        while "heard cue on" not in caplog.text and time.monotonic() < deadline:
            time.sleep(0.01)
    assert r.json()["reply"] == "Sure." and "not sent" in caplog.text


def test_a_slow_ha_never_delays_the_reply():
    d = Door(p=0.9, post=Post(sleep=2.0))
    started = time.monotonic()
    r = d.say("what's the weather tomorrow")
    took = time.monotonic() - started
    assert r.json()["reply"] == "Sure." and len(d.asked) == 1
    assert took < 1.0, f"the reply waited on the light ({took:.2f} s)"


def test_a_cue_function_that_raises_never_affects_the_reply():
    def boom(device_id):
        raise RuntimeError("cue broke")

    s = settings()
    gate = AmbientGate(lambda *a: 0.9, clock=lambda: 1000.0)
    c = TestClient(build_app(lambda *a: "Sure.", "sekrit", owner_person_id=OWNER, settings=s,
                             guest_clock=lambda: 1000.0, ambient_gate=gate, heard_cue_fn=boom))
    r = c.post("/ask", json={"text": "what's the weather tomorrow", "voice": True, "device_id": OFFICE,
                             "ambient": True, "speaker": HIM, "display_name": "Chris (Voice)"},
               headers={"Authorization": "Bearer sekrit"})
    assert r.status_code == 200 and r.json()["reply"] == "Sure."


def test_a_thread_that_cannot_start_never_affects_the_reply(monkeypatch):
    import aerys_v2.heard_cue as hc

    class NoThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    d = Door(p=0.9)
    monkeypatch.setattr(hc.threading, "Thread", NoThread)
    assert d.say("what's the weather tomorrow").json()["reply"] == "Sure."
    assert d.post.calls == []


def test_one_info_line_with_the_time_and_never_the_token(caplog):
    d = Door(p=0.9, ha_token="very-secret-token")
    with caplog.at_level(logging.INFO, logger="aerys_v2.heard_cue"):
        d.say("what's the weather tomorrow")
        d.wait_cue()
        deadline = time.monotonic() + 3
        while "heard cue on" not in caplog.text and time.monotonic() < deadline:
            time.sleep(0.01)
    lines = [r for r in caplog.records if r.name == "aerys_v2.heard_cue"]
    assert len(lines) == 1 and lines[0].levelno == logging.INFO
    msg = lines[0].getMessage()
    assert f"heard cue on {OFFICE} sent" in msg and " ms" in msg
    assert "very-secret-token" not in caplog.text and "weather" not in caplog.text
