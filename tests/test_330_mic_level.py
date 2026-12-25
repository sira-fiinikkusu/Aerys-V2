"""T-44, part 2 (measure only): how loud a sentence arrived. Home Assistant's speaker step works the numbers out beside the
transcription, the request carries them, and the door logs one line of numbers ahead of its gate's line. Nothing decides
on them, no words and no audio go anywhere, and a turn never waits for them or fails on them."""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import logging
import math
import random
from array import array
from pathlib import Path

import pytest

from test_330_ambient import HER_VOICE, OFFICE, Door
from test_speaker_stt_wrapper import (_agent, _entity, _hass, _load, _load_conversation, _meta, _says, _source,
                                      _stream, _vf)

LEVEL_PY = Path(__file__).resolve().parents[1] / "ha_custom_components" / "aerys_speaker_stt" / "level.py"
spec = importlib.util.spec_from_file_location("aerys_level", LEVEL_PY)
level = importlib.util.module_from_spec(spec)
spec.loader.exec_module(level)
RATE = 16000


def clip(voice_db: float, noise_db: float, *, talk_s=1.5, pause_s=1.0, gain_db=0.0) -> bytes:
    """A made-up sentence: a tone for the voice over a hiss, then a pause of hiss alone."""
    rnd, g = random.Random(7), 10 ** (gain_db / 20)
    voice, hiss = 32768 * 10 ** (voice_db / 20) * math.sqrt(2) * g, 32768 * 10 ** (noise_db / 20) * g
    n, talk = int((talk_s + pause_s) * RATE), int(talk_s * RATE)
    return array("h", (int(max(-32768, min(32767, rnd.gauss(0, hiss)
                 + (voice * math.sin(2 * math.pi * 220 * i / RATE) if i < talk else 0)))) for i in range(n))).tobytes()


# ── the numbers ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_numbers_are_the_clips_own():
    got = level.clip_level(clip(-20, -60), RATE)
    assert got["speech"] == pytest.approx(-20, abs=.5) and got["noise"] == pytest.approx(-60, abs=1)
    assert got["snr"] == pytest.approx(40, abs=1.5) and got["peak"] == pytest.approx(-17, abs=.6) and got["seconds"] == 2.5


def test_a_gain_moves_the_level_but_not_the_gap():
    far, raised = level.clip_level(clip(-45, -60), RATE), level.clip_level(clip(-45, -60, gain_db=20), RATE)
    assert raised["speech"] - far["speech"] == pytest.approx(20, abs=.3)
    assert raised["snr"] == pytest.approx(far["snr"], abs=.3)


@pytest.mark.parametrize("pcm", [b"", b"\x01", b"\x00\x01" * 100])
def test_too_short_to_say_is_none(pcm):
    assert level.clip_level(pcm, RATE) is None


def test_silence_and_an_odd_last_byte_are_no_trouble():
    assert level.clip_level(b"\x00\x00" * RATE + b"\x01", RATE)["speech"] == level.FLOOR_DB


# ── Home Assistant: beside the transcription, onto the run ───────────────────────────────────────────────────────

def heard(monkeypatch, *, codec=None, broken=False):
    """One voice-first run through the real wrapper; what the conversation agent would add to its request."""
    ent, hass, _, meta, _ = _vf(monkeypatch, _says("Owner"))
    meta.sample_rate = RATE
    if codec:
        meta.codec = codec
    import sys
    if broken:
        monkeypatch.setattr(sys.modules["aerys_speaker_stt.stt"], "clip_level", lambda *a: 1 / 0)
    c = _load_conversation(monkeypatch)
    agent = _agent(c, hass)

    async def turn():
        result = await ent.async_process_audio_stream(meta, _stream([clip(-20, -60)]))
        run = hass.data["aerys_speaker_stt"]["turn_var"].get()
        for _ in range(200):                                     # the real transcription takes longer than the numbers
            if run["level"] or broken or codec:
                break
            await asyncio.sleep(.01)
        await asyncio.sleep(.05)
        return result.text, agent._mic_level(result.text), agent._turn_speaker(result.text, "sat"), agent._mic_level(result.text)

    return asyncio.run(turn())


def test_the_request_carries_the_numbers_and_the_speaker_still_rides(monkeypatch):
    text, first, speaker, again = heard(monkeypatch)
    assert first["mic_level"]["snr"] == pytest.approx(40, abs=1.5) and speaker["id"] == "Owner"
    assert again == {}, "taken with the run: a later turn never gets this clip's numbers"


@pytest.mark.parametrize("how", [{"codec": "opus"}, {"broken": True}])
def test_no_numbers_and_the_turn_is_as_it_was(monkeypatch, how):
    text, first, speaker, _ = heard(monkeypatch, **how)
    assert text and first == {} and speaker["id"] == "Owner"


def test_a_failure_is_not_an_error_in_home_assistants_log(monkeypatch, caplog):
    heard(monkeypatch, broken=True)
    gc.collect()                                                 # a forgotten failure is reported when it is collected
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.parametrize("read", [None, 2])                      # the transcriber reads to the end, or stops early
def test_a_wake_word_sentence_is_measured_too(monkeypatch, read):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    hass = _hass(_source(SpeechResult, State, read=read))
    ent, meta, pcm = _entity(stt, hass), _meta(Codec, Channels), clip(-20, -60)
    ent._recognize, meta.sample_rate = _says("Owner"), RATE

    async def turn():
        await ent.async_process_audio_stream(meta, _stream([pcm[:32000], pcm[32000:64000], pcm[64000:]]))
        run = hass.data["aerys_speaker_stt"]["turn_var"].get()
        for _ in range(200):
            if run["level"]:
                break
            await asyncio.sleep(.01)
        return run["level"]

    assert asyncio.run(turn())["speech"] == pytest.approx(-20, abs=.5)


def test_the_turn_does_not_wait_for_the_numbers(monkeypatch):
    import sys
    import threading

    ent, hass, _, meta, _ = _vf(monkeypatch, _says("Owner"))
    meta.sample_rate, go = RATE, threading.Event()
    monkeypatch.setattr(sys.modules["aerys_speaker_stt.stt"], "clip_level", lambda *a: go.wait(5))

    async def turn():
        try:
            async with asyncio.timeout(2):
                await ent.async_process_audio_stream(meta, _stream([clip(-20, -60)]))
            return hass.data["aerys_speaker_stt"]["turn_var"].get()["level"]
        finally:
            go.set()

    assert asyncio.run(turn()) is None


def test_both_requests_read_the_numbers_before_the_run_is_taken():
    src = (LEVEL_PY.parents[1] / "aerys_conversation" / "conversation.py").read_text()
    assert src.count("**self._mic_level(user_input.text)") == 2
    for body in src.split("**self._mic_level(user_input.text)")[1:]:
        assert body.index("self._turn_speaker(user_input.text") < 200


# ── the door ──────────────────────────────────────────────────────────────────────────────────────────────────────

NUMBERS = {"speech": -31.24, "noise": -58.0, "snr": 26.8, "peak": -14.1, "seconds": 3.4}


def post(door, **body):
    return door.c.post("/ask", json={"text": "the secret word is pineapple", "voice": True, "thread_id": "voice:beta",
                                     "device_id": OFFICE, "ambient": True, "speaker": HER_VOICE, **body},
                       headers={"Authorization": "Bearer sekrit"})


def test_one_line_of_numbers_ahead_of_the_gates_line_even_for_a_skipped_sentence(caplog):
    with caplog.at_level(logging.INFO):
        assert post(Door(), mic_level=NUMBERS).json()["reply"] == ""
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("voice: ")]
    at = lines.index("voice: mic level on office-device: speech=-31.2 noise=-58.0 snr=26.8 peak=-14.1 dB, 3.4s")
    assert "ambient on office-device skipped" in lines[at + 1] and "pineapple" not in " ".join(lines)


@pytest.mark.parametrize("odd", [None, "loud", 7, [], {}, {**NUMBERS, "snr": "pineapple"}, {**NUMBERS, "peak": None}])
def test_an_odd_value_costs_the_line_and_never_the_turn(odd, caplog):
    with caplog.at_level(logging.INFO):
        assert post(Door(p=.9), mic_level=odd, speaker={"id": "chris", "confidence": .8,
                    "scores": {"chris": .8, "robin": .1}}).json()["reply"] == "Sure."
    assert "mic level" not in caplog.text and "pineapple" not in caplog.text


def test_the_numbers_decide_nothing_and_never_reach_her():
    quiet, loud = Door(p=.9), Door(p=.9)
    him = {"id": "chris", "confidence": .8, "scores": {"chris": .8, "robin": .1}}
    post(quiet, mic_level={**NUMBERS, "speech": -80, "snr": 1}, speaker=him), post(loud, speaker=him)
    assert quiet.asked == loud.asked
