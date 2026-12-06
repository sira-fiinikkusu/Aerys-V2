"""#298 (12/05): the HA speaker wrapper must score the clip even when the cloud STT returns before reading the
whole audio stream. A household member's weather ask came through untagged (no recognition at all) and was
answered as the owner, with his calendar. Home Assistant is stubbed: only the wrapper's own logic runs."""
from __future__ import annotations

import asyncio
import enum
import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "ha_custom_components" / "aerys_speaker_stt"


def _stub_homeassistant(monkeypatch):
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    class Codec(enum.Enum):
        PCM = "pcm"
        OPUS = "opus"

    class Channels(enum.Enum):
        CHANNEL_MONO = 1
        CHANNEL_STEREO = 2

    class State(enum.Enum):
        SUCCESS = "success"
        ERROR = "error"

    class SpeechResult:
        def __init__(self, text, result):
            self.text, self.result = text, result

    class SpeechToTextEntity:
        def async_write_ha_state(self):
            pass

    mod("homeassistant")
    mod("homeassistant.components")
    mod("homeassistant.components.stt", AudioBitRates=object, AudioChannels=Channels, AudioCodecs=Codec,
        AudioFormats=object, AudioSampleRates=object, SpeechMetadata=object, SpeechResult=SpeechResult,
        SpeechResultState=State, SpeechToTextEntity=SpeechToTextEntity,
        async_get_speech_to_text_entity=lambda hass, eid: hass.sources.get(eid))
    mod("homeassistant.config_entries", ConfigEntry=object)
    mod("homeassistant.const", STATE_UNAVAILABLE="unavailable", Platform=types.SimpleNamespace(STT="stt"))
    mod("homeassistant.core", Event=object, EventStateChangedData=object, HomeAssistant=object,
        callback=lambda f: f)
    mod("homeassistant.helpers")
    mod("homeassistant.helpers.aiohttp_client", async_get_clientsession=lambda hass: None)
    mod("homeassistant.helpers.entity_platform", AddEntitiesCallback=object)
    mod("homeassistant.helpers.event", async_track_state_change_event=lambda *a, **k: (lambda: None))
    return Codec, Channels, State, SpeechResult


def _load(monkeypatch):
    names = _stub_homeassistant(monkeypatch)
    pkg = importlib.util.spec_from_file_location("aerys_speaker_stt", ROOT / "__init__.py",
                                                 submodule_search_locations=[str(ROOT)])
    package = importlib.util.module_from_spec(pkg)
    monkeypatch.setitem(sys.modules, "aerys_speaker_stt", package)
    pkg.loader.exec_module(package)
    spec = importlib.util.spec_from_file_location("aerys_speaker_stt.stt", ROOT / "stt.py")
    stt = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "aerys_speaker_stt.stt", stt)
    spec.loader.exec_module(stt)
    return stt, names


class _Bus:
    def __init__(self):
        self.fired = []

    def async_fire(self, name, data):
        self.fired.append((name, data))


def _entity(stt, source):
    hass = types.SimpleNamespace(data={}, bus=_Bus(), sources={"stt.cloud": source})
    entry = types.SimpleNamespace(entry_id="e1", data={"source_stt_entity": "stt.cloud",
                                                       "recognizer_url": "http://rec:8099", "recognizer_timeout": 2.0})
    ent = stt.AerysSpeakerSttEntity(hass, entry)
    ent.entity_id = "stt.aerys_speaker_home_assistant_cloud"   # HA sets this when it adds the entity
    heard = []

    async def recognize(audio, metadata):
        heard.append(audio)
        return {"user_id": "partner", "confidence": 0.71, "all_scores": {"chris": 0.1, "partner": 0.71}}

    ent._recognize = recognize
    return ent, hass, heard


async def _stream(chunks):
    for c in chunks:
        yield c


def _source(result_cls, state, *, read):
    class Source:
        async def async_process_audio_stream(self, metadata, stream):
            got = 0
            async for _ in stream:
                got += 1
                if read is not None and got >= read:
                    break                     # the cloud STT has its transcript: it stops reading
            return result_cls("what's the weather", state.SUCCESS)

    return Source()


@pytest.mark.parametrize("read", [None, 1, 2])
def test_the_clip_is_scored_whether_or_not_the_source_reads_to_the_end(monkeypatch, read):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    ent, hass, heard = _entity(stt, _source(SpeechResult, State, read=read))
    meta = types.SimpleNamespace(codec=Codec.PCM, channel=Channels.CHANNEL_MONO, sample_rate=16000)
    result = asyncio.run(ent.async_process_audio_stream(meta, _stream([b"aa", b"bb", b"cc"])))
    assert result.text == "what's the weather"
    assert len(heard) == 1                           # scored once
    assert heard[0] == b"aabbcc"[: 2 * (read or 3)]  # on what was heard
    assert [n for n, _ in hass.bus.fired] == ["aerys_speaker_detected"]
    assert hass.data["aerys_speaker_stt"]["last_result"]["user_id"] == "partner"


def test_a_failed_recognition_never_reuses_the_last_speaker(monkeypatch):
    """Codex 12/05: the previous turn's verdict sat in hass.data for 15 s; a turn whose recognition failed could be
    tagged with it. Each turn clears it first."""
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    ent, hass, heard = _entity(stt, _source(SpeechResult, State, read=None))

    async def fails(audio, metadata):
        raise RuntimeError("recognizer down")

    ent._recognize = fails
    hass.data["aerys_speaker_stt"] = {"last_result": {"user_id": "owner", "confidence": 0.9, "at": 0}}
    meta = types.SimpleNamespace(codec=Codec.PCM, channel=Channels.CHANNEL_MONO, sample_rate=16000)
    asyncio.run(ent.async_process_audio_stream(meta, _stream([b"aa"])))
    assert "last_result" not in hass.data["aerys_speaker_stt"] and hass.bus.fired == []


def test_no_recognition_starts_or_runs_after_the_turn(monkeypatch):
    """Codex 12/05: a source that hands its stream on and drains it later must not start a recognition after the
    wrapper answered, and one still running when the turn ends is cancelled."""
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    later = []

    class Lazy:
        async def async_process_audio_stream(self, metadata, stream):
            later.append(stream)                 # reads nothing now
            return SpeechResult("hi", State.SUCCESS)

    ent, hass, heard = _entity(stt, Lazy())
    meta = types.SimpleNamespace(codec=Codec.PCM, channel=Channels.CHANNEL_MONO, sample_rate=16000)

    async def turn_then_drain():
        await ent.async_process_audio_stream(meta, _stream([b"aa", b"bb"]))
        async for _ in later[0]:                 # drained only after the wrapper answered
            pass
        await asyncio.sleep(0)

    asyncio.run(turn_then_drain())
    assert heard == [] and hass.bus.fired == []

    cancelled = []

    async def slow(audio, metadata):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    class Drains:
        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                pass
            await asyncio.sleep(30)              # still transcribing when the turn is cancelled
            return SpeechResult("hi", State.SUCCESS)

    ent2, _hass2, _ = _entity(stt, Drains())
    ent2._recognize = slow

    async def cancel_mid_turn():
        task = asyncio.ensure_future(ent2.async_process_audio_stream(meta, _stream([b"aa"])))
        for _ in range(20):
            await asyncio.sleep(0)               # the stream drains and the recognition starts
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        for _ in range(5):
            await asyncio.sleep(0)

    asyncio.run(cancel_mid_turn())
    assert cancelled == [True]


def test_a_cancelled_recognition_has_finished_its_cleanup_when_the_turn_ends(monkeypatch):
    """Codex 12/05 r2: cancel() alone did not wait for the recognition's own cleanup."""
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    cleaned = []

    async def slow(audio, metadata):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            await asyncio.sleep(0.01)            # asynchronous cleanup
            cleaned.append(True)
            raise

    class Drains:
        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                pass
            await asyncio.sleep(30)
            return SpeechResult("hi", State.SUCCESS)

    ent, _hass, _ = _entity(stt, Drains())
    ent._recognize = slow
    meta = types.SimpleNamespace(codec=Codec.PCM, channel=Channels.CHANNEL_MONO, sample_rate=16000)

    async def run():
        task = asyncio.ensure_future(ent.async_process_audio_stream(meta, _stream([b"aa"])))
        for _ in range(20):
            await asyncio.sleep(0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return list(cleaned)                     # read right when the turn has ended, no extra loop turns

    assert asyncio.run(run()) == [True]


def test_overlapping_turns_never_borrow_each_others_speaker(monkeypatch):
    """Codex 12/05 r2: turn A (the owner) starts, turn B starts and clears the slot, A publishes the owner, B's
    recognition fails, and B finished with A's verdict. Now, while turns overlap, neither publishes."""
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    gate_a = asyncio.Event()

    class Waits:
        def __init__(self, gate):
            self.gate = gate

        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                pass
            if self.gate is not None:
                await self.gate.wait()
            return SpeechResult("hi", State.SUCCESS)

    ent, hass, _ = _entity(stt, Waits(gate_a))
    verdicts = {"a": {"user_id": "owner", "confidence": 0.9, "all_scores": {}}}

    async def recognize(audio, metadata):
        if audio == b"bb":
            raise RuntimeError("recognizer down")
        return verdicts["a"]

    ent._recognize = recognize
    meta = types.SimpleNamespace(codec=Codec.PCM, channel=Channels.CHANNEL_MONO, sample_rate=16000)

    async def run():
        a = asyncio.ensure_future(ent.async_process_audio_stream(meta, _stream([b"aa"])))
        for _ in range(5):
            await asyncio.sleep(0)
        hass.sources["stt.cloud"] = Waits(None)
        b = asyncio.ensure_future(ent.async_process_audio_stream(meta, _stream([b"bb"])))
        for _ in range(5):
            await asyncio.sleep(0)
        gate_a.set()
        await a
        await b
        return dict(hass.data.get("aerys_speaker_stt") or {})

    slot = asyncio.run(run())
    assert "last_result" not in slot and hass.bus.fired == []           # nobody borrows; both untagged
    # and once the overlap is over, a lone turn publishes again
    ent2_hass_sources = hass.sources
    ent2_hass_sources["stt.cloud"] = Waits(None)
    asyncio.run(ent.async_process_audio_stream(meta, _stream([b"aa"])))
    assert hass.data["aerys_speaker_stt"]["last_result"]["user_id"] == "owner"


def test_no_audio_at_all_stays_untagged(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    ent, hass, heard = _entity(stt, _source(SpeechResult, State, read=None))
    meta = types.SimpleNamespace(codec=Codec.PCM, channel=Channels.CHANNEL_MONO, sample_rate=16000)
    asyncio.run(ent.async_process_audio_stream(meta, _stream([])))
    assert heard == [] and hass.bus.fired == []


def test_two_wrapper_entities_share_one_overlap_count(monkeypatch):
    """Codex 12/05 r3: the overlap count was per entity while the verdict slot is per house; two wrappers (two
    source STT entities) never saw each other."""
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    gate = asyncio.Event()

    class Waits:
        def __init__(self, g):
            self.g = g

        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                pass
            if self.g is not None:
                await self.g.wait()
            return SpeechResult("hi", State.SUCCESS)

    ent_a, hass, _ = _entity(stt, Waits(gate))
    entry_b = types.SimpleNamespace(entry_id="e2", data={"source_stt_entity": "stt.other",
                                                         "recognizer_url": "http://rec:8099", "recognizer_timeout": 2.0})
    hass.sources["stt.other"] = Waits(None)
    ent_b = stt.AerysSpeakerSttEntity(hass, entry_b)
    ent_b.entity_id = "stt.aerys_speaker_other"

    async def owner(audio, metadata):
        return {"user_id": "owner", "confidence": 0.9, "all_scores": {}}

    async def fails(audio, metadata):
        raise RuntimeError("down")

    ent_a._recognize, ent_b._recognize = owner, fails
    meta = types.SimpleNamespace(codec=Codec.PCM, channel=Channels.CHANNEL_MONO, sample_rate=16000)

    async def run():
        a = asyncio.ensure_future(ent_a.async_process_audio_stream(meta, _stream([b"aa"])))
        for _ in range(5):
            await asyncio.sleep(0)
        b = asyncio.ensure_future(ent_b.async_process_audio_stream(meta, _stream([b"bb"])))
        for _ in range(5):
            await asyncio.sleep(0)
        gate.set()
        await a
        await b

    asyncio.run(run())
    assert "last_result" not in hass.data["aerys_speaker_stt"] and hass.bus.fired == []
    assert hass.data["aerys_speaker_stt"]["active_turns"] == 0 and hass.data["aerys_speaker_stt"]["overlap"] is False


def test_a_recognition_that_already_failed_is_retrieved(monkeypatch, caplog):
    """Codex 12/05 r3: a recognition that failed while the source was still running, then the turn cancelled, left
    'Task exception was never retrieved'."""
    import gc
    import logging

    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)

    async def fails(audio, metadata):
        raise RuntimeError("down")

    class Drains:
        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                pass
            await asyncio.sleep(30)
            return SpeechResult("hi", State.SUCCESS)

    ent, _hass, _ = _entity(stt, Drains())
    ent._recognize = fails
    meta = types.SimpleNamespace(codec=Codec.PCM, channel=Channels.CHANNEL_MONO, sample_rate=16000)

    async def run():
        task = asyncio.ensure_future(ent.async_process_audio_stream(meta, _stream([b"aa"])))
        for _ in range(20):
            await asyncio.sleep(0)            # the recognition has failed by now; the source still runs
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    with caplog.at_level(logging.ERROR, logger="asyncio"):
        asyncio.run(run())
        gc.collect()
    assert "never retrieved" not in caplog.text
