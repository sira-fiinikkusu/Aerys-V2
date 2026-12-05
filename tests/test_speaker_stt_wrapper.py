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


def test_no_audio_at_all_stays_untagged(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    ent, hass, heard = _entity(stt, _source(SpeechResult, State, read=None))
    meta = types.SimpleNamespace(codec=Codec.PCM, channel=Channels.CHANNEL_MONO, sample_rate=16000)
    asyncio.run(ent.async_process_audio_stream(meta, _stream([])))
    assert heard == [] and hass.bus.fired == []
