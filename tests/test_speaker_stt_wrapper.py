"""#298 (12/05): the HA speaker wrapper scores every clip, and a verdict reaches ONLY its own voice turn.

The incident: a household member's weather ask was answered as the owner, with his calendar: her clip got no verdict
(the cloud STT returned before the wrapper read the stream to its end) and an untagged turn is his by default. The
owner's ruling (12/05 20:24, "do it right before we add more speakers throughout the house"): no shared slot. Home
Assistant runs every voice pipeline inside a chat session (helpers/chat_session.current_session), so the verdict is
filed under that session's conversation_id and aerys_conversation takes the one for its own conversation_id.
Home Assistant is stubbed here: only the two components' own logic runs."""
from __future__ import annotations

import asyncio
import contextvars
import enum
import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "ha_custom_components"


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

    current = contextvars.ContextVar("current_session", default=None)
    mod("homeassistant")
    mod("homeassistant.components")
    mod("homeassistant.components.stt", AudioBitRates=object, AudioChannels=Channels, AudioCodecs=Codec,
        AudioFormats=object, AudioSampleRates=object, SpeechMetadata=object, SpeechResult=SpeechResult,
        SpeechResultState=State, SpeechToTextEntity=SpeechToTextEntity,
        async_get_speech_to_text_entity=lambda hass, eid: hass.sources.get(eid))
    mod("homeassistant.config_entries", ConfigEntry=object)
    mod("homeassistant.const", STATE_UNAVAILABLE="unavailable",
        Platform=types.SimpleNamespace(STT="stt", CONVERSATION="conversation"), MATCH_ALL="*")
    mod("homeassistant.core", Event=object, EventStateChangedData=object, HomeAssistant=object,
        callback=lambda f: f)
    helpers = mod("homeassistant.helpers")
    chat = mod("homeassistant.helpers.chat_session", current_session=current)
    helpers.chat_session = chat
    mod("homeassistant.helpers.aiohttp_client", async_get_clientsession=lambda hass: None)
    mod("homeassistant.helpers.entity_platform", AddEntitiesCallback=object)
    mod("homeassistant.helpers.event", async_track_state_change_event=lambda *a, **k: (lambda: None))
    return Codec, Channels, State, SpeechResult, current


def _load(monkeypatch):
    names = _stub_homeassistant(monkeypatch)
    base = ROOT / "aerys_speaker_stt"
    pkg = importlib.util.spec_from_file_location("aerys_speaker_stt", base / "__init__.py",
                                                 submodule_search_locations=[str(base)])
    package = importlib.util.module_from_spec(pkg)
    monkeypatch.setitem(sys.modules, "aerys_speaker_stt", package)
    pkg.loader.exec_module(package)
    spec = importlib.util.spec_from_file_location("aerys_speaker_stt.stt", base / "stt.py")
    stt = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "aerys_speaker_stt.stt", stt)
    spec.loader.exec_module(stt)
    return stt, names


class _Bus:
    def __init__(self):
        self.fired = []

    def async_fire(self, name, data):
        self.fired.append((name, data))


def _hass(source):
    return types.SimpleNamespace(data={}, bus=_Bus(), sources={"stt.cloud": source})


def _entity(stt, hass, eid="e1", source_id="stt.cloud"):
    entry = types.SimpleNamespace(entry_id=eid, data={"source_stt_entity": source_id,
                                                      "recognizer_url": "http://rec:8099", "recognizer_timeout": 2.0})
    ent = stt.AerysSpeakerSttEntity(hass, entry)
    ent.entity_id = f"stt.aerys_speaker_{eid}"   # HA sets this when it adds the entity
    return ent


def _says(who):
    async def recognize(audio, metadata):
        return {"user_id": who, "confidence": 0.71, "all_scores": {"owner": 0.1, who: 0.71}}

    return recognize


async def _stream(chunks):
    for c in chunks:
        yield c


def _source(result_cls, state, *, read=None, gate=None):
    class Source:
        async def async_process_audio_stream(self, metadata, stream):
            got = 0
            async for _ in stream:
                got += 1
                if read is not None and got >= read:
                    break                        # the cloud STT has its transcript: it stops reading
            if gate is not None:
                await gate.wait()
            return result_cls("what's the weather", state.SUCCESS)

    return Source()


def _meta(Codec, Channels):
    return types.SimpleNamespace(codec=Codec.PCM, channel=Channels.CHANNEL_MONO, sample_rate=16000)


async def _turn(ent, current, conversation_id, meta, chunks):
    """One voice pipeline run: HA enters the chat session, then runs STT inside it."""
    session = types.SimpleNamespace(conversation_id=conversation_id) if conversation_id else None
    token = current.set(session)
    try:
        return await ent.async_process_audio_stream(meta, _stream(chunks))
    finally:
        current.reset(token)


def _by_turn(hass):
    return hass.data.get("aerys_speaker_stt", {}).get("by_turn", {})


@pytest.mark.parametrize("read", [None, 1, 2])
def test_the_clip_is_scored_whether_or_not_the_source_reads_to_the_end(monkeypatch, read):
    stt, (Codec, Channels, State, SpeechResult, current) = _load(monkeypatch)
    hass = _hass(_source(SpeechResult, State, read=read))
    ent = _entity(stt, hass)
    heard = []

    async def recognize(audio, metadata):
        heard.append(audio)
        return {"user_id": "partner", "confidence": 0.71, "all_scores": {"owner": 0.1, "partner": 0.71}}

    ent._recognize = recognize
    result = asyncio.run(_turn(ent, current, "turn-a", _meta(Codec, Channels), [b"aa", b"bb", b"cc"]))
    assert result.text == "what's the weather"
    assert heard == [b"aabbcc"[: 2 * (read or 3)]]                 # scored once, on what was heard
    assert _by_turn(hass)["turn-a"]["user_id"] == "partner"       # filed under its own turn
    assert [n for n, _ in hass.bus.fired] == ["aerys_speaker_detected"]


def test_overlapping_turns_each_keep_their_own_speaker(monkeypatch):
    """Two satellites at once: each turn's verdict lands under its own conversation, never the other's."""
    stt, (Codec, Channels, State, SpeechResult, current) = _load(monkeypatch)
    gate = asyncio.Event()
    hass = _hass(_source(SpeechResult, State, gate=gate))
    ent = _entity(stt, hass)
    by_audio = {b"aa": "owner", b"bb": "partner"}

    async def recognize(audio, metadata):
        return {"user_id": by_audio[audio], "confidence": 0.8, "all_scores": {}}

    ent._recognize = recognize
    meta = _meta(Codec, Channels)

    async def both():
        a = asyncio.ensure_future(_turn(ent, current, "turn-a", meta, [b"aa"]))
        b = asyncio.ensure_future(_turn(ent, current, "turn-b", meta, [b"bb"]))
        for _ in range(5):
            await asyncio.sleep(0)
        gate.set()
        await asyncio.gather(a, b)

    asyncio.run(both())
    assert _by_turn(hass)["turn-a"]["user_id"] == "owner"
    assert _by_turn(hass)["turn-b"]["user_id"] == "partner"


def test_a_failed_recognition_never_reuses_an_earlier_verdict_of_the_same_conversation(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult, current) = _load(monkeypatch)
    hass = _hass(_source(SpeechResult, State))
    ent = _entity(stt, hass)
    ent._recognize = _says("owner")
    meta = _meta(Codec, Channels)
    asyncio.run(_turn(ent, current, "turn-a", meta, [b"aa"]))
    assert _by_turn(hass)["turn-a"]["user_id"] == "owner"

    async def fails(audio, metadata):
        raise RuntimeError("recognizer down")

    ent._recognize = fails
    asyncio.run(_turn(ent, current, "turn-a", meta, [b"aa"]))       # a continued conversation, same id
    assert "turn-a" not in _by_turn(hass)                             # untagged, never the earlier verdict


def test_without_a_chat_session_the_verdict_is_not_filed(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult, current) = _load(monkeypatch)
    hass = _hass(_source(SpeechResult, State))
    ent = _entity(stt, hass)
    ent._recognize = _says("owner")
    asyncio.run(_turn(ent, current, None, _meta(Codec, Channels), [b"aa"]))
    assert _by_turn(hass) == {}


def test_old_verdicts_age_out(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult, current) = _load(monkeypatch)
    hass = _hass(_source(SpeechResult, State))
    ent = _entity(stt, hass)
    ent._recognize = _says("owner")
    hass.data["aerys_speaker_stt"] = {"by_turn": {"stale": {"user_id": "x", "at": -1e9}}}
    asyncio.run(_turn(ent, current, "turn-a", _meta(Codec, Channels), [b"aa"]))
    assert set(_by_turn(hass)) == {"turn-a"}


def test_no_recognition_starts_or_runs_after_the_turn(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult, current) = _load(monkeypatch)
    later, heard = [], []

    class Lazy:
        async def async_process_audio_stream(self, metadata, stream):
            later.append(stream)                 # reads nothing now
            return SpeechResult("hi", State.SUCCESS)

    hass = _hass(Lazy())
    ent = _entity(stt, hass)

    async def recognize(audio, metadata):
        heard.append(audio)
        return {"user_id": "owner", "confidence": 0.9, "all_scores": {}}

    ent._recognize = recognize
    meta = _meta(Codec, Channels)

    async def turn_then_drain():
        await _turn(ent, current, "turn-a", meta, [b"aa", b"bb"])
        async for _ in later[0]:                 # drained only after the wrapper answered
            pass
        await asyncio.sleep(0)

    asyncio.run(turn_then_drain())
    assert heard == []                           # nothing was heard by the time it answered, and nothing starts later


def test_a_cancelled_or_failed_recognition_is_awaited(monkeypatch, caplog):
    import gc
    import logging

    stt, (Codec, Channels, State, SpeechResult, current) = _load(monkeypatch)
    cleaned = []

    class Drains:
        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                pass
            await asyncio.sleep(30)
            return SpeechResult("hi", State.SUCCESS)

    async def slow(audio, metadata):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            await asyncio.sleep(0.01)
            cleaned.append(True)
            raise

    async def fails(audio, metadata):
        raise RuntimeError("down")

    meta = _meta(Codec, Channels)
    for recognizer in (slow, fails):
        hass = _hass(Drains())
        ent = _entity(stt, hass)
        ent._recognize = recognizer

        async def cancel_mid_turn():
            task = asyncio.ensure_future(_turn(ent, current, "turn-a", meta, [b"aa"]))
            for _ in range(20):
                await asyncio.sleep(0)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return list(cleaned)

        with caplog.at_level(logging.ERROR, logger="asyncio"):
            got = asyncio.run(cancel_mid_turn())
            gc.collect()
        if recognizer is slow:
            assert got == [True]
    assert "never retrieved" not in caplog.text


# --- the conversation side: aerys_conversation takes its own turn's verdict, once -------------------------------------

def _load_conversation(monkeypatch):
    _stub_homeassistant(monkeypatch)

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    class ConversationEntity:
        pass

    conv = mod("homeassistant.components.conversation", ConversationEntity=ConversationEntity,
               ConversationEntityFeature=types.SimpleNamespace(CONTROL=1), ConversationInput=object,
               ConversationResult=object, AbstractConversationAgent=object)
    sys.modules["homeassistant.components"].conversation = conv
    mod("homeassistant.helpers.intent", IntentResponse=object, IntentResponseErrorCode=object)
    sys.modules["homeassistant.helpers"].intent = sys.modules["homeassistant.helpers.intent"]
    base = ROOT / "aerys_conversation"
    pkg = importlib.util.spec_from_file_location("aerys_conversation", base / "__init__.py",
                                                 submodule_search_locations=[str(base)])
    package = importlib.util.module_from_spec(pkg)
    monkeypatch.setitem(sys.modules, "aerys_conversation", package)
    pkg.loader.exec_module(package)
    spec = importlib.util.spec_from_file_location("aerys_conversation.conversation", base / "conversation.py")
    c = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "aerys_conversation.conversation", c)
    spec.loader.exec_module(c)
    return c


def test_the_conversation_takes_only_its_own_turns_verdict_once(monkeypatch):
    import time

    c = _load_conversation(monkeypatch)
    agent = c.AerysConversationAgent.__new__(c.AerysConversationAgent)
    now = time.monotonic()
    agent.hass = types.SimpleNamespace(data={"aerys_speaker_stt": {"by_turn": {
        "turn-a": {"user_id": "owner", "confidence": 0.9, "all_scores": {"owner": 0.9}, "at": now},
        "turn-b": {"user_id": "partner", "confidence": 0.8, "all_scores": {}, "at": now},
        "turn-old": {"user_id": "owner", "confidence": 0.9, "all_scores": {}, "at": now - 999}}}})
    assert agent._turn_speaker("turn-b") == {"id": "partner", "confidence": 0.8, "scores": None}
    assert agent._turn_speaker("turn-b") is None                      # taken once
    assert agent._turn_speaker("turn-c") is None                      # no verdict of its own: untagged
    assert agent._turn_speaker("turn-old") is None                    # too old
    assert agent._turn_speaker(None) is None
    assert agent._turn_speaker("turn-a")["id"] == "owner"
