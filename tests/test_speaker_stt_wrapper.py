"""#298 (12/05): the HA speaker wrapper scores every clip, and a verdict reaches ONLY its own voice turn.

The incident: a household member's weather ask was answered as the owner, with his calendar: her clip got no verdict
(the cloud STT returned before the wrapper read the stream to its end) and an untagged turn is his by default. The
owner's ruling (12/05 20:24, "do it right before we add more speakers throughout the house"): no shared slot. The
wrapper makes a fresh token for every voice run and sets it on a ContextVar; Home Assistant awaits STT and then the
conversation agent inline in the one task that runs the pipeline, so aerys_conversation reads that run's token and
takes only that run's verdict. Home Assistant is stubbed here: only the two components' own logic runs."""
from __future__ import annotations

import asyncio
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
    mod("homeassistant.helpers")
    mod("homeassistant.helpers.aiohttp_client", async_get_clientsession=lambda hass: None)
    mod("homeassistant.helpers.entity_platform", AddEntitiesCallback=object)
    mod("homeassistant.helpers.event", async_track_state_change_event=lambda *a, **k: (lambda: None))
    return Codec, Channels, State, SpeechResult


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


class _Services:
    def __init__(self):
        self.calls = []

    async def async_call(self, domain, service, data):
        self.calls.append((domain, service, data))


def _hass(source):
    hass = types.SimpleNamespace(data={}, bus=_Bus(), sources={"stt.cloud": source}, services=_Services())
    hass.async_create_task = lambda coro: asyncio.ensure_future(coro)
    return hass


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


def _agent(c, hass):
    agent = c.AerysConversationAgent.__new__(c.AerysConversationAgent)
    agent.hass = hass
    return agent


async def _run(ent, agent, meta, chunks, *, converse=True):
    """One voice pipeline run as Home Assistant does it: STT, then the conversation agent, awaited inline in ONE task
    (assist_pipeline/default_pipeline.py). Each run is its own task, as each satellite's pipeline is."""
    async def pipeline():
        await ent.async_process_audio_stream(meta, _stream(chunks))
        return agent._turn_speaker() if converse else None

    return await asyncio.ensure_future(pipeline())


def _by_turn(hass):
    return hass.data.get("aerys_speaker_stt", {}).get("by_turn", {})


def _both(monkeypatch, source_factory):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    c = _load_conversation(monkeypatch)
    hass = _hass(source_factory(SpeechResult, State))
    return stt, c, hass, _meta(Codec, Channels)


@pytest.mark.parametrize("read", [None, 1, 2])
def test_the_clip_is_scored_whether_or_not_the_source_reads_to_the_end(monkeypatch, read):
    stt, c, hass, meta = _both(monkeypatch, lambda R, S: _source(R, S, read=read))
    ent, agent = _entity(stt, hass), _agent(c, hass)
    heard = []

    async def recognize(audio, metadata):
        heard.append(audio)
        return {"user_id": "partner", "confidence": 0.71, "all_scores": {"owner": 0.1, "partner": 0.71}}

    ent._recognize = recognize
    got = asyncio.run(_run(ent, agent, meta, [b"aa", b"bb", b"cc"]))
    assert heard == [b"aabbcc"[: 2 * (read or 3)]]                 # scored once, on what was heard
    assert got == {"id": "partner", "confidence": 0.71, "scores": {"owner": 0.1, "partner": 0.71}}
    assert _by_turn(hass) == {}                                     # taken by its own run
    assert [n for n, _ in hass.bus.fired] == ["aerys_speaker_detected"]


def test_two_satellites_at_once_each_get_their_own_speaker(monkeypatch):
    """Codex 12/05 (blocker 1): a conversation id two runs can share is a shared slot. Two wrappers, two runs at once,
    their verdicts land while both are open: each conversation gets its own run's speaker, never the other's."""
    gate = asyncio.Event()
    stt, c, hass, meta = _both(monkeypatch, lambda R, S: _source(R, S, gate=gate))
    kitchen, office = _entity(stt, hass, "e1"), _entity(stt, hass, "e2")
    agent = _agent(c, hass)
    by_audio = {b"aa": "owner", b"bb": "partner"}

    async def recognize(audio, metadata):
        return {"user_id": by_audio[audio], "confidence": 0.8, "all_scores": {}}

    kitchen._recognize = office._recognize = recognize

    async def both():
        a = asyncio.ensure_future(_run(kitchen, agent, meta, [b"aa"]))
        b = asyncio.ensure_future(_run(office, agent, meta, [b"bb"]))
        for _ in range(5):
            await asyncio.sleep(0)
        gate.set()
        return await asyncio.gather(a, b)

    a, b = asyncio.run(both())
    assert a["id"] == "owner" and b["id"] == "partner"


def test_the_token_survives_home_assistants_progress_generators(monkeypatch):
    """HA 2026.12 (stt/entity.py) reaches an entity through internal_async_process_audio_stream, two nested async
    generators under aclosing, then async_process_audio_stream. A ContextVar set down there must still be what the
    conversation agent sees when the pipeline awaits it next, in the same task."""
    from contextlib import aclosing

    stt, c, hass, meta = _both(monkeypatch, _source)
    ent, agent = _entity(stt, hass), _agent(c, hass)
    ent._recognize = _says("partner")

    async def with_progress(metadata, stream):            # the default async_process_audio_stream_with_progress
        yield await ent.async_process_audio_stream(metadata=metadata, stream=stream)

    async def internal_with_progress(metadata, stream):
        async with aclosing(with_progress(metadata, stream)) as results:
            async for result in results:
                yield result

    async def internal(metadata, stream):                  # what default_pipeline.speech_to_text awaits
        async with aclosing(internal_with_progress(metadata, stream)) as results:
            async for result in results:
                return result

    async def pipeline():
        await internal(meta, _stream([b"aa"]))
        return agent._turn_speaker()

    assert asyncio.run(pipeline())["id"] == "partner"


def test_an_abandoned_verdict_reaches_no_later_turn(monkeypatch):
    """Codex 12/05 (blocker 2): a run whose conversation never ran leaves its verdict behind. A later voice run whose
    recognition fails, and a typed question, both stay untagged: neither can take the leftover."""
    stt, c, hass, meta = _both(monkeypatch, _source)
    ent, agent = _entity(stt, hass), _agent(c, hass)
    ent._recognize = _says("owner")
    asyncio.run(_run(ent, agent, meta, [b"aa"], converse=False))   # heard, never answered
    assert len(_by_turn(hass)) == 1

    async def fails(audio, metadata):
        raise RuntimeError("recognizer down")

    ent._recognize = fails
    assert asyncio.run(_run(ent, agent, meta, [b"bb"])) is None       # its own recognition failed: untagged

    async def typed():
        return agent._turn_speaker()                                    # a typed question: no voice run at all

    assert asyncio.run(typed()) is None
    assert len(_by_turn(hass)) == 1                                     # the leftover is still unclaimed


def test_a_run_whose_source_is_missing_still_takes_a_fresh_token(monkeypatch):
    """Codex 12/05 (should-fix): the early return for a missing source must not leave an earlier run's token in
    place. Same task, two runs: the first is heard and abandoned, the second has no source; its conversation is
    untagged."""
    stt, c, hass, meta = _both(monkeypatch, _source)
    ent, agent = _entity(stt, hass), _agent(c, hass)
    ent._recognize = _says("owner")

    async def same_task_twice():
        await ent.async_process_audio_stream(meta, _stream([b"aa"]))      # heard; its conversation never ran
        hass.sources.pop("stt.cloud")
        result = await ent.async_process_audio_stream(meta, _stream([b"bb"]))
        return result, agent._turn_speaker()

    result, got = asyncio.run(same_task_twice())
    assert result.text is None and got is None


def test_when_the_token_stops_travelling_it_says_so_loudly_once(monkeypatch):
    """If Home Assistant ever runs STT and the conversation in different tasks, the token would not arrive and every
    voice turn would quietly be the owner's by default. After two such turns in a row while verdicts are being
    published, an event and a notification say so, once per start. One typed question in a busy moment does not."""
    stt, c, hass, meta = _both(monkeypatch, _source)
    ent, agent = _entity(stt, hass), _agent(c, hass)
    ent._recognize = _says("owner")

    async def broken_run():
        await asyncio.ensure_future(ent.async_process_audio_stream(meta, _stream([b"aa"])))   # STT in another task
        return agent._turn_speaker()

    async def one_typed_then_two_broken_then_one_more():
        await asyncio.ensure_future(ent.async_process_audio_stream(meta, _stream([b"aa"])))
        assert agent._turn_speaker() is None                           # a typed question, fresh verdict around
        assert hass.bus.fired[-1][0] == "aerys_speaker_detected"
        await _run(ent, agent, meta, [b"aa"])                           # a good voice run resets the count
        got = [await broken_run() for _ in range(3)]
        await asyncio.sleep(0)
        return got

    assert asyncio.run(one_typed_then_two_broken_then_one_more()) == [None, None, None]
    assert [n for n, _ in hass.bus.fired].count("aerys_speaker_untied") == 1
    notes = [x for x in hass.services.calls if x[:2] == ("persistent_notification", "create")]
    assert len(notes) == 1 and notes[0][2]["notification_id"] == "aerys_speaker_untied"


def test_old_verdicts_age_out(monkeypatch):
    stt, c, hass, meta = _both(monkeypatch, _source)
    ent = _entity(stt, hass)
    ent._recognize = _says("owner")
    hass.data["aerys_speaker_stt"] = {"by_turn": {"stale": {"user_id": "x", "at": -1e9}}}
    asyncio.run(_run(ent, _agent(c, hass), meta, [b"aa"], converse=False))
    assert "stale" not in _by_turn(hass) and len(_by_turn(hass)) == 1


def test_an_old_verdict_of_its_own_is_not_used(monkeypatch):
    import time

    stt, c, hass, meta = _both(monkeypatch, _source)
    ent, agent = _entity(stt, hass), _agent(c, hass)
    ent._recognize = _says("owner")

    async def slow_conversation():
        await ent.async_process_audio_stream(meta, _stream([b"aa"]))
        (entry,) = _by_turn(hass).values()
        entry["at"] = time.monotonic() - 999
        return agent._turn_speaker()

    assert asyncio.run(slow_conversation()) is None


def test_without_the_wrapper_every_turn_is_untagged_quietly(monkeypatch):
    c = _load_conversation(monkeypatch)
    hass = _hass(None)
    assert _agent(c, hass)._turn_speaker() is None and hass.bus.fired == []


def test_no_recognition_starts_or_runs_after_the_turn(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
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
        await ent.async_process_audio_stream(meta, _stream([b"aa", b"bb"]))
        async for _ in later[0]:                 # drained only after the wrapper answered
            pass
        await asyncio.sleep(0)

    asyncio.run(turn_then_drain())
    assert heard == []                           # nothing was heard by the time it answered, and nothing starts later


def test_a_cancelled_or_failed_recognition_is_awaited(monkeypatch, caplog):
    import gc
    import logging

    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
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
            task = asyncio.ensure_future(ent.async_process_audio_stream(meta, _stream([b"aa"])))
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


# --- the conversation side's loader -----------------------------------------------------------------------------------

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
