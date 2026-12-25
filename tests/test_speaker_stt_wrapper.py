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


WORDS = "what's the weather"            # what every stub source hears


async def _run(ent, agent, meta, chunks, *, converse=True, device="sat-kitchen"):
    """One voice pipeline run as Home Assistant does it: STT, then the conversation agent with the transcript
    unchanged, awaited inline in ONE task (assist_pipeline/default_pipeline.py). Each run is its own task."""
    async def pipeline():
        result = await ent.async_process_audio_stream(meta, _stream(chunks))
        return agent._turn_speaker(result.text, device) if converse else None

    return await asyncio.ensure_future(pipeline())


def _both(monkeypatch, source_factory):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    c = _load_conversation(monkeypatch)
    hass = _hass(source_factory(SpeechResult, State))
    return stt, c, hass, _meta(Codec, Channels)


def _warnings(hass):
    return [x for x in hass.services.calls if x[:2] == ("persistent_notification", "create")]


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
    assert [n for n, _ in hass.bus.fired] == ["aerys_speaker_detected"]
    assert _warnings(hass) == []


def test_the_run_survives_home_assistants_progress_generators(monkeypatch):
    """HA 2026.12 (stt/entity.py) reaches an entity through internal_async_process_audio_stream, two nested async
    generators under aclosing, then async_process_audio_stream. The record set down there must still be what the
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
        result = await internal(meta, _stream([b"aa"]))
        return agent._turn_speaker(result.text, "sat-kitchen")

    assert asyncio.run(pipeline())["id"] == "partner"


def test_two_satellites_at_once_each_get_their_own_speaker(monkeypatch):
    gate = asyncio.Event()
    stt, c, hass, meta = _both(monkeypatch, lambda R, S: _source(R, S, gate=gate))
    kitchen, office = _entity(stt, hass, "e1"), _entity(stt, hass, "e2")
    agent = _agent(c, hass)
    by_audio = {b"aa": "owner", b"bb": "partner"}

    async def recognize(audio, metadata):
        return {"user_id": by_audio[audio], "confidence": 0.8, "all_scores": {}}

    kitchen._recognize = office._recognize = recognize

    async def both():
        a = asyncio.ensure_future(_run(kitchen, agent, meta, [b"aa"], device="sat-kitchen"))
        b = asyncio.ensure_future(_run(office, agent, meta, [b"bb"], device="sat-office"))
        for _ in range(5):
            await asyncio.sleep(0)
        gate.set()
        return await asyncio.gather(a, b)

    a, b = asyncio.run(both())
    assert a["id"] == "owner" and b["id"] == "partner"


def test_an_abandoned_run_reaches_no_later_conversation_in_the_same_task(monkeypatch):
    """Codex 12/05 r4 (blocker): the record lives as long as the task. A run whose conversation never came, then a
    later conversation in the same task (other words, or the same words after the window), stays untagged."""
    import time

    stt, c, hass, meta = _both(monkeypatch, _source)
    ent, agent = _entity(stt, hass), _agent(c, hass)
    ent._recognize = _says("owner")

    async def same_task():
        await ent.async_process_audio_stream(meta, _stream([b"aa"]))       # heard; its conversation never ran
        other = agent._turn_speaker("turn off the lights", None)          # an intent-only turn, other words
        var = hass.data["aerys_speaker_stt"]["turn_var"]
        var.get()["done_at"] = time.monotonic() - 999
        late = agent._turn_speaker(WORDS, None)                           # the same words, long after
        return other, late

    assert asyncio.run(same_task()) == (None, None)


def test_a_child_task_cannot_take_the_run_a_second_time(monkeypatch):
    """Codex 12/05 r4 (blocker): a task created after STT inherits the record. It is taken once, by one of them."""
    stt, c, hass, meta = _both(monkeypatch, _source)
    ent, agent = _entity(stt, hass), _agent(c, hass)
    ent._recognize = _says("owner")

    async def parent_then_child():
        await ent.async_process_audio_stream(meta, _stream([b"aa"]))
        first = agent._turn_speaker(WORDS, "sat-kitchen")

        async def child():
            return agent._turn_speaker(WORDS, None)

        return first, await asyncio.ensure_future(child())

    first, second = asyncio.run(parent_then_child())
    assert first["id"] == "owner" and second is None


def test_a_run_whose_source_is_missing_leaves_nothing_to_take(monkeypatch):
    stt, c, hass, meta = _both(monkeypatch, _source)
    ent, agent = _entity(stt, hass), _agent(c, hass)
    ent._recognize = _says("owner")

    async def same_task_twice():
        await ent.async_process_audio_stream(meta, _stream([b"aa"]))      # heard; its conversation never ran
        hass.sources.pop("stt.cloud")
        result = await ent.async_process_audio_stream(meta, _stream([b"bb"]))
        return result, agent._turn_speaker(WORDS, None)

    result, got = asyncio.run(same_task_twice())
    assert result.text is None and got is None


def test_a_failed_recognition_is_untagged_without_a_warning(monkeypatch):
    stt, c, hass, meta = _both(monkeypatch, _source)
    ent, agent = _entity(stt, hass), _agent(c, hass)

    async def fails(audio, metadata):
        raise RuntimeError("recognizer down")

    ent._recognize = fails
    assert asyncio.run(_run(ent, agent, meta, [b"aa"])) is None
    assert _warnings(hass) == []                                          # the run arrived; only the match failed


def test_a_speaker_without_the_matching_step_says_so_once(monkeypatch):
    """Side-agent note 12/05: a speaker whose voice assistant uses plain cloud STT never runs the wrapper, so every
    turn from it would quietly be the owner's. Its first turn raises a notification naming it, once per speaker per
    start; a typed question (no device) never does."""
    c = _load_conversation(monkeypatch)
    hass = _hass(None)
    agent = _agent(c, hass)

    async def turns():
        got = [agent._turn_speaker(WORDS, "sat-new"), agent._turn_speaker(WORDS, "sat-new"),
               agent._turn_speaker(WORDS, None), agent._turn_speaker(WORDS, "sat-garage")]
        await asyncio.sleep(0)
        return got

    assert asyncio.run(turns()) == [None, None, None, None]
    notes = _warnings(hass)
    assert [n[2]["notification_id"] for n in notes] == ["aerys_speaker_unmatched_sat-new",
                                                       "aerys_speaker_unmatched_sat-garage"]
    assert [n for n, _ in hass.bus.fired].count("aerys_speaker_unmatched") == 2


def test_a_stale_inherited_run_does_not_hide_a_broken_handoff(monkeypatch):
    """Codex 12/05 r4 (should-fix): one good turn, then STT runs in child tasks while the conversation stays in the
    parent. The parent still holds the old, used record; each such voice turn is untagged and the speaker is named."""
    stt, c, hass, meta = _both(monkeypatch, _source)
    ent, agent = _entity(stt, hass), _agent(c, hass)
    ent._recognize = _says("owner")

    async def good_then_broken():
        result = await ent.async_process_audio_stream(meta, _stream([b"aa"]))
        good = agent._turn_speaker(result.text, "sat-kitchen")
        broken = []
        for _ in range(3):
            r = await asyncio.ensure_future(ent.async_process_audio_stream(meta, _stream([b"aa"])))
            broken.append(agent._turn_speaker(r.text, "sat-kitchen"))
        await asyncio.sleep(0)
        return good, broken

    good, broken = asyncio.run(good_then_broken())
    assert good["id"] == "owner" and broken == [None, None, None]
    assert len(_warnings(hass)) == 1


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


# ---- #330 voice first: on the no-wake-word wrapper, only the listed voice is ever transcribed ---------------------
def _vf_entity(stt, hass, voice="owner"):
    entry = types.SimpleNamespace(entry_id="vf", data={"source_stt_entity": "stt.cloud", "recognizer_url": "http://rec:8099",
                                                       "recognizer_timeout": 0.3},
                                  options={"voice_first_speaker": voice})
    ent = stt.AerysSpeakerSttEntity(hass, entry)
    ent.entity_id = "stt.aerys_speaker_vf"
    return ent


def _counting_source(result_cls, state, heard):
    class Source:
        async def async_process_audio_stream(self, metadata, stream):
            async for chunk in stream:
                heard.append(chunk)
            return result_cls("turn the office lights off", state.SUCCESS)
    return Source()


def _vf(monkeypatch, recognize):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    heard = []
    hass = _hass(_counting_source(SpeechResult, State, heard))
    ent = _vf_entity(stt, hass)
    ent._recognize = recognize
    return ent, hass, heard, _meta(Codec, Channels), State


def test_voice_first_passes_the_listed_voice_whole_to_the_transcriber(monkeypatch):
    ent, hass, heard, meta, State = _vf(monkeypatch, _says("Owner"))
    chunks = [b"a" * 4000, b"b" * 4000, b"c" * 10]
    result = asyncio.run(ent.async_process_audio_stream(meta, _stream(chunks)))
    assert result.text == "turn the office lights off"
    assert b"".join(heard) == b"".join(chunks)                     # every byte, in order, after the verdict
    assert [n for n, _ in hass.bus.fired] == ["aerys_speaker_detected"]


def _named_source(result_cls, state, heard, text):
    class Source:
        async def async_process_audio_stream(self, metadata, stream):
            async for chunk in stream:
                heard.append(chunk)
            return result_cls(text, state.SUCCESS)
    return Source()


@pytest.mark.parametrize("recognize", ["another", "none", "timeout", "error"])
@pytest.mark.parametrize("said, kept", [
    ("turn the office lights off", False),                 # no name: dropped
    ("Aerys, what's the weather like?", True),             # her real name: passed on for the gate to judge
    ("hey aerys turn on the fan", True),
    ("Hey, Aeris, what's the weather tomorrow?", True),  # 12/20: how the local whisper actually writes her name
    ("I talked to Harris about it", False),                # the loose catcher's 'Arris' must not count for guests
    ("did Aerith say that?", False),                       # nor 'Aerith'
])
def test_voice_first_keeps_another_voice_only_when_it_says_her_name(monkeypatch, recognize, said, kept):
    """Chris 12/20 (option B): anyone not listed is transcribed, but kept only if it calls her by her real name."""
    async def slow(audio, metadata):
        await asyncio.sleep(5)

    async def boom(audio, metadata):
        raise RuntimeError("recognizer down")

    async def nothing(audio, metadata):
        return None
    fn = {"another": _says("someone_else"), "none": nothing, "timeout": slow, "error": boom}[recognize]
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    heard = []
    hass = _hass(_named_source(SpeechResult, State, heard, said))
    ent = _vf_entity(stt, hass)
    ent._recognize = fn
    result, run = _run_record(ent, _meta(Codec, Channels), [b"x" * 3200, b"y" * 3200])
    kept = kept and recognize == "another"                  # review 12/20: no verdict = dropped, name or not
    assert heard, "another voice is transcribed (option B)"
    assert result.result == State.SUCCESS
    assert (result.text == said) is kept and (result.text == "") is (not kept)
    assert run["text"] == (said if kept else "")             # a dropped sentence leaves nothing in the run record
    assert bool(run.get("guest_named")) is kept


def test_voice_first_drops_another_voice_when_its_transcription_fails(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)

    class Broken:
        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                pass
            raise RuntimeError("whisper down")
    ent = _vf_entity(stt, _hass(Broken()))
    ent._recognize = _says("someone_else")
    result = asyncio.run(ent.async_process_audio_stream(_meta(Codec, Channels), _stream([b"x" * 3200])))
    assert result.text == "" and result.result == State.SUCCESS


def test_voice_first_never_logs_a_dropped_sentence(monkeypatch, caplog):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    secret = "this is a private conversation about the surprise party"
    ent = _vf_entity(stt, _hass(_named_source(SpeechResult, State, [], secret)))
    ent._recognize = _says("someone_else")
    caplog.set_level("DEBUG")
    asyncio.run(ent.async_process_audio_stream(_meta(Codec, Channels), _stream([b"x" * 3200])))
    assert "surprise" not in caplog.text and "private" not in caplog.text
    assert "dropped" in caplog.text


@pytest.mark.parametrize("recognize", ["another", "none", "timeout", "error"])
def test_voice_first_never_passes_an_unnamed_other_voice_on(monkeypatch, recognize):
    async def slow(audio, metadata):
        await asyncio.sleep(5)

    async def boom(audio, metadata):
        raise RuntimeError("recognizer down")

    async def nothing(audio, metadata):
        return None
    fn = {"another": _says("someone_else"), "none": nothing, "timeout": slow, "error": boom}[recognize]
    ent, hass, heard, meta, State = _vf(monkeypatch, fn)
    result = asyncio.run(ent.async_process_audio_stream(meta, _stream([b"x" * 3200, b"y" * 3200])))
    # 12/20 option B: it IS transcribed now ("turn the office lights off", no name), and dropped.
    assert result.text == "" and result.result == State.SUCCESS    # HA: "no text recognized", not a failure


def test_voice_first_with_no_audio_transcribes_nothing(monkeypatch):
    called = []

    async def rec(audio, metadata):
        called.append(audio)
        return {"user_id": "owner", "confidence": 0.9, "all_scores": {}}
    ent, hass, heard, meta, State = _vf(monkeypatch, rec)
    result = asyncio.run(ent.async_process_audio_stream(meta, _stream([])))
    assert called == [] and heard == [] and result.text == ""


def test_without_the_option_the_wrapper_streams_as_before(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    heard = []
    hass = _hass(_counting_source(SpeechResult, State, heard))
    ent = _entity(stt, hass)
    ent._recognize = _says("someone_else")
    result = asyncio.run(ent.async_process_audio_stream(_meta(Codec, Channels), _stream([b"a" * 100])))
    assert heard == [b"a" * 100] and result.text == "turn the office lights off"


def _run_record(ent, meta, chunks):
    """Run the wrapper in its own task, as HA does, and hand back that run's #298 record."""
    async def go():
        result = await ent.async_process_audio_stream(meta, _stream(chunks))
        return result, ent._turn_var().get()
    return asyncio.run(go())


def test_voice_first_keeps_the_run_record_on_both_paths(monkeypatch):
    ent, hass, heard, meta, State = _vf(monkeypatch, _says("owner"))
    result, run = _run_record(ent, meta, [b"a" * 3200])
    assert run["text"] == "turn the office lights off" and run["verdict"]["user_id"] == "owner" and run["done_at"]
    ent2, hass2, heard2, meta2, _ = _vf(monkeypatch, _says("someone_else"))
    result2, run2 = _run_record(ent2, meta2, [b"a" * 3200])
    assert run2["text"] == "" and run2["verdict"]["user_id"] == "someone_else" and run2["done_at"]


def test_voice_first_with_its_source_missing_is_no_text_not_an_error_light(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    hass = _hass(None)
    hass.sources = {}                                    # the whisper door is unavailable
    ent = _vf_entity(stt, hass)
    result = asyncio.run(ent.async_process_audio_stream(_meta(Codec, Channels), _stream([b"a"])))
    assert result.text == "" and result.result == State.SUCCESS


def test_voice_first_takes_a_list_of_voices(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    heard = []
    hass = _hass(_counting_source(SpeechResult, State, heard))
    ent = _vf_entity(stt, hass, voice="owner, second")
    for who, passes in (("Second", True), ("owner", True), ("someone_else", False)):
        heard.clear()
        ent._recognize = _says(who)
        r = asyncio.run(ent.async_process_audio_stream(_meta(Codec, Channels), _stream([b"a" * 100])))
        assert (r.text != "") is passes          # 12/20: others are transcribed too, but no name = no text


# ---- 12/20 latency: on the voice-first wrapper the voice match and the transcription run side by side -------------
import logging  # noqa: E402

import aiohttp  # noqa: E402

TIMING = r"voice first: clip=\d+\.\ds recognize=\d+ms stt=\d+ms"


def _timing_lines(caplog):
    import re
    return [r for r in caplog.records if re.search(TIMING, r.getMessage())]


def test_voice_first_scores_and_transcribes_at_the_same_time(monkeypatch):
    """Each side waits until the other has started: done one after the other, the match times out and the listed
    voice's sentence is lost; done together, both finish and his words pass."""
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)

    async def go():
        scoring, transcribing = asyncio.Event(), asyncio.Event()

        async def recognize(audio, metadata):
            scoring.set()
            await transcribing.wait()
            return {"user_id": "owner", "confidence": 0.9, "all_scores": {}}

        class Source:
            async def async_process_audio_stream(self, metadata, stream):
                async for _ in stream:
                    pass
                transcribing.set()
                await scoring.wait()
                return SpeechResult("turn the office lights off", State.SUCCESS)

        ent = _vf_entity(stt, _hass(Source()))
        ent._recognize = recognize
        return await asyncio.wait_for(ent.async_process_audio_stream(_meta(Codec, Channels), _stream([b"a" * 3200])), 5)

    assert asyncio.run(go()).text == "turn the office lights off"


def _quiet(result_cls, state, text):
    class Source:
        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                pass
            return result_cls(text, state.SUCCESS)
    return Source()


@pytest.mark.parametrize("case", ["listed", "other_no_name", "other_named", "timeout", "error", "stt_fails", "empty"])
def test_voice_first_logs_one_timing_line_per_turn_and_never_the_words(monkeypatch, caplog, case):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    secret = "Aerys the surprise party is on friday" if case == "other_named" else "the surprise party is on friday"

    async def slow(audio, metadata):
        await asyncio.sleep(5)

    async def boom(audio, metadata):
        raise RuntimeError("recognizer down")

    class Broken:
        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                pass
            raise RuntimeError("whisper down")
    source = Broken() if case == "stt_fails" else _quiet(SpeechResult, State, secret)
    ent = _vf_entity(stt, _hass(source))
    ent._recognize = {"listed": _says("owner"), "timeout": slow, "error": boom}.get(case, _says("someone_else"))
    chunks = [] if case == "empty" else [b"x" * 16000, b"y" * 16000]        # 1.0 s of 16 kHz PCM16
    caplog.set_level(logging.DEBUG)
    asyncio.run(ent.async_process_audio_stream(_meta(Codec, Channels), _stream(chunks)))
    lines = _timing_lines(caplog)
    assert len(lines) == 1 and lines[0].levelno == logging.INFO
    assert ("clip=0.0s" if case == "empty" else "clip=1.0s") in lines[0].getMessage()
    assert "surprise" not in caplog.text and "friday" not in caplog.text


@pytest.mark.parametrize("recognize", ["timeout", "error"])
def test_a_failed_match_drops_the_sentence_loudly_with_its_length_only(monkeypatch, caplog, recognize):
    """The recognizer failing may lose HIS sentence (the brain skips an unscored ambient clip, name or not), so the
    drop is a warning in Home Assistant's log, never a quiet line. Still dropped: the guest rules are unchanged."""
    async def slow(audio, metadata):
        await asyncio.sleep(5)

    async def boom(audio, metadata):
        raise RuntimeError("recognizer down")
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    said = "Aerys, what's on my calendar tomorrow"
    ent = _vf_entity(stt, _hass(_quiet(SpeechResult, State, said)))
    ent._recognize = {"timeout": slow, "error": boom}[recognize]
    caplog.set_level(logging.DEBUG)
    result, run = _run_record(ent, _meta(Codec, Channels), [b"x" * 3200])
    assert result.text == "" and result.result == State.SUCCESS and run["text"] == "" and not run.get("guest_named")
    drops = [r for r in caplog.records if "dropped" in r.getMessage()]
    assert len(drops) == 1 and drops[0].levelno == logging.WARNING
    assert f"a {len(said)}-char sentence was dropped" in drops[0].getMessage()
    assert "calendar" not in caplog.text


def test_voice_first_a_listed_voice_whose_transcription_fails_still_fails(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)

    class Broken:
        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                pass
            raise RuntimeError("whisper down")
    ent = _vf_entity(stt, _hass(Broken()))
    ent._recognize = _says("owner")
    with pytest.raises(RuntimeError, match="whisper down"):
        asyncio.run(ent.async_process_audio_stream(_meta(Codec, Channels), _stream([b"x" * 3200])))


def test_voice_first_a_cancelled_turn_leaves_no_match_running(monkeypatch):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    ended = []

    async def go():
        started = asyncio.Event()

        async def recognize(audio, metadata):
            try:
                started.set()
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                ended.append("cancelled")
                raise

        class Hangs:
            async def async_process_audio_stream(self, metadata, stream):
                async for _ in stream:
                    pass
                await asyncio.sleep(30)

        ent = _vf_entity(stt, _hass(Hangs()))
        ent._timeout = 60
        ent._recognize = recognize
        turn = asyncio.ensure_future(ent.async_process_audio_stream(_meta(Codec, Channels), _stream([b"x" * 3200])))
        await started.wait()
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        return others

    assert asyncio.run(go()) == [] and ended == ["cancelled"]


# ---- 12/20: a connection the recognizer had closed is sent once more; its answers and timeouts are final ----------
class _Resp:
    def __init__(self, status, data=None):
        self.status, self._data = status, data or {}

    def raise_for_status(self):
        if self.status >= 400:
            raise aiohttp.ClientResponseError(
                types.SimpleNamespace(real_url="http://rec:8099/recognize"), (), status=self.status,
                message="Bad Request")

    async def json(self):
        return self._data


class _Post:
    def __init__(self, outcome):
        self._outcome = outcome

    async def __aenter__(self):
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        if callable(self._outcome):
            return await self._outcome()
        return self._outcome

    async def __aexit__(self, *exc):
        return False


class _Session:
    def __init__(self, *outcomes):
        self._outcomes, self.calls = list(outcomes), 0

    def post(self, url, json=None, timeout=None):
        self.calls += 1
        return _Post(self._outcomes.pop(0))


OWNER_SCORED = _Resp(200, {"user_id": "owner", "confidence": 0.9, "all_scores": {"owner": 0.9}})


async def _hangs():
    await asyncio.sleep(5)


@pytest.mark.parametrize("outcomes, calls, kept", [
    ((aiohttp.ServerDisconnectedError(), OWNER_SCORED), 2, True),       # a closed pooled connection: sent once more
    ((BrokenPipeError(32, "Broken pipe"), OWNER_SCORED), 2, True),
    ((aiohttp.ServerDisconnectedError(), aiohttp.ServerDisconnectedError()), 2, False),   # once more, not forever
    ((_Resp(400), OWNER_SCORED), 1, False),                               # its answer (too short) is final
    ((_hangs, OWNER_SCORED), 1, False),                                   # a timeout is not resent
    ((OWNER_SCORED,), 1, True),
    # review 12/20: a refused connection is a recognizer that is down, not a stale pooled one: not sent again
    ((aiohttp.ClientConnectorError(types.SimpleNamespace(host="rec", port=8099, ssl=False),
                                   ConnectionRefusedError(111, "Connection refused")), OWNER_SCORED), 1, False),
])
def test_the_recognizer_is_asked_once_more_only_when_its_connection_had_closed(monkeypatch, outcomes, calls, kept):
    stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
    session = _Session(*outcomes)
    monkeypatch.setattr(stt, "async_get_clientsession", lambda hass: session)
    ent = _vf_entity(stt, _hass(_quiet(SpeechResult, State, "turn the office lights off")))
    result = asyncio.run(ent.async_process_audio_stream(_meta(Codec, Channels), _stream([b"x" * 3200])))
    assert session.calls == calls
    assert (result.text == "turn the office lights off") is kept and (result.text == "") is (not kept)


def test_the_wake_word_wrapper_also_resends_on_a_closed_connection(monkeypatch):
    stt, c, hass, meta = _both(monkeypatch, lambda R, S: _source(R, S))
    session = _Session(aiohttp.ServerDisconnectedError(), OWNER_SCORED)
    monkeypatch.setattr(stt, "async_get_clientsession", lambda h: session)
    ent = _entity(stt, hass)
    asyncio.run(ent.async_process_audio_stream(meta, _stream([b"x" * 3200])))
    assert session.calls == 2 and [n for n, _ in hass.bus.fired] == ["aerys_speaker_detected"]


def test_a_clip_too_short_to_score_is_a_quiet_drop_but_a_failure_warns(monkeypatch, caplog):
    """Review 12/20: with no wake word every cough gets the recognizer's 400; that is never his sentence, so it is
    logged at INFO, while a real failure (his sentence may be lost) stays a WARNING. Lengths only either way."""
    import logging

    for outcome, level in ((_Resp(400), logging.INFO), (_Resp(500), logging.WARNING)):
        stt, (Codec, Channels, State, SpeechResult) = _load(monkeypatch)
        monkeypatch.setattr(stt, "async_get_clientsession", lambda hass, s=_Session(outcome): s)
        ent = _vf_entity(stt, _hass(_quiet(SpeechResult, State, "turn the office lights off")))
        caplog.clear()
        with caplog.at_level(logging.INFO):
            result = asyncio.run(ent.async_process_audio_stream(_meta(Codec, Channels), _stream([b"x" * 3200])))
        assert result.text == ""
        drops = [r for r in caplog.records if "sentence was dropped" in r.getMessage()]
        assert len(drops) == 1 and drops[0].levelno == level
        assert max(r.levelno for r in caplog.records) == level
        assert all("office lights" not in r.getMessage() for r in caplog.records)
