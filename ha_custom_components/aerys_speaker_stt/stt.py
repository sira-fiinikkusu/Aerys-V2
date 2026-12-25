"""The wrapping STT entity (see package docstring)."""
from __future__ import annotations

import asyncio
import re
import base64
import contextvars
import logging
import time
import uuid
from collections.abc import AsyncIterable

import aiohttp

from homeassistant.components.stt import (
    AudioBitRates, AudioChannels, AudioCodecs, AudioFormats, AudioSampleRates,
    SpeechMetadata, SpeechResult, SpeechResultState, SpeechToTextEntity,
    async_get_speech_to_text_entity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, callback
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import async_track_state_change_event

from .const import (
    TURN_VAR_KEY, CONF_RECOGNIZER_URL, CONF_SOURCE_STT, CONF_TIMEOUT, CONF_VOICE_FIRST, DEFAULT_TIMEOUT, DOMAIN,
)
from .level import clip_level

_LOGGER = logging.getLogger(__name__)
EVENT_SPEAKER = "aerys_speaker_detected"


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddEntitiesCallback) -> None:
    async_add_entities([AerysSpeakerSttEntity(hass, entry)])



#: Chris 12/20: a voice he did not list reaches her only by calling her by name. Her REAL name only, as a whole word
#: (the brain's name catcher is looser on purpose, for his own voice: "Aris"/"Arris" would catch a guest named Harris).
#: 12/20 office test: the local whisper writes her "Aeris" (3 of 3 of his sentences), so that spelling counts too.
GUEST_NAME = re.compile(r"(?<![A-Za-z])ae(?:rys|ris)(?![A-Za-z])", re.IGNORECASE)
#: A connection the recognizer had closed (a pooled one left idle): worth one immediate resend (12/20).
STALE_CONNECTION = (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError, ConnectionError)

class AerysSpeakerSttEntity(SpeechToTextEntity):
    _attr_should_poll = False
    _attr_has_entity_name = False

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self._source_id: str = entry.data[CONF_SOURCE_STT]
        self._url: str = entry.data[CONF_RECOGNIZER_URL].rstrip("/")
        self._timeout: float = float(entry.data.get(CONF_TIMEOUT, DEFAULT_TIMEOUT))
        options = getattr(entry, "options", None) or {}
        # one enrolled voice, or several separated by commas (12/19: the household voices he approved for this room)
        self._voice_first: frozenset[str] = frozenset(
            v.strip().lower() for v in str(options.get(CONF_VOICE_FIRST) or "").split(",") if v.strip())
        self._attr_unique_id = entry.entry_id
        self._attr_name = f"Aerys speaker ({self._source_id.split('.', 1)[-1]})"

    def _turn_var(self) -> contextvars.ContextVar:
        """The carrier of this voice run's record (#298, owner 12/05 20:24: "do it right before we add more
        speakers"). Home Assistant awaits the STT step and then the conversation agent inline, in the one task that
        runs the voice pipeline (assist_pipeline/default_pipeline.py: speech_to_text, then recognize_intent, then
        conversation.async_converse with the transcript unchanged), so the record set here is what aerys_conversation
        reads for the same run. Kept in hass.data so the conversation agent needs no import from this package."""
        return self.hass.data.setdefault(DOMAIN, {}).setdefault(
            TURN_VAR_KEY, contextvars.ContextVar("aerys_speaker_run", default=None))

    # ---- mirror the source entity's capabilities -------------------------------
    def _source(self):
        return async_get_speech_to_text_entity(self.hass, self._source_id)

    @property
    def supported_languages(self) -> list[str]:
        s = self._source(); return list(s.supported_languages) if s else []

    @property
    def supported_formats(self) -> list[AudioFormats]:
        s = self._source(); return list(s.supported_formats) if s else []

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        s = self._source(); return list(s.supported_codecs) if s else []

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        s = self._source(); return list(s.supported_bit_rates) if s else []

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        s = self._source(); return list(s.supported_sample_rates) if s else []

    @property
    def supported_channels(self) -> list[AudioChannels]:
        s = self._source(); return list(s.supported_channels) if s else []

    @callback
    def _source_changed(self, event: Event[EventStateChangedData] | None = None) -> None:
        state = self.hass.states.get(self._source_id)
        self._attr_available = state is not None and state.state != STATE_UNAVAILABLE
        self.async_write_ha_state()

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self.async_on_remove(async_track_state_change_event(self.hass, [self._source_id], self._source_changed))
        self._source_changed()

    # ---- the turn ---------------------------------------------------------------
    async def async_process_audio_stream(self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]) -> SpeechResult:
        # #298: this run's own record, set FIRST (before any early return), so the conversation that follows reads
        # this run or nothing. aerys_conversation takes it once, only for the exact words this run heard, and only
        # within RUN_WINDOW_S of the transcript: an earlier run, used or abandoned, can never reach a later turn.
        run = {"id": uuid.uuid4().hex, "text": None, "done_at": None, "verdict": None, "used": False,
               "entity_id": self.entity_id, "level": None}
        self._turn_var().set(run)

        source = self._source()
        if source is None:
            _LOGGER.error("source STT entity %s is missing", self._source_id)
            if self._voice_first:
                # With no wake word every sentence in the room lands here: "no text", not an error light each time.
                run["text"], run["done_at"] = "", time.monotonic()
                return SpeechResult("", SpeechResultState.SUCCESS)
            return SpeechResult(None, SpeechResultState.ERROR)
        if self._voice_first:
            return await self._voice_first_turn(metadata, stream, source, run)

        buffer = bytearray()
        recognize: asyncio.Task | None = None
        returned = False                     # once the wrapper has answered, nothing starts a recognition
        loop = asyncio.get_running_loop()

        async def tee() -> AsyncIterable[bytes]:
            nonlocal recognize
            async for chunk in stream:
                buffer.extend(chunk)
                yield chunk
            # Stream over: the clip is complete, start recognition NOW so it runs while
            # the cloud recognizer is still finishing its transcript.
            if buffer and recognize is None and not returned:
                recognize = loop.create_task(self._recognize(bytes(buffer), metadata))
                self._measure(bytes(buffer), metadata, run)

        try:
            result = await source.async_process_audio_stream(metadata, tee())

            # #298 (12/05): the source can return its transcript WITHOUT reading the stream to its end, and then the
            # lines after the loop above never run: no recognition, an untagged turn, his by default. A household
            # member's weather ask was answered with his calendar that way. Whatever audio is here is the speaker's;
            # the recognizer's own gates (minimum length, match floor, margin) decide, as for a full clip.
            if recognize is None and buffer:
                _LOGGER.info("speaker: source returned before the stream ended; recognizing the %d bytes heard",
                             len(buffer))
                recognize = loop.create_task(self._recognize(bytes(buffer), metadata))
                self._measure(bytes(buffer), metadata, run)
            elif recognize is None:
                _LOGGER.warning("speaker: no audio reached the wrapper; turn untagged")

            if recognize is not None:
                try:
                    verdict = await asyncio.wait_for(recognize, timeout=self._timeout)
                except asyncio.TimeoutError:
                    _LOGGER.warning("speaker recognizer timed out (%.1fs); turn untagged", self._timeout)
                    verdict = None
                except Exception:  # noqa: BLE001 — identity is fail-open, speech is not
                    _LOGGER.warning("speaker recognizer failed; turn untagged", exc_info=True)
                    verdict = None
                if verdict:
                    run["verdict"] = verdict
                    self.hass.bus.async_fire(EVENT_SPEAKER, {**verdict, "entity_id": self.entity_id})
                    _LOGGER.info("speaker: %s (%.2f) %s", verdict["user_id"], verdict["confidence"],
                                 verdict.get("all_scores"))
            run["text"] = getattr(result, "text", None)
            run["done_at"] = time.monotonic()
            return result
        finally:
            # A recognition never outlives its turn (Codex 12/05): cancelled with it, and none starts later.
            returned = True
            if recognize is not None:
                if not recognize.done():
                    recognize.cancel()
                try:
                    await recognize          # its cleanup has finished, and a failure is retrieved (Codex r3)
                except BaseException:        # noqa: BLE001 - cancelled, or failed: either way it has ended
                    pass

    async def _voice_first_turn(self, metadata: SpeechMetadata, stream: AsyncIterable[bytes], source, run: dict) -> SpeechResult:
        """#330 (12/18, the peer's order, Chris "i like your planned direction"): with no wake word, the room's every
        sentence reaches this wrapper. A listed voice is passed on whole.
        12/20 (Chris, option B): anyone else (another voice, or no verdict) is transcribed too, but the text is kept
        only if it says her real name; otherwise it is dropped right here, before Home Assistant sees it, and only its
        length is logged. The brain's gate then judges a named guest sentence like any other. No audio, or a failed
        transcription of another voice, means no transcript (Home Assistant reports no text recognized).
        12/20 (latency): since option B every clip is transcribed whatever its verdict, so the voice match and the
        transcription run AT THE SAME TIME on the one buffered clip, and the decision waits for both. The turn costs
        the slower of the two, not their sum. What is kept, dropped or logged is decided exactly as before."""
        buffer = bytearray()
        async for chunk in stream:
            buffer.extend(chunk)
        clip_s = len(buffer) / (2.0 * max(int(getattr(metadata, "sample_rate", 0) or 16000), 1))   # PCM16 mono
        timing = {"recognize": 0.0, "stt": 0.0}
        if not buffer:
            run["text"], run["done_at"] = "", time.monotonic()
            self._log_voice_first_timing(clip_s, timing)
            return SpeechResult("", SpeechResultState.SUCCESS)

        self._measure(bytes(buffer), metadata, run)

        async def replay() -> AsyncIterable[bytes]:
            step = 3200                                       # 100 ms of 16 kHz PCM16 per chunk, as a satellite sends
            for i in range(0, len(buffer), step):
                yield bytes(buffer[i:i + step])

        started = time.monotonic()

        async def recognize() -> dict | None:
            try:
                return await asyncio.wait_for(self._recognize(bytes(buffer), metadata), timeout=self._timeout)
            finally:
                timing["recognize"] = time.monotonic() - started

        recognition = asyncio.get_running_loop().create_task(recognize())
        verdict, no_verdict_why = None, "none"
        result, transcribe_error = None, None
        try:
            try:
                result = await source.async_process_audio_stream(metadata, replay())
            except Exception as exc:  # noqa: BLE001 -- judged below, once the voice is known
                transcribe_error = exc
            finally:
                timing["stt"] = time.monotonic() - started
            try:
                verdict = await recognition
            except asyncio.TimeoutError:
                no_verdict_why = "the recognizer timed out"
                _LOGGER.warning("speaker: voice first: the recognizer timed out (%.1fs); no verdict", self._timeout)
            except Exception as exc:  # noqa: BLE001 -- voice first fails closed
                # Review 12/20: a 400 is the recognizer's answer for a clip too short to score (a cough, "mm"):
                # common with no wake word, and never his sentence, so it is a quiet drop, not a warning.
                too_short = isinstance(exc, aiohttp.ClientResponseError) and exc.status == 400
                no_verdict_why = "the clip was too short to score" if too_short else "the recognizer failed"
                (_LOGGER.info if too_short else _LOGGER.warning)(
                    "speaker: voice first: the recognizer failed (%s: %s); no verdict", type(exc).__name__, exc)
        finally:
            # A recognition never outlives its turn (Codex 12/05): cancelled with it, and its end awaited.
            if not recognition.done():
                recognition.cancel()
            try:
                await recognition
            except BaseException:  # noqa: BLE001 - cancelled, or failed: either way it has ended
                pass
            self._log_voice_first_timing(clip_s, timing)

        if verdict:
            run["verdict"] = verdict
            self.hass.bus.async_fire(EVENT_SPEAKER, {**verdict, "entity_id": self.entity_id})
        listed = bool(verdict) and str(verdict.get("user_id") or "").strip().lower() in self._voice_first
        if listed:
            _LOGGER.info("speaker: voice first: a listed voice (%.2f); transcribed", verdict["confidence"])
            if transcribe_error is not None:
                raise transcribe_error                        # his own sentence: the failure shows, as before
            run["text"] = getattr(result, "text", None)
            run["done_at"] = time.monotonic()
            return result
        # Chris 12/20 10:26 (option B, "we discard it anyways"): anyone else's sentence is transcribed HERE and kept
        # only if it calls her by her real name. Otherwise the text is dropped inside this wrapper, before Home
        # Assistant (or its pipeline debug history) ever sees it, and nothing logs it: only its length.
        if transcribe_error is not None:  # a guest's turn fails closed
            _LOGGER.warning("speaker: voice first: transcribing another voice failed; dropped")
            run["text"], run["done_at"] = "", time.monotonic()
            return SpeechResult("", SpeechResultState.SUCCESS)
        text = getattr(result, "text", None) or ""
        # Review 12/20: with no verdict the brain can't place the voice and skips it anyway (http_api: an ambient clip
        # with no speaker is skipped, her name or not), so a named sentence with no verdict would only leave its text
        # in Home Assistant's debug history for nothing: dropped here too. 12/20 (latency): a recognizer that failed or
        # timed out drops what may be HIS sentence, so that drop is a warning, never a quiet line (length only).
        if not verdict:
            log = (_LOGGER.warning if no_verdict_why not in ("none", "the clip was too short to score")
                   else _LOGGER.info)
            log("speaker: voice first: no verdict (%s); a %d-char sentence was dropped", no_verdict_why, len(text))
            run["text"], run["done_at"] = "", time.monotonic()
            return SpeechResult("", SpeechResultState.SUCCESS)
        if not GUEST_NAME.search(text):
            _LOGGER.info("speaker: voice first: another voice, no name; transcribed and dropped (%d chars)", len(text))
            run["text"], run["done_at"] = "", time.monotonic()
            return SpeechResult("", SpeechResultState.SUCCESS)
        _LOGGER.info("speaker: voice first: another voice said her name; passed on for the gate to judge")
        run["guest_named"] = True
        run["text"], run["done_at"] = text, time.monotonic()
        return result

    @staticmethod
    def _measure(audio: bytes, metadata: SpeechMetadata, run: dict) -> None:
        """T-44, measure only: how loud this clip arrived, onto the run's record, worked out on a worker thread while
        the clip is transcribed. Nobody waits for it: not ready, or failed, and the turn simply goes without."""
        def work() -> None:
            try:
                run["level"] = clip_level(audio, int(metadata.sample_rate))
            except Exception:  # noqa: BLE001 -- a number for a log line, never a turn
                _LOGGER.debug("speaker: the clip's level couldn't be worked out", exc_info=True)

        if metadata.codec != AudioCodecs.PCM or metadata.channel != AudioChannels.CHANNEL_MONO:
            return
        try:
            asyncio.get_running_loop().run_in_executor(None, work)
        except Exception:  # noqa: BLE001 -- no worker to be had (Home Assistant is stopping)
            _LOGGER.debug("speaker: the clip's level wasn't measured", exc_info=True)

    @staticmethod
    def _log_voice_first_timing(clip_s: float, timing: dict) -> None:
        """One line per voice-first turn (12/20 latency work): lengths and timings only, never words."""
        _LOGGER.info("speaker: voice first: clip=%.1fs recognize=%dms stt=%dms",
                     clip_s, round(timing["recognize"] * 1000), round(timing["stt"] * 1000))

    async def _recognize(self, audio: bytes, metadata: SpeechMetadata) -> dict | None:
        # PCM16 mono is what the satellites send; anything else is passed through untagged.
        if metadata.codec != AudioCodecs.PCM or metadata.channel != AudioChannels.CHANNEL_MONO:
            _LOGGER.warning("speaker: %s/%s audio is not scored; turn untagged", metadata.codec, metadata.channel)
            return None
        # 12/20: 8 of the evening's 22 failed matches were a pooled connection the recognizer had already closed
        # (ServerDisconnectedError, BrokenPipeError). Scoring a clip changes nothing, so it is sent once more, at once,
        # inside the same time budget. An answer it did give (400: the clip is too short) is final, and so is a timeout.
        try:
            return await self._recognize_once(audio, metadata)
        except aiohttp.ClientConnectorError:
            raise                      # review 12/20: refused / DNS / TLS is a recognizer that is down, not a stale one
        except STALE_CONNECTION as exc:
            _LOGGER.info("speaker: the recognizer's connection had closed (%s); sent once more", type(exc).__name__)
        return await self._recognize_once(audio, metadata)

    async def _recognize_once(self, audio: bytes, metadata: SpeechMetadata) -> dict | None:
        session = async_get_clientsession(self.hass)
        body = {"audio": {"audio_data": base64.b64encode(audio).decode(), "sample_rate": int(metadata.sample_rate)}}
        async with session.post(f"{self._url}/recognize", json=body,
                                timeout=aiohttp.ClientTimeout(total=self._timeout + 0.5)) as resp:
            if resp.status == 409:  # nobody enrolled yet — untagged, by design
                return None
            resp.raise_for_status()
            data = await resp.json()
        return {"user_id": str(data.get("user_id") or "unknown"), "confidence": float(data.get("confidence") or 0.0),
                "all_scores": data.get("all_scores") or {}}
