"""The wrapping STT entity (see package docstring)."""
from __future__ import annotations

import asyncio
import base64
import logging
import time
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
    CONF_RECOGNIZER_URL, CONF_SOURCE_STT, CONF_TIMEOUT, DEFAULT_TIMEOUT, DOMAIN, LAST_KEY,
)

_LOGGER = logging.getLogger(__name__)
EVENT_SPEAKER = "aerys_speaker_detected"


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddEntitiesCallback) -> None:
    async_add_entities([AerysSpeakerSttEntity(hass, entry)])


class AerysSpeakerSttEntity(SpeechToTextEntity):
    _attr_should_poll = False
    _attr_has_entity_name = False

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self._source_id: str = entry.data[CONF_SOURCE_STT]
        self._url: str = entry.data[CONF_RECOGNIZER_URL].rstrip("/")
        self._timeout: float = float(entry.data.get(CONF_TIMEOUT, DEFAULT_TIMEOUT))
        self._attr_unique_id = entry.entry_id
        self._attr_name = f"Aerys speaker ({self._source_id.split('.', 1)[-1]})"
        # #298 (Codex 12/05): the verdict slot is one per house, and the conversation agent that reads it cannot
        # tell which turn wrote it. So while two turns overlap (two satellites at once), neither publishes: both
        # stay untagged (the existing default) rather than one borrowing the other's speaker. The count lives
        # beside the slot in hass.data (one per house, whatever number of wrapper entities: Codex r3).

    def _shared(self) -> dict:
        d = self.hass.data.setdefault(DOMAIN, {})
        d.setdefault("active_turns", 0)
        d.setdefault("overlap", False)
        return d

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
        source = self._source()
        if source is None:
            _LOGGER.error("source STT entity %s is missing", self._source_id)
            return SpeechResult(None, SpeechResultState.ERROR)

        # #298 (Codex 12/05): a verdict belongs to ITS turn. Clear the last one now, so a turn whose recognition
        # fails can never pick up the previous speaker's verdict (it stays untagged, as before).
        shared = self._shared()
        shared.pop(LAST_KEY, None)
        shared["active_turns"] += 1
        if shared["active_turns"] > 1:
            shared["overlap"] = True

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
                if verdict and self._shared()["overlap"]:
                    self.hass.data.setdefault(DOMAIN, {}).pop(LAST_KEY, None)
                    _LOGGER.warning("speaker: another turn overlapped this one; both stay untagged")
                elif verdict:
                    self.hass.data.setdefault(DOMAIN, {})[LAST_KEY] = {**verdict, "at": time.monotonic(),
                                                                       "entity_id": self.entity_id}
                    self.hass.bus.async_fire(EVENT_SPEAKER, {**verdict, "entity_id": self.entity_id})
                    _LOGGER.info("speaker: %s (%.2f) %s", verdict["user_id"], verdict["confidence"],
                                 verdict.get("all_scores"))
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
            shared = self._shared()
            shared["active_turns"] -= 1
            if shared["active_turns"] == 0:
                shared["overlap"] = False

    async def _recognize(self, audio: bytes, metadata: SpeechMetadata) -> dict | None:
        # PCM16 mono is what the satellites send; anything else is passed through untagged.
        if metadata.codec != AudioCodecs.PCM or metadata.channel != AudioChannels.CHANNEL_MONO:
            _LOGGER.warning("speaker: %s/%s audio is not scored; turn untagged", metadata.codec, metadata.channel)
            return None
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
