"""The Aerys conversation agent — a pure forwarder to the aerys-v2 Brain.

It carries ``user_input.device_id`` (the originating satellite, populated by the
Assist pipeline) into the ``/ask`` body so the Brain can route the spoken
follow-up back to the SAME device. No LLM work happens here.
"""

from __future__ import annotations

from typing import Literal

import time

import aiohttp

from homeassistant.components import conversation
from homeassistant.components.conversation import (
    ConversationEntity,
    ConversationEntityFeature,
    ConversationInput,
    ConversationResult,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from . import CONF_API_TOKEN, CONF_BASE_URL

# Speaker ID (2026-09-20): the aerys_speaker_stt wrapper leaves its verdict in
# hass.data; a fresh one rides the /ask body as `speaker` so the Brain can key the
# turn to the person who spoke. Absent/stale = untagged (the Brain treats that as
# the owner, exactly as before speaker ID existed).
SPEAKER_DOMAIN = "aerys_speaker_stt"
# #298 (12/05): the verdict of THIS turn, keyed by the chat session (conversation_id) the voice pipeline runs in.
SPEAKER_BY_TURN_KEY = "by_turn"
SPEAKER_TTL_S = 60.0

# One shared voice thread for the beta pipeline (owner decision: voice rides the
# owner thread) — matches the thread_id the OpenAI shim used, so history is
# continuous across the pipeline swap.
THREAD_ID = "voice:beta"
DISPLAY_NAME = "Chris (Voice)"
REQUEST_TIMEOUT_S = 15


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the Aerys conversation agent from a config entry."""
    async_add_entities([AerysConversationAgent(config_entry)])


class AerysConversationAgent(ConversationEntity, conversation.AbstractConversationAgent):
    """Forwards HA Assist turns to aerys-v2's /ask, carrying the device_id."""

    _attr_has_entity_name = True
    _attr_name = "Aerys"
    # CONTROL: the Brain runs its OWN gated home-control path (HA_CANARY_ENTITIES),
    # so this agent is allowed to affect device state on the owner's behalf.
    _attr_supported_features = ConversationEntityFeature.CONTROL

    def __init__(self, entry: ConfigEntry) -> None:
        self.entry = entry
        # base_url + api_token come from the config entry — never hardcoded here.
        self._base_url = entry.data[CONF_BASE_URL].rstrip("/")
        self._api_token = entry.data[CONF_API_TOKEN]
        self._attr_unique_id = entry.entry_id

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        return MATCH_ALL

    def _turn_speaker(self, conversation_id: str | None) -> dict | None:
        """This turn's own speaker verdict (#298, 12/05), taken once. Another satellite's turn can never reach it:
        verdicts are keyed by the conversation_id of the voice pipeline that heard them. None = untagged."""
        if not conversation_id:
            return None
        by_turn = (self.hass.data.get(SPEAKER_DOMAIN) or {}).get(SPEAKER_BY_TURN_KEY) or {}
        mine = by_turn.pop(conversation_id, None)
        if not mine or time.monotonic() - float(mine.get("at", 0)) > SPEAKER_TTL_S:
            return None
        return {"id": mine.get("user_id"), "confidence": mine.get("confidence"), "scores": mine.get("all_scores") or None}

    async def _async_handle_message(
        self, user_input: ConversationInput, chat_log
    ) -> ConversationResult:
        session = async_get_clientsession(self.hass)
        intent_response = intent.IntentResponse(language=user_input.language)
        # Keep listening (11/11): the Brain says when to leave the mic open (the owner's
        # input_boolean.aerys_keep_listening is on and her reply asks him something). An
        # empty reply (a bare "never mind" right after she opened the mic) stays silent.
        keep_listening = False
        try:
            resp = await session.post(
                f"{self._base_url}/ask",
                json={
                    "text": user_input.text,
                    # Explicit voice signal: this component IS the voice pipeline, so the
                    # Brain person-keys the turn onto the owner's thread (cross-surface
                    # continuity) and arms ack-then-act / emotion tags. Without it the
                    # Brain fell back to the standalone THREAD_ID (the "2nd person_id"
                    # bug, 2026-07-05). thread_id is now ignored by the Brain when voice.
                    "voice": True,
                    "thread_id": THREAD_ID,
                    "display_name": DISPLAY_NAME,
                    # The load-bearing field: which satellite started this turn.
                    "device_id": user_input.device_id,
                    "speaker": self._turn_speaker(user_input.conversation_id),
                },
                headers={"Authorization": f"Bearer {self._api_token}"},
                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S),
            )
            resp.raise_for_status()
            data = await resp.json()
            reply = data.get("reply") or ""
            if reply:
                intent_response.async_set_speech(reply)
            keep_listening = data.get("keep_listening") is True
        except Exception as err:  # never crash the pipeline — speak the failure
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                f"Aerys is unreachable: {err}",
            )
        return ConversationResult(
            response=intent_response,
            conversation_id=user_input.conversation_id,
            continue_conversation=keep_listening,
        )
