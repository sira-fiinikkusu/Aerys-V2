"""The Aerys conversation agent — a pure forwarder to the aerys-v2 Brain.

It carries ``user_input.device_id`` (the originating satellite, populated by the
Assist pipeline) into the ``/ask`` body so the Brain can route the spoken
follow-up back to the SAME device. No LLM work happens here.
"""

from __future__ import annotations

from typing import Literal

import logging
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

_LOGGER = logging.getLogger(__name__)

# Speaker ID (2026-09-20): the aerys_speaker_stt wrapper leaves its verdict in
# hass.data; a fresh one rides the /ask body as `speaker` so the Brain can key the
# turn to the person who spoke. Absent/stale = untagged (the Brain treats that as
# the owner, exactly as before speaker ID existed).
SPEAKER_DOMAIN = "aerys_speaker_stt"
# #298 (12/05): the verdict of THIS voice run, keyed by a token the wrapper makes fresh for each run and sets on a
# ContextVar (hass.data[SPEAKER_DOMAIN][SPEAKER_TURN_VAR_KEY]) inside the run; this agent runs in the same task and
# reads the same token. No token = not a voice run the wrapper heard = untagged.
SPEAKER_BY_TURN_KEY = "by_turn"
SPEAKER_TURN_VAR_KEY = "turn_var"
SPEAKER_TTL_S = 60.0
# The tripwire: voice runs that reach this agent WITHOUT a token while the wrapper is publishing verdicts mean the
# token no longer travels (Home Assistant changed how it runs the pipeline). Each such turn would quietly be the
# owner's by default, so after this many in a row it says so where Chris and Kael will see it, once per start.
SPEAKER_FRESH_S = 15.0
SPEAKER_MISSES_TO_REPORT = 2
EVENT_UNTIED = "aerys_speaker_untied"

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

    def _turn_speaker(self) -> dict | None:
        """This voice run's own speaker verdict (#298, 12/05), taken once. Another run (another satellite, an earlier
        turn, a typed question) can never reach it: verdicts are filed under a token only this run can see.
        None = untagged."""
        d = self.hass.data.get(SPEAKER_DOMAIN)
        if not d:
            return None                     # the speaker wrapper is not installed: untagged, as before it existed
        var = d.get(SPEAKER_TURN_VAR_KEY)
        token = var.get() if var is not None else None
        by_turn = d.get(SPEAKER_BY_TURN_KEY) or {}
        if not token:
            self._missed_token(d, by_turn)
            return None
        d["token_misses"] = 0
        mine = by_turn.pop(token, None)
        if not mine or time.monotonic() - float(mine.get("at", 0)) > SPEAKER_TTL_S:
            return None
        return {"id": mine.get("user_id"), "confidence": mine.get("confidence"), "scores": mine.get("all_scores") or None}

    def _missed_token(self, d: dict, by_turn: dict) -> None:
        now = time.monotonic()
        if not any(now - float(v.get("at", 0)) <= SPEAKER_FRESH_S for v in by_turn.values()):
            return                          # nothing heard just now: a typed question, or no voice traffic
        d["token_misses"] = d.get("token_misses", 0) + 1
        if d["token_misses"] < SPEAKER_MISSES_TO_REPORT or d.get("untied_reported"):
            return
        d["untied_reported"] = True
        _LOGGER.error("speaker: voice turns are reaching Aerys without their speaker match; every voice turn is "
                      "untagged until this is fixed")
        self.hass.bus.async_fire(EVENT_UNTIED, {"misses": d["token_misses"]})
        self.hass.async_create_task(self.hass.services.async_call(
            "persistent_notification", "create",
            {"title": "Aerys speaker ID",
             "message": "Aerys can't match voices to their turns any more (Home Assistant changed how it runs voice "
                        "turns). Every voice turn is being treated as Chris's by default. Tell Kael.",
             "notification_id": "aerys_speaker_untied"}))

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
                    "speaker": self._turn_speaker(),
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
