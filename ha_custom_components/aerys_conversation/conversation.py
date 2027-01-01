"""The Aerys conversation agent — a pure forwarder to the aerys-v2 Brain.

It carries ``user_input.device_id`` (the originating satellite, populated by the
Assist pipeline) into the ``/ask`` body so the Brain can route the spoken
follow-up back to the SAME device. No LLM work happens here.
"""

from __future__ import annotations

from typing import Literal

import asyncio
import json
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
from .stream import StreamedReply

_LOGGER = logging.getLogger(__name__)

# Speaker ID (2026-09-20): the aerys_speaker_stt wrapper leaves its verdict in
# hass.data; a fresh one rides the /ask body as `speaker` so the Brain can key the
# turn to the person who spoke. Absent/stale = untagged (the Brain treats that as
# the owner, exactly as before speaker ID existed).
SPEAKER_DOMAIN = "aerys_speaker_stt"
# #298 (12/05): the speaker of THIS voice run. The wrapper sets a fresh run record on a ContextVar
# (hass.data[SPEAKER_DOMAIN][SPEAKER_TURN_VAR_KEY]) at the start of every run; Home Assistant awaits STT and then this
# agent inline in the same task, handing over the transcript unchanged. The record is taken once, only for the exact
# words that run heard, within SPEAKER_RUN_WINDOW_S of the transcript. Anything else = untagged.
SPEAKER_TURN_VAR_KEY = "turn_var"
SPEAKER_RUN_WINDOW_S = 30.0
# A voice turn from a speaker (it carries a device_id; a typed question does not) that arrives without its run means
# that speaker's voice assistant doesn't run the Aerys speaker step, or Home Assistant changed how it runs voice
# turns. Either way nobody on it can be told apart, so it is said where he will see it: once per speaker
# per Home Assistant start. Side-agent note 12/05: a NEW speaker set up with plain cloud speech-to-text must announce
# itself, not hide.
EVENT_UNMATCHED = "aerys_speaker_unmatched"
WARNED_KEY = "unmatched_devices"

# One shared voice thread for the beta pipeline (owner decision: voice rides the
# owner thread) — matches the thread_id the OpenAI shim used, so history is
# continuous across the pipeline swap.
THREAD_ID = "voice:beta"
DISPLAY_NAME = "Chris (Voice)"
REQUEST_TIMEOUT_S = 15
# #147 (Chris 12/13: "voice streaming is approved"): the streaming agent's waits. No total: her reply lasts as long
# as she talks. The Brain sends its first line within its own hand-off window (a short line at 9 s at the latest);
# after that a gap this long between lines means the stream is dead.
STREAM_CONNECT_S = 5
STREAM_GAP_S = 20       # also the wait for her first line: the Brain answers only once it has one
# #330 (Chris 12/18): a satellite's "Listen without wake word" switch (its firmware's ambient_listen). When it is on,
# the turn rides to the Brain as ambient, and the Brain decides at its door whether the words were for her.
AMBIENT_SWITCH_SUFFIX = "_listen_without_wake_word"
AMBIENT_SWITCH_NAME = "Listen without wake word"
# 12/29: a speaker that listens for her name AND without it (the living room Dot) says which of the two began a turn,
# in its "Last wake word" sensor, set as the turn begins. Called by name = asked, whatever the switch says.
LAST_WAKE_SUFFIX = "_last_wake_word"
LAST_WAKE_NAME = "Last wake word"
HER_NAME_WAKES = frozenset({"hey aerys"})
# A capture can still be transcribing when the switch goes off: for this long after it goes off, a turn still counts
# as ambient (Neon 12/18).
AMBIENT_OFF_GRACE_S = 30


def _named(entries, domain: str, name: str, suffix: str) -> list:
    """This device's DOMAIN entities that the firmware itself calls NAME, whatever they were renamed to since. Only where the
    firmware's name isn't on record does the entity's own (SUFFIX) decide."""
    mine = [e for e in entries if e.domain == domain]
    return ([e for e in mine if str(e.unique_id or "").endswith(f"/{domain}/{name}") or (e.original_name or "") == name]
            or [e for e in mine if e.entity_id.endswith(suffix)])


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the Aerys conversation agent from a config entry."""
    # The second agent streams her reply as she writes it (#147). It is a separate choice in a voice assistant's
    # settings, so a speaker changes only when its assistant is pointed at "Aerys (streaming)".
    async_add_entities([AerysConversationAgent(config_entry), AerysStreamingAgent(config_entry)])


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

    def _ambient(self, device_id: str | None) -> bool:
        """#330: True when the satellite that heard this is listening without a wake word, read from its switch now
        (never cached). Fails closed: if the device's entities can't be read, the turn counts as ambient, so the
        Brain's gate judges it rather than answering a sentence that may not have been for her."""
        if not device_id:
            return False
        try:
            from homeassistant.helpers import entity_registry as er

            from homeassistant.util import dt as dt_util

            entries = er.async_entries_for_device(er.async_get(self.hass), device_id)
            woke = [self.hass.states.get(e.entity_id) for e in _named(entries, "sensor", LAST_WAKE_NAME, LAST_WAKE_SUFFIX)]
            # Two that disagree (one left over from before a re-install, say) prove nothing: the turn is judged.
            if woke and all(w is not None and str(w.state).strip().casefold() in HER_NAME_WAKES for w in woke):
                return False
            for entry in _named(entries, "switch", AMBIENT_SWITCH_NAME, AMBIENT_SWITCH_SUFFIX):
                state = self.hass.states.get(entry.entity_id)
                if state is None or state.state != "off":
                    return True
                return (dt_util.utcnow() - state.last_changed).total_seconds() < AMBIENT_OFF_GRACE_S
            return False
        except Exception:  # noqa: BLE001
            _LOGGER.warning("ambient: couldn't read %s's wake-word switch; the turn counts as ambient", device_id)
            return True

    @staticmethod
    def _words(text: str | None) -> str:
        return " ".join((text or "").split()).casefold()

    def _this_run(self, text: str | None) -> dict | None:
        """The voice run these words came from, if it is theirs and nobody took it yet."""
        d = self.hass.data.get(SPEAKER_DOMAIN) or {}
        var = d.get(SPEAKER_TURN_VAR_KEY)
        run = var.get() if var is not None else None
        ok = (isinstance(run, dict) and not run.get("used") and run.get("done_at") is not None
              and time.monotonic() - float(run["done_at"]) <= SPEAKER_RUN_WINDOW_S
              and run.get("text") is not None and self._words(run["text"]) == self._words(text))
        return run if ok else None

    def _mic_level(self, text: str | None) -> dict:
        """T-44, measure only: how loud this run's clip arrived (numbers), for the Brain to log beside its gate's line.
        Read before _turn_speaker takes the run. {} when it wasn't measured: the request is then as it always was."""
        level = (self._this_run(text) or {}).get("level")
        return {"mic_level": level} if level else {}

    def _turn_speaker(self, text: str | None, device_id: str | None) -> dict | None:
        """This voice run's own speaker verdict (#298, 12/05), taken once. None = untagged."""
        run = self._this_run(text)
        if run is None:
            if device_id:
                self._unmatched(device_id)
            return None
        run["used"] = True
        mine = run.get("verdict")
        if not mine:
            return None                     # the run was heard; recognition gave no verdict (fail-open)
        return {"id": mine.get("user_id"), "confidence": mine.get("confidence"), "scores": mine.get("all_scores") or None}

    def _unmatched(self, device_id: str) -> None:
        warned = self.hass.data.setdefault(SPEAKER_DOMAIN, {}).setdefault(WARNED_KEY, set())
        if device_id in warned:
            return
        warned.add(device_id)
        name = device_id
        try:
            from homeassistant.helpers import device_registry as dr
            dev = dr.async_get(self.hass).async_get(device_id)
            name = (dev.name_by_user or dev.name or device_id) if dev else device_id
        except Exception:  # noqa: BLE001 - the name is a nicety; the warning is not
            pass
        _LOGGER.error("speaker: a voice turn from %s reached Aerys without its speaker match; turns from it are "
                      "untagged (Aerys can't tell who is speaking)", name)
        self.hass.bus.async_fire(EVENT_UNMATCHED, {"device_id": device_id, "name": name})
        self.hass.async_create_task(self.hass.services.async_call(
            "persistent_notification", "create",
            {"title": "Aerys speaker ID",
             "message": f"A voice turn from {name} reached Aerys without her voice matching, so she can't tell who "
                        "is speaking there. Set that speaker's voice assistant to the Aerys one (with the Aerys "
                        "speaker step), or tell Kael if it already is.",
             "notification_id": f"aerys_speaker_unmatched_{device_id}"}))

    async def _async_handle_message(
        self, user_input: ConversationInput, chat_log
    ) -> ConversationResult:
        session = async_get_clientsession(self.hass)
        intent_response = intent.IntentResponse(language=user_input.language)
        # Keep listening (11/11): the Brain says when to leave the mic open (the owner's
        # input_boolean.aerys_keep_listening is on and her reply asks him something). An
        # empty reply (a bare "never mind" right after she opened the mic) stays silent.
        keep_listening = False
        ambient = self._ambient(user_input.device_id)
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
                    **self._mic_level(user_input.text),         # before the speaker: that one takes the run
                    "speaker": self._turn_speaker(user_input.text, user_input.device_id),
                    "ambient": ambient,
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
            if ambient:
                # #330 (Chris 12/20: "the speaker pass HA disconnect errors when her brain is rebooting"): with no
                # wake word, a sentence the room said while her Brain is down was never asked of her: silence.
                _LOGGER.warning("Aerys: an ambient sentence found the Brain unreachable (%s); stayed silent",
                                type(err).__name__)
            else:
                intent_response.async_set_error(
                    intent.IntentResponseErrorCode.UNKNOWN,
                    f"Aerys is unreachable: {err}",
                )
        return ConversationResult(
            response=intent_response,
            conversation_id=user_input.conversation_id,
            continue_conversation=keep_listening,
        )


class AerysStreamingAgent(AerysConversationAgent):
    """The same forwarder, speaking her reply as she writes it (#147).

    It posts to the Brain's /ask/stream and hands each piece to Home Assistant's chat log as it arrives, so a
    text-to-speech engine that streams starts on her first sentence. Everything the Brain decides stays the Brain's:
    who spoke, what is held back, whether the mic stays open. A Brain without the streaming door (404/405: the turn
    never started) is asked the old way, once, with the same body.
    """

    _attr_name = "Aerys (streaming)"
    _attr_supports_streaming = True

    def __init__(self, entry: ConfigEntry) -> None:
        super().__init__(entry)
        self._attr_unique_id = f"{entry.entry_id}_stream"

    async def _async_handle_message(
        self, user_input: ConversationInput, chat_log
    ) -> ConversationResult:
        session = async_get_clientsession(self.hass)
        intent_response = intent.IntentResponse(language=user_input.language)
        headers = {"Authorization": f"Bearer {self._api_token}"}
        body = {
            "text": user_input.text,
            "voice": True,
            "thread_id": THREAD_ID,
            "display_name": DISPLAY_NAME,
            "device_id": user_input.device_id,
            **self._mic_level(user_input.text),                 # before the speaker: that one takes the run
            # taken once: the same verdict rides the old-way retry below
            "speaker": self._turn_speaker(user_input.text, user_input.device_id),
            "ambient": self._ambient(user_input.device_id),
        }
        got = StreamedReply()
        problem: str | None = None
        first: str | None = None        # her first words, read BEFORE anything is handed to the speech engine
        resp = None

        def failed(why: str) -> ConversationResult:
            if body["ambient"]:
                # #330 (Chris 12/20): nothing was said yet, and no one asked her with a wake word: silence, not an
                # "unreachable" line, while her Brain restarts.
                _LOGGER.warning("Aerys (streaming): an ambient sentence found the Brain unreachable (%s); "
                                "stayed silent", why[:120])
            else:
                intent_response.async_set_error(intent.IntentResponseErrorCode.UNKNOWN,
                                                f"Aerys is unreachable: {why}")
            return ConversationResult(response=intent_response, conversation_id=user_input.conversation_id,
                                      continue_conversation=False)

        async def next_piece(wait_s: float) -> str | None:
            """Her next piece of text, or None when the stream is over."""
            while not got.ended:
                raw = await asyncio.wait_for(resp.content.readline(), wait_s)
                if not raw:
                    return None                  # the Brain closed the stream
                piece = got.feed(raw)
                if piece:
                    return piece
            return None

        try:
            resp = await session.post(
                f"{self._base_url}/ask/stream", json=body, headers=headers,
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=STREAM_CONNECT_S, sock_read=STREAM_GAP_S),
            )
            if resp.status in (404, 405):
                # An older Brain: the streaming door isn't there, so no turn began. Ask the old way.
                resp.release()
                resp = None
                _LOGGER.warning("Aerys (streaming): the Brain has no /ask/stream; asked the usual way")
                async with session.post(f"{self._base_url}/ask", json=body, headers=headers,
                                        timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S)) as whole:
                    whole.raise_for_status()
                    data = await whole.json()
                first = got.feed(json.dumps({"end": True, "streamed": False, "reply": data.get("reply") or "",
                                             "keep_listening": data.get("keep_listening") is True}))
            else:
                resp.raise_for_status()
                first = await next_piece(STREAM_GAP_S)
        except asyncio.CancelledError:
            if resp is not None:
                resp.release()      # he closed the app before her first word: the Brain must see that nobody listens
            raise
        except Exception as err:  # never crash the pipeline: speak the failure (nothing was handed on yet)
            if resp is not None:
                resp.release()
            return failed(str(err) or type(err).__name__)
        if first is None:
            if resp is not None:
                resp.release()
            if not got.ended or got.failed:
                return failed("the reply stopped before it began")
            # Nothing to say (a dropped capture, a bare "never mind"): silent, exactly as the usual agent is.
            return ConversationResult(response=intent_response, conversation_id=user_input.conversation_id,
                                      continue_conversation=got.keep_listening)

        async def pieces():
            nonlocal problem
            yield {"role": "assistant"}
            yield {"content": first}
            if resp is None:
                return
            try:
                while (piece := await next_piece(STREAM_GAP_S)) is not None:
                    yield {"content": piece}
            except Exception as err:  # noqa: BLE001 - what was said stays said; the rest is reported below
                problem = type(err).__name__

        try:
            async for _ in chat_log.async_add_delta_content_stream(self.entity_id, pieces()):
                pass
        finally:
            if resp is not None:
                resp.release()
        if problem or not got.ended or got.failed:
            _LOGGER.warning("Aerys (streaming): her reply stopped early (%s); what she had said was spoken",
                            problem or ("the Brain reported a failure" if got.failed else "the stream closed"))
        if got.said:
            intent_response.async_set_speech(got.said)
        return ConversationResult(
            response=intent_response,
            conversation_id=user_input.conversation_id,
            continue_conversation=got.keep_listening and got.ended and not got.failed,
        )
