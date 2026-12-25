"""Config flow: which STT entity to wrap, where the recognizer lives, how long to wait."""
from __future__ import annotations

from typing import Any

import voluptuous as vol

from homeassistant.config_entries import ConfigEntry, ConfigFlow, ConfigFlowResult, OptionsFlow
from homeassistant.core import callback

from .const import (
    CONF_RECOGNIZER_URL, CONF_SOURCE_STT, CONF_TIMEOUT, CONF_VOICE_FIRST, DEFAULT_RECOGNIZER_URL,
    DEFAULT_SOURCE_STT, DEFAULT_TIMEOUT, DOMAIN,
)


class AerysSpeakerSttConfigFlow(ConfigFlow, domain=DOMAIN):
    VERSION = 1

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        return AerysSpeakerSttOptionsFlow()

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        if user_input is not None:
            await self.async_set_unique_id(user_input[CONF_SOURCE_STT])
            self._abort_if_unique_id_configured()
            return self.async_create_entry(title=f"Aerys speaker ({user_input[CONF_SOURCE_STT]})", data=user_input)
        schema = vol.Schema({
            vol.Required(CONF_SOURCE_STT, default=DEFAULT_SOURCE_STT): str,
            vol.Required(CONF_RECOGNIZER_URL, default=DEFAULT_RECOGNIZER_URL): str,
            vol.Required(CONF_TIMEOUT, default=DEFAULT_TIMEOUT): vol.Coerce(float),
        })
        return self.async_show_form(step_id="user", data_schema=schema)


class AerysSpeakerSttOptionsFlow(OptionsFlow):
    """#330: voice first. Name one enrolled voice to transcribe only that voice's clips (empty = off)."""

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        if user_input is not None:
            name = str(user_input.get(CONF_VOICE_FIRST) or "").strip()
            # "unknown" is what the recognizer says for a voice it can't place: listing it would pass the TV.
            if "unknown" in {v.strip().lower() for v in name.split(",")}:
                errors[CONF_VOICE_FIRST] = "not_a_voice"
            else:
                return self.async_create_entry(data={CONF_VOICE_FIRST: name})
        current = str(self.config_entry.options.get(CONF_VOICE_FIRST) or "")
        # A suggested value, not a default: clearing the field must turn voice first OFF (a default would refill it).
        schema = vol.Schema({vol.Optional(CONF_VOICE_FIRST, description={"suggested_value": current}): str})
        return self.async_show_form(step_id="init", data_schema=schema, errors=errors)
