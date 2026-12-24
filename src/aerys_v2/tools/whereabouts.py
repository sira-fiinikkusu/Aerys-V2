"""Request-scoped nearby location, fenced before any HA read."""
import json
import logging
import math

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from aerys_v2.services.location_guard import mark_location_turn
from aerys_v2.state import identity_from_config
from aerys_v2.services.presence import location_fields

log = logging.getLogger(__name__)

_GUIDANCE = (
    "Never tell anyone else where he is, and never repeat coordinates back unless Chris asks. "
    "If it matters to him later, you may keep it as where he was, with the date."
)


def build_whereabouts_tool(*, base_url: str, token: str, person_entity: str,
                           geocoded_entity: str, owner_person_id: str | None,
                           coords_entity: str = "",
                           client: httpx.Client | None = None):
    """Build the owner/private-only HA reader; identity is injected, never model input."""
    def read(http, entity):
        response = http.get(f"{base_url.rstrip('/')}/api/states/{entity}",
                            headers={"Authorization": f"Bearer {token}"})
        response.raise_for_status()
        return response.json()

    @tool
    def where_is_chris_nearby(config: RunnableConfig) -> str:
        """Call ONLY when Chris asks for something near him right now (food,
        a store, directions). Never tell anyone else where he is, and never repeat
        coordinates back unless he asks. A place of his may be kept as where he was.
        """
        identity = identity_from_config(config)
        from aerys_v2.rooms import NOT_HIM, SHARED, his_private_read

        thread = str((config.get("configurable") or {}).get("thread_id") or "")
        why = his_private_read(identity, thread, owner_person_id)
        if why == NOT_HIM:
            return "Location request refused: I can only tell him where he is."
        if why == SHARED:
            return "Location request refused: others can read this room; ask me in a DM or by voice."
        if why is not None:
            return "Location request refused: I'm not sure it's him; type it to me or ask when I know your voice."
        if not person_entity or not geocoded_entity:
            return "Current location is unavailable. Never guess."
        def locate(http):
            person = read(http, person_entity)
            state = person.get("state")
            if not isinstance(state, str) or not state.strip() or state in ("unknown", "unavailable"):
                raise ValueError("No person state")
            geocoded = read(http, geocoded_entity)
            geo_state = geocoded.get("state")
            if (not isinstance(geo_state, str) or not geo_state.strip()
                    or geo_state.strip().lower() in ("unknown", "unavailable")):
                raise ValueError("No geocoded state")
            attrs = geocoded.get("attributes")
            if not isinstance(attrs, dict):
                raise ValueError("No geocoded attributes")
            fields = location_fields(attrs, nearby=state != "home")
            if state == "home":
                mark_location_turn(values=[fields.get("locality", "")], person_id=identity.get("user_id"))
                return "Chris is home. " + json.dumps({"city": fields.get("locality", "")}) + " " + _GUIDANCE
            # Home/away comes from the presence entity, which in production is a settled
            # sensor with no GPS (live 2026-11-02: every lookup came back unavailable).
            # Coordinates come from the HA person, which carries the phone's tracker.
            source = read(http, coords_entity) if coords_entity and coords_entity != person_entity else person
            coords = source.get("attributes", {})
            if not isinstance(coords, dict):
                raise ValueError("No coordinate attributes")
            result = {label: fields.get(key, "") for label, key in (
                ("street", "thoroughfare"), ("neighborhood", "sub_locality"),
                ("city", "locality"), ("state", "administrative_area"))}
            for key, limit in (("latitude", 90), ("longitude", 180)):
                value = coords.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("No coordinates")
                if not math.isfinite(value) or abs(value) > limit:
                    raise ValueError("Invalid coordinates")
                result[key] = f"{value:.3f}"
            mark_location_turn(values=(result[k] for k in ("street", "neighborhood", "city", "state")),
                               person_id=identity.get("user_id"))
            return json.dumps(result) + " " + _GUIDANCE
        try:
            if client is not None:
                return locate(client)
            with httpx.Client(timeout=2.0) as http:
                return locate(http)
        except Exception as e:
            # Do not log response bodies or exception strings: they can contain
            # geocoded attributes and unrounded coordinates. The type alone says what broke (12/24).
            log.warning("whereabouts: the location read failed (%s)", type(e).__name__)
            if isinstance(e, httpx.HTTPError):
                return "Current location is unavailable: reading it FAILED — Home Assistant didn't give it. Never guess."
            return "Current location is unavailable. Never guess."

    return where_is_chris_nearby
