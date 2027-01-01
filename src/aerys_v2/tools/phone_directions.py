"""phone_directions: she starts directions on his phone (owner 1/1: "If Aerys could interact with the infotainment via voice
(directions, music, audible, even setting directions to specific things like home, a charger nearby or places)"). What the phone
plays is the music tool's (target "phone").

Home Assistant's app on the phone carries it out: a command is sent to it like a notification. Home Assistant only says that it
took the command, so this never says more than "sent to his phone": whether Maps opened isn't known here.

His alone (owner_only.py), and only on his own turn: a phone that starts navigating by itself is nobody's wish. Never raises.
"""
from __future__ import annotations

import logging
import re
from urllib.parse import quote

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from aerys_v2.state import identity_from_config

log = logging.getLogger(__name__)

SERVICE = re.compile(r"mobile_app_[a-z0-9_]+")
MAPS = "com.google.android.apps.maps"
HOME = {"home", "my home", "my house", "our house", "the house", "house", "back home"}
NOT_HIS_TURN = "Not sent: you only start directions on his phone when he asks for it, in that same conversation."


def _by_herself(config) -> bool:
    identity = identity_from_config(config)
    thread = str(((config or {}).get("configurable") or {}).get("thread_id") or "").strip().lower()
    return bool(thread.startswith("kael:") or identity.get("unattended") or identity.get("home_job_return")
                or str(identity.get("platform") or "").strip().lower() == "wake")


def build_phone_directions_tool(*, ha_url: str, ha_token: str, service: str, client: httpx.Client | None = None):
    http, base, house = client or httpx.Client(timeout=httpx.Timeout(15.0, connect=5.0)), ha_url.rstrip("/"), {"Authorization": f"Bearer {ha_token}"}

    def send(data: dict) -> str:
        """'' when Home Assistant took it, else what to say."""
        try:
            r = http.post(f"{base}/api/services/notify/{service}", headers=house,
                          json={"message": "command_activity", "data": {"ttl": 0, "priority": "high", **data}})
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return "Not sent: the house system can't be reached just now."
        except httpx.HTTPError as e:
            log.warning("phone: no answer (%s)", type(e).__name__)
            return "MAY HAVE GONE: the house system never answered, so it isn't known whether his phone got it. Don't claim it did, and don't send it again unasked."
        if r.status_code != 200:
            log.warning("phone: refused (%s)", r.status_code)
            return f"Not sent: the house system refused it ({r.status_code})."
        return ""

    @tool
    def phone_directions(place: str, config: RunnableConfig, let_him_pick: bool = False) -> str:
        """Start directions in Google Maps on Chris's phone (in the car, or anywhere).

        CALL THIS TOOL when he wants to be taken somewhere: "take me home", "directions to Publix", "navigate to the airport",
        "find me a charger nearby". Not for a question about a place ("how far is Tampa?", "is Publix open?"): answer those.

        place: "home", or what you would type into Google Maps: a name, a name with its town, or an address. Use his words; add a
        town only when he said it or it is plain from the talk. For his car, a charger is "EV fast charger".
        let_him_pick: False starts the route right away, also to the nearest of a kind: "find me a charger nearby", "take me to a
        gas station". True starts nothing: it shows the places on a map on his phone and he has to tap one. Only when he asks
        which there are ("what chargers are nearby?") or wants to choose; then say that he picks on his phone.

        Returns whether it was sent to his phone. You can't see the phone: say it's on its way to his phone, never that he is being
        navigated, and never make up the distance, the time or which place it found.
        """
        if _by_herself(config):
            return NOT_HIS_TURN
        where = " ".join((place or "").split()).strip(" .,!?\"'")
        if not where:
            return "Not sent: where to? There was no place in it."
        if len(where) > 200:
            return "Not sent: that's too long for a place. Give a name or an address."
        home = where.lower() in HOME
        if home:
            try:
                r = http.get(f"{base}/api/states/zone.home", headers=house)
                r.raise_for_status()
                at = r.json()["attributes"]
                target = f"{float(at['latitude'])},{float(at['longitude'])}"
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
                log.warning("phone: no home (%s)", type(e).__name__)
                return "Not sent: the house system didn't say where home is just now."
        else:
            target = quote(where, safe="", errors="replace")
        pick = let_him_pick and not home
        wrong = send({"intent_package_name": MAPS, "intent_action": "android.intent.action.VIEW",
                                          "intent_uri": f"geo:0,0?q={target}" if pick else f"google.navigation:q={target}"})
        if wrong:
            return wrong
        log.info("phone: %s sent", "places" if pick else "directions")      # never where to
        return f'Sent to his phone: {"the places on a map for" if pick else "directions to"} "{"home" if home else where}".'

    return phone_directions
