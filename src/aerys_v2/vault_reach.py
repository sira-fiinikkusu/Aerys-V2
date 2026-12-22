"""His vault outside glasses conversation mode (D84 widened, owner 12/05 18:25, 18:31 and 18:43).

His words: "i kinda wanna open it to DMs and Voice", and for Voice, "my voice only". So search_vault joins her
main graph ONLY when VAULT_SEARCH_CHANNELS names the surfaces (empty = off, the default), and on that graph:

- it is shown and runs only on those surfaces (surface_of: 'discord_dm', 'telegram_dm', 'voice', and since 18:43
  'lens' and 'desk'), never in a guild or group, on a stick, or anywhere he has not named;
- it is shown only to him (the turn's caller is the owner); owner_only.OWNER_ONLY refuses it for anyone else and,
  while a second person is configured, for an unsure voice that does not clearly lean him (the rule his email
  tools follow).

Glasses conversation mode keeps its own graph and fence (conversation.py); this module does not touch it.
"""
from __future__ import annotations

import asyncio
import logging

log = logging.getLogger(__name__)

VAULT_TOOL = "search_vault"
#: Every tool that reads his vault (owner 12/06 21:45: reading a whole note joins searching), shown and run the same way.
VAULT_TOOLS = frozenset({"search_vault", "read_vault_note"})

NOT_HERE = ("Not done: his vault isn't open here. It is open only in his direct messages and when he talks to you "
            "himself. Nothing was read.")


def vault_channels_for(settings) -> frozenset[str]:
    raw = str(getattr(settings, "vault_search_channels", "") or "")
    return frozenset(c.strip().lower() for c in raw.split(",") if c.strip())


def _turn(request=None):
    """(identity, thread_id) of the run in progress: the request's own config first (as owner_only reads it),
    else the run's context; ({}, '') outside one."""
    conf = ((getattr(getattr(request, "runtime", None), "config", None) or {}).get("configurable") or {})
    if not conf:
        try:
            from langgraph.config import get_config

            conf = (get_config() or {}).get("configurable") or {}
        except RuntimeError:
            conf = {}
    return conf.get("identity") or {}, str(conf.get("thread_id") or "")


def surface_of(identity: dict) -> str:
    """The surface a turn is on, from what the transports RESOLVED, never from a thread name a caller chose
    (Codex 12/05: an /ask caller could name a "discord:dm:..." thread). '' = not one this module knows.

    - 'discord_dm' / 'telegram_dm': only the Discord and Telegram gateways set platform + channel_kind;
    - 'voice': the voice flag WITH a speaker verdict from the voice door (the house speakers);
    - 'lens': his glasses (surface lens, set by the glasses bridge), never read as 'voice' even when spoken
      (Codex 12/05); 'desk': his desk window (surface desk, which only the desk door sets). Owner 12/05 18:43:
      "both of those should open too". Any other named surface: ''."""
    from aerys_v2.state import VOICE_KEY, is_desk_surface, is_lens_surface

    ident = identity if isinstance(identity, dict) else {}
    if is_lens_surface(ident):
        return "lens"
    if is_desk_surface(ident):
        return "desk"
    if ident.get("surface"):
        return ""                                  # any other named surface: not one he named
    if ident.get(VOICE_KEY):
        return "voice" if isinstance(ident.get("speaker"), dict) else ""
    platform = str(ident.get("platform") or "").lower()
    if platform in ("discord", "telegram") and str(ident.get("channel_kind") or "").lower() == "dm":
        return f"{platform}_dm"
    return ""


def his_voice(identity: dict) -> bool:
    """'my voice only' (owner 12/05 18:31): a voice turn named as him, or an unsure clip that clearly leans him.
    Applied for showing AND running, whether or not a second person is configured (Codex 12/05)."""
    from aerys_v2.state import SPEAKER_LEANS_OWNER, VOICE_OWNER_ASSUMED_KEY

    if not identity.get(VOICE_OWNER_ASSUMED_KEY):
        return True                                # a named match to his own print
    speaker = identity.get("speaker") if isinstance(identity.get("speaker"), dict) else {}
    return bool(speaker.get(SPEAKER_LEANS_OWNER))


def allowed(identity: dict, thread_id: str, channels: frozenset[str], owner) -> bool:
    """Is his vault open to this turn: a surface he named, the caller is him, and in voice his own voice.
    thread_id is not consulted (a caller can choose it)."""
    ident = identity if isinstance(identity, dict) else {}
    if not channels or not owner or str(ident.get("user_id") or "") != str(owner):
        return False
    where = surface_of(ident)
    if not where or where not in channels:
        return False
    if where == "voice" and (ident.get("house_place") == "shared" or ident.get("house_unplaced")):
        # #343 (privacy review 12/21): his second brain stays shut in a shared place in the house, and to a line voice
        # ID placed as nobody (it rides the unplaced thread). Neither key exists with VOICE_HOUSE_ROOM off.
        return False
    return where != "voice" or his_voice(ident)


def vault_reach_middleware(channels: frozenset[str], owner):
    """Shows search_vault to the model only on an allowed turn, and refuses a call to it on any other."""
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage

    def name_of(tool) -> str:
        return str(tool.get("name", "") if isinstance(tool, dict) else getattr(tool, "name", "") or "")

    def shown(request):
        identity, thread = _turn(request)
        if allowed(identity, thread, channels, owner):
            return request
        return request.override(tools=[t for t in (request.tools or []) if name_of(t) not in VAULT_TOOLS])

    def refusal(request):
        call = getattr(request, "tool_call", None) or {}
        name = str(call.get("name") or "")
        if name not in VAULT_TOOLS:
            return None
        identity, thread = _turn(request)
        if allowed(identity, thread, channels, owner):
            return None
        log.info("vault reach: %s refused on this surface", name)
        return ToolMessage(content=NOT_HERE, tool_call_id=call.get("id") or "", name=name)

    class VaultReach(AgentMiddleware):
        def wrap_model_call(self, request, handler):
            return handler(shown(request))

        async def awrap_model_call(self, request, handler):
            return await handler(shown(request))

        def wrap_tool_call(self, request, handler):
            refused = refusal(request)
            return handler(request) if refused is None else refused

        async def awrap_tool_call(self, request, handler):
            refused = await asyncio.to_thread(refusal, request)
            return await handler(request) if refused is None else refused

    return VaultReach()
