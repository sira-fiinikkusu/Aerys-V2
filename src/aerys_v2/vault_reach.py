"""His vault outside glasses conversation mode (D84 widened, owner 12/05 18:25 and 18:31).

His words: "i kinda wanna open it to DMs and Voice", and for Voice, "my voice only". So search_vault joins her
main graph ONLY when VAULT_SEARCH_CHANNELS names the surfaces (empty = off, the default), and on that graph:

- it is shown and runs only on those surfaces (surface_channel: 'discord_dm', 'telegram_dm', 'voice'), never in a
  guild or group, on a stick, his desk or the glasses lens unless he names them;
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

NOT_HERE = ("Not done: his vault isn't open here. It is open only in his direct messages and when he talks to you "
            "himself. Nothing was read. Say so plainly; do not try another way.")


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


def allowed(identity: dict, thread_id: str, channels: frozenset[str], owner) -> bool:
    """Is his vault open to this turn: one of the named surfaces, and the caller is him."""
    from aerys_v2.turns import surface_channel

    if not channels or not owner:
        return False
    if str((identity or {}).get("user_id") or "") != str(owner):
        return False
    return surface_channel(identity, thread_id) in channels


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
        return request.override(tools=[t for t in (request.tools or []) if name_of(t) != VAULT_TOOL])

    def refusal(request):
        call = getattr(request, "tool_call", None) or {}
        if str(call.get("name") or "") != VAULT_TOOL:
            return None
        identity, thread = _turn(request)
        if allowed(identity, thread, channels, owner):
            return None
        log.info("vault reach: search_vault refused on this surface")
        return ToolMessage(content=NOT_HERE, tool_call_id=call.get("id") or "", name=VAULT_TOOL)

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
