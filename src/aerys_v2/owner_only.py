"""Tools that stay the owner's when a second household member is on the action stack.

`house_control_person_ids` puts a second person on the main action graph, and that graph's tool
list is built once and shared by every caller. The owner's ruling (11/29): the house and the
calendars are open to that person; these stay his alone:

  his approval cards        my_pending_requests
  Kael's tickets            kael_tickets
  Kael's check-ins          kael_checkins
  when and how she reaches  reach_prefs
  check-backs               check_back
  her own mailbox           search_email, read_email, draft_email, send_email

The test is exactly "is this turn's caller the configured owner". It is no stricter than that on
purpose: a wake-up, a job return, his desk, his panel and Kael's line all carry the owner's id and
keep these tools exactly as before. With no owner configured nothing is enforced, the same stance as
the action allowlist.

Two doors are covered. On the graph, the middleware is mounted OUTSIDE the outside-action guard, so
a refused call never raises an approval card to him first. At the approval replay, which invokes a
tool outside any graph, `refusal_for` is asked with the identity stored on the row.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

OWNER_ONLY = frozenset({
    "my_pending_requests", "kael_tickets", "kael_checkins", "reach_prefs", "check_back",
    "search_email", "read_email", "draft_email", "send_email",
})
# Starts with "Not done: only Chris can" so the one-loop checks count it as a refusal, for a read as
# well as for a write (service._ONE_LOOP_REFUSED_RE and _ONE_LOOP_READ_REFUSED).
REFUSAL = ("Not done: only Chris can use this one. It is his alone, even for someone in the "
           "household. Nothing was read, changed or sent. Say so plainly; do not try another way.")


def refusal_for(owner_person_id, name: str, identity) -> str | None:
    """The refusal text when `name` is one of his tools and the caller is not him, else None."""
    if not owner_person_id or name not in OWNER_ONLY:
        return None
    # A second person always arrives with her own id (the action allowlist is keyed on it), so the
    # refusal is for a caller who is KNOWN to be someone else. A turn with no id at all (an old
    # approval row, a bare call in a test) is left exactly as it was before this file.
    caller = str((identity or {}).get("user_id") or "")
    return REFUSAL if caller and caller != str(owner_person_id) else None


def owner_only_middleware(owner_person_id):
    """Refuses a call to one of his tools from anyone else, before any other middleware sees it."""
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage

    def refusal(request):
        call = getattr(request, "tool_call", None) or {}
        name = call.get("name") or ""
        conf = ((getattr(getattr(request, "runtime", None), "config", None) or {}).get("configurable") or {})
        why = refusal_for(owner_person_id, name, conf.get("identity"))
        if why is None:
            return None
        log.info("owner-only: %s refused for a caller who is not the owner", name)
        return ToolMessage(content=why, tool_call_id=call.get("id") or "", name=name)

    class OwnerOnly(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            refused = refusal(request)
            return handler(request) if refused is None else refused

        async def awrap_tool_call(self, request, handler):
            refused = refusal(request)
            return await handler(request) if refused is None else refused

    return OwnerOnly()
