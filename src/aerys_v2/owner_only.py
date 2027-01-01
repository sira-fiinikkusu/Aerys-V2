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

The first test is "is this turn's caller known to be someone other than the owner". A wake-up, a
job return, his desk, his panel and Kael's line all carry the owner's id and keep these tools exactly
as before. With no owner configured nothing is enforced, the same stance as the action allowlist.

The second test is the unsure voice (his ruling 11/30: "tighten it but it should be able to clearly
decide if it leans me or leans [her]"). A voice clip the recognizer could not name is answered as
his by default. Once a second household member is on the stack, such a clip could be hers, so it
keeps his tools only when the voice door marked it as clearly leaning him (SPEAKER_LEANS_OWNER).
This applies only while a second person is configured, and only to a voice turn that was assumed
to be his: a named match, typed text, a wake-up and his desk are untouched.

Two doors are covered. On the graph, the middleware is mounted OUTSIDE the outside-action guard, so
a refused call never raises an approval card to him first. At the approval replay, which invokes a
tool outside any graph, `refusal_for` is asked with the identity stored on the row; there his own tap
on the card has already answered "was this you", so only a row raised for someone else is refused.
"""
from __future__ import annotations

import logging

from aerys_v2.state import SPEAKER_LEANS_OWNER, VOICE_OWNER_ASSUMED_KEY, is_lens_surface

log = logging.getLogger(__name__)

OWNER_ONLY = frozenset({
    "my_pending_requests", "kael_tickets", "kael_checkins", "reach_prefs", "check_back",
    "search_email", "read_email", "draft_email", "send_email",
    "show_card",          # her cards on HIS desktop: "mine and Aerys self starts" (owner 12/02)
    "desktop",            # her hands on his desktop (#270): "1. (a) only me" (owner 12/08 17:16)
    "phone_directions",   # a route on HIS phone, mostly in his car (owner 1/1)
    "search_vault",       # his vault: "my voice only" (owner 12/05 18:31; vault_reach.py)
    "read_vault_note",    # a whole note of his vault: the same reach as search_vault (owner 12/06 21:45)
    "send_video_clip",    # part of a video, to HIS Discord DM (#305 Cut, owner 12/24)
    "calendar_edit",      # adding to and changing HIS calendar (owner 12/14, item 4); reading it stays open
})
# Starts with "Not done: only Chris can" so the one-loop checks count it as a refusal, for a read as
# well as for a write (service._ONE_LOOP_REFUSED_RE and _ONE_LOOP_READ_REFUSED).
REFUSAL = ("Not done: only Chris can use this one. It is his alone, even for someone in the "
           "household. Nothing was read, changed or sent.")


# "I'm not sure it's him" is a phrase the one-loop checks already read as a refusal.
UNSURE = ("Not done: I'm not sure it's him. That voice was not clear enough to tell who spoke, and this "
          "one is his alone. Nothing was read, changed or sent. He can say it again, or type it.")


def refusal_for(owner_person_id, name: str, identity, *, unsure_voice: bool = False) -> str | None:
    """The refusal text when `name` is one of his tools and the caller is not (clearly) him, else None.
    unsure_voice: also refuse a voice turn that was only ASSUMED to be his, unless it leans him."""
    if not owner_person_id or name not in OWNER_ONLY:
        return None
    # A second person always arrives with her own id (the action allowlist is keyed on it), so the
    # refusal is for a caller who is KNOWN to be someone else. A turn with no id at all (an old
    # approval row, a bare call in a test) is left exactly as it was before this file.
    ident = identity if isinstance(identity, dict) else {}
    caller = str(ident.get("user_id") or "")
    if caller and caller != str(owner_person_id):
        return REFUSAL
    # His glasses are his own (his 11/27 ruling: "trust it, this is my prescription glasses so they'll come
    # from me either way"): a lens turn arrives with no speaker verdict at all and is not an unsure clip.
    if unsure_voice and caller and ident.get(VOICE_OWNER_ASSUMED_KEY) and not is_lens_surface(ident):
        speaker = ident.get("speaker") if isinstance(ident.get("speaker"), dict) else {}
        if not speaker.get(SPEAKER_LEANS_OWNER):
            return UNSURE
    return None


def owner_only_middleware(owner_person_id, *, unsure_voice: bool = False):
    """Refuses a call to one of his tools from anyone else, before any other middleware sees it.
    unsure_voice: a second household member is configured, so an assumed voice turn must lean him."""
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage

    def refusal(request):
        call = getattr(request, "tool_call", None) or {}
        name = call.get("name") or ""
        conf = ((getattr(getattr(request, "runtime", None), "config", None) or {}).get("configurable") or {})
        why = refusal_for(owner_person_id, name, conf.get("identity"), unsure_voice=unsure_voice)
        if why is None:
            return None
        log.info("owner-only: %s refused (%s)", name, "an unsure voice" if why is UNSURE else "a caller who is not the owner")
        return ToolMessage(content=why, tool_call_id=call.get("id") or "", name=name)

    class OwnerOnly(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            refused = refusal(request)
            return handler(request) if refused is None else refused

        async def awrap_tool_call(self, request, handler):
            refused = refusal(request)
            return await handler(request) if refused is None else refused

    return OwnerOnly()
