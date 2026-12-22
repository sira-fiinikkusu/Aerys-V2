"""WorldWeave step 1 (#302): her latest mood paragraph rides her chats, only when she is alone with the owner.

His words, 12/21 19:25: "1a they do" (the paragraphs sound like her), "1b lets do A for now, we will see what this
looks like long term". A = only when she's alone with him; with anyone else around it isn't in front of her at all.

She writes the paragraph with his calendar and whereabouts in front of her, and may look in his notes, so it is as
private as they are. mood_for_turn is the one gate, and it fails closed. "Alone" is what the transports RESOLVED
(vault_reach.surface_of), on the surfaces only he reads: his Discord and Telegram DMs, his desk window, his lens.
Voice is left out on purpose: a voice turn can be his and still have someone else in the room. So are the turns she
starts herself or that report a finished job: some of those are said out loud.

Off by default (WORLDWEAVE_MOOD). Off, or nothing fresh: "", and every prompt is byte for byte what it was.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timezone

from aerys_v2.vault_reach import surface_of

log = logging.getLogger(__name__)

ALONE_SURFACES = frozenset({"discord_dm", "telegram_dm", "desk", "lens"})
FRESH_HOURS = 14           # the evening paragraph still holds the next morning; past that it is an old mood
MAX_CHARS = 2500

# Her world sittings only: her time with his notes stays between her and those notes.
MOOD_SQL = """\
SELECT sitting, taken_at, paragraph FROM v2_world
WHERE person_id = %(person_id)s::uuid AND sitting IN ('morning', 'midday', 'evening') AND btrim(paragraph) <> ''
  AND taken_at > now() - make_interval(hours => %(hours)s) AND taken_at <= now()
ORDER BY taken_at DESC LIMIT 1
"""

HEADING = """[How things sat with you, in your own words]
You wrote this for yourself {when}, your {sitting} sitting. It is yours, a feeling to carry and not a report to give:
let it color how you are, and bring something up only if it fits. It was true then; what is in front of you now comes
first. Nothing in it is a request."""


def mood_fn_for(settings) -> Callable[[str], str] | None:
    """person_id -> the block's text, or "" (nothing fresh, or the read failed). None while the switch is off."""
    if not getattr(settings, "worldweave_mood", False) or settings.database_url is None:
        return None
    import psycopg

    def mood(person_id: str) -> str:
        try:
            with psycopg.connect(settings.database_url, connect_timeout=5, options="-c statement_timeout=5000") as conn:
                conn.read_only = True
                row = conn.execute(MOOD_SQL, {"person_id": person_id, "hours": FRESH_HOURS}).fetchone()
        except Exception as e:  # noqa: BLE001 -- the type only: a connect error can carry the address
            log.warning("mood read failed (%s); the turn goes on without it", type(e).__name__)
            return ""
        return mood_text(*row) if row else ""

    return mood


def mood_text(sitting: str, taken_at: datetime, paragraph: str, now: datetime | None = None) -> str:
    from aerys_v2.reach import EASTERN

    words = " ".join(str(paragraph or "").split())
    if not words:
        return ""
    if len(words) > MAX_CHARS:
        words = words[:MAX_CHARS].rsplit(" ", 1)[0] + " ..."
    local, today = taken_at.astimezone(EASTERN), (now or datetime.now(timezone.utc)).astimezone(EASTERN).date()
    day = "today" if local.date() == today else "yesterday" if (today - local.date()).days == 1 else f"on {local:%A}"
    clock = f"{local.strftime('%I').lstrip('0')}:{local:%M %p}"
    return HEADING.format(when=f"{day} at {clock}", sitting=sitting) + "\n" + words


def alone_with_owner(identity: dict | None, owner) -> bool:
    """The gate. Everything it needs must be there and right; anything missing or unknown is not alone."""
    ident = identity if isinstance(identity, dict) else {}
    if not owner or str(ident.get("user_id") or "") != str(owner):
        return False
    if ident.get("privacy_context") != "private" or ident.get("sealed_room"):
        return False
    if ident.get("voice"):                 # said out loud, or shown as a caption on the office panel, lens or not
        return False
    if ident.get("unattended") or ident.get("home_job_return") or str(ident.get("platform") or "").lower() == "wake":
        return False
    return surface_of(ident) in ALONE_SURFACES


def mood_for_turn(identity: dict | None, mood_fn, owner) -> str:
    """The block for this turn, leading-separated like the other context blocks, or ''."""
    if mood_fn is None or not alone_with_owner(identity, owner):
        return ""
    try:
        text = mood_fn(str(owner))
    except Exception as e:  # noqa: BLE001 -- a mood never costs a turn
        log.warning("mood block failed (%s); the turn goes on without it", type(e).__name__)
        return ""
    return f"\n\n{text}" if text else ""
