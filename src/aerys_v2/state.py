from typing import Annotated, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    """Checkpointed conversation state — the running message list ONLY.

    `add_messages` appends so history accumulates per thread. The AUTHORIZATION identity is intentionally absent here (per-call only); only the conversational record of who-said-what lives in the messages.
    """

    messages: Annotated[list, add_messages]


class Identity(TypedDict, total=False):
    """Represents the identity of the user making the request."""

    user_id: str
    display_name: str
    email: str
    # Room-scoped privacy, set by the transport resolver: 'private' for a 1:1 DM,
    # 'public' for a group/guild. Threaded into build_context so the profile
    # service's visibility gates keep dm-only claims out of shared rooms. Absent =
    # 'private' (the owner's own single-user channels — CLI, voice/HTTP).
    privacy_context: str
    # D2 (2026-11-08): True on a voice turn that is the owner's only by default
    # (untagged / recognizer unsure). See VOICE_OWNER_ASSUMED_KEY below.
    voice_owner_assumed: bool
    # HA ConversationInput.device_id — the originating satellite. Set by the HA
    # aerys_conversation component (via /ask); lets the spoken follow-up answer on
    # the SAME device the voice turn came from. Absent = fall back to the single
    # configured announce entity (today's single-satellite behavior).
    device_id: str
    # #330 (Chris 12/20, the last layer): True on a voice turn the room's no-wake-word path let in, his own voice
    # saying her name in a sentence included ("did you ask Aerys?" is about her, not to her). Only on such a turn may
    # she stay quiet (ambient.QUIET_MARKER): the gates before her can be wrong, and she is the last judge.
    ambient: bool
    # Human room label for shared channels (e.g. Discord "#general", a Telegram
    # group title). Set by the transport resolver from the event; display-only,
    # feeds the "where you're talking" line so she can name the public channel
    # she's in. Absent/"" for DMs and single-user channels.
    channel_name: str
    # The room's WHERE, threaded gateway->resolver->identity alongside channel_name
    # (track/memory-continuity). Since the checkpointer thread is now person-keyed
    # ('person:{id}' for every surface), thread_id no longer encodes the surface —
    # so the resolver carries it here instead: platform ('discord'|'telegram'),
    # channel_kind ('dm'|'guild'|'group'), and channel_id (the raw platform room id,
    # a discord channel snowflake or telegram chat id). Consumed by the chat/action
    # nodes (the "where you're talking" line + the public-channel room block) and by
    # the v2_turns audit row (channel enum + channel_id column). Absent for the
    # owner's single-user channels (CLI, voice/HTTP), whose thread_id still names the
    # surface directly.
    platform: str
    channel_kind: str
    channel_id: str
    # The room's id again, set ONLY when the room is SEALED (a shared channel that is
    # private by membership; discord_gateway.sealed_room_for). Turns said there are
    # stamped with it and never show in any other shared room. Absent = ordinary room.
    sealed_room: str
    # EXPLICIT voice signal (track/memory-continuity): set True by the voice
    # transport (http_api's /v1/chat/completions shim, and /ask when voice=True).
    # It is what arms the three voice behaviors — parallel-start (service.py),
    # ElevenLabs emotion tags (the chat node), and the standard-tier pin — now that
    # voice folds into the owner's person-keyed thread ('person:{id}') and no longer
    # names 'voice' in the thread_id. Per-call only (rides config, never checkpointed),
    # so the SAME person thread is a voice turn or a text turn purely by this flag.
    voice: bool
    # Speaker ID (2026-09-20): the voice recognizer's verdict for THIS turn —
    # {"id": "chris"|"<another enrolled voice>"|"unknown"|..., "confidence": float}. Set by /ask from
    # the HA wrapper's tag; absent = untagged. Per-call only, like `voice`. The /ask
    # door has ALREADY turned it into user_id/display_name; this is for audit and
    # for anything that wants to know how sure the voice match was.
    speaker: dict
    # Which PHYSICAL SURFACE renders this turn, when the transport knows and it
    # changes how she should write. Today's only value: 'lens' (the G2 glasses
    # text display, set by the g2-bridge on /ask) — a tiny screen where her reply
    # is READ, not spoken, and anything past ~350 chars gets machine-summarized
    # by the bridge (another model paraphrasing her; owner and Kael agreed
    # 2026-08-26 that her own words should reach the lens instead). Per-call
    # only, like voice — rides config, never checkpointed.
    surface: str


UNKNOWN_CALLER: Identity = {"display_name": "Unknown Caller"}

# The Identity key the explicit voice flag lives under — one constant so the writer
# (the voice transport) and every reader (is_voice_turn) can never drift on spelling.
VOICE_KEY = "voice"

# D2 (Chris 2026-11-08, board #176): a voice turn that stayed the owner's only BY
# DEFAULT (untagged, or the recognizer itself unsure) carries this flag. Chat keeps
# answering it as his, on purpose (9/22), but it never becomes HIS memory: the
# extractor skips the turn and the remember tool won't keep its facts, so a voice
# that wasn't clearly his (his wife, a guest, the TV) can't be written in as him.
VOICE_OWNER_ASSUMED_KEY = "voice_owner_assumed"
# The household tier (owner 12/05 20:57): the user_id a voice turn takes when she could not place the speaker (no
# verdict, or a verdict leaning nobody). Its own thread per device, the house and the calendars, nothing of his.
HOUSEHOLD_VOICE_ID = "voice-household"
VOICE_OWNER_ASSUMED_MARKER = "voice_owner_assumed"
# Set by the voice door inside identity["speaker"] on an assumed turn whose scores still clearly lean
# the owner (his own print on top, ahead of every other enrolled voice by the margin). Read by
# owner_only.py: an assumed turn without it may not use the tools that are his alone.
SPEAKER_LEANS_OWNER = "leans_owner"

# The Identity key the rendering-surface hint lives under, and the one surface
# value with behavior attached — same writer/reader-can-never-drift rationale.
SURFACE_KEY = "surface"
LENS_SURFACE = "lens"


def is_lens_surface(identity: Identity | dict | None) -> bool:
    """Is this turn rendered on the glasses lens? Single source of truth.

    Set by the g2-bridge (surface='lens' on /ask). Deliberately independent of
    is_voice_turn: a lens turn IS usually a voice turn (spoken in via STT), but
    the lens styling is about where the reply is READ, and the voice flag is
    about how the words came in — the two compose, they don't imply each other.
    """
    return (identity or {}).get(SURFACE_KEY) == LENS_SURFACE


#: The owner's typed line on his own desktop (the desk door, POST /desk). Only that door sets it (the /ask
#: door drops the word if a caller sends it), and it fixes the rest of the identity itself.
#: The desk window is HIS space, as private as his DMs (the owner 11/28: "desk window is considered my
#: space, so like my DMs"). There is deliberately no "shared screen" mode for it: a first cut had one, and
#: it only fenced the tools while his private history and memories still reached the prompt.
DESK_SURFACE = "desk"


def is_desk_surface(identity: Identity | dict | None) -> bool:
    """Is this turn typed in the window beside her on his desktop? Typed, never spoken."""
    return (identity or {}).get(SURFACE_KEY) == DESK_SURFACE


#: A small round screen the owner wears (his ruling 12/27: her own judgment there, no wall). It arrives through its own
#: door, always as a voice turn; anybody near it can touch it, so unlike the glasses it is never "his by device".
PENDANT_SURFACE = "pendant"
#: the one device id its turns carry, whatever the caller sent: her late answers find their way back by it
PENDANT_DEVICE = "pendant"


class PendantNotWorn(RuntimeError):
    """Nobody has the pendant on (or it is out of reach) when she has something to say on it: an ordinary thing, unlike a
    speaker that fails."""


class NobodyListening(RuntimeError):
    """No app is there to say the phone event (#361: asked from a watch, or the phone app is closed): ordinary too."""


#: identity["pendant"], set by the /ask door only: how it is worn at this moment, or that somebody else is speaking
PENDANT_KEY, PENDANT_HANGING, PENDANT_HELD, PENDANT_OTHER = "pendant", "hanging", "held", "other"


def is_pendant_surface(identity: Identity | dict | None) -> bool:
    return (identity or {}).get(SURFACE_KEY) == PENDANT_SURFACE


def identity_from_config(config: RunnableConfig | None) -> Identity:
    """Returns the identity of the user making the request, or the unknown caller if not found."""
    configurable = (config or {}).get("configurable") or {}
    identity = configurable.get("identity") or {}
    return identity if identity else UNKNOWN_CALLER


def is_voice_turn(identity: Identity | dict | None, thread_id: object) -> bool:
    """Is THIS turn a voice turn? Single source of truth for voice detection.

    The PRIMARY signal is the explicit per-call `voice` flag on identity, set by the
    voice transport. Person-keying folded voice into the owner's 'person:{id}' thread,
    so the thread_id no longer names 'voice' — the flag is what carries voice-ness now.

    The legacy thread-prefix check is retained as a FALLBACK: the single-user raw-thread
    surfaces (and direct callers/tests) that still name a 'voice:*' thread keep working
    unchanged. A person-keyed voice thread never starts with 'voice', so the fallback
    never fires there — the flag does. No false positives: the '::spec::' speculative
    voice thread is 'person:{id}::spec::...' (flag-detected), and a text 'discord:*'/
    'telegram:*'/'person:*' thread has no flag and no 'voice' prefix.
    """
    if (identity or {}).get(VOICE_KEY):
        return True
    return str(thread_id or "").startswith("voice")
