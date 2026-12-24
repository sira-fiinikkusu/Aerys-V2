"""Per-message CONTENT privacy — the short-term (checkpointer) privacy gate.

Two jobs live here, both PURE (no DB, no network — same testable-with-fakes stance
as services/context.py and turns.py):

  1. CLASSIFY (Part 2): decide whether a piece of conversation is 'private' CONTENT
     (health / finances / relationship struggles / trauma / orientation) or 'public'
     general content (name / job / location / hobbies / a number he mentioned). This
     is the SAME rule workers/extraction.py's `privacy_level` prompt applies to
     long-term memories — copied here as the short-term twin. Privacy is by CONTENT,
     NOT by origin room: a general thing said in a DM may carry into a public room,
     while a private thing said ANYWHERE (even a DM) must never surface in public.

  2. GATE (Part 3, the security-critical piece): given a thread's message history and
     a PUBLIC viewing context, drop every human turn tagged 'private' AND its paired
     assistant response, so the model in a public room never sees private DM content
     — nor a reply that references it. Structural, not a prompt request.

The tag rides `additional_kwargs["content_privacy"]` on each HumanMessage (the
checkpointer persists additional_kwargs verbatim). FAIL-CLOSED is the load-bearing
contract: anything NOT explicitly tagged 'public' is treated as private when viewed
in public. A DM message is tagged 'private' at ingest and only ever RELAXED to
'public' by an off-the-hot-path classifier that has looked at the actual content —
so an unclassified (or unclassifiable) message reveals LESS, never more.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

# The additional_kwargs key the tag lives under — one constant so service.py (writer)
# and the gate (reader) can never drift on the spelling.
CONTENT_PRIVACY_KEY = "content_privacy"
PUBLIC = "public"
PRIVATE = "private"
# The room a turn was said in, when that room is SEALED (see redact_sealed_history).
# Absent on every turn from an ordinary room.
SEALED_ROOM_KEY = "sealed_room"

# Keyword fast-path for the classifier: a small, high-precision set of markers for the
# five private CATEGORIES (extraction.py's privacy_level rules). A hit is a confident
# 'private' short-circuit that skips the LLM entirely — it can only ADD privacy, never
# remove it, so a false positive over-hides (annoying, safe) and never leaks. Nuanced
# private content with NO obvious marker ("I've been really struggling lately") is
# exactly what the LLM judge is for; keyword-only mode leaves those to the fail-closed
# default. Word-boundary anchored so "therapist" doesn't fire on "the rapist"-style
# substrings and "meds" doesn't fire inside "immeds"/"comedy".
_PRIVATE_MARKERS = re.compile(
    r"\b("
    # health / medical
    r"diagnos\w*|symptoms?|therap(?:y|ist)|depress\w*|anxiety|anxious|"
    r"medications?|meds|prescriptions?|disorders?|disabilit\w*|"
    r"suicid\w*|self[- ]harm|cancer|chronic|illness|mental health|"
    # finances (specifics — not "I bought a truck", which is a general life fact)
    r"salary|my income|in debt|owe\w*|bankrupt\w*|credit score|net worth|"
    r"bank account|savings account|social security number|ssn|"
    # relationship struggles
    r"divorce\w*|break(?:ing)?[- ]?up|broke up|cheat(?:ed|ing)|affair|"
    r"custody|marriage problems|couples? (?:counsel\w*|therapy)|"
    # trauma
    r"trauma\w*|ptsd|abus(?:e|ed|ive)|assault\w*|molest\w*|"
    # orientation
    r"gay|lesbian|bisexual|transgender|closeted|coming out|my orientation|"
    # secrets / credentials — a "number" or "location" that is a SECRET is NOT a
    # general fact. These must never depend on the LLM judge's discretion (the
    # 2026-07-05 review's confirmed leak: "the garage code is 4482" relaxed to public).
    r"passwords?|passcodes?|passwd|\bpins?\b|"
    r"(?:garage|gate|door|alarm|access|entry|security|lock|vault|keypad|safe|house|building|combo|combination)[- ]?codes?|"
    r"\bwi[- ]?fi\b|\bssid\b|network password|"
    r"api[- ]?keys?|secret[- ]?keys?|private[- ]?keys?|\baccess[- ]?keys?|seed phrase|recovery phrase|\bwallet\b|"
    r"account numbers?|routing numbers?|credit[- ]?cards?|debit[- ]?cards?|\bcvv\b|card numbers?|"
    r"(?:home|street|mailing|physical|my)[- ]?address"
    r")\b",
    re.IGNORECASE,
)


def keyword_verdict(text: str) -> str | None:
    """PRIVATE if any private-category marker appears, else None ("no opinion").

    None is deliberately NOT 'public': the keyword pass only ever ASSERTS privacy.
    Whether a marker-free message is general-enough to carry into public is a
    judgment the LLM (or, absent one, the fail-closed default) makes — see
    classify_content_privacy.
    """
    return PRIVATE if _PRIVATE_MARKERS.search(text or "") else None


def normalize_verdict(raw: object) -> str:
    """Coerce a judge's free-text answer to 'public'|'private', FAIL-CLOSED.

    The classifier LLM is told to answer with one word, but models wander
    ("This looks private."). We look for an explicit 'public' and default to
    'private' on ANYTHING ambiguous — a mis-read judge must hide, never reveal.
    """
    low = str(raw or "").strip().lower()
    # 'private' wins ties and anything unclear; only an unambiguous 'public' relaxes.
    if PRIVATE in low:
        return PRIVATE
    if PUBLIC in low:
        return PUBLIC
    return PRIVATE


def classify_content_privacy(text: str, llm=None) -> str:
    """Classify one piece of conversation as 'public' or 'private' CONTENT.

    Order (the keyword+LLM combo): a keyword hit short-circuits to 'private' with no
    model spend. Otherwise, if an `llm` judge is wired (Callable[[str], str] returning
    a verdict word), its normalized answer decides — a judge exception fails CLOSED to
    'private'. With NO judge, a marker-free message defaults to 'public' (the honest
    "keyword classifier alone" behavior); callers that must not risk a keyword false
    negative (the async retag path) only ARM this with a judge present, so the
    unqualified 'public' default is never on the leak-critical path.
    """
    if keyword_verdict(text) == PRIVATE:
        return PRIVATE
    if llm is not None:
        try:
            return normalize_verdict(llm(text))
        except Exception:
            log.warning("content-privacy judge raised — failing closed to private", exc_info=True)
            return PRIVATE
    return PUBLIC


def content_privacy_of(message: object) -> str | None:
    """Read a message's content-privacy tag, or None when it carries none.

    Duck-typed on additional_kwargs so fakes and every message class work without
    importing concrete langchain types (same stance as turns.extract_tool_calls).
    """
    kwargs = getattr(message, "additional_kwargs", None) or {}
    return kwargs.get(CONTENT_PRIVACY_KEY)


#: On an AI line: she said it on her own (a brief, a mail notice, a check-in), it is not a reply to the line before it.
UNPROMPTED_KEY = "unprompted"


def she_started_it(message: object) -> bool:
    kwargs = getattr(message, "additional_kwargs", None) or {}
    return bool(kwargs.get(UNPROMPTED_KEY) or kwargs.get("reach_source") or kwargs.get("delivery_notice")
                or kwargs.get("dj_player"))


def _private_line_of_hers(message: object) -> bool:
    """12/24 read-through: what she tells him on her own stood in his thread as if it were her reply to his last line, so
    after an everyday (public) line of his, his morning brief and mail notices were shown to her in a shared room. Such a
    line is private unless it says otherwise; and any line of hers tagged private is."""
    tag = content_privacy_of(message)
    return tag == PRIVATE or (she_started_it(message) and tag != PUBLIC)


def redact_private_history(messages: list) -> list:
    """The GATE: strip private human turns + their responses for a PUBLIC viewer.

    FAIL-CLOSED: a human turn is KEPT only when its tag is EXACTLY 'public'. A turn
    tagged 'private', OR carrying no tag at all (legacy history from before this
    feature, or a DM turn the async classifier hasn't relaxed yet), is dropped —
    along with every following non-human message (its assistant reply, and any tool
    messages that reply generated), up to the next human turn. That pairing is what
    keeps a reply that QUOTES private content out of the public model input, not just
    the private message itself.

    Called by the chat node whenever the room is NOT explicitly private (fail-closed:
    public OR unknown context redacts; only a private DM passes through untouched).
    Pure and order-preserving.

    The CURRENT (final) human turn is ALWAYS kept regardless of tag — it is the
    message the user just said IN THIS room, so it is appropriate to answer here (and
    in production it is tagged 'public' at ingest anyway; this is belt-and-braces so a
    fail-closed unknown context can never drop the very message being answered). It's
    not a leak: its privacy is the current room's, which is the room we're serving.
    """
    last_human = max(
        (i for i, m in enumerate(messages) if getattr(m, "type", "") == "human"),
        default=-1,
    )
    kept: list = []
    keeping_response = False  # are we inside a KEPT (public) human turn's response span?
    for i, m in enumerate(messages):
        if getattr(m, "type", "") == "human":
            # keep a PRIOR human only when explicitly tagged 'public'; ALWAYS keep the
            # current turn (i == last_human). Private/untagged priors drop with their
            # whole response span (keeping_response=False until the next kept human).
            keeping_response = content_privacy_of(m) == PUBLIC or i == last_human
            if keeping_response:
                kept.append(m)
            continue
        if keeping_response and not _private_line_of_hers(m):
            kept.append(m)
    return kept


def sealed_room_of(message: object) -> str:
    """The sealed room a message was said in, or '' for an ordinary room."""
    kwargs = getattr(message, "additional_kwargs", None) or {}
    return str(kwargs.get(SEALED_ROOM_KEY) or "")


def redact_sealed_history(messages: list, current_room: str) -> list:
    """The SEALED-ROOM gate: what is said in a sealed room stays in that room.

    The content gate above judges what a turn SAYS; this one honours where it was
    said. A sealed room is a shared channel that is private by membership, used for
    something that reads as everyday (a job search, say) but must not come up in any
    other shared room. Every turn said there carries its room (SEALED_ROOM_KEY); in
    any other room that turn is dropped along with its whole response span, exactly
    like a private turn above. Turns from the room being served stay, and so does the
    current turn, always.

    Callers apply this only to shared rooms (gate_for_room): a person's own 1:1
    surfaces see their whole thread, sealed turns included.
    """
    last_human = max(
        (i for i, m in enumerate(messages) if getattr(m, "type", "") == "human"),
        default=-1,
    )
    kept: list = []
    keeping_response = False
    for i, m in enumerate(messages):
        if getattr(m, "type", "") == "human":
            room = sealed_room_of(m)
            keeping_response = not room or room == current_room or i == last_human
            if keeping_response:
                kept.append(m)
            continue
        if keeping_response:
            kept.append(m)
    return kept


def gate_for_room(messages: list, identity: dict | None) -> list:
    """Everything a room may see of a person's thread: the ONE place both gates meet.

    A 1:1 private surface (DM, voice) sees the whole thread. Any other room, public
    or unknown (fail-closed), loses private-tagged turns AND turns sealed to some
    other room. Every path that shows thread history to a model goes through here, so
    the two gates cannot drift apart.
    """
    from aerys_v2.services.said_when import with_said_dates

    identity = identity or {}
    if identity.get("privacy_context") == PRIVATE:
        return with_said_dates(messages)
    # T-6: earlier days' lines carry when they were said (said_when.py), on every path.
    return with_said_dates(redact_sealed_history(
        redact_private_history(messages), str(identity.get("sealed_room") or "")
    ))
