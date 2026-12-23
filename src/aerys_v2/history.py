"""Model-only history views; the checkpointer keeps the literal record."""

import hashlib
import hmac
import re
import secrets
import unicodedata
from collections.abc import Callable, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage


def window_messages(messages: list[BaseMessage], limit: int) -> list[BaseMessage]:
    """Keep the tail, dropping any orphan reply/tool result at its boundary.

    Measured 2026-09-19: replaying 824 messages made one voice turn 62,588
    input tokens. Limit what she sees, never what the checkpointer remembers.
    Zero disables the window.
    """
    if limit <= 0:
        return list(messages)
    if len(messages) <= limit:
        kept = list(messages)
    else:
        # Stepped boundary: the cut index is aligned to a multiple of limit/4, so
        # the window's leading edge moves only every limit/4 messages instead of
        # every turn. A boundary that slid by two messages per turn would re-shape
        # the cached history prefix on every request — the history breakpoint
        # would write every turn and read never, the exact failure the
        # 2026-09-19 measurements found for the clock line. The view stays
        # between 3/4 of the limit and the limit; the stored thread only ever
        # appends, so absolute indexes are a stable thing to align on.
        step = max(1, limit // 4)
        low_water = max(1, limit - step)
        cut = ((len(messages) - low_water) // step) * step
        kept = messages[cut:]
    start = next((i for i, message in enumerate(kept) if isinstance(message, HumanMessage)), len(kept))
    return kept[start:]


#: PROMPT_CONTEXT_TRAILING's section for this turn's context. 2026-09-19 16:55 live: with the context glued
#: inside his line ("User: [Context for this turn] ... his words") she answered the context instead of him. So
#: it is its own block now, named as nobody's speech, ahead of his words: his words are the last thing she reads.
#: The block key below is how the renderers (oauth_model._flatten_parts) tell it from anything he sent: it is
#: set only here, never by an adapter, and langchain-anthropic drops unknown keys before the API sees them.
TURN_BLOCK_KEY = "aerys_turn"
#: The delimiters carry a random marker made for each prompt (prompt_with_context), so text from a room, a
#: page or a person cannot close the background or open a section of its own: it would have to guess the
#: marker. Lookalikes are also quoted out of untrusted text (scrub_untrusted). Each constant is the part
#: before the marker.
#: The label says what it is (12/20 A/B: as "not said by anyone" she let a promised update sitting in it go):
#: HER OWN knowledge for this moment, nobody's words to her just now, hers to use when it matters.
BACKGROUND_OPEN = ("[What you know right now \u2014 your own knowledge of the house and from your memory. "
                   "Nobody said this to you just now; it is yours to use when it matters] <<<bg-")
BACKGROUND_CLOSE = ">>> end of what you know right now bg-"
#: The per-turn instructions that used to lead the context (the spoken-ack overlay, the introduction, the
#: shared-surface note): system words, with their own label rather than inside the "not said by anyone"
#: background. Full header: TURN_INSTRUCTIONS_OPEN + marker + "]".
TURN_INSTRUCTIONS_OPEN = "[System instructions for this turn in-"

# Invisible characters an attacker can put inside a lookalike to slip past a plain match.
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u180e\u200b\u200c\u200d\u200e\u200f\u2060\u2061\u2062\u2063"
                                    "\u2064\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\ufeff"))
# Linear on adversarial runs (whitespace, "<", ">"): possessive quantifiers, and a run of "<" or ">" is tried
# only from its first character (the lookbehinds). Python 3.11+.
_LOOKALIKE = re.compile(
    r"\[[^\]\n]{0,40}?system\s++instructions[^\]\n]{0,80}\]"           # any "[... system instructions ...]"
    r"|\[[^\]\n]{0,40}?this\s++turn['\u2019]?s\s++background[^\]\n]{0,160}\]"  # any "[... this turn's background ...]"
    r"|\[[^\]\n]{0,40}?what\s++you\s++know\s++right\s++now[^\]\n]{0,200}\]"  # any "[... what you know right now ...]"
    r"|(?<!>)>{2,}+\s*+end\s++of\s++(?:background|what\s++you\s++know\s++right\s++now)[^\n]{0,40}"   # any close
    r"|(?<!>)>{3,}+\s*+end\s++of\s++tool\s++result[^\n]{0,80}"     # a tool result's close
    r"|(?<!<)<{2,}+\s*+bg-[0-9a-z]*+",                              # an open's marker
    re.I)


#: outside_guard's markers (<outside_text>, </outside_text>) in a disguise (fullwidth, invisible characters):
#: never live in what we emit, and quoted when found. The real ASCII markers the guard itself wrote are left as is.
_OUTSIDE_LOOKALIKE = re.compile(r"<\s*+/?\s*+outside_text\s*+>?", re.I)


def _shadow(text: str) -> tuple[str, Sequence[int]]:
    """TEXT normalised for MATCHING only (NFKC per character, invisible characters dropped), with, for each
    character of the shadow, the index of the original character it came from."""
    if text.isascii():
        return text, range(len(text))       # plain letters are their own shadow (#350: this was 71 ms per 100 KB)
    chars: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        if ch < "\x80":
            chars.append(ch)
            index.append(i)
            continue
        for c in unicodedata.normalize("NFKC", ch).translate(_INVISIBLE):
            if unicodedata.category(c) in ("Mn", "Me"):     # combining marks can't hide a lookalike either
                continue
            chars.append(c)
            index.append(i)
    return "".join(chars), index


def scrub_untrusted(text: str) -> str:
    """Untrusted text, safe to place inside or around the turn's sections. Lookalikes of our delimiters (and
    disguised outside-text markers) are FOUND on a normalised shadow (NFKC, invisible characters dropped), but
    the ORIGINAL text is emitted, with only the matched spans quoted: his "\u00b2" and "\u2122" and a joined
    family emoji come through as written, and nothing normalisation could revive (a fullwidth outside-text
    marker) is ever emitted live."""
    shadow, index = _shadow(text)
    spans = [(index[m.start()], index[m.end() - 1] + 1) for m in _LOOKALIKE.finditer(shadow) if m.end() > m.start()]
    for m in _OUTSIDE_LOOKALIKE.finditer(shadow):
        a, b = index[m.start()], index[m.end() - 1] + 1
        if text[a:b] != m.group(0):           # only a disguised marker; the guard's own ASCII ones stay
            spans.append((a, b))
    if not spans:
        return text
    merged: list[list[int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out, at = [], 0
    for a, b in merged:
        out.append(text[at:a])
        out.append("\u2039quoted: " + text[a:b].translate(_INVISIBLE).translate(_QUOTED) + "\u203a")
        at = b
    out.append(text[at:])
    return "".join(out)


# Every character whose NFKC form is "[", "]", "<" or ">" (Unicode 14, checked by a test over all code points).
_QUOTED = str.maketrans({"[": "(", "]": ")", "<": "\u2039", ">": "\u203a",
                         "\ufe47": "(", "\ufe48": ")", "\ufe64": "\u2039", "\ufe65": "\u203a",
                         "\uff3b": "(", "\uff3d": ")", "\uff1c": "\u2039", "\uff1e": "\u203a"})


def is_his(message: BaseMessage) -> bool:
    """The speaker test for HIS messages among human ones: not a note on Kael's line, not the honesty gate's
    correction (both ride the thread as human messages)."""
    from aerys_v2.kael_line import NOTE_PREFIX
    from aerys_v2.turns import ACTION_NO_TOOL_CORRECTION

    if not isinstance(message, HumanMessage):
        return False
    content = message.content
    text = content if isinstance(content, str) else "".join(
        str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text")
    return not text.startswith(NOTE_PREFIX) and text != ACTION_NO_TOOL_CORRECTION


_MARKER_SALT = secrets.token_bytes(16)   # per process, never written anywhere


def new_marker(message: BaseMessage | None = None) -> str:
    """The delimiters' marker for HIS message: secret (keyed by a per-process random salt) and the same on
    every pass of one turn (the tool loop rebuilds the prompt), so the delimiters she reads don't change
    mid-turn. Without a message, a fresh random one."""
    if message is None:
        return secrets.token_hex(4)
    key = f"{getattr(message, 'id', None)}\x00{message.content!r}".encode()
    return hmac.new(_MARKER_SALT, key, hashlib.sha256).hexdigest()[:8]


def background_text(dynamic: str, marker: str) -> str:
    body = scrub_untrusted(dynamic.strip("\n"))
    return f"{BACKGROUND_OPEN}{marker}\n{body}\n{BACKGROUND_CLOSE}{marker}"


def instructions_text(instructions: str, marker: str) -> str:
    body = scrub_untrusted(instructions.strip("\n"))
    return f"{TURN_INSTRUCTIONS_OPEN}{marker}]\n{body}"


def is_turn_block(block) -> bool:
    return isinstance(block, dict) and block.get(TURN_BLOCK_KEY) in ("background", "instructions")


def without_turn_keys(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The same messages with the turn-block key taken off (for models that might pass unknown block keys
    through, e.g. the local model door's OpenAI-style API). The text is unchanged."""
    out = []
    for m in messages:
        if isinstance(m, HumanMessage) and isinstance(m.content, list) and any(is_turn_block(b) for b in m.content):
            m = m.model_copy(update={"content": [
                {k: v for k, v in b.items() if k != TURN_BLOCK_KEY} if is_turn_block(b) else b for b in m.content]})
        out.append(m)
    return out


def lift_turn_blocks(messages: list[BaseMessage], kinds=("background", "instructions")
                     ) -> tuple[list[BaseMessage], str, int | None]:
    """(messages with the turn's blocks of KINDS taken out of his message, their text joined (instructions
    first), the index of his message or None). His own blocks are untouched."""
    out = list(messages)
    for i, m in enumerate(out):
        if isinstance(m, HumanMessage) and isinstance(m.content, list) and any(
                is_turn_block(b) and b[TURN_BLOCK_KEY] in kinds for b in m.content):
            ours = [b for b in m.content if is_turn_block(b) and b[TURN_BLOCK_KEY] in kinds]
            his = [b for b in m.content if not (is_turn_block(b) and b[TURN_BLOCK_KEY] in kinds)]
            out[i] = m.model_copy(update={"content": his or ""})
            ours.sort(key=lambda b: b[TURN_BLOCK_KEY] != "instructions")
            return out, "\n".join(str(b.get("text", "")) for b in ours), i
    return out, "", None


def _prepend(message: HumanMessage, blocks: list[dict]) -> HumanMessage:
    content = ([{"type": "text", "text": message.content}] if isinstance(message.content, str)
               else list(message.content))
    return message.model_copy(update={"content": [*blocks, *content]})


def prompt_with_context(static: str, messages: list[BaseMessage], dynamic: str,
                        instructions: str = "",
                        anchor: Callable[[BaseMessage], bool] | None = None,
                        marker: str | None = None) -> list[BaseMessage]:
    """Attach live context to COPIES so privacy retagging still sees the original.

    The minute clock ahead of history caused cache writes every turn (2026-09-19).
    Keep the system prefix stable, including on later passes through a tool loop.

    Order: head ... history ... [mark] background, this turn's instructions, his PREVIOUS exchange (the last
    earlier human message she replied to) and any note since, his words, last. So the most recent exchange
    reads unbroken right before his new words (12/20 A/B: anything between a Kael note and his line made her
    drop the update the note carried). No earlier exchange in view: both ride ahead of his words. The oauth
    renderer lifts them out into their own section; the API path sends the background as a block of that
    earlier turn and the instructions as a system block.

    anchor: the speaker test for HIS messages (default is_his); his message is the last that passes, his
    previous exchange starts at the one before it. The honesty bounce appends a system
    correction as a human message after her first answer; the background must sit before his words,
    not between them and the correction.

    marker: the delimiters' secret marker (new_marker(his message) unless given, for tests).
    """
    prompt = list(messages)
    humans = [i for i, m in enumerate(prompt) if isinstance(m, HumanMessage)]
    his = anchor or is_his
    chosen = [i for i in humans if his(prompt[i])] or humans
    for i in chosen[-1:]:
        current = prompt[i]
        if isinstance(current, HumanMessage):
            marker = marker or new_marker(current)
            background = {"type": "text", "text": background_text(dynamic, marker), TURN_BLOCK_KEY: "background"}
            ours = ([{"type": "text", "text": instructions_text(instructions, marker),
                      TURN_BLOCK_KEY: "instructions"}] if instructions.strip() else [])
            # his last earlier message (the same speaker test: a Kael note she answered is not it)
            previous = next((j for j in range(i - 1, -1, -1) if isinstance(prompt[j], HumanMessage) and his(prompt[j])),
                            None)
            # Background, then this turn's instructions, both ahead of his previous exchange (12/20 A/B: the
            # styling block between a Kael note and his words made her drop the update; right after the
            # background she relayed it 5/6 and kept her tags 6/6).
            at = i if previous is None else previous
            prompt[at] = _prepend(prompt[at], [background, *ours])
            return [SystemMessage(content=static), *prompt]
    # Defensive: even malformed/no-human inputs must retain their live context.
    return [SystemMessage(content=f"{static}\n{instructions}{dynamic}"), *prompt]
