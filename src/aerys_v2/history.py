"""Model-only history views; the checkpointer keeps the literal record."""

from collections.abc import Callable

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
BACKGROUND_OPEN = ("[This turn's background \u2014 gathered by the house and her memory, "
                   "not said by anyone] <<<")
BACKGROUND_CLOSE = ">>> end of background"
#: The per-turn instructions that used to lead the context (the spoken-ack overlay): system words, so they
#: carry their own label instead of riding inside the "not said by anyone" background.
TURN_INSTRUCTIONS_OPEN = "[System instructions for this turn]"


def background_text(dynamic: str) -> str:
    body = dynamic.strip("\n")
    return f"{BACKGROUND_OPEN}\n{body}\n{BACKGROUND_CLOSE}"


def instructions_text(instructions: str) -> str:
    body = instructions.strip("\n")
    return f"{TURN_INSTRUCTIONS_OPEN}\n{body}"


def is_turn_block(block) -> bool:
    return isinstance(block, dict) and block.get(TURN_BLOCK_KEY) in ("background", "instructions")


def without_turn_keys(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The same messages with the turn-block key taken off (for models that might pass unknown block keys
    through, e.g. the local lifeboat's OpenAI-style API). The text is unchanged."""
    out = []
    for m in messages:
        if isinstance(m, HumanMessage) and isinstance(m.content, list) and any(is_turn_block(b) for b in m.content):
            m = m.model_copy(update={"content": [
                {k: v for k, v in b.items() if k != TURN_BLOCK_KEY} if is_turn_block(b) else b for b in m.content]})
        out.append(m)
    return out


def prompt_with_context(static: str, messages: list[BaseMessage], dynamic: str,
                        instructions: str = "",
                        anchor: Callable[[BaseMessage], bool] | None = None) -> list[BaseMessage]:
    """Attach live context to a COPY so privacy retagging still sees the original.

    The minute clock ahead of history caused cache writes every turn (2026-09-19).
    Keep the system prefix stable, including on later passes through a tool loop.

    The copy's content is [background, (this turn's instructions), *his blocks]: his words stay last.
    The oauth renderer lifts the first two out of his "User:" line into their own section between the
    history and his line; the API path sends them as separate content blocks of the same turn.

    anchor: which human message is HIS (default: the last). The honesty bounce appends a system
    correction as a human message after her first answer; the background must sit before his words,
    not between them and the correction.
    """
    prompt = list(messages)
    humans = [i for i, m in enumerate(prompt) if isinstance(m, HumanMessage)]
    chosen = [i for i in humans if anchor is None or anchor(prompt[i])] or humans
    for i in chosen[-1:]:
        current = prompt[i]
        if isinstance(current, HumanMessage):
            blocks = ([{"type": "text", "text": current.content}]
                      if isinstance(current.content, str) else list(current.content))
            ours = [{"type": "text", "text": background_text(dynamic), TURN_BLOCK_KEY: "background"}]
            if instructions.strip():
                ours.append({"type": "text", "text": instructions_text(instructions), TURN_BLOCK_KEY: "instructions"})
            prompt[i] = current.model_copy(update={"content": [*ours, *blocks]})
            return [SystemMessage(content=static), *prompt]
    # Defensive: even malformed/no-human inputs must retain their live context.
    return [SystemMessage(content=f"{static}\n{instructions}{dynamic}"), *prompt]
