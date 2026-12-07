"""Her private note of a video she watched (#305; owner 12/07 10:59: "maybe she narrates what she sees internally and
that is captured for the memory logging, while to me she is like you 'seen it Chris, the lights look great etc'").

Right after a whole watch, her own chat model (the same one she talks with, build_model) looks at the same frames and
the look's timeline and writes a short first-person note of what the video shows. That note, not what she says to him,
is what video_memory judges (Jev, against the frames) and keeps. Her reply to him stays free to be a reaction.
Any failure is None (video_memory logs it and retries an unavailable model like an unavailable judge).
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

#: Blocks in a model answer that carry no note and are skipped on purpose (her model's reasoning).
SKIPPED_BLOCKS = frozenset({"thinking", "redacted_thinking"})

PROMPT = (
    "You are Aerys. You just watched a short video someone sent you. Write yourself a private note for your own memory "
    "of what the video shows. On the FIRST LINE, alone, write ONE short sentence that says what the video is mostly "
    "about, the way you'd name it later (\"A dog chasing a ball across a backyard on a sunny afternoon.\"): that line "
    "is what comes back to you on its own. Then, on the next line, the details: the subject, the setting, colors, what "
    "happens in it and any words said, in plain first person, at most 3 more short sentences (the whole note under 450 "
    "characters), only "
    "what you can see clearly in the pictures or what the "
    "timeline says was heard. Leave out counts, small text and fine details you can't make out clearly: say less rather "
    "than guess. Describe people or animals by how they look; never guess a name. Leave out reactions "
    "and greetings, how you watched it (frames, sampling, transcripts, unsure words), and any street, address, town "
    "or other place name. This note is for you; nobody else reads it."
)


class VideoNarrator:
    """narrate(frames_b64, timeline) -> her note, or None (unavailable or malformed). It sees ONLY the frames and the
    look's timeline: no caller-supplied text (Codex vmem r6 #1: a name must not steer the note)."""

    def __init__(self, model: object):
        self.model = model

    def __call__(self, frames: list[str], timeline: str) -> str | None:
        from langchain_core.messages import HumanMessage, SystemMessage

        if not frames:
            return None
        content = [{"type": "text", "text": "What was heard in it and where it cuts:\n" + str(timeline or "")}]
        content += [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": f}}
                    for f in frames]
        try:
            out = self.model.invoke([SystemMessage(content=PROMPT), HumanMessage(content=content)])
            body = getattr(out, "content", None)
            if isinstance(body, str):
                text = body
            elif isinstance(body, list):
                parts = []
                for block in body:                      # every element is checked; nothing is dropped unseen
                    if not isinstance(block, dict):
                        raise ValueError(f"a {type(block).__name__} in the answer")
                    kind = block.get("type", "text")
                    if kind == "text":
                        if not isinstance(block.get("text"), str):
                            raise ValueError("a text block without text")
                        parts.append(block["text"])
                    elif kind not in SKIPPED_BLOCKS:
                        raise ValueError(f"an unexpected {kind!r} block")
                text = " ".join(parts)
            else:
                raise ValueError(f"unexpected answer type {type(body).__name__}")
        except Exception as err:  # noqa: BLE001 -- unavailable or malformed: the caller logs and retries
            log.warning("video note: her model's answer was unavailable or malformed (%s)", type(err).__name__)
            return None
        # the gist stays on its own first line (video_memory keeps exactly that line); whitespace is tidied per line
        text = "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
        if not text:
            log.warning("video note: her model returned no note")
            return None
        return text


def video_narrator_for(settings) -> VideoNarrator | None:
    try:
        from aerys_v2.factory import build_model

        return VideoNarrator(build_model(settings, timeout_s=120.0))
    except Exception:  # noqa: BLE001
        log.warning("video note unavailable (no chat model); videos won't enter her memory", exc_info=True)
        return None
