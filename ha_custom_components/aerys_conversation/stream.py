"""The Brain's streamed reply, one line at a time (#147). No Home Assistant imports here, so it can be tested
anywhere. The Brain's /ask/stream sends one JSON object per line: {"say": text} for each piece of her reply as she
writes it, then {"end": true, "reply", "thread_id", "keep_listening", "streamed"} once. "streamed" false means no
piece was sent and "reply" is still to be spoken (a turn that does not stream)."""

from __future__ import annotations

import json


class StreamedReply:
    """What one streamed turn has given so far."""

    def __init__(self) -> None:
        self.said = ""              # everything handed on to be spoken
        self.keep_listening = False
        self.ended = False          # the end line arrived
        self.failed = False         # the Brain said the turn failed after words were out

    def feed(self, raw: bytes | str) -> str | None:
        """One line from the Brain. Returns the text to speak now, or None when the line carries none.
        A line that is not what the Brain sends is ignored, never spoken."""
        if self.ended:
            return None
        try:
            line = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
            item = json.loads(line) if line.strip() else None
        except (UnicodeDecodeError, ValueError):
            return None
        if not isinstance(item, dict):
            return None
        piece = None
        if item.get("end") is True:
            self.ended = True
            self.keep_listening = item.get("keep_listening") is True
            self.failed = bool(item.get("error"))
            reply = item.get("reply")
            if item.get("streamed") is not True and isinstance(reply, str) and reply and not self.said:
                piece = reply       # a turn that did not stream: its whole reply, once
        elif isinstance(item.get("say"), str) and item["say"]:
            piece = item["say"]
        if piece:
            self.said += piece
        return piece
