"""Her voice as she writes it (#147, Chris 12/13: "voice streaming is approved").

A spoken turn used to wait for the whole reply. Here the words of a voice banter turn go out sentence by
sentence while the model is still writing. The rules, all his or already hers:

- Plain talk streams. A sentence that claims something was done, before any tool has run this turn, is HELD
  with everything after it until the pass has ended and the turn's existing check has had its say (the
  zero-tool claim gate in service.py). Held words that the check bounces are never spoken.
- Only an answer is spoken. Words a pass wrote and then followed with a tool call, where they are not out yet,
  are dropped, as they always were.
- A sentence that is out cannot be taken back, so the turn's record is what was said.
- A tool call typed out as text is never spoken (12/21, written_calls.py): from its opening tag on the pass waits
  for its end, and only the words around the call go out.

This module is the bookkeeping only: it never calls a model and knows nothing about HTTP. service.py feeds it
the agent loop's stream (stream_action_graph) and decides who owns the turn.
"""

from __future__ import annotations

import logging
import re
from typing import Callable

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from aerys_v2.services.said_when import without_her_label
from aerys_v2.written_calls import OPENING_RE, strip_written_calls

log = logging.getLogger(__name__)

#: The node of langchain's create_agent that runs her model pass (langchain 1.4: "model"; pinned by a test).
MODEL_NODE = "model"

#: A sentence ends at . ! ? or … (with any closing quote or bracket) followed by white space, or at a line
#: break. "Mr. Blue Sky" is cut after "Mr. ": harmless, the pieces are spoken as one unbroken text; the cut only
#: decides how soon words go out and how much a held claim holds back.
_SENTENCE_END = re.compile(r"(?:[.!?…]+[\"'”’)\]]*(?:[ \t]+\n*|\n+)|\n+)(?=\S)|\n+$")


#: A title before a name is not the end of a sentence ("I've started Mr. Blue's home job" must reach the claim
#: check whole; review 12/13).
_TITLES = ("mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "prof.", "sr.", "jr.")


def sentence_end(text: str) -> int | None:
    """Where the first finished sentence in TEXT ends (its trailing white space included), or None while the
    text is still inside its first sentence. A terminator at the very end of the text does not count yet:
    the next piece may continue it ("3." then "5 inches")."""
    at = 0
    while True:
        m = _SENTENCE_END.search(text, at)
        if m is None:
            return None
        before = text[:m.start() + 1].rsplit(None, 1)[-1].lower() if text[:m.start() + 1].strip() else ""
        if before in _TITLES and m.group(0).strip() == ".":
            at = m.end()
            continue
        break
    return m.end()


def chunk_text(content) -> str:
    """The answer text in one stream chunk: a plain string, or the text blocks of a block list (thinking and
    tool-call blocks carry no spoken words)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content
                       if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
    return ""


class SpokenStream:
    """One voice turn's words on their way out.

    say(piece) -> bool sends a piece and answers whether it was taken; a refusal (the turn was handed off)
    closes the stream for good. claims(text) is the turn's own claim check. clean(text) removes what is never
    spoken (the handoff token). quiet(tool_messages) says a pass must not be streamed because its reply is
    rewritten whole (music writes). spoke_then_tool() is called once, when a pass that had spoken ends in a
    tool call: the caller ends the stream there and the rest of the turn follows as her spoken follow-up.
    """

    def __init__(self, say: Callable[[str], bool], *, claims: Callable[[str], bool],
                 clean: Callable[[str], str] = lambda s: s,
                 quiet: Callable[[list], bool] = lambda notes: False,
                 spoke_then_tool: Callable[[], None] = lambda: None) -> None:
        self._say, self._claims, self._clean, self._quiet = say, claims, clean, quiet
        self._spoke_then_tool = spoke_then_tool
        self.said: list[str] = []       # every piece that went out, in order
        self.closed = False             # nothing more goes out (handed off)
        self.handed_off_by_tool = False
        self._notes: list = []          # this run's tool results so far
        self._tools_ran = False
        self._buf = ""                  # this pass: text not yet cut into a sentence
        self._pass = ""                 # this pass: every sentence seen so far
        self._held = ""                 # this pass: held from the first claiming sentence on
        self._holding = False
        self._run_id: str | None = None

    # ---- the agent loop's stream ---------------------------------------------------------------------------
    def chunk(self, chunk: AIMessageChunk) -> None:
        """A piece of a model pass, as it is written."""
        if (getattr(chunk, "response_metadata", None) or {}).get("stop_reason") == "refusal":
            # #340 r3: the model refused this pass. What already went out stays said (option B), but its unsent
            # tail and any held claim are never spoken: the lifeboat's honest answer follows on its own.
            self._buf, self._pass, self._held, self._holding = "", "", "", False
            self._run_id = None
            return
        piece = chunk_text(chunk.content)
        if not piece:
            return
        if self._run_id is not None and chunk.id and chunk.id != self._run_id and self._buf:
            # A second model answered inside the same pass (the lifeboat after a failed start): what the first
            # one began is closed off, so the two are not glued into one word.
            log.warning("voice stream: a second model run began mid-pass; closing the first one's last words")
            self._sentence(strip_written_calls(self._buf) + " ")
            self._buf = ""
        self._run_id = chunk.id or self._run_id
        self._buf += piece
        while (cut := sentence_end(self._buf)) is not None:
            opening = OPENING_RE.search(self._buf)
            if opening and cut > opening.start():
                return                      # maybe a typed-out call: the rest of this pass waits for its end
            sentence, self._buf = self._buf[:cut], self._buf[cut:]
            self._sentence(sentence)

    def message(self, message) -> None:
        """A finished message from the loop: a tool result, or the pass that just ended."""
        if isinstance(message, ToolMessage):
            self._notes.append(message)
            self._tools_ran = True
        elif isinstance(message, AIMessage):
            self._end_pass(bool(message.tool_calls))

    # ---- the turn's check ----------------------------------------------------------------------------------
    @property
    def holding(self) -> bool:
        return bool(self._held)

    def drop_held(self) -> None:
        """The check bounced the reply: the held words are never spoken."""
        self._held, self._holding = "", False

    def finish(self, reply: str) -> str:
        """The turn is done and REPLY passed (or was let through by) its check: release what was held, and
        answer with the turn's words. Streamed: what was said. Handed off after speaking: REPLY, which is still
        to be spoken as the follow-up. Nothing streamed: REPLY, untouched, for the caller to send whole."""
        if self._held and not self.closed:
            held, self._held, self._holding = self._held, "", False
            self._out(held)
        if self.handed_off_by_tool or not self.said:
            return reply
        return "".join(self.said).strip()

    def spoken(self) -> str:
        return "".join(self.said).strip()

    # ---- inside ---------------------------------------------------------------------------------------------
    def _sentence(self, sentence: str) -> None:
        if self.closed or self._quiet(self._notes):
            return
        if not self._pass:
            sentence = without_her_label(sentence)
        self._pass += sentence
        if not self._holding and not self._tools_ran and self._claims(self._pass):
            self._holding = True
        if self._holding:
            self._held += sentence
        else:
            self._out(sentence)

    def _out(self, text: str) -> None:
        text = self._clean(text)
        if not text.strip() or self.closed:
            return
        if self._say(text):
            self.said.append(text)
        else:
            self.closed = True

    def _end_pass(self, tool_calls: bool) -> None:
        tail, self._buf, self._run_id = strip_written_calls(self._buf), "", None
        if tool_calls:
            # Words before a tool call are not her answer: what is not out yet is dropped.
            self._pass, self._held, self._holding = "", "", False
            if self.said and not self.closed:
                self.closed = self.handed_off_by_tool = True
                self._spoke_then_tool()
            return
        if tail:
            self._sentence(tail)
        self._pass = ""             # the held words wait for the turn's check (drop_held or finish)


def stream_action_graph(action_graph, messages: list, config: dict, spoken: SpokenStream, sink: list | None = None) -> dict:
    """action_graph.invoke, heard as it runs: the same final state, with every model pass fed to SPOKEN.
    The caller wraps this exactly as it wraps invoke (fallback tracking, the per-turn memo). SINK keeps the latest full
    message list as it runs, so a break after a tool still leaves that tool's receipt (12/24)."""
    seen: int | None = None
    last: dict | None = None
    for mode, payload in action_graph.stream({"messages": messages}, config, stream_mode=["messages", "values"]):
        if mode == "messages":
            chunk, meta = payload if isinstance(payload, tuple) else (payload, {})
            # Only the loop's own model pass is her voice. A tool that asks a model of its own (the memory key
            # labeler inside remember) streams chunks too, from the tools node: those are never spoken (review r2).
            node = (meta or {}).get("langgraph_node")
            if isinstance(chunk, AIMessageChunk) and node in (None, MODEL_NODE):
                spoken.chunk(chunk)
            continue
        last = payload
        state = payload.get("messages", []) if isinstance(payload, dict) else []
        if sink is not None and state:
            sink[:] = list(state)
        if seen is None:
            seen = len(state)       # the first state is the turn as it came in: history, not this run
            continue
        for message in state[seen:]:
            spoken.message(message)
        seen = len(state)
    if last is None:
        raise RuntimeError("the action loop's stream ended without a state")
    return last
