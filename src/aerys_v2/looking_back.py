"""D99 (the owner, 11/25 12:46, "your pick works here"): in a group room, a household member's "looking back"
question goes to her tool side, where search_memory and search_history are.

D95-A put her search tools on the action graph. A group room's chat-shaped turn goes to the tool-less chat
side, so a household member's "remember when we talked about the router?" in the guild got the 5 recalled
lines and nothing more. This check lets ask() move only that kind of turn:
  - ONE Jev judgement: does the message ask her to remember or look back at something from before;
  - code decides: reroute at REROUTE_AT or above; anything else (a lower score, a timeout, an error, no key)
    leaves the turn on the chat side exactly as before (the old path, never a new failure);
  - who may be rerouted is decided in service.room_recall_eligible (household only, group rooms only), never
    here. Guests keep the recalled lines and no search tools.
Judgements from Jev, the decision in code (the TypeSafe rule). The state is the message alone.
"""
from __future__ import annotations

from aerys_v2.jev import Bounded, client_for, score

MODEL = "jev-1.14.0"
TIMEOUT_S = 1.0
REROUTE_AT = 0.7
MESSAGE_MAX = 600

QUESTION_ID = "looking_back"
QUESTIONS = {
    QUESTION_ID: {
        "type": "noul",
        "instructions": (
            "Does `message` ask Aerys to remember or look back at something from before: what someone said or "
            "did earlier, what happened, or when something was talked about?"
        ),
        "criteria": {
            "true": "He wants her to recall the past (\"remember when we talked about the router?\", "
                    "\"what did Sam say about Saturday?\", \"when did I mention the trip?\", "
                    "\"didn't you tell me the bag rules?\").",
            "false": "He asks about now or the future, asks her to do or look up something new, chats, or tells "
                     "her something (\"what's the weather tomorrow?\", \"turn on the lights\", \"look up the price "
                     "of a Switch 2\", \"lol nice\", \"I just got back from the store\").",
        },
    }
}


def build_state(message: str) -> dict:
    text = " ".join(str(message or "").split())
    return {"message": text if len(text) <= MESSAGE_MAX else text[:MESSAGE_MAX] + "…"}


def reroute(p: float | None) -> bool:
    """Send the turn to her tool side? Only on a real score at or above REROUTE_AT. None never reroutes."""
    return p is not None and p >= REROUTE_AT


class LookingBackCheck(Bounded):
    """check(message) -> the chance the message asks her to look back, or None (unavailable: timeout, error,
    bad score, too many in flight). One request, bounded; a late answer is never used."""

    def __init__(self, client: object, *, model: str = MODEL, timeout_s: float = TIMEOUT_S):
        super().__init__(client, model=model, timeout_s=timeout_s, at_once=8)

    def __call__(self, message: str) -> float | None:
        state = build_state(message)
        return self._ask(state, QUESTIONS, lambda answers: score(answers[QUESTION_ID].noul))[0] if state["message"] else None


def looking_back_for(settings) -> LookingBackCheck | None:
    """On the reflex's TypeSafe key, like the honesty judge; None without one (then no turn is ever moved)."""
    client = client_for(settings, model=MODEL, timeout_s=TIMEOUT_S)
    return LookingBackCheck(client) if client else None
