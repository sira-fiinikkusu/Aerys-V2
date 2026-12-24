"""Offline tests for FALSE-WAKE GRACE (owner ask 2026-08-27, Alexa-style).

A wake word that misfires mid-human-conversation produces a captured fragment
that was never directed at Aerys. The router now judges "unaddressed" alongside
route/tier; on voice and lens turns with the feature armed, ask() drops the
turn — nothing spoken, nothing run, the fragment never enters thread history —
but ALWAYS writes a receipt row (dropped_unaddressed) so the judgment is
auditable and tunable.

Pinned here: the parse contract (flag read, absent = False), the STRUCTURAL
guard (a command-shaped message is never dropped, whatever the model said),
both drop paths (voice, lens-text) with their receipts, the kill-switch, the
typed-surface immunity (unaddressed verdict is inert off voice/lens), and that
a dropped fragment stays out of durable history.

v2 (same day): the first prompt's "fragment with no ask shape" clause dropped
three of the owner's real mid-conversation replies within three hours of
arming — the router sees one message at a time and cannot distinguish a
continuation from an overheard fragment. The rule is now explicit-evidence
only (direct second-person address to someone else, or a wave-off); the
mechanics tested here are unchanged, and the feature ships DISARMED
(VOICE_DROP_UNADDRESSED=false) until the owner blesses re-arm.
"""

import threading
import time

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from aerys_v2.factory import build_action_graph, build_graph
from aerys_v2.router import RouteDecision, parse_route_reply
from aerys_v2.service import CANCEL_ACK, DROPPED_CANCELLED_MARKER, DROPPED_UNADDRESSED_MARKER, ask

CHRIS = {"user_id": "person-1", "display_name": "Chris"}
# v2 rule (live failure 2026-08-27): only DIRECT second-person address to
# someone else, or an explicit wave-off, may drop. A story that merely MENTIONS
# another person is ADDRESSED — this constant is the droppable kind.
SIDE_CHATTER = "Robin, can you grab my towel real quick?"


def fake_model(*replies) -> GenericFakeChatModel:
    msgs = [r if isinstance(r, AIMessage) else AIMessage(content=r) for r in replies]
    return GenericFakeChatModel(messages=iter(msgs))


def unaddressed_router(_text: str) -> RouteDecision:
    return RouteDecision(route="chat", ack="", unaddressed=True)


def chat_router(_text: str) -> RouteDecision:
    return RouteDecision(route="chat", ack="")


def cancelled_router(_text: str) -> RouteDecision:
    # J10: only the live reflex decider ever sets this; the flag is what the
    # service consumes, so the test speaks the flag directly.
    return RouteDecision(route="action", ack="On it.", cancelled=True)


class Recorder:
    def __init__(self):
        self.rows: list[dict] = []
        self._lock = threading.Lock()

    def __call__(self, row: dict) -> None:
        with self._lock:
            self.rows.append(row)

    def wait_for_rows(self, n: int, timeout: float = 2.0) -> list[dict]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if len(self.rows) >= n:
                    return list(self.rows)
            time.sleep(0.01)
        with self._lock:
            return list(self.rows)


# ---- parse contract ----


def test_parser_reads_the_unaddressed_flag():
    d = parse_route_reply(
        '{"route": "chat", "ack": "", "tier": "fast", "unaddressed": true}',
        SIDE_CHATTER,
    )
    assert d.unaddressed is True


def test_flag_absent_or_false_means_addressed():
    assert (
        parse_route_reply('{"route": "chat", "ack": ""}', "hey aerys").unaddressed
        is False
    )
    assert (
        parse_route_reply(
            '{"route": "chat", "ack": "", "unaddressed": false}', "hey"
        ).unaddressed
        is False
    )


def test_structural_guard_command_shape_is_never_dropped():
    # The model said unaddressed, but the text carries a command shape — the
    # plausibly_asks_for_action union overrides. Eating a real "turn off the
    # lights" is the one failure this feature must not have.
    d = parse_route_reply(
        '{"route": "action", "ack": "on it", "unaddressed": true}',
        "turn off the office lights",
    )
    assert d.unaddressed is False


# ---- voice path ----


def voice_ask(router, *, drop: bool, recorder=None, model_reply="hi there"):
    graph = build_graph(fake_model(model_reply), "SOUL")
    action_graph = build_action_graph(fake_model(model_reply), "SOUL", tools=[])
    return ask(
        graph,
        SIDE_CHATTER,
        identity={**CHRIS, "voice": True},
        thread_id="person:person-1",
        router=router,
        action_graph=action_graph,
        record_turn=recorder,
        drop_unaddressed=drop,
        activity_registry={},  # fresh cold thread — no cross-test bleed
    ), graph


def test_voice_unaddressed_turn_is_dropped_with_a_receipt():
    rec = Recorder()
    reply, graph = voice_ask(unaddressed_router, drop=True, recorder=rec)
    assert reply == ""
    rows = rec.wait_for_rows(1)
    assert len(rows) == 1
    assert rows[0]["classifier_intent"] == "unaddressed"
    assert DROPPED_UNADDRESSED_MARKER in (rows[0]["degraded"] or [])
    assert rows[0]["emitted_reply"] == ""


def test_dropped_fragment_never_enters_thread_history():
    _, graph = voice_ask(unaddressed_router, drop=True)
    state = graph.get_state({"configurable": {"thread_id": "person:person-1"}})
    assert not state.values.get("messages")


def test_kill_switch_disarms_the_drop():
    reply, _ = voice_ask(unaddressed_router, drop=False)
    assert reply != ""  # turn ran normally despite the verdict


def test_addressed_voice_turns_flow_unchanged():
    reply, _ = voice_ask(chat_router, drop=True)
    assert reply != ""


# ---- lens text path ----


def lens_ask(identity, *, drop: bool, recorder=None):
    graph = build_graph(fake_model("hi there"), "SOUL")
    action_graph = build_action_graph(fake_model("unused"), "SOUL", tools=[])
    return ask(
        graph,
        SIDE_CHATTER,
        identity=identity,
        thread_id="glasses:s1",
        router=unaddressed_router,
        action_graph=action_graph,
        record_turn=recorder,
        drop_unaddressed=drop,
        activity_registry={},  # fresh cold thread — no cross-test bleed
    )


def test_lens_text_turn_is_dropped_with_a_receipt():
    rec = Recorder()
    reply = lens_ask({**CHRIS, "surface": "lens"}, drop=True, recorder=rec)
    assert reply == ""
    rows = rec.wait_for_rows(1)
    assert rows and rows[0]["classifier_intent"] == "unaddressed"
    assert DROPPED_UNADDRESSED_MARKER in (rows[0]["degraded"] or [])


def test_typed_surfaces_are_immune_even_when_the_router_says_unaddressed():
    # No voice flag, no lens surface: a typed message is intentional by
    # definition — the verdict is inert metadata and the turn runs normally.
    reply = lens_ask(dict(CHRIS), drop=True)
    assert reply != ""


# ---- v3: conversation-in-flight window (owner design, same day) ----


def test_in_flight_conversation_suppresses_the_drop():
    # A real turn just happened on this thread — the gate must stand down even
    # when the router says unaddressed ("her silence gate should be aware I'm
    # already talking to her within the last couple minutes" — owner, 8/27).
    registry: dict[str, float] = {}
    graph = build_graph(fake_model("hey!", "hi again"), "SOUL")
    action_graph = build_action_graph(
        fake_model("first reply", "second reply"), "SOUL", tools=[]
    )

    def ask_once(router):
        return ask(
            graph,
            "yeah, the rides keep closing for an hour at a time",
            identity={**CHRIS, "voice": True},
            thread_id="person:person-1",
            router=router,
            action_graph=action_graph,
            drop_unaddressed=True,
            activity_registry=registry,
        )

    first = ask_once(chat_router)          # opens the conversation window
    assert first != ""
    second = ask_once(unaddressed_router)  # verdict says drop; window says no
    assert second != ""


def test_cold_capture_still_drops_and_expired_window_reopens_the_gate():
    registry = {"person:person-1": time.monotonic() - 9999.0}  # long-expired
    graph = build_graph(fake_model("unused"), "SOUL")
    action_graph = build_action_graph(fake_model("unused"), "SOUL", tools=[])
    reply = ask(
        graph,
        SIDE_CHATTER,
        identity={**CHRIS, "voice": True},
        thread_id="person:person-1",
        router=unaddressed_router,
        action_graph=action_graph,
        drop_unaddressed=True,
        drop_conversation_window_s=180.0,
        activity_registry=registry,
    )
    assert reply == ""


# ---- J10: cancel / never mind (Chris 2026-09-19: "silent on voice") ----


def test_voice_cancelled_turn_is_dropped_silently_with_a_receipt():
    rec = Recorder()
    reply, graph = voice_ask(cancelled_router, drop=False, recorder=rec)
    assert reply == ""                              # no ack, even though the router had one
    rows = rec.wait_for_rows(1)
    assert len(rows) == 1
    assert rows[0]["classifier_intent"] == "cancelled"
    assert DROPPED_CANCELLED_MARKER in (rows[0]["degraded"] or [])
    assert rows[0]["emitted_reply"] == ""
    state = graph.get_state({"configurable": {"thread_id": "person:person-1"}})
    kept = [m.content for m in state.values["messages"]]    # 12/24: she knows it was taken back; nothing was said or done
    assert len(kept) == 2 and "never mind" in kept[1]


def test_typed_cancel_gets_one_word_back_and_runs_nothing():
    rec = Recorder()
    graph = build_graph(fake_model("should not be called"), "SOUL")
    action_graph = build_action_graph(fake_model("should not run"), "SOUL", tools=[])
    reply = ask(
        graph, "never mind", identity={**CHRIS, "platform": "discord", "channel_kind": "dm"},
        thread_id="person:person-1", router=cancelled_router, action_graph=action_graph,
        record_turn=rec, drop_unaddressed=False, activity_registry={},
    )
    assert reply == CANCEL_ACK
    rows = rec.wait_for_rows(1)
    assert rows[0]["classifier_intent"] == "cancelled"
    assert DROPPED_CANCELLED_MARKER in (rows[0]["degraded"] or [])
    state = graph.get_state({"configurable": {"thread_id": "person:person-1"}})
    assert [m.content for m in state.values["messages"]] == ["never mind", CANCEL_ACK]


# ---- Option A: a STRONG verdict drops even inside the conversation-in-flight window ----


def strong_router(_text: str) -> RouteDecision:
    return RouteDecision(route="chat", ack="", unaddressed=True, unaddressed_strong=True)


def test_strong_unaddressed_drops_inside_the_grace_window():
    rec = Recorder()
    registry = {"person:person-1": time.monotonic()}          # she replied a moment ago
    graph = build_graph(fake_model("hi there"), "SOUL")
    action_graph = build_action_graph(fake_model("hi there"), "SOUL", tools=[])
    reply = ask(graph, SIDE_CHATTER, identity={**CHRIS, "voice": True}, thread_id="person:person-1",
                router=strong_router, action_graph=action_graph, record_turn=rec,
                drop_unaddressed=True, activity_registry=registry)
    assert reply == ""
    rows = rec.wait_for_rows(1)
    assert DROPPED_UNADDRESSED_MARKER in (rows[0]["degraded"] or [])


def test_weak_unaddressed_still_respects_the_grace_window():
    rec = Recorder()
    registry = {"person:person-1": time.monotonic()}
    graph = build_graph(fake_model("hi there"), "SOUL")
    action_graph = build_action_graph(fake_model("hi there"), "SOUL", tools=[])
    reply = ask(graph, SIDE_CHATTER, identity={**CHRIS, "voice": True}, thread_id="person:person-1",
                router=unaddressed_router, action_graph=action_graph, record_turn=rec,
                drop_unaddressed=True, activity_registry=registry)
    assert reply == "hi there"                                 # inside the window, a weak verdict is a follow-up


def test_round6_capture_log_feeds_the_next_turn(monkeypatch):
    # service._note_capture: the previous capture (text, age, outcome) and the count of
    # background captures in the last 5 minutes are computed in code for Jev.
    from aerys_v2 import service as svc

    svc._LAST_CAPTURE.clear(); svc._CAPTURE_LOG.clear()
    now = [1000.0]
    monkeypatch.setattr(svc.time, "monotonic", lambda: now[0])
    assert svc._note_capture("t", "so I told Robin") == {"background_captures_5m": 0}
    svc._note_outcome("t", "dropped as background speech")
    now[0] += 11
    ctx = svc._note_capture("t", "and then he left it in the driveway")
    assert ctx == {"background_captures_5m": 1,
                   "previous_capture": {"text": "so I told Robin", "seconds_ago": 11.0, "outcome": "dropped as background speech"}}
    svc._note_reply_outcome("t", "That one didn't come through, what was the question?")
    now[0] += 5
    assert svc._note_capture("t", "hey Aerys how are you")["background_captures_5m"] == 2
    svc._note_reply_outcome("t", "Good, steady day.")
    now[0] += 400  # the two bad captures age out of the window
    assert svc._note_capture("t", "turn off the lights")["background_captures_5m"] == 0


def test_codex_capture_outcomes_land_on_their_own_capture_and_threads_expire(monkeypatch):
    # Round-6 review #3/#4/#8: A captures, B captures, then A's outcome arrives — A
    # gets it, B stays pending; an untouched capture is finalized by the audit seam
    # (failed when the row carries an error); idle threads are evicted after an hour.
    import contextvars
    from aerys_v2 import service as svc

    svc._LAST_CAPTURE.clear(); svc._CAPTURE_LOG.clear()
    now = [5000.0]
    monkeypatch.setattr(svc.time, "monotonic", lambda: now[0])
    ctx_a = contextvars.copy_context(); ctx_b = contextvars.copy_context()
    ctx_a.run(svc._note_capture, "t", "A: so I told Robin")
    now[0] += 2
    ctx_b.run(svc._note_capture, "t", "B: turn off the lights")
    ctx_a.run(svc._note_outcome, "t", "dropped as background speech")
    a, b = list(svc._CAPTURE_LOG["t"])
    assert a["outcome"] == "dropped as background speech" and b["outcome"] == "pending"
    # the audit seam finalizes B: failed if the row carries an error, else answered
    ctx_b.run(svc._fire_turn_record, None, {"configurable": {}}, "B", 10, error="boom")
    assert b["outcome"] == "the turn failed"
    now[0] += 3
    ctx_c = contextvars.copy_context(); ctx_c.run(svc._note_capture, "t", "C: hey")
    c = list(svc._CAPTURE_LOG["t"])[-1]
    ctx_c.run(svc._fire_turn_record, None, {"configurable": {}}, "C", 10)
    assert c["outcome"] == "answered normally"
    # a still-pending previous capture is described as in flight, not as answered
    ctx_d = contextvars.copy_context(); ctx_d.run(svc._note_capture, "t", "D")
    ctx_e = contextvars.copy_context()
    assert ctx_e.run(svc._note_capture, "t", "E")["previous_capture"]["outcome"] == "still being handled"
    # eviction: another thread, an hour later, forgets 't'
    now[0] += 3601
    svc._note_capture("other", "x")
    assert "t" not in svc._LAST_CAPTURE and "t" not in svc._CAPTURE_LOG and "other" in svc._LAST_CAPTURE


def test_codex_question_flag_sees_the_end_of_a_long_reply():
    # Round-6 review #5: the exchanges list truncates her reply to 240 chars for Jev,
    # but the "did she just ask a question?" flag must see the END of the reply.
    from types import SimpleNamespace
    from aerys_v2 import service as svc

    long_reply = ("Here is what I found about the sunroom lights and the office lights and why they " * 4) + "Which ones did you mean?"
    msgs = [SimpleNamespace(type="human", content="the lights", additional_kwargs={}),
            SimpleNamespace(type="ai", content=long_reply, additional_kwargs={}, tool_calls=None)]
    graph = SimpleNamespace(get_state=lambda cfg: SimpleNamespace(values={"messages": msgs}))
    ex = svc._recent_exchanges(graph, {"thread_id": "t"})
    assert len(ex[-1]["assistant"]) == 240 and ex[-1]["assistant_full"].endswith("Which ones did you mean?")
