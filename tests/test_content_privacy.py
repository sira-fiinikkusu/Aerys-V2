"""Offline tests for the short-term content-privacy gate — no network, no DB.

Three layers, all with fakes:
  1. The PURE classifier + gate (services.content_privacy): keyword short-circuit,
     LLM path, fail-closed defaults, and redact_private_history's drop-the-turn logic.
  2. Ingest TAGGING through ask(): a public-channel turn is tagged 'public', a
     DM/private turn is tagged fail-closed 'private' — verified on the checkpointer.
  3. The SECURITY property (Part 3): a private DM turn is ABSENT from a later public
     turn's model input (and so is its reply), yet PRESENT in a private turn — because
     his DM and his public channel now share one person-keyed thread.
  4. The async retag (Part 2): a wired judge relaxes a general DM turn to 'public' so
     it carries into public rooms; a 'private' verdict leaves the fail-closed tag.
"""

import time

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from aerys_v2.factory import build_graph
from aerys_v2.service import ask
from aerys_v2.services.content_privacy import (
    CONTENT_PRIVACY_KEY,
    classify_content_privacy,
    content_privacy_of,
    keyword_verdict,
    normalize_verdict,
    redact_private_history,
)

PRIVATE_DM = {"user_id": "person-1", "display_name": "Chris", "privacy_context": "private"}
PUBLIC_GUILD = {
    "user_id": "person-1", "display_name": "Chris", "privacy_context": "public",
    "platform": "discord", "channel_kind": "guild", "channel_id": "555",
}
# Voice is a PRIVATE modality (owner talking to a satellite at home) that now folds
# into the SAME person-keyed thread as his text — so it gets DM-identical content
# protection: fail-closed 'private' at ingest, relaxed off-hot-path by the judge.
PRIVATE_VOICE = {
    "user_id": "person-1", "display_name": "Chris (Voice)",
    "privacy_context": "private", "voice": True,
}


def fake_model(*replies: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=r) for r in replies]))


def _tagged(content: str, tag: str | None) -> HumanMessage:
    kw = {CONTENT_PRIVACY_KEY: tag} if tag is not None else {}
    return HumanMessage(content=content, additional_kwargs=kw)


# ── PURE: keyword_verdict / normalize_verdict / classify_content_privacy ──────

def test_keyword_verdict_flags_private_categories():
    assert keyword_verdict("my therapist says I'm improving") == "private"
    assert keyword_verdict("I'm buried in debt right now") == "private"
    assert keyword_verdict("we're going through a divorce") == "private"
    assert keyword_verdict("the PTSD flashbacks are rough") == "private"
    assert keyword_verdict("I'm bisexual, by the way") == "private"
    # general content has no marker — the keyword pass has "no opinion" (None, NOT public)
    assert keyword_verdict("the number is 42") is None
    assert keyword_verdict("I drive a Dodge Ram and live in Florida") is None


def test_normalize_verdict_is_fail_closed():
    assert normalize_verdict("public") == "public"
    assert normalize_verdict("PRIVATE") == "private"
    assert normalize_verdict("This looks public to me") == "public"
    # ambiguous / garbage / empty -> private (a confused judge must hide, never reveal)
    assert normalize_verdict("hmm not sure") == "private"
    assert normalize_verdict("") == "private"
    assert normalize_verdict(None) == "private"
    # 'private' wins when both words appear (least-disclosure tiebreak)
    assert normalize_verdict("not public, it's private") == "private"


def test_classify_keyword_short_circuits_before_llm():
    calls = []

    def judge(_t):
        calls.append(_t)
        return "public"

    # a keyword hit returns private WITHOUT ever consulting the (would-say-public) judge
    assert classify_content_privacy("my depression is bad", llm=judge) == "private"
    assert calls == []


def test_classify_uses_judge_for_marker_free_text():
    assert classify_content_privacy("how's the weather", llm=lambda _t: "public") == "public"
    assert classify_content_privacy("something subtle", llm=lambda _t: "private") == "private"


def test_classify_judge_error_fails_closed():
    def boom(_t):
        raise RuntimeError("judge down")

    assert classify_content_privacy("marker-free text", llm=boom) == "private"


def test_classify_no_judge_defaults_public_for_marker_free():
    # keyword classifier alone: no marker + no judge -> public (the honest default;
    # the leak-critical async path only ARMS this with a judge present).
    assert classify_content_privacy("just a normal sentence") == "public"


# ── PURE: the gate (redact_private_history) ──────────────────────────────────

def test_gate_drops_private_human_and_its_reply_keeps_public():
    history = [
        _tagged("my therapy is going well", "private"),
        AIMessage(content="glad to hear it"),          # the private turn's reply
        _tagged("what's the weather", "public"),
        AIMessage(content="sunny"),
    ]
    kept = redact_private_history(history)
    contents = [str(m.content) for m in kept]
    assert "my therapy is going well" not in contents
    assert "glad to hear it" not in contents          # reply that referenced private -> gone
    assert "what's the weather" in contents
    assert "sunny" in contents


def test_gate_is_fail_closed_on_untagged_history():
    # a legacy/untagged PRIOR turn (pre-feature) is treated as private in a public
    # view and dropped with its reply; the CURRENT turn is always kept.
    history = [
        _tagged("old message", None), AIMessage(content="old reply"),
        _tagged("what's up now", "public"),
    ]
    assert [m.content for m in redact_private_history(history)] == ["what's up now"]


def test_gate_always_keeps_the_current_turn_even_if_untagged():
    # robustness for the fail-closed predicate: the final human turn is the message
    # being answered (said in THIS room), so it survives even untagged — otherwise a
    # tagging hiccup would drop the very thing the user just asked. Not a leak: its
    # privacy is the current room's.
    history = [
        _tagged("private thing", "private"), AIMessage(content="noted"),
        _tagged("current question", None),
    ]
    assert [m.content for m in redact_private_history(history)] == ["current question"]


def test_gate_hides_secret_bearing_dm_turn_from_public():
    # the 2026-07-05 review's confirmed-leak scenario: a secret said in a DM must not
    # surface in a public room. The keyword backstop tags it private regardless of the
    # LLM judge, so redaction drops it.
    for secret in ("the garage code is 4482", "wifi password is guest1234",
                   "my home address is 12 Example Blvd", "the pin is 9931"):
        assert keyword_verdict(secret) == "private", secret
        history = [_tagged(secret, "private"), AIMessage(content="got it"),
                   _tagged("hey everyone", "public")]
        kept = [m.content for m in redact_private_history(history)]
        assert secret not in kept and "got it" not in kept


def test_gate_keeps_only_explicitly_public():
    history = [_tagged("keep me", "public"), AIMessage(content="kept reply")]
    kept = redact_private_history(history)
    assert [str(m.content) for m in kept] == ["keep me", "kept reply"]


# ── ingest TAGGING through ask() (verified on the checkpointer) ──────────────

def _human_tag(graph, thread_id, needle):
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    for m in state.values.get("messages", []):
        if getattr(m, "type", "") == "human" and needle in str(m.content):
            return content_privacy_of(m)
    return "<not found>"


def test_public_origin_human_tagged_public():
    graph = build_graph(fake_model("ok"), soul="s")
    ask(graph, "hi all", identity=PUBLIC_GUILD, thread_id="person:p1")
    assert _human_tag(graph, "person:p1", "hi all") == "public"


def test_private_origin_human_tagged_private_failclosed():
    graph = build_graph(fake_model("ok"), soul="s")
    ask(graph, "hey there", identity=PRIVATE_DM, thread_id="person:p1")
    assert _human_tag(graph, "person:p1", "hey there") == "private"


# ── the SECURITY property: private DM content is walled out of a public turn ──

class CapturingModel(GenericFakeChatModel):
    """Fake that records the NON-system messages each invoke actually saw."""

    seen: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        type(self).seen.append(
            [str(m.content) for m in messages if getattr(m, "type", "") != "system"]
        )
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_private_dm_content_absent_from_public_turn_present_in_private():
    CapturingModel.seen = []
    m = CapturingModel(
        messages=iter([AIMessage(content="a"), AIMessage(content="b"), AIMessage(content="c")])
    )
    graph = build_graph(m, soul="s")

    # 1) a private DM turn on the person thread (no judge -> stays fail-closed private)
    ask(graph, "my depression has been rough lately", identity=PRIVATE_DM, thread_id="person:p1")
    # 2) a PUBLIC guild turn on the SAME person-keyed thread
    ask(graph, "hey everyone", identity=PUBLIC_GUILD, thread_id="person:p1")
    # 3) a private DM turn again on the same thread
    ask(graph, "still just me", identity=PRIVATE_DM, thread_id="person:p1")

    public_seen = CapturingModel.seen[1]   # what the model saw on the public turn
    private_seen = CapturingModel.seen[2]  # what it saw on the later private turn

    # THE GATE: private DM content — and the reply it produced — never reach public.
    assert not any("depression" in s for s in public_seen)
    assert "a" not in public_seen                     # the private turn's reply is gone too
    assert any("hey everyone" in s for s in public_seen)  # the current message is still there

    # ...but in a private DM the owner sees his own history in full.
    assert any("depression" in s for s in private_seen)


# ── async retag: a judge relaxes general DM content to 'public' ──────────────

def _wait_for_tag(graph, thread_id, needle, want, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _human_tag(graph, thread_id, needle) == want:
            return want
        time.sleep(0.02)
    return _human_tag(graph, thread_id, needle)


def test_judge_relaxes_general_dm_turn_to_public():
    graph = build_graph(fake_model("noted"), soul="s")
    ask(graph, "the alarm code is 4231", identity=PRIVATE_DM, thread_id="person:p1",
        content_privacy_classifier=lambda _t: "public")
    # the daemon-thread retag flips the fail-closed 'private' to 'public'
    assert _wait_for_tag(graph, "person:p1", "alarm code", "public") == "public"


def test_judge_private_verdict_leaves_failclosed_tag():
    graph = build_graph(fake_model("noted"), soul="s")
    ask(graph, "my anxiety spiked today", identity=PRIVATE_DM, thread_id="person:p1",
        content_privacy_classifier=lambda _t: "private")
    time.sleep(0.2)   # give any (there should be none) retag a chance to land
    assert _human_tag(graph, "person:p1", "anxiety") == "private"


def test_public_origin_never_consults_judge():
    calls = []
    graph = build_graph(fake_model("ok"), soul="s")
    ask(graph, "hi all", identity=PUBLIC_GUILD, thread_id="person:p1",
        content_privacy_classifier=lambda t: calls.append(t) or "private")
    time.sleep(0.2)
    assert calls == []                                 # a public turn is already public
    assert _human_tag(graph, "person:p1", "hi all") == "public"


def test_action_path_tags_and_can_relax_human_turn():
    # the ACTION path lands the human turn in history via _action_turn — it must be
    # tagged (fail-closed private) and eligible for the same async relaxation.
    from aerys_v2.router import RouteDecision

    class StubAction:
        def invoke(self, inp, config):
            return {"messages": [AIMessage(content="Done — noted.")]}

    graph = build_graph(fake_model("unused"), soul="s")
    ask(graph, "remember the wifi is guest1234", identity=PRIVATE_DM, thread_id="person:p1",
        router=lambda _t: RouteDecision(route="action", ack="on it"),
        action_graph=StubAction(),
        content_privacy_classifier=lambda _t: "public")
    assert _wait_for_tag(graph, "person:p1", "wifi", "public") == "public"


def test_voice_origin_human_tagged_private_failclosed():
    # Voice ingestion rides the SAME tagging path as a DM: a voice turn starts
    # fail-closed 'private' on the owner's person thread.
    graph = build_graph(fake_model("ok"), soul="s")
    ask(graph, "hey there", identity=PRIVATE_VOICE, thread_id="person:p1")
    assert _human_tag(graph, "person:p1", "hey there") == "private"


def test_private_voice_content_walled_out_of_public_but_seen_in_private():
    # THE security property for voice: because voice now shares the owner's person
    # thread, a private thing he said BY VOICE must be gated out of a later PUBLIC
    # text turn (and its reply too) — yet remain visible in a private turn.
    CapturingModel.seen = []
    m = CapturingModel(
        messages=iter([AIMessage(content="a"), AIMessage(content="b"), AIMessage(content="c")])
    )
    graph = build_graph(m, soul="s")
    # 1) a private VOICE turn on the person thread (no judge -> stays fail-closed private)
    ask(graph, "my depression has been rough lately", identity=PRIVATE_VOICE, thread_id="person:p1")
    # 2) a PUBLIC guild text turn on the SAME person-keyed thread
    ask(graph, "hey everyone", identity=PUBLIC_GUILD, thread_id="person:p1")
    # 3) a private VOICE turn again
    ask(graph, "still just me", identity=PRIVATE_VOICE, thread_id="person:p1")

    public_seen = CapturingModel.seen[1]
    private_seen = CapturingModel.seen[2]
    # the private voice content — and the reply it produced — never reach public.
    assert not any("depression" in s for s in public_seen)
    assert "a" not in public_seen                          # the voice turn's reply is gone too
    assert any("hey everyone" in s for s in public_seen)   # the current public message stays
    # ...but a private voice turn is NOT redacted: the owner sees his own history in full.
    assert any("depression" in s for s in private_seen)


def test_judge_relaxes_general_voice_turn_to_public():
    # A GENERAL thing said by voice must carry into public rooms — the async judge
    # relaxes its fail-closed 'private' tag exactly as it does for a general DM turn.
    graph = build_graph(fake_model("noted"), soul="s")
    ask(graph, "add milk to the grocery list", identity=PRIVATE_VOICE, thread_id="person:p1",
        content_privacy_classifier=lambda _t: "public")
    assert _wait_for_tag(graph, "person:p1", "milk", "public") == "public"


def test_private_voice_turn_keeps_failclosed_tag_on_private_verdict():
    # A genuinely private voice line stays 'private' even with a judge wired.
    graph = build_graph(fake_model("noted"), soul="s")
    ask(graph, "my anxiety spiked today", identity=PRIVATE_VOICE, thread_id="person:p1",
        content_privacy_classifier=lambda _t: "private")
    time.sleep(0.2)
    assert _human_tag(graph, "person:p1", "anxiety") == "private"


def test_retag_survives_lost_update_race_via_retry(monkeypatch):
    # Regression for the concurrent-update_state race (confirmed 2026-07-05: a turn
    # landing between the retag's read and write orphaned it ~95% of the time on the
    # shared person thread). The retry-with-verify loop must RE-APPLY until the tag is
    # observed on the head. FlakyRetagGraph models the race deterministically: the first
    # two update_states "don't stick" (a racing turn orphaned them), the third does.
    from types import SimpleNamespace

    from aerys_v2 import service
    from aerys_v2.service import _reclassify_content_privacy

    monkeypatch.setattr(service, "_RETAG_BACKOFF_S", 0.01)  # keep the test fast

    class FlakyRetagGraph:
        def __init__(self, msg_id, lose_first):
            self.msg_id, self.lose_first = msg_id, lose_first
            self.update_calls = 0
            self._tag = "private"

        def update_state(self, cfg, values, as_node=None):
            self.update_calls += 1
            if self.update_calls > self.lose_first:  # a clear window: the write finally sticks
                self._tag = "public"

        def get_state(self, cfg):
            msg = HumanMessage(
                content="the drink is cotton candy", id=self.msg_id,
                additional_kwargs={CONTENT_PRIVACY_KEY: self._tag},
            )
            return SimpleNamespace(values={"messages": [msg]})

    g = FlakyRetagGraph("mid-1", lose_first=2)
    _reclassify_content_privacy(
        g, {"configurable": {"thread_id": "person:p1"}}, "mid-1",
        "the drink is cotton candy", "noted", classifier=lambda _t: "public",
    )
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline and g._tag != "public":
        time.sleep(0.01)
    assert g._tag == "public"          # the retag WON despite the first two being lost
    assert g.update_calls == 3         # 2 orphaned attempts + the one that stuck


def test_retag_gives_up_fail_safe_after_max_attempts(monkeypatch):
    # If churn never lets the retag stick, it gives up after the bounded attempts and
    # leaves the tag PRIVATE — fail-safe: a lost retag over-hides a benign thing, it
    # never leaks a private one.
    from types import SimpleNamespace

    from aerys_v2 import service
    from aerys_v2.service import _reclassify_content_privacy

    monkeypatch.setattr(service, "_RETAG_BACKOFF_S", 0.005)

    class NeverSticksGraph:
        def __init__(self):
            self.update_calls = 0

        def update_state(self, cfg, values, as_node=None):
            self.update_calls += 1  # always "lost" — a racing turn orphans every attempt

        def get_state(self, cfg):
            msg = HumanMessage(content="x", id="mid-1",
                               additional_kwargs={CONTENT_PRIVACY_KEY: "private"})
            return SimpleNamespace(values={"messages": [msg]})

    g = NeverSticksGraph()
    _reclassify_content_privacy(
        g, {"configurable": {"thread_id": "person:p1"}}, "mid-1",
        "x", "noted", classifier=lambda _t: "public",
    )
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline and g.update_calls < service._RETAG_MAX_ATTEMPTS:
        time.sleep(0.01)
    assert g.update_calls == service._RETAG_MAX_ATTEMPTS  # bounded — no infinite retry


def test_voice_parallel_start_chat_relaxes_general_turn():
    # The PRODUCTION voice path (router + action_graph armed) runs parallel-start; the
    # human turn lands on the real person thread and must get the SAME off-hot-path
    # relaxation. A general voice line -> 'public', through the voice-chat branch.
    from aerys_v2.router import RouteDecision

    class StubAction:
        def invoke(self, inp, config):
            return {"messages": [AIMessage(content="unused")]}

    graph = build_graph(fake_model("here's the forecast"), soul="s")
    ask(graph, "what's the weather tomorrow", identity=PRIVATE_VOICE, thread_id="person:p1",
        router=lambda _t: RouteDecision(route="chat", ack=""),
        action_graph=StubAction(),
        content_privacy_classifier=lambda _t: "public")
    assert _wait_for_tag(graph, "person:p1", "weather", "public") == "public"


def test_voice_parallel_start_action_relaxes_general_turn():
    # The voice ACTION branch: the human turn is written from the background thread,
    # then relaxed off the hot path — a general spoken command carries into public.
    from aerys_v2.router import RouteDecision

    class StubAction:
        def invoke(self, inp, config):
            return {"messages": [AIMessage(content="Set a 5 minute timer.")]}

    graph = build_graph(fake_model("speculative"), soul="s")
    ask(graph, "set a five minute timer", identity=PRIVATE_VOICE, thread_id="person:p1",
        router=lambda _t: RouteDecision(route="action", ack="[warmly] on it"),
        action_graph=StubAction(),
        content_privacy_classifier=lambda _t: "public")
    assert _wait_for_tag(graph, "person:p1", "timer", "public") == "public"


def test_content_privacy_fn_for_arming():
    import types

    from pydantic import SecretStr

    from aerys_v2.factory import content_privacy_fn_for

    # None without a judge (no anthropic key) — DM content stays fail-closed private
    assert content_privacy_fn_for(types.SimpleNamespace(anthropic_api_key=None)) is None
    # a callable classifier when a key can arm the judge (no network at construction)
    fn = content_privacy_fn_for(
        types.SimpleNamespace(anthropic_api_key=SecretStr("sk-test"), tier_fast_model="claude-haiku-4-5")
    )
    assert callable(fn)


def test_his_answer_to_a_line_she_sent_on_her_own_stays_private(monkeypatch):
    # The judge reads "oh nice, when?" and her "Thursday, the bridge", not the private line they are about (12/24).
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    from aerys_v2 import service
    from aerys_v2.services.content_privacy import UNPROMPTED_KEY

    monkeypatch.setattr(service, "_RETAG_BACKOFF_S", 0.001)
    judged, retagged = [], []

    def run(before):
        said = HumanMessage(content="oh nice, when?", id="mid-1", additional_kwargs={CONTENT_PRIVACY_KEY: "public"})
        graph = SimpleNamespace(get_state=lambda cfg: SimpleNamespace(values={"messages": [*before, said]}),
                                update_state=lambda *a, **k: retagged.append(1))
        service._reclassify_content_privacy(graph, {"configurable": {"thread_id": "person:p1"}}, "mid-1", "oh nice, when?",
                                            "Thursday, the bridge", classifier=lambda t: judged.append(t) or "public")
        time.sleep(0.3)

    run([AIMessage(content="The bridge closes.", additional_kwargs={UNPROMPTED_KEY: True})])
    assert judged == [] and retagged == []
    run([AIMessage(content="an ordinary answer")])
    assert len(judged) == 1 and retagged

