"""#350: her fixed opening is sent once more before it goes cold, and that call touches nothing."""
import pytest

from aerys_v2 import warm_heads
from aerys_v2.warm_heads import ASK, HeadKeeper, KEPT_S, REFRESH_AFTER_S

HEAD = {"type": "text", "text": "h" * 50_000, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
TURN = [HEAD, {"type": "text", "text": "his words"}]


class Rig:
    def __init__(self, hour=12, idle_stop_h=10):
        self.now, self.hour, self.sent, self.busy = 1000.0, hour, [], False
        self.keeper = HeadKeeper(start_hour=7, end_hour=24, idle_stop_h=idle_stop_h, clock=lambda: self.now, hour=lambda: self.hour)

    def ask(self, blocks):
        if self.busy:
            return None
        self.sent.append(blocks)
        return {"cache_read_input_tokens": 30000}

    def turn(self, key="a", blocks=TURN):
        self.keeper.note((key,), blocks, self.ask)

    def after(self, seconds):
        self.now += seconds
        return self.keeper.refresh()


def test_it_is_sent_once_before_the_hour_is_up_and_again_an_hour_on():
    rig = Rig()
    rig.turn()
    assert rig.after(REFRESH_AFTER_S - 1) == 0
    assert rig.after(2) == 1 and rig.after(60) == 0
    assert rig.after(REFRESH_AFTER_S) == 1
    assert rig.sent[0] == [HEAD, ASK] and "his words" not in str(rig.sent)      # the opening only, never what was said


def test_a_turn_starts_the_clock_again():
    rig = Rig()
    rig.turn()
    rig.after(REFRESH_AFTER_S - 60)
    rig.turn()
    assert rig.after(120) == 0


def test_gone_cold_is_left_alone():
    rig = Rig()
    rig.turn()
    assert rig.after(KEPT_S) == 0 and rig.after(60) == 0 and rig.sent == []


@pytest.mark.parametrize("hour,sent", [(6, 0), (7, 1), (23, 1), (0, 0)])
def test_only_while_people_are_about(hour, sent):
    rig = Rig(hour=hour)
    rig.turn()
    assert rig.after(REFRESH_AFTER_S + 1) == sent


def test_it_stops_when_nobody_has_talked_to_her_for_long():
    rig = Rig(idle_stop_h=2)
    rig.turn()
    assert [rig.after(REFRESH_AFTER_S + 1) for _ in range(4)] == [1, 1, 0, 0]


def test_a_failure_is_dropped_and_never_tried_again_until_a_turn():
    rig = Rig()
    rig.keeper.note(("a",), TURN, lambda blocks: 1 / 0)
    assert rig.after(REFRESH_AFTER_S + 1) == 0 and rig.after(60) == 0
    rig.turn()
    assert rig.after(REFRESH_AFTER_S + 1) == 1


def test_a_turn_during_a_failed_refresh_is_kept():
    rig = Rig()

    def fails_while_he_talks(blocks):
        rig.turn()
        raise RuntimeError("busy")
    rig.keeper.note(("a",), TURN, fails_while_he_talks)
    rig.after(REFRESH_AFTER_S + 1)
    assert rig.after(REFRESH_AFTER_S + 1) == 1


@pytest.mark.parametrize("blocks", [[], [HEAD], [{**HEAD, "text": "short"}, {"type": "text", "text": "x"}],
                                    [{"type": "text", "text": "h" * 50_000}, {"type": "text", "text": "x"}]])
def test_only_a_long_marked_opening_is_worth_it(blocks):
    rig = Rig()
    rig.turn(blocks=blocks)
    assert rig.after(REFRESH_AFTER_S + 1) == 0


def test_only_the_newest_few_are_kept():
    rig = Rig()
    for n in range(7):
        rig.now += 1
        rig.turn(blocks=[{**HEAD, "text": HEAD["text"] + str(n)}, TURN[1]])
    assert rig.after(REFRESH_AFTER_S + 1) == warm_heads.MAX_HEADS


def test_conversation_and_action_openings_are_both_kept():
    """Same model, same tools, another text: a light command must not make her forget the conversation's opening."""
    rig = Rig()
    rig.turn()
    rig.turn(blocks=[{**HEAD, "text": "action " + HEAD["text"]}, TURN[1]])
    assert rig.after(REFRESH_AFTER_S + 1) == 2 and {b[0]["text"][:6] for b in rig.sent} == {"hhhhhh", "action"}


def test_a_busy_pool_is_left_alone_and_looked_at_again():
    rig = Rig()
    rig.turn()
    rig.busy = True
    assert rig.after(REFRESH_AFTER_S + 1) == 0
    rig.busy = False
    assert rig.after(60) == 1


def test_in_the_morning_the_newest_opening_goes_once_although_it_is_cold():
    rig = Rig(hour=23, idle_stop_h=12)
    rig.turn(blocks=[{**HEAD, "text": "older " + HEAD["text"]}, TURN[1]])
    rig.now += 60
    rig.turn()
    rig.hour = 3
    assert rig.after(6 * 3600) == 0
    rig.hour = 7
    assert rig.after(3600) == 1 and rig.sent == [[HEAD, ASK]]
    assert rig.after(60) == 0 and rig.after(REFRESH_AFTER_S) == 1


def test_a_night_with_nobody_there_is_a_morning_with_nothing_to_send():
    rig = Rig(hour=20, idle_stop_h=4)
    rig.turn()
    rig.hour = 2
    rig.after(6 * 3600)
    rig.hour = 7
    assert rig.after(5 * 3600) == 0


# ---- the real model and the real pool --------------------------------------------------------------------------------

def real_model(monkeypatch, refresh, asked):
    from aerys_v2 import oauth_model

    class Pool:
        def ask(self, blocks):
            asked.append(blocks)
            return "Hi.", [], {}

        def ask_stream(self, blocks):
            asked.append(blocks)
            yield "Hi."
            yield "Hi.", [], {}

        def __init__(self, partial):
            self.partial = partial

        def refresh(self, blocks):
            return refresh(self.partial, blocks)
    monkeypatch.setattr(oauth_model, "warm_client_for", lambda model, tools, timeout, partial=False: Pool(partial))
    return oauth_model.ClaudeOAuthChatModel(model="claude-sonnet-5-5")


def her_prompt():
    from langchain_core.messages import AIMessage, HumanMessage
    from aerys_v2.history import prompt_with_context
    return prompt_with_context("her soul " + "s" * 50_000, [HumanMessage(content="earlier"), AIMessage(content="yes"),
                                                           HumanMessage(content="PRIVATE WORDS")], "PRIVATE MEMORY", instructions="style")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("talking,kept", [(True, 1), (False, 0)])
def test_a_persons_turn_is_kept_warm_through_its_own_pool_with_the_opening_only(monkeypatch, talking, kept, stream):
    from aerys_v2.factory import TURN_FLAGS
    rig, asked, warmed = Rig(), [], []
    monkeypatch.setattr(warm_heads, "_KEEPER", rig.keeper)
    model = real_model(monkeypatch, lambda partial, blocks: warmed.append((partial, blocks)) or {}, asked)
    token = TURN_FLAGS.set(set() if talking else None)
    try:
        list(model.stream(her_prompt())) if stream else model.invoke(her_prompt())
    finally:
        TURN_FLAGS.reset(token)
    assert rig.after(REFRESH_AFTER_S + 1) == kept and len(asked) == 1
    if kept:
        partial, blocks = warmed[0]
        assert partial is stream and blocks[0] == asked[0][0] and "her soul" in blocks[0]["text"] and blocks[1] == ASK
        assert "PRIVATE" in str(asked) and "PRIVATE" not in str(blocks)


def test_the_real_pool_never_waits_behind_or_holds_up_a_turn(monkeypatch):
    import threading
    from aerys_v2.oauth_model import _WarmClient
    pool = _WarmClient.__new__(_WarmClient)
    pool._lock, ran = threading.Lock(), []
    monkeypatch.setattr(_WarmClient, "_turn", lambda self, prompt: prompt)
    monkeypatch.setattr(_WarmClient, "_run", lambda self, coro, timeout=None: ran.append(timeout) or ("ignored", [], {"usage": {"cache_read_input_tokens": 9}}))
    with pool._lock:
        assert pool.refresh(["x"]) is None and ran == []
    assert pool.refresh(["x"]) == {"cache_read_input_tokens": 9} and ran == [20.0]
    assert not pool._lock.locked()


def test_off_is_nothing_at_all_and_it_needs_the_trailing_layout(monkeypatch):
    from aerys_v2.config import Settings
    monkeypatch.setattr(warm_heads, "_KEEPER", None)
    monkeypatch.setattr(HeadKeeper, "start", lambda self: None)
    made = lambda **kw: warm_heads.arm(Settings(_env_file=None, anthropic_api_key="t", **kw))
    assert made() is None and not warm_heads.on()
    assert made(warm_heads=True, prompt_context_trailing=False) is None and not warm_heads.on()
    assert made(warm_heads=True, prompt_context_trailing=True) is not None and warm_heads.on()
