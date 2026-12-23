"""#350: her fixed opening is sent once more before it goes cold, and that call touches nothing."""
import pytest

from aerys_v2 import warm_heads
from aerys_v2.warm_heads import ASK, HeadKeeper, KEPT_S, REFRESH_AFTER_S

HEAD = {"type": "text", "text": "h" * 50_000, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
TURN = [HEAD, {"type": "text", "text": "his words"}]


class Rig:
    def __init__(self, hour=12, idle_stop_h=10):
        self.now, self.hour, self.sent = 1000.0, hour, []
        self.keeper = HeadKeeper(start_hour=7, end_hour=24, idle_stop_h=idle_stop_h, clock=lambda: self.now, hour=lambda: self.hour)

    def ask(self, blocks):
        self.sent.append(blocks)
        return "."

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
        rig.turn(key=n)
    assert rig.after(REFRESH_AFTER_S + 1) == warm_heads.MAX_HEADS


class Model:
    """The real model class around a stubbed query."""

    def __new__(cls, monkeypatch, sent):
        from aerys_v2.oauth_model import ClaudeOAuthChatModel
        monkeypatch.setattr(ClaudeOAuthChatModel, "_query", lambda self, blocks: sent.append(blocks) or ("Hi.", [], {}))
        return ClaudeOAuthChatModel(model="claude-sonnet-5-5")


@pytest.mark.parametrize("talking,kept", [(True, 1), (False, 0)])
def test_the_real_model_notes_a_persons_turn_and_no_background_call(monkeypatch, talking, kept):
    from langchain_core.messages import HumanMessage, SystemMessage
    from aerys_v2.factory import TURN_FLAGS
    rig, sent = Rig(), []
    monkeypatch.setattr(warm_heads, "_KEEPER", rig.keeper)
    monkeypatch.setattr("aerys_v2.oauth_model._prompt_blocks", lambda messages, **kw: [dict(HEAD), {"type": "text", "text": "hi"}])
    model = Model(monkeypatch, sent)
    token = TURN_FLAGS.set(set() if talking else None)
    try:
        model.invoke([SystemMessage(content="s"), HumanMessage(content="hi")])
    finally:
        TURN_FLAGS.reset(token)
    assert rig.after(REFRESH_AFTER_S + 1) == kept
    assert len(sent) == 1 + kept and (not kept or sent[1] == [HEAD, ASK])


def test_off_is_nothing_at_all(monkeypatch):
    from aerys_v2.config import Settings
    monkeypatch.setattr(warm_heads, "_KEEPER", None)
    assert Settings(_env_file=None, anthropic_api_key="t").warm_heads is False
    assert warm_heads.arm(Settings(_env_file=None, anthropic_api_key="t")) is None and warm_heads.note(("a",), TURN, None) is None
