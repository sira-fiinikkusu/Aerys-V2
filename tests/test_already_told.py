"""#341: a ticket answer held while the room was busy isn't sent again when she told him herself meanwhile."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from aerys_v2 import already_told as at
from aerys_v2.reach import TOLD_MEANWHILE, Delivery, MemoryReachStore, ReachDesk, ReachEvent

NOW = datetime(2026, 11, 9, 19, 0, tzinfo=timezone.utc)      # Monday 2 PM Eastern
NEWS = "Kael fixed the hallway frame. Its plug had come loose."


def answers(**scores):
    return {k: SimpleNamespace(noul=v) for k, v in scores.items()}


@pytest.mark.parametrize("scores, want", [
    (dict(needs_him=0.1, told_0=0.9, step_0=0.0), True),       # she gave the news, nothing for him to do
    (dict(needs_him=0.9, told_0=0.9, step_0=0.9), True),       # the news and his step
    (dict(needs_him=0.9, told_0=0.9, step_0=0.1), False),      # his step was left out
    (dict(needs_him=0.5, told_0=0.9, step_0=0.1), False),      # unsure whether there is a step
    (dict(needs_him=0.1, told_0=0.5, step_0=0.0), False),      # unsure whether she told him
    (dict(needs_him=0.1, told_0=0.1, step_0=0.9), False),
    (dict(told_0=0.9, step_0=0.9), False),                     # a missing score is never a yes
    (dict(needs_him=float("nan"), told_0=0.9, step_0=0.9), False),
    (dict(needs_him=0.1, told_0=True, step_0=0.9), False),
])
def test_the_rule(scores, want):
    assert at.told(answers(**scores), 1) is want


def test_one_reply_has_to_carry_both_halves():
    split = answers(needs_him=0.9, told_0=0.9, step_0=0.1, told_1=0.1, step_1=0.9)
    assert at.told(split, 2) is False
    assert at.told(answers(needs_him=0.1, told_0=0.1, step_0=0.1, told_1=0.9, step_1=0.1), 2) is True


class Jev:
    def __init__(self, **scores):
        self.scores, self.calls = scores, []

    def system_one(self, *, state, questions, model):
        self.calls.append((state, questions))
        return SimpleNamespace(answers=answers(**self.scores))


def row(**kw):
    base = dict(source="ticket", created_at=NOW, headline=NEWS, detail="")
    return SimpleNamespace(**{**base, **kw})


def check(jev, replies, reads=None):
    def read(since):
        if reads is not None:
            reads.append(since)
        return replies
    return at.already_told_for(SimpleNamespace(), client=jev, read=read)


def test_what_is_asked():
    jev, reads = Jev(needs_him=0.1, told_0=0.9, step_0=0.1), []
    fn = check(jev, [("morning", "Kael fixed the frame, its plug was loose.")], reads)
    assert fn(row(headline="Kael got back to me; it's on Discord.", detail=NEWS)) is True
    state, questions = jev.calls[0]
    assert state["message"] == NEWS and reads == [NOW]
    assert state["replies"] == {"reply_0": {"he_said": "morning", "she_said": "Kael fixed the frame, its plug was loose."}}
    assert set(questions) == {"needs_him", "told_0", "step_0"}


def test_when_nothing_is_asked_it_goes():
    jev = Jev(needs_him=0.1, told_0=0.9, step_0=0.9)
    assert check(jev, [])(row()) is False, "she said nothing to him since"
    assert check(jev, [("a", "b")])(row(source="home-job")) is False, "only ticket answers"
    assert check(jev, [("a", "b")])(row(detail="x" * (at.MESSAGE_MAX + 1))) is False, "a long write-up always goes"
    assert jev.calls == []
    assert at.already_told_for(SimpleNamespace(typesafe_api_key=None, database_url="x")) is None


def test_the_read_is_only_what_she_said_to_him():
    for part in ("person_id = %s::uuid", "channel NOT IN ('kael', 'sentinel', 'http')", "voice_owner_assumed",
                 "voice_unplaced", "started_at", "COALESCE(emitted_reply, '') <> ''"):
        assert part in at.REPLIES_SQL


class World:
    """The desk with a room that can be busy, and a clock that moves."""

    def __init__(self, already_told):
        self.now, self.busy, self.sent, self.asked = NOW, True, [], []
        world = self

        class Deliverer:
            text_surface, notify = "discord", None

            def deliver(self, r, decision):
                if world.busy:
                    return Delivery("busy", "device:kitchen")
                world.sent.append(r.headline)
                return Delivery("sent", "device:kitchen", spoken=True)

        def told(r):
            world.asked.append(r.id)
            return already_told(r)

        self.store = MemoryReachStore()
        self.desk = ReachDesk(self.store, Deliverer(), clock=lambda: self.now, already_told=told)

    def queue(self, **kw):
        event = ReachEvent(**{**dict(source="ticket", topic="kael", headline=NEWS, owed=True, dedupe_key="ticket:1:x"), **kw})
        assert self.desk.reach_out(event) == "queued"

    def later(self):
        self.busy, self.now = False, self.now + timedelta(minutes=6)
        return self.desk.tick()


def test_told_meanwhile_the_held_answer_is_not_sent_again():
    w = World(lambda r: True)
    w.queue()
    out = w.later()
    assert w.sent == [] and out["dropped"] == 1 and out["sent"] == 0
    held = next(iter(w.store.rows.values()))
    assert (held.status, held.reason) == ("dropped", TOLD_MEANWHILE)
    assert w.desk.tick()["sent"] == 0 and w.sent == [], "and never later"


@pytest.mark.parametrize("answer", [False, RuntimeError("jev is down")])
def test_not_told_or_unknown_it_goes_once(answer):
    def told(r):
        if isinstance(answer, Exception):
            raise answer
        return answer

    w = World(told)
    w.queue()
    assert w.later()["sent"] == 1 and w.sent == [NEWS]
    w.desk.tick()
    assert w.sent == [NEWS]


def test_nothing_is_asked_while_it_still_has_to_wait_and_a_first_send_is_never_asked():
    w = World(lambda r: True)
    w.queue()
    w.desk.tick()
    assert w.asked == [], "not due yet"
    w.busy = False
    assert w.desk.reach_out(ReachEvent(source="ticket", topic="kael", headline="fresh", owed=True, dedupe_key="ticket:2:x")) == "sent"
    assert w.asked == [], "nothing was held, so there was no meanwhile"
