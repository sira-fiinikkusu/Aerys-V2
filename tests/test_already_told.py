"""#341: a ticket answer held while the room was busy isn't sent again when she told him herself meanwhile."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from aerys_v2 import already_told as at
from aerys_v2.reach import TOLD_IN_PART, TOLD_MEANWHILE, Delivery, MemoryReachStore, ReachDesk, ReachEvent

NOW = datetime(2026, 11, 9, 19, 0, tzinfo=timezone.utc)      # Monday 2 PM Eastern
NEWS = "Kael fixed the hallway frame. Its plug had come loose."


def answers(**scores):
    """Scores as Jev returns them; "nothing else was reported" unless a case says otherwise."""
    for k in [k for k in scores if k.startswith("told_")]:
        scores.setdefault(k.replace("told_", "more_"), 0.1)
    return {k: SimpleNamespace(noul=v) for k, v in scores.items()}


@pytest.mark.parametrize("scores, want", [
    (dict(needs_him=0.1, told_0=0.9, step_0=0.0), "all"),              # she gave the news, nothing for him to do
    (dict(needs_him=0.9, told_0=0.9, step_0=0.9), "all"),              # the news and his step
    (dict(needs_him=0.9, told_0=0.9, step_0=0.1), "step"),             # his step was left out
    (dict(needs_him=0.5, told_0=0.9, step_0=0.1), "step"),             # unsure whether there is a step
    (dict(needs_him=0.1, told_0=0.9, step_0=0.0, more_0=0.9), "part"),    # a second finding she left out
    (dict(needs_him=0.1, told_0=0.9, step_0=0.0, more_0=0.5), "part"),    # unsure whether there is one
    (dict(needs_him=0.1, told_0=0.9, step_0=0.0, more_0=None), "part"),   # a missing score is never a yes
    (dict(told_0=0.9, step_0=0.1), "step"),
    (dict(needs_him=float("nan"), told_0=0.9, step_0=0.1), "step"),
    (dict(needs_him=0.1, told_0=0.5, step_0=0.0), ""),                 # unsure whether she told him
    (dict(needs_him=0.1, told_0=0.1, step_0=0.9), ""),
    (dict(needs_him=0.1, told_0=True, step_0=0.9), ""),
    (dict(needs_him=0.1, step_0=0.9), ""),
])
def test_the_rule(scores, want):
    assert at.told(answers(**scores), [True], [True]) == want
    if want == "all":
        assert at.told(answers(**scores), [False], [True]) == "part", "a link, a figure or a long write-up is still owed"
        stopped = at.told(answers(**scores), [True], [False])
        assert stopped == ("step" if scores["needs_him"] > at.NO else "part"), "she was stopped: he may have missed it"


def test_one_reply_has_to_carry_all_of_it():
    split = answers(needs_him=0.9, told_0=0.9, step_0=0.1, told_1=0.1, step_1=0.9)
    assert at.told(split, [True, True], [True, True]) == "step"
    assert at.told(answers(needs_him=0.1, told_0=0.9, step_0=0.1, more_0=0.9, told_1=0.9, step_1=0.1), [True, True], [True, True]) == "all"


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
        return [r if len(r) == 5 else (*r, "discord_dm", "dm", NOW + timedelta(minutes=1)) for r in replies]
    return at.already_told_for(SimpleNamespace(), client=jev, read=read)


def test_what_is_asked():
    jev, reads = Jev(needs_him=0.1, told_0=0.9, step_0=0.1), []
    fn = check(jev, [("morning", "Kael fixed the frame, its plug was loose.")], reads)
    assert fn(row(headline="Kael got back to me; it's on Discord.", detail=NEWS)) == "all"
    state, questions = jev.calls[0]
    assert state["message"] == NEWS and reads == [NOW]
    assert state["replies"] == {"reply_0": {"he_said": "morning", "she_said": "Kael fixed the frame, its plug was loose."}}
    assert set(questions) == {"needs_him", "told_0", "step_0", "more_0"}


def test_when_nothing_is_asked_it_goes():
    jev = Jev(needs_him=0.1, told_0=0.9, step_0=0.9)
    assert check(jev, [])(row()) == "", "she said nothing to him since"
    assert check(jev, [("a", "b")])(row(source="home-job")) == "", "only ticket answers"
    assert jev.calls == []
    assert check(jev, [("a", "b")])(row(detail="x" * (at.MESSAGE_MAX + 1))) == "part", "a long write-up is still owed"
    assert at.already_told_for(SimpleNamespace(typesafe_api_key=None, database_url="x")) is None


def test_a_link_or_path_she_didnt_send_is_still_owed():
    jev = Jev(needs_him=0.1, told_0=0.9, step_0=0.1)
    news = "The page is up: https://example.com/p1 and the file is ~/notes/p1.md"
    assert check(jev, [("", "Kael finished your page.")])(row(headline=news)) == "part"
    assert check(jev, [("", "It's up: https://example.com/p1 and ~/notes/p1.md")])(row(headline=news)) == "all"


@pytest.mark.parametrize("reply, want", [
    ("Kael ordered the part.", "part"),
    ("Kael ordered the part, it's $84.", "part"),
    ("Kael ordered the part: $84, here Thursday.", "all"),
])
def test_a_price_or_a_day_she_left_out_is_still_owed(reply, want):
    jev = Jev(needs_him=0.1, told_0=0.9, step_0=0.1)
    assert check(jev, [("", reply)])(row(headline="(T-42) The part is ordered. It was $84 and arrives Thursday.")) == want


def test_a_reply_she_was_stopped_in_doesnt_count(monkeypatch):
    from aerys_v2 import speaker_redirect as sr

    monkeypatch.setattr(sr, "_HUSH_AT", {})
    began = NOW + timedelta(minutes=1)
    jev = Jev(needs_him=0.1, told_0=0.9, step_0=0.1)
    fn = check(jev, [("hey", "Kael fixed the frame.", "voice", "puck", began)])
    assert fn(row()) == "all"
    sr._HUSH_AT["puck"] = began.timestamp() - 5
    assert fn(row()) == "all", "stopped before this turn: it was heard"
    sr._HUSH_AT["puck"] = began.timestamp() + 5
    assert fn(row()) == "part", "he stopped her after it began: in writing, not aloud again"


def test_the_read_is_only_what_reached_him():
    for part in ("person_id = %s::uuid", "started_at > %s", "channel IN ('voice', 'discord_dm', 'telegram_dm', 'desk')",
                 "error IS NULL", "voice_owner_assumed", "voice_unplaced", "COALESCE(emitted_reply, '') <> ''"):
        assert part in at.REPLIES_SQL


def test_the_real_read_and_its_wiring(monkeypatch):
    import psycopg

    from aerys_v2 import test_bodies

    seen = {}

    class Conn:
        read_only = False

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params):
            seen.update(sql=sql, params=params, read_only=self.read_only)
            return SimpleNamespace(fetchall=lambda: [("hey", "Kael fixed the frame.", "desk", None, NOW)])

    monkeypatch.setattr(psycopg, "connect", lambda url, **kw: (seen.update(kw), Conn())[1])
    monkeypatch.setattr(test_bodies, "patterns_for", lambda s: ["test-%"])
    settings = SimpleNamespace(database_url="postgresql://x", owner_person_id="me")
    fn = at.already_told_for(settings, client=Jev(needs_him=0.1, told_0=0.9, step_0=0.1))
    assert fn(row()) == "all"
    assert seen["sql"] == at.REPLIES_SQL and seen["params"] == ("me", NOW, ["test-%"], at.REPLIES_MAX)
    assert seen["read_only"] is True and "statement_timeout" in seen["options"]


def test_the_desk_gets_the_check(monkeypatch):
    import inspect

    from aerys_v2 import kael_line

    assert "already_told=already_told_for(settings)" in inspect.getsource(kael_line.reach_desk_for)


class World:
    """The desk with a room that can be busy, and a clock that moves."""

    def __init__(self, already_told):
        self.now, self.busy, self.sent, self.asked = NOW, True, [], []
        world = self

        class Deliverer:
            text_surface, notify = "discord", None

            def take_rest(self):
                return None

            def deliver(self, r, decision):
                if world.busy:
                    return Delivery("busy", "device:kitchen")
                aloud = decision.voice == "ok"
                world.sent.append(({"ok": "aloud", "reroute": "text"}.get(decision.voice, decision.voice), decision.silent, r.headline))
                return Delivery("sent", "device:kitchen", spoken=aloud, texted=not aloud)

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
    w = World(lambda r: "all")
    w.queue()
    out = w.later()
    assert w.sent == [] and out["dropped"] == 1 and out["sent"] == 0
    held = next(iter(w.store.rows.values()))
    assert (held.status, held.reason) == ("dropped", TOLD_MEANWHILE)
    assert w.desk.tick()["sent"] == 0 and w.sent == [], "and never later"


def test_told_in_part_the_whole_answer_goes_in_writing_and_never_aloud():
    w = World(lambda r: "part")
    w.queue()
    assert w.later()["sent"] == 1 and w.sent == [("text", True, NEWS)]
    w.now += timedelta(minutes=30)
    w.desk.tick()
    assert len(w.sent) == 1 and "gist" in TOLD_IN_PART


def test_a_step_she_left_out_buzzes_his_phone_and_the_morning_brief_never_repeats_either():
    from aerys_v2.reach import told_quietly

    w = World(lambda r: "step")
    w.queue()
    w.later()
    assert w.sent == [("notify", False, NEWS)]
    w = World(lambda r: "part")
    w.queue()
    w.later()
    quiet = w.store.sent_quietly(NOW)
    assert [r.headline for r in quiet] == [NEWS] and told_quietly(quiet) == []


def test_at_night_the_quiet_decision_stands_even_for_a_step():
    w = World(lambda r: "step")
    w.queue()
    w.desk.quiet = lambda now: True
    w.later()
    assert w.sent == [("text", True, NEWS)]


@pytest.mark.parametrize("answer", ["", None, RuntimeError("jev is down")])
def test_not_told_or_unknown_it_goes_once(answer):
    def told(r):
        if isinstance(answer, Exception):
            raise answer
        return answer

    w = World(told)
    w.queue()
    assert w.later()["sent"] == 1 and w.sent == [("aloud", False, NEWS)]
    w.desk.tick()
    assert w.sent == [("aloud", False, NEWS)]


def test_nothing_is_asked_while_it_still_has_to_wait_and_a_first_send_is_never_asked():
    w = World(lambda r: "all")
    w.queue()
    w.desk.tick()
    assert w.asked == [], "not due yet"
    w.busy = False
    assert w.desk.reach_out(ReachEvent(source="ticket", topic="kael", headline="fresh", owed=True, dedupe_key="ticket:2:x")) == "sent"
    assert w.asked == [], "nothing was held, so there was no meanwhile"
