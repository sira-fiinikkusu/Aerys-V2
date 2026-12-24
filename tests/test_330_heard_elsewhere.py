"""#330 (12/23): a wake word that went off by itself brought in "bring X a coffee next time". The judge heard it as said to
another person, but the slower router decided and never heard that, and it became a chore. Now she is told, and judges."""
import json

import pytest

from aerys_v2 import factory
from aerys_v2.ambient import AMBIENT_QUIET_MARKER
from aerys_v2.reflex import LAST_REFLEX, LiveReflexRecord, WithoutWords, heard_elsewhere
from aerys_v2.router import RouteDecision
from aerys_v2.service import DROPPED_UNADDRESSED_MARKER, ask
from test_330_quiet import ACK, HEARD, action_pass_system, action_turn
from test_action_orchestration import CHRIS, action_router, wait_until


def verdict(choice="another_person", background=.69, **more):
    return {"mode": "live", "jev": {"addressee": {"choice": choice, "background": background, "confidence": .3}},
            "decided_by": "router", **more}


@pytest.mark.parametrize("record,text,said_elsewhere", [
    (verdict(), "bring her a coffee next time", True),
    (verdict(background=.76), "I can't get it there.", True),
    (verdict(background=.59), "bring her a coffee next time", False),                        # not sure enough
    (verdict("request_to_assistant", .7), "turn that off", False), (verdict("fragment_nobody", .9), "and then", False),
    (verdict(), "Aerys, bring her a coffee", False), (verdict(), "Eris bring her a coffee", False),    # her name, any spelling
    (verdict(unaddressed_bypass="short_followup"), "thank you, sweetheart", False),        # right after a line of hers
    ({"jev": {"error": "timeout"}}, "x", False), ({"jev": {"addressee": {"choice": "another_person", "background": "?"}}}, "x", False),
    (None, "x", False)])
def test_when_a_line_counts_as_said_to_someone_else(record, text, said_elsewhere):
    assert heard_elsewhere(record, text) is said_elsewhere


def with_verdict(monkeypatch, record):
    """The real voice path, with a router that leaves the judge's record as the live one does."""
    import test_action_orchestration as t

    def router(text):
        LAST_REFLEX.set(LiveReflexRecord(record, None, {}))
        return action_router(text)
    monkeypatch.setattr(t, "action_router", router)


def test_she_judges_before_anything_is_said_and_may_let_it_pass(monkeypatch):
    with_verdict(monkeypatch, verdict())
    out, followups, turns, msgs, _ = action_turn(monkeypatch, "<<QUIET>>", ambient=False)
    assert out == "" and followups == [] and msgs == [], "not even the router's friendly first line"
    row = json.dumps(turns[-1], default=str)
    assert AMBIENT_QUIET_MARKER in turns[-1]["degraded"] and HEARD not in row
    assert "heard_elsewhere" in row and "0.69" in row, "why it was let pass can be looked up, without the words"


def test_if_it_was_for_her_she_does_it_as_ever(monkeypatch):
    with_verdict(monkeypatch, verdict())
    out, followups, turns, msgs, took = action_turn(monkeypatch, "Sent it.", ambient=False, tool="send_message", think=.4, work=.3)
    assert took >= .4, "the short line waits for her own judgment"
    assert out == ACK and [f[0] for f in followups] == ["Sent it."] and len(msgs) == 2
    assert turns[-1]["input_text"] == HEARD


def test_she_may_ask_whether_it_was_for_her(monkeypatch):
    with_verdict(monkeypatch, verdict())
    out, followups, _, msgs, _ = action_turn(monkeypatch, "Was that for me?", ambient=False)
    assert out == "" and [f[0] for f in followups] == ["Was that for me?"] and len(msgs) == 2


@pytest.mark.parametrize("record", [verdict("request_to_assistant", .1), verdict(command={"action": "turn_on"}, silent_ack=True)])
def test_an_ordinary_command_is_exactly_as_before(monkeypatch, record):
    """A request to her hears the short line at once; a plain device command the code carries out is not second-guessed."""
    with_verdict(monkeypatch, record)
    out, _, turns, _, took = action_turn(monkeypatch, "It's off.", tool="home_control", think=.6, ambient=False)
    assert took < .5 and turns[-1]["input_text"] == HEARD and out == ("" if record.get("command") else ACK)


# ── what she is told ───────────────────────────────────────────────────────────────────────────────────────────────

def test_she_is_told_only_what_is_true():
    head = factory.HEARD_ELSEWHERE_OVERLAY[:60]
    woken = action_pass_system("On it.", ambient=True, heard_elsewhere=True, woken=True)
    assert head in woken and factory.HEARD_ELSEWHERE_WOKEN in woken and factory.AMBIENT_QUIET_ACTION_OVERLAY not in woken
    room = action_pass_system("On it.", ambient=True, heard_elsewhere=True, woken=False)
    assert head in room and factory.HEARD_ELSEWHERE_WOKEN not in room and factory.AMBIENT_QUIET_ACTION_OVERLAY in room
    for other in ({}, {"ambient": True}, {"ambient": True, "heard_elsewhere": True, "surface": "lens"}):
        assert head not in action_pass_system("On it.", **other)
    assert "{" not in woken[woken.index(head):]
    assert "Nobody said your name" not in woken, "the wake word IS her name and is seldom in the transcript"
    for unsure in (woken, room):
        assert "you have already said" not in unsure and "don't ask one" not in unsure and "they can answer you" in unsure
    plain = action_pass_system("On it.")
    assert "you have already said, out loud: 'On it.'" in plain and "don't ask one" in plain


# ── a line that wasn't for her keeps no words, and keeps its scores ─────────────────────────────────────────────────

def test_a_dropped_line_keeps_its_scores_and_none_of_its_words():
    from aerys_v2.factory import build_graph
    from test_action_orchestration import fake_model
    rec = verdict(background=.95, unaddressed_score=.95, router={"ack": "Noted, " + HEARD, "route": "chat"}, ack=HEARD)

    def router(text):
        LAST_REFLEX.set(LiveReflexRecord(rec, None, {}))
        return RouteDecision(route="chat", ack="", tier="fast", unaddressed=True, unaddressed_strong=True)
    rows = []
    out = ask(build_graph(fake_model("never"), soul="s"), HEARD, identity={**CHRIS, "voice": True, "device_id": "d"},
              thread_id="voice:x", router=router, action_graph=object(), record_turn=rows.append,
              drop_unaddressed=True, activity_registry={})
    wait_until(lambda: rows)
    assert out == "" and DROPPED_UNADDRESSED_MARKER in rows[0]["degraded"]
    kept = json.dumps(rows[0], default=str)
    assert HEARD not in kept and "0.95" in kept and '"another_person"' in kept.replace('\\"', '"')


def test_the_scores_survive_but_no_line_written_about_the_words():
    rec = LiveReflexRecord(verdict(router={"ack": "about her coffee", "tier": "fast"}, ack="about her coffee"), None, {})
    assert "coffee" in json.dumps(rec.collect())
    kept = WithoutWords(rec).collect()
    assert "coffee" in json.dumps(rec.collect()), "the live record itself is untouched"
    assert "coffee" not in json.dumps(kept) and kept["router"]["tier"] == "fast" and kept["jev"]["addressee"]["background"] == .69
