"""#324, 12/25: which of his lines, and how much of her replies, the extraction model gets to read.

An exchange used to be left out for one opening word: a line that began like a memory probe, her answer to "hey", a wish
that began with "what". So did the middle of a long plan. Every test here holds both sides:
what must now come through, and what must still stay out. Made-up people and places (the repo is public)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from aerys_v2.workers import extraction as ex
from aerys_v2.workers.extraction import LlmReply, quoted_observations, run_live_extraction, transcript_turns
from test_extraction import CHRIS, FakeConn, FakeLlm, cut_off, lease_conn, row

T0 = datetime(2026, 12, 20, 15, 0, tzinfo=timezone.utc)


def msg(content, reply=None, at=T0, **kw):
    return {"id": content[:12], "content": content, "reply": reply, "created_at": at, "speaker_name": "Alex", **kw}


def group(*messages):
    return {"person_id": CHRIS, "messages": list(messages), "privacy_level": "private", "source_platform": "discord_dm",
            "latest": messages[-1]}


def obs(key, value, quote, **kw):
    return {"key_label": key, "value_text": value, "source_text": quote, "context": "", "event_date": "",
            "privacy_level": "private", "replaces": "", **kw}


def live(rows, *replies, **kw):
    """One live pass over v2_turns rows: (summary, the memory rows written, the model's double)."""
    staging = lease_conn(holder="brain", routes=[("FROM v2_turns", rows)])
    write = FakeConn([("RETURNING id", [("n1",)]), ("FROM memories", [])])
    llm = FakeLlm([r if isinstance(r, LlmReply) else json.dumps(r) for r in replies])
    summary = run_live_extraction(FakeConn(), staging, write, llm, lambda t: [0.5], **kw)
    return summary, [p for s, p in write.calls if s.lstrip().startswith("INSERT INTO memories")], llm


# ---- items 2 and 3: a probe or a greeting is his line alone, and only when it is nothing else -----------------------

MORE_THAN_A_PROBE = [
    "memory test results came back, my mom has early dementia",
    "Do you remember my friend Sam? He got engaged",
    "Just say no to the dentist, Jenna told me",
    "Testing the memory foam mattress, I love it",
    "do you know my birthday and I also got promoted",
    "do you remember my friend Sam he got engaged",
    "Recall test. My sister Jenna had her baby on Friday",
    "Memory test: mom scored 12 out of 30",
    "Jenna has the flu, do you know the dosage",
    "do you remember what my truck is? just say yes or no, I just bought a Ram 1500, didn't I?",
]
ONLY_A_PROBE = [
    "Do you remember my friend Sam?", "do you know my birthday? just say yes or no", "Memory test: favorite drink",
    "Memory test: what's my dog's name?", "Testing your memory", "Just say no", "What do you know about me?",
    "hey Aerys, without telling me what it is, can you confirm that you know what car i drive? don\u2019t tell me what it is",
    "hey", "hello world",
]


def test_only_a_line_that_is_nothing_but_a_probe_is_left_out():
    assert [t for t in MORE_THAN_A_PROBE if ex.test_shaped(t)] == []
    assert [t for t in ONLY_A_PROBE if not ex.test_shaped(t)] == []
    shown = transcript_turns(group(*(msg(t) for t in MORE_THAN_A_PROBE + ONLY_A_PROBE)))
    assert [t["content"] for t in shown] == MORE_THAN_A_PROBE


def test_news_behind_a_probe_is_an_asking_line_whose_facts_are_judged():
    line = "Do you remember my friend Sam? He got engaged"
    g = group(msg(line))
    assert [t["role"] for t in transcript_turns(g)] == ["context"]
    fact = obs("relationship.sam", "His friend Sam got engaged", "He got engaged")
    asked = []

    def stated(message, facts):
        asked.append((message, facts))
        return [0.95]
    assert len(quoted_observations([dict(fact)], g, {}, stated)) == 1 and asked == [(line, [fact["value_text"]])]
    assert quoted_observations([dict(fact)], g, {}, lambda message, facts: [0.1]) == []
    assert quoted_observations([dict(fact)], g, {}, None) == []


def test_her_promise_after_a_bare_greeting_is_kept_and_his_hey_is_not_shown():
    reply = "Morning! I'll check on the furnace part and tell you by noon."
    summary, written, llm = live(
        [row(CHRIS, "hey", platform="discord_dm", reply=reply)],
        [obs("aerys.promised.furnace", "Aerys promised to check on the furnace part by noon", "I'll check on the furnace part"),
         obs("user.greeting", "Says hey", "hey")])
    assert [p["key_label"] for p in written] == ["aerys.promised.furnace"]
    assert "[Aerys]: Morning!" in llm.calls[0][1] and "]: hey" not in llm.calls[0][1]


def test_what_she_recites_to_a_probe_is_never_shown_but_her_answer_to_a_greeting_is():
    """A fact he deleted could otherwise come back as something she told him: a probe is where she recites."""
    g = group(msg("do you know my favorite drink?", reply="Hibiscus tea."),
              msg("hey", reply="Morning! I'll check on the furnace part and tell you by noon."))
    assert [(t["role"], t["content"][:8]) for t in transcript_turns(g)] == [("aerys", "Morning!")]
    his = obs("interest.beverage", "Favorite drink is hibiscus tea", "Hibiscus tea")
    assert quoted_observations([his], g, {}, lambda m, f: [1.0]) == []


# ---- item 75: a statement that only opens like a question ----------------------------------------------------------

STATEMENTS = [
    "What I really want for Christmas is a new telescope", "When I was ten we lived in Ohio",
    "Would love to visit Japan someday", "Could use a new pair of running shoes, I'm a size 11",
    "How I take my coffee is black with sugar", "What he wants is a quiet dinner", "When we moved here I had two dogs",
    "When I\u2019m tired I like tea",
]
REAL_QUESTIONS = [
    "Can Rowan drive", "Could Sam drive us", "Would Jenna mind", "would he like tea", "could it rain", "what I should buy",
    "how my sister is doing", "how my little sister is doing", "what he is doing", "how I get to the station",
    "where my keys are", "when my appointment is", "when I get there should I call", "when he calls what do I say",
    "when we get there do we need tickets", "when he said he was coming", "how I know my dad is coming",
    "What I want to know is where my keys are", "what she is allergic to", "what he wants for dinner",
    "What I really want for Christmas is a new telescope, can you tell Sam", "Would love to know what he said",
    "what kind of dog does he have", "how many people are coming", "What I really want is a new telescope?",
    "When I was ten, where did we live",
]


def test_a_statement_that_opens_like_a_question_is_a_statement_and_a_question_is_not():
    assert [t for t in STATEMENTS if ex.question_shaped(t)] == []
    assert [t for t in REAL_QUESTIONS if not ex.question_shaped(t)] == []


def test_a_wish_and_a_childhood_home_are_kept_with_the_check_off_and_a_question_never_is():
    summary, written, _ = live(
        [row(CHRIS, STATEMENTS[0], id="1", platform="discord_dm"), row(CHRIS, STATEMENTS[1], id="2", platform="discord_dm"),
         row(CHRIS, "what he wants for dinner is still a secret, would Jenna mind pizza?", id="3", platform="discord_dm")],
        [obs("preference.gift", "Wants a new telescope for Christmas", STATEMENTS[0]),
         obs("event.childhood", "Lived in Ohio at age ten", STATEMENTS[1], event_date="2001"),
         obs("preference.food.pizza", "Jenna doesn't mind pizza", "Jenna mind pizza")])
    assert [(p["key_label"], p["event_date"]) for p in written] == [("preference.gift", None), ("event.childhood", "2001")]


def test_her_remember_tool_takes_the_same_statements():
    from aerys_v2.tools.remember import QUESTION_REFUSAL, refusal_for

    assert refusal_for(STATEMENTS[0]) is None and refusal_for("would Jenna mind") == QUESTION_REFUSAL


# ---- item 16: her long replies, whole --------------------------------------------------------------------------------

def plan(days):
    """A long plan: one paragraph a day, about 900 letters each, every one with a fact of its own."""
    filler = "Take the early train and leave the bags at the desk. " * 16
    return "\n\n".join(f"Day {d}: the museum in Sample Town number {d} opens at {d + 7}. {filler}" for d in range(1, days + 1))


def test_every_day_of_a_long_plan_reaches_the_model():
    reply = plan(7)
    assert len(reply) > 6000
    summary, written, llm = live(
        [row(CHRIS, "Plan me a week away.", platform="discord_dm", reply=reply)],
        [obs("aerys.told.trip_day_4", "Aerys told him the day 4 museum opens at 11",
             "Day 4: the museum in Sample Town number 4 opens at 11")])
    shown = llm.calls[0][1]
    assert all(f"Day {d}: the museum" in shown for d in range(1, 8)) and "omitted" not in shown
    assert [p["key_label"] for p in written] == ["aerys.told.trip_day_4"]


def test_one_long_reply_whose_answer_is_cut_off_is_read_in_two_halves():
    """Shown whole, a single reply can hold more facts than an answer has room for: alone it used to hold the line."""
    reply = plan(12)
    rows = [row(CHRIS, "hey", platform="discord_dm", reply=reply)]          # his line is left out: one message stands alone
    halves = [[obs("aerys.told.trip_day_2", "Aerys told him the day 2 museum opens at 9", "Day 2: the museum in Sample Town number 2 opens at 9")],
              [obs("aerys.told.trip_day_11", "Aerys told him the day 11 museum opens at 18", "Day 11: the museum in Sample Town number 11 opens at 18")]]
    summary, written, llm = live(rows, cut_off('[{"key'), cut_off('[{"key'), *halves)
    stats = summary["sources"]["v2_turns"]
    assert [p["key_label"] for p in written] == ["aerys.told.trip_day_2", "aerys.told.trip_day_11"]
    assert (stats["splits"], stats["parse_failures"]) == (1, 0) and stats["watermark"] == rows[0][6]
    first, second = llm.calls[2][1], llm.calls[3][1]
    assert "Day 1:" in first and "Day 12:" not in first and "Day 12:" in second and "Day 1:" not in second
    for d in range(1, 13):
        assert (f"Day {d}: the museum" in first) != (f"Day {d}: the museum" in second)          # nothing lost, nothing twice


def test_a_reply_that_can_never_be_read_still_holds_the_line_and_stops_soon():
    rows = [row(CHRIS, "hey", platform="discord_dm", reply=plan(12))]
    summary, written, llm = live(rows, *[cut_off("[{")] * 200)
    stats = summary["sources"]["v2_turns"]
    assert stats["parse_failures"] == 1 and written == [] and stats["watermark"] != rows[0][6]
    assert len(llm.calls) < 40                                    # it halves towards one sentence, never sweeps them all


@pytest.mark.parametrize("his", ["One. Two. Three.", "a line\nanother line"])
def test_his_own_line_is_never_cut_in_two(his):
    assert ex._halves([msg(his) | {"role": "him"}]) is None
    assert ex._halves([msg(his) | {"role": "aerys"}]) is not None
    assert ex._halves([msg("one sentence only") | {"role": "aerys"}]) is None
    two = [msg("a", at=T0), msg("b", at=T0 + timedelta(seconds=1))]
    assert ex._halves(two) == (two[:1], two[1:])
