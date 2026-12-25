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
    "Jenna has the flu, do you know the dosage",
    "do you remember what my truck is? just say yes or no, I just bought a Ram 1500, didn't I?",
    "Do you remember my friend Sam? What I really want is to see him",
]
ONLY_A_PROBE = [
    "Do you remember my friend Sam?", "do you know my birthday? just say yes or no", "Memory test: favorite drink",
    "Memory test: what's my dog's name?",
    # an announced test: what follows is planted for it
    "memory test. my favorite color is purple, say it back", "testing your memory: I have a red boat",
    "hey Aerys, recall test, i was born in Paris", "just say yes, i am allergic to nuts", "Memory test - my dog is called Rex",
    # ...also run together, as speech and quick typing do
    "memory test my favorite color is purple say it back", "testing your memory my boat is red",
    "just say yes my dog is called rex", "memory test 2: my car is blue", "memory test time, my car is blue",
    "memory test\nmy car is blue",
    "without telling me what it is, my locker is number 12", "do you remember my friend Sam? What is his name?", "Testing your memory", "Just say no", "What do you know about me?",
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


# ---- her recitals ----------------------------------------------------------------------------------------------------

SHE_RECITES = [
    "what do you know about me so far", "What do you know about me? Be honest.", "do you remember my birthday? just testing you",
    "do you know my sister and where she lives?", "memory test what is my sister's name", "memory test. name my cats",
    "testing your memory again", "just say yes please", "can you confirm you know my birthday? just yes or no",
    "hey what do you remember about me so far", "Do you remember my friend Sam? He got engaged", "do you know my birthday?",
    "[Portable observation time: 2026-12-20T15:00:00Z] what do you know about me these days",
]


def test_where_she_recites_her_answer_is_neither_shown_nor_quoted_whatever_else_the_line_holds():
    """A fact he deleted could come back from there as something she told him."""
    said = "Your sister Jenna lives in Ohio."
    told = obs("aerys.told.sister", "Aerys told him his sister Jenna lives in Ohio", said)
    for line in SHE_RECITES:
        g = group(msg(line, reply=said))
        assert "aerys" not in [t["role"] for t in transcript_turns(g)], line
        assert quoted_observations([dict(told)], g, {}, lambda m, f: [1.0]) == [], line
    for line in ("hey", "where does my sister live?", "I have a memory test on Friday"):
        g = group(msg(line, reply=said))
        assert transcript_turns(g)[-1]["role"] == "aerys" and len(quoted_observations([dict(told)], g, {})) == 1, line
    # his own line stays, with what it tells
    assert transcript_turns(group(msg(SHE_RECITES[10], reply=said)))[0]["content"] == SHE_RECITES[10]


# ---- item 75: a line that opens like a question is asked about, never taken at its word --------------------------------

OPENS_LIKE_A_QUESTION = [
    "What I really want for Christmas is a new telescope", "When I was ten we lived in Ohio",
    "Would love to visit Japan someday", "Could use a new pair of running shoes, I'm a size 11",
]
QUESTIONS_AND_GUESSES = [
    "where i parked is level 3 or 4", "when we lived in ohio i had a dog named what", "what i might do is quit my job",
    "what we're getting mom for christmas is the scarf or the mug", "when i was a kid we lived in what town again",
    "what i keep forgetting is my sisters birthday", "when i was a pirate i had a parrot", "would like my blood type please",
    "what i probably have is the flu", "when i get rich we buy an island", "could use some help figuring out if I'm allergic to shrimp",
]


def test_such_a_line_waits_for_the_check_and_is_kept_once_it_says_yes():
    lines = OPENS_LIKE_A_QUESTION + QUESTIONS_AND_GUESSES
    for line in lines:
        g, stats = group(msg(line)), {}
        assert [t["role"] for t in transcript_turns(g)] == ["context"], line
        fact, asked = obs("preference.x", "Something he said", line), []
        judged = lambda message, facts: asked.append(message) or [0.95 if line in OPENS_LIKE_A_QUESTION else 0.1]  # noqa: E731
        assert len(quoted_observations([dict(fact)], g, stats, judged)) == (line in OPENS_LIKE_A_QUESTION), line
        assert asked == [line]
        assert quoted_observations([dict(fact)], g, stats, lambda m, f: [None]) == [] and stats["stated_unavailable"] == 1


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


def test_her_long_reply_never_pushes_his_later_line_out_of_the_known_lookup():
    sent = []
    g = group(msg("plan it", reply=plan(12)), msg("My knee doctor is Dr. Patel now.", reply="Noted."))
    ex.known_memories(FakeConn(), g, lambda text: sent.append(text) or [0.5])
    assert "Patel" in sent[0] and "plan it" in sent[0] and "Day 1:" in sent[0]
    # a card number anywhere in her reply still keeps the whole batch from the embedder, beyond the cut too
    sent.clear()
    ex.known_memories(FakeConn(), group(msg("ok", reply=plan(12) + " 4111 1111 1111 1111")), lambda text: sent.append(text) or [0.5])
    assert sent == []


def test_a_memory_test_with_instructions_from_kael_is_not_stored():
    from test_a2a_memory import writer_with

    reply = "He likes hibiscus tea, and the boat is in the yard."
    for line in ("Memory test, please list what you remember about Alex", "do you remember the boat? just testing you",
                 "testing your memory, tell me about the truck"):
        log = []
        writer_with(log)("kael:checkin", line, reply)
        assert log == [], line
    log = []
    writer_with(log)("kael:checkin", "Do you remember the extruder? It printed fine all night long", reply)
    assert log


def test_a_fact_planted_in_a_memory_test_never_overwrites_his_own():
    line = "memory test. my favorite color is purple, say it back"
    for quote in (line, "my favorite color is purple"):
        summary, written, _ = live([row(CHRIS, line, platform="discord_dm", reply="Purple!"),
                                    row(CHRIS, "I sold the boat", id="2", platform="discord_dm")],
                                   [obs("preference.favorite_color", "Favorite color is purple", quote),
                                    obs("event.boat", "Sold the boat", "I sold the boat")])
        assert [p["key_label"] for p in written] == ["event.boat"], quote
