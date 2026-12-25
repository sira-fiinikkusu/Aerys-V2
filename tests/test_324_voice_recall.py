"""#324: her long-term memory in a spoken conversation (voice_recall.py).

First model pass: the profile and what the sentence's own words find, in one trip to the database, no embedding call.
Later passes: the full recall, once. Only for a voice the recognizer placed. The rig is the real stack
(test_warm_start.Stack: the builders cli --serve uses, service.ask from the door) on a stand-in memories database; the
SQL itself was run on a real Postgres."""
import contextlib
import json
import logging
import re
import threading
from datetime import datetime, timezone

import psycopg
import pytest

pytest.importorskip("langchain.agents")
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool

from aerys_v2 import factory, service, voice_recall
from aerys_v2.config import Settings
from aerys_v2.router import RouteDecision
from aerys_v2.services import context, household as hh
from aerys_v2.services.context import MEMORIES_HEAD, RECALLED, WordRecall, build_word_context
from aerys_v2.services.household import HOUSEHOLD_SQL, HOUSEHOLD_WORDS_SQL
from aerys_v2.services.memory import MEMORY_WORDS_SQL, RETRIEVE_LIMIT, recall_words
from test_voice_router_parallel import Script
from test_warm_start import CHRIS as OWNER, Kept, SAM, SAT, Stack, VOICE

JENNA = "44444444-1111-4111-8111-111111111111"
T0 = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
ASKED = "What did I want for my birthday?"
SURE_SAM = {"id": "sam", "confidence": 0.9, "demoted": False}


def read(messages) -> str:
    """A prompt as she reads it: every text in it, in order."""
    return "\n".join(m.content if isinstance(m.content, str) else "".join(b.get("text", "") for b in m.content)
                     for m in messages)


class Streams(Script):
    """Script, with its answer written piece by piece as the live model does."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        out = self.reply(messages, False)
        for piece in ([out.content[i:i + 6] for i in range(0, len(out.content), 6)] or [""]):
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece, tool_call_chunks=[
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": 0} for c in out.tool_calls]))


# ---- a stand-in memories database --------------------------------------------------------------------------------

class Rows:
    def __init__(self, rows=(), error=None):
        self.rows, self.error = list(rows), error

    def fetchall(self):
        if self.error:
            raise psycopg.ProgrammingError("the last operation didn't produce a result")
        return self.rows


class Db:
    """Two people's rows. Answers by person and level, as the real statements do; keeps what it was asked."""
    MEMORIES = [("p-sam", SAM, "remember.gift: Sam wants a telescope for his birthday", "private"),
                ("s-sam", SAM, "event.party: Sam's birthday party is at the lake", "public"),
                ("p-jenna", JENNA, "remember.gift: Jenna wants a kayak for her birthday", "private")]

    def __init__(self, fail=None, away=False):
        self.fail, self.away, self.log, self.trips = fail, away, [], 0

    @contextlib.contextmanager
    def reading(self, _url):
        if self.away:
            self.log.append(("connect", None))
            raise psycopg.OperationalError("away")
        yield self

    @contextlib.contextmanager
    def pipeline(self):
        self.trips += 1
        self.broken = None
        yield
        if self.broken:
            raise self.broken

    def execute(self, sql, params=None):
        self.log.append((sql, params))
        if "core_claim" in sql:
            return Rows([(1, "basic.name", f"Name of {params['pid'][:4]}", "approved", True, 1.0, "P2", "all")])
        if "combined_score" not in sql:
            return Rows()
        by_words = "to_tsquery" in sql
        if by_words and self.fail:
            self.broken = self.fail
            return Rows(error=True)
        if "m.scope = 'household'" in sql:
            return Rows([("h1", JENNA, "pet.birthday: the cat's birthday is in May", "discord", "private", T0, 0.5,
                          "pet.birthday", None, "household")])
        how = "" if by_words else " (by meaning)"
        return Rows([(i, who, text + how, "discord", level, T0, 0.5, text.split(":")[0], None, None)
                     for i, who, text, level in self.MEMORIES
                     if who == params["person_id"] and level in params["levels"]])

    def count(self, needle):
        return sum(needle in sql for sql, _p in self.log)


@pytest.fixture
def world(monkeypatch):
    """The real stack over DB, with her model scripted: STEPS tool calls, then an answer. .prompts = what each pass read."""
    def build(db=None, steps=0, **settings):
        db = db or Db()
        monkeypatch.setattr(factory, "reading", db.reading)
        embedded = []
        monkeypatch.setattr(context, "embedder_from_settings", lambda s: lambda text: embedded.append(text) or [0.1])
        stack = Stack(monkeypatch, Kept(), **settings)
        stack.db, stack.embedded, stack.prompts, stack.rows, stack.steps = db, embedded, [], [], steps

        @tool
        def look(n: str) -> str:
            """Look."""
            return "seen"

        def reply(messages, early):
            stack.prompts.append(read(messages))
            done = 0
            for m in reversed(messages):
                if m.type == "human":
                    break
                done += m.type == "tool"
            if done < stack.steps:
                return AIMessage(content="", tool_calls=[{"id": f"c{done}", "name": "look", "args": {"n": str(done)}}])
            return AIMessage(content="A telescope. You told me in spring.")

        # Her real prompt builder and voice path; a scripted model and one harmless tool in place of the plan's.
        from aerys_v2.action_loop import AgentToolModels, build_agent_action_graph

        s = stack.settings
        model = Streams(reply=reply, log=[])
        rebuilt = build_agent_action_graph(
            AgentToolModels(model, (model, False)), "SOUL", [look], context_fn=factory.context_fn_for(s, profile_only=True),
            conversational_context_fn=factory.context_fn_for(s), context_trailing=True)
        rebuilt.voice_recall = getattr(stack.main, "voice_recall", None)        # as the real stack wired it
        stack.main = rebuilt
        return stack

    set_owner = factory._OWNER_ID
    yield build
    factory.set_owner_id(set_owner)
    hh._CURRENT = hh.Household()


def speak(stack, text=ASKED, *, who=SAM, name="Sam", speaker=SURE_SAM, route="chat", early=True, thread=None, sink=None,
          router=None, **extra):
    identity = {"user_id": who, "display_name": name, **VOICE, "speaker": speaker, **extra}
    if speaker is None:
        del identity["speaker"]
    token = service.VOICE_STREAM_SINK.set(sink or (lambda piece: None)) if early else None
    try:
        return service.ask(
            stack.chat, text, identity=identity, thread_id=thread or f"person:{who}",
            router=router or (lambda _t: RouteDecision(route=route, ack="On it.")), action_graph=stack.main,
            guest_action_graph=stack.main if who not in (OWNER, SAM, JENNA) else None,
            action_allowlist=frozenset({OWNER, SAM, JENNA}), record_turn=stack.rows.append,
            voice_router_parallel=early)
    finally:
        if token is not None:
            service.VOICE_STREAM_SINK.reset(token)


# ---- the two steps -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("early", [True, False])
def test_her_first_pass_has_what_the_words_found_and_asks_nothing_outside(world, early):
    stack = world()
    assert "telescope" in speak(stack, early=early)
    assert len(stack.prompts) == 1
    assert "Sam wants a telescope" in stack.prompts[0] and MEMORIES_HEAD in stack.prompts[0]
    assert "Name of 2222" in stack.prompts[0], "the profile is still there"
    assert stack.embedded == [] and stack.db.count("<=>") == 0
    assert stack.db.trips == 1 and stack.db.count("core_claim") == 1, "one round trip for the profile and the words"


def test_once_a_tool_ran_she_has_the_full_recall_looked_up_once_for_three_steps(world):
    stack = world(steps=3)
    speak(stack)
    assert len(stack.prompts) == 4
    assert "(by meaning)" not in stack.prompts[0]
    assert all("Sam wants a telescope for his birthday (by meaning)" in p for p in stack.prompts[1:])
    assert stack.embedded == [ASKED] and stack.db.count("<=>") == 1
    assert stack.db.count("to_tsquery") == 1


def test_the_block_reads_as_in_typed_talk_and_sits_behind_the_kept_opening(world):
    """The same words around it, and what changes from turn to turn never in the opening the service keeps."""
    stack = world(steps=1)
    speak(stack)
    by_words, full = stack.prompts
    head = "\n\n[What you know about this person]\n• Name of 2222\n\n" + MEMORIES_HEAD
    assert head in by_words and head in full
    seen = []
    build = factory._action_prompt_builder(
        "SOUL", charter="C", overlay="O", context_fn=lambda *a, **k: "PROFILE", family_notes_fn=None, room_context_fn=None,
        portable_context_fn=None, presence_fn=None, voice_room_fn=None, shared_surface_ids=None, context_trailing=True,
        conversational_context_fn=lambda *a, **k: "FULL")
    for recall in (None, voice_recall.TurnRecall(lambda *a, **k: WordRecall("BY WORDS", 1), 0.0)):
        conf = {"identity": {"user_id": SAM, **VOICE}, "thread_id": "person:x"}
        prompt, _s, _f = build([HumanMessage(content="hi")], {"configurable": {**conf, "voice_recall": recall}})
        seen.append(prompt)
    assert seen[0][0] == seen[1][0], "the opening is the same bytes with and without it"
    assert "PROFILE" in str(seen[0][1:]) and "BY WORDS" in str(seen[1][1:])


# ---- who gets it -------------------------------------------------------------------------------------------------

UNPLACED = {
    "nobody scored it (the /v1 door)": dict(speaker=None),
    "his only by default": dict(voice_owner_assumed=True),
    "unsure": dict(speaker={**SURE_SAM, "unsure": True}),
    "unknown": dict(speaker={"id": "unknown", "confidence": 0.3}),
    "carried from the line before": dict(speaker={**SURE_SAM, "carried": True}),
    "leaning": dict(speaker={**SURE_SAM, "leans_owner": True}),
    "a guest": dict(who="voice-guest", speaker={"id": "unknown", "confidence": 0.1, "demoted": True}),
    "a guest with a name, not of the house": dict(who="55555555-1111-4111-8111-111111111111"),
    "glasses that sent no score": dict(speaker=None, surface="lens", voice_owner_assumed=True),
    "a shared screen": dict(surface="sticky"),
}


@pytest.mark.parametrize("why", UNPLACED)
def test_a_voice_nobody_placed_keeps_the_profile(world, why):
    stack = world(steps=1)
    kw = UNPLACED[why]
    if why == "a guest with a name, not of the house":
        guests = factory.guest_action_graph_for(stack.settings, "SOUL")
        assert getattr(guests, "voice_recall", None) is None        # the graph such a caller runs on has none
        stack.main.voice_recall = None
    speak(stack, **kw)
    assert stack.db.count("combined_score") == 0 and stack.embedded == []
    assert MEMORIES_HEAD not in "".join(stack.prompts)
    if kw.get("who") is None:
        assert "Name of 2222" in stack.prompts[0]
    placed = world(steps=1)                         # the same stack, the same words, a voice it did place
    speak(placed)
    assert all("wants a telescope" in p for p in placed.prompts) and placed.embedded == [ASKED]


def test_glasses_the_recognizer_placed_get_it(world):
    stack = world()
    speak(stack, surface="lens")
    assert "telescope" in stack.prompts[0]


def test_only_her_main_graph_carries_it(monkeypatch):
    stack = Stack(monkeypatch, Kept())
    assert stack.main.voice_recall.words is not None
    for graph in (stack.guest, stack.house, stack.main.wake_graph, stack.main.return_graph):
        assert getattr(graph, "voice_recall", None) is None


@pytest.mark.parametrize("early", [True, False])
def test_a_command_keeps_the_profile(world, early):
    """The action's own run is a specialist's: no memories, and no line about recall. (The early run may have looked.)"""
    stack = world(steps=1)
    speak(stack, "Turn on the lamp", route="action", early=early)
    for _ in range(200):
        if stack.rows:
            break
        threading.Event().wait(0.02)
    acting = [p for p in stack.prompts if "SOUL" not in p]
    assert acting and all(MEMORIES_HEAD not in p and "Name of 2222" in p for p in acting)
    assert stack.embedded == []


# ---- what may be said here ---------------------------------------------------------------------------------------

def test_a_shared_room_hears_no_private_row(world):
    stack = world(steps=1)
    speak(stack, privacy_context="public")
    assert all("the lake" in p for p in stack.prompts), "what may be said there is found"
    assert all("telescope" not in p and "kayak" not in p for p in stack.prompts)
    levels = [p["levels"] for _s, p in stack.db.log if p and "levels" in p]
    assert levels == [["public"], ["public"]]


def test_a_household_only_room_opens_the_shelf_as_typed_talk_does_and_no_other_shared_room(world):
    from aerys_v2.house_room import HOUSE_HOUSEHOLD_KEY, HOUSE_PLACE_KEY, SHARED_PLACE

    hh._CURRENT = hh.Household(enabled=True, owner_id=OWNER, roster=(OWNER, SAM, JENNA), names=((JENNA, "Jenna"),))
    stack = world(steps=1)
    room = {"privacy_context": "public", HOUSE_PLACE_KEY: SHARED_PLACE}
    speak(stack, **room, **{HOUSE_HOUSEHOLD_KEY: True})
    assert len(stack.prompts) == 2
    for prompt in stack.prompts:
        assert "the cat's birthday is in May (from Jenna)" in prompt and "kayak" not in prompt
        assert "Sam wants a telescope" not in prompt
    stack.prompts.clear()
    speak(stack, **room)
    assert "in May" not in "".join(stack.prompts) and "the lake" in stack.prompts[0]


def test_two_turns_at_once_never_mix(world):
    stack = world(steps=2)
    at_once = threading.Barrier(2)
    plain = stack.db.execute

    def together(sql, params=None):
        if "to_tsquery" in sql or "<=>" in sql:
            at_once.wait(5)
        return plain(sql, params)

    stack.db.execute = together
    turns = [threading.Thread(target=speak, args=(stack,), kwargs=kw) for kw in (
        {}, dict(who=JENNA, name="Jenna", speaker={"id": "jenna", "confidence": 0.9}))]
    for t in turns:
        t.start()
    for t in turns:
        t.join(20)
    assert len(stack.prompts) == 6
    hers = [p for p in stack.prompts if "kayak" in p]
    his = [p for p in stack.prompts if "wants a telescope" in p]
    assert len(hers) == len(his) == 3 and not set(hers) & set(his)
    assert all("Name of 4444" in p and "Name of 2222" not in p for p in hers)


# ---- when it goes wrong ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("error", [psycopg.errors.QueryCanceled("statement timeout"),
                                   psycopg.errors.UndefinedColumn("no such column")])
def test_a_slow_or_broken_word_search_costs_only_the_memories(world, error):
    stack = world(Db(fail=error))
    assert "telescope" in speak(stack)
    assert "Name of 2222" in stack.prompts[0] and MEMORIES_HEAD not in stack.prompts[0]
    assert stack.db.count("SET LOCAL statement_timeout = 150") == 1
    order = ["core_claim" in s or "SET LOCAL" in s or "to_tsquery" in s for s, _p in stack.db.log]
    assert order[:3] == [True] * 3 and "core_claim" in stack.db.log[0][0], "the profile is read before the limit is set"


def test_a_database_that_is_away_is_asked_once_for_each_recall_and_never_fails_the_turn(world):
    stack = world(Db(away=True), steps=3)
    assert "telescope" in speak(stack)
    # by words, then the full recall, once each; the block about people named in the talk still asks at every pass
    assert len(stack.prompts) == 4 and stack.db.log == [("connect", None)] * (2 + 4)


def test_an_embedding_service_that_is_away_is_asked_once_and_what_the_words_found_stays(world, monkeypatch):
    calls = []

    def away(_text):
        calls.append(1)
        raise RuntimeError("away")

    stack = world(steps=3)
    monkeypatch.setattr(context, "embedder_from_settings", lambda s: away)
    stack.main = _with_full(stack, factory.context_fn_for(stack.settings))
    speak(stack)
    assert calls == [1] and len(stack.prompts) == 4
    assert all("Sam wants a telescope" in p for p in stack.prompts)


def _with_full(stack, full):
    """The same graph whose full recall is FULL."""
    from aerys_v2.action_loop import AgentToolModels, build_agent_action_graph

    def reply(messages, early):
        stack.prompts.append(read(messages))
        done = sum(m.type == "tool" for m in messages)
        if done < stack.steps:
            return AIMessage(content="", tool_calls=[{"id": f"c{done}", "name": "look", "args": {"n": "1"}}])
        return AIMessage(content="A telescope.")

    @tool
    def look(n: str) -> str:
        """Look."""
        return "seen"

    model = Streams(reply=reply, log=[])
    graph = build_agent_action_graph(
        AgentToolModels(model, (model, False)), "SOUL", [look], conversational_context_fn=full, context_trailing=True,
        context_fn=factory.context_fn_for(stack.settings, profile_only=True))
    graph.voice_recall = stack.main.voice_recall
    return graph


def test_typed_talk_still_asks_again_after_a_failure():
    """An empty answer is kept for the turn by voice only: typed, a lookup that failed once may work a second later."""
    from aerys_v2.action_context import memoized

    answers = ["", "FULL"]
    look = memoized(lambda _q: answers.pop(0), {})
    assert [look("q"), look("q"), look("q")] == ["", "FULL", "FULL"]
    turn, asked = voice_recall.TurnRecall(lambda q: WordRecall(""), 0.0), []
    for _ in range(3):
        assert turn.block("q", first=False, full=lambda q: asked.append(q) or "") == ""
    assert asked == ["q"]


# ---- the setting, the line in the log, the words -----------------------------------------------------------------

def lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "aerys_v2.voice_recall"]


def test_the_setting_is_on_by_default_and_off_brings_back_the_profile(world, monkeypatch, caplog):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert Settings(_env_file=None).voice_full_recall is True
    monkeypatch.setenv("VOICE_FULL_RECALL", "false")
    assert Settings(_env_file=None).voice_full_recall is False
    caplog.set_level(logging.INFO, logger="aerys_v2.voice_recall")
    stack = world(steps=1, voice_full_recall=False)
    speak(stack)
    assert stack.db.count("combined_score") == 0 and stack.embedded == []
    assert all("Name of 2222" in p and MEMORIES_HEAD not in p for p in stack.prompts)
    (line,) = lines(caplog)
    assert line.startswith("voice recall | by words: off | full recall: not needed | first words: ")


def test_one_line_per_turn_with_times_and_counts_and_none_of_the_words(world, caplog):
    caplog.set_level(logging.INFO, logger="aerys_v2.voice_recall")
    stack = world(steps=1)
    speak(stack)
    (line,) = lines(caplog)
    assert re.fullmatch(r"voice recall \| by words: \d+ ms, 2 rows \| full recall: \d+ ms, used \| first words: \d+ ms",
                        line), line
    caplog.clear()
    speak(stack, "Turn on the lamp", route="action")
    assert not lines(caplog), "a command is not a conversation turn"
    stack.steps = 0
    speak(stack, "How are you?", early=False)
    (line,) = lines(caplog)
    assert "2 rows | full recall: not needed | first words: not streamed, ready at " in line


@pytest.mark.parametrize("said,words", [
    ("What did I want for my birthday?", "what | did | i | want | for | my | birthday"),
    ("Tell me, tell me", "tell | me"),                                  # each word once, and none held back
    ("", ""), ("?!", ""),
    ("tea & (cake | ! 'pie') :* <-> \\ 7", "tea | cake | pie | 7"),       # nothing said is query syntax
])
def test_the_words_she_looks_for(said, words):
    assert recall_words(said) == words


def test_a_sentence_without_a_single_word_asks_for_the_profile_alone():
    db = Db()
    got = build_word_context(SAM, "...?", db, privacy_context="private")
    assert got == WordRecall("• Name of 2222", 0, "no words to look for") and len(db.log) == 1


def test_words_decide_the_order_not_the_date():
    """12/25: the recency boost outweighed the words (17 of 25 well-fitting sentences found, 23 without it)."""
    for sql in (MEMORY_WORDS_SQL, HOUSEHOLD_WORDS_SQL):
        assert "ts_rank(d.doc, q.any_word, 1) AS combined_score" in sql and "NOW()" not in sql
    assert "NOW()" in HOUSEHOLD_SQL, "typed talk keeps its own order"


def test_the_word_searches_keep_the_fences_of_their_siblings():
    """The stand-in database filters by the parameters, so the statements' own fences are pinned here."""
    mine, shelf = (" ".join(sql.split()) for sql in (MEMORY_WORDS_SQL, HOUSEHOLD_WORDS_SQL))
    for part in ("WHERE m.person_id = %(person_id)s::uuid", "AND m.deleted_at IS NULL",
                 "AND m.privacy_level = ANY(%(levels)s)", "AND d.doc @@ q.any_word", f"LIMIT {RETRIEVE_LIMIT}"):
        assert part in mine, part
    for part in ("WHERE m.scope = 'household'", "AND m.person_id = ANY(%(household_ids)s::uuid[])",
                 "AND m.deleted_at IS NULL", "AND d.doc @@ q.any_word", "m.key_label NOT LIKE 'a2a\\_%%'",
                 "m.key_label NOT LIKE 'skill.%%'", "m.key_label NOT LIKE 'aerys.%%'",
                 "AND m.source_platform IS DISTINCT FROM 'kael_line'", f"LIMIT {hh.HOUSEHOLD_LIMIT}"):
        assert part in shelf, part
    assert " OR " not in mine.split("WHERE", 1)[1]


def test_the_memories_she_was_shown_are_noted_for_the_turn():
    token = RECALLED.set([])
    try:
        build_word_context(SAM, ASKED, Db(), privacy_context="private")
        assert RECALLED.get() == ["p-sam", "s-sam"]
    finally:
        RECALLED.reset(token)
