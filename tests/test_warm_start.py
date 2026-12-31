"""#350, 12/24: after a restart her openings are ready before anybody speaks, and what is warmed is what a turn sends.

The rig is her real stack: the builders cli --serve uses, real Settings with her tools armed, service.ask from the door.
Only the CLI pool is a fake that keeps what it was asked. Nothing here opens a connection."""
import json
import threading

import pytest

from aerys_v2 import warm_heads
from aerys_v2.warm_heads import ASK, Graphs, HeadKeeper, REFRESH_AFTER_S, WHICH

CHRIS, SAM, ALEX = (f"{n}{n}{n}{n}{n}{n}{n}{n}-1111-4111-8111-111111111111" for n in "123")
SAT = "a" * 32
URL = "postgresql://u:p@localhost:1/aerys_v2"
USAGE = {"cache_read_input_tokens": 25_000, "cache_creation_input_tokens": 4_000}
NOTES = "KAEL'S NOTE FOR CHRIS"
STICK = {CHRIS: "WHAT CHRIS SAID ON HIS STICK", SAM: "WHAT SAM SAID ON A STICK"}

VOICE = {"voice": True, "privacy_context": "private", "device_id": SAT}
DM = {"privacy_context": "private", "platform": "discord", "channel_kind": "dm", "channel_id": "9"}
ROOM = {"privacy_context": "public", "platform": "discord", "channel_kind": "guild", "channel_id": "7", "channel_name": "#den"}
CHRIS_IS, SAM_IS, ALEX_IS = ({"user_id": p, "display_name": n} for p, n in ((CHRIS, "Chris"), (SAM, "Sam"), (ALEX, "Alex")))
SURE = {"speaker": {"id": "chris", "confidence": 0.9}}
TURNS = {       # name: (identity, the router's verdict, its tier)
    "his voice, talking": ({**CHRIS_IS, **VOICE, **SURE}, "chat", "standard"),
    "his voice, a command": ({**CHRIS_IS, **VOICE, **SURE}, "action", "standard"),
    "his voice, a light command": ({**CHRIS_IS, **VOICE, **SURE}, "action", "fast"),
    "his glasses": ({**CHRIS_IS, **VOICE, "surface": "lens"}, "chat", "standard"),
    "his desk": ({**CHRIS_IS, "privacy_context": "private", "surface": "desk"}, "chat", "standard"),
    "his DM, talking": ({**CHRIS_IS, **DM}, "chat", "standard"),
    "his DM, a task": ({**CHRIS_IS, **DM}, "action", "standard"),
    "his words in a room": ({**CHRIS_IS, **ROOM}, "chat", "standard"),
    "his task in a room": ({**CHRIS_IS, **ROOM}, "action", "standard"),
    "Sam's voice, talking": ({**SAM_IS, **VOICE, "speaker": {"id": "sam", "confidence": 0.9}}, "chat", "standard"),
    "Sam's voice, a command": ({**SAM_IS, **VOICE, "speaker": {"id": "sam", "confidence": 0.9}}, "action", "standard"),
    "Sam's DM": ({**SAM_IS, **DM}, "chat", "standard"),
    "a voice nobody placed": ({"user_id": "voice-household", "display_name": "Someone", **VOICE}, "action", "standard"),
    "Alex, a guest, in a room": ({**ALEX_IS, **ROOM}, "chat", "standard"),
    "Alex's task in a room": ({**ALEX_IS, **ROOM}, "action", "standard"),
}
HIS = [n for n in TURNS if n.startswith("his ")]


class Kept:
    """v2_followup_state in memory: it outlives a restart."""
    def __init__(self):
        self.rows = {}

    def get_state(self, key):
        return self.rows.get(key)

    def set_state(self, key, value, now):
        self.rows[key] = value


class Stack:
    """One run of the service: fresh graphs, fresh pools, a fresh keeper; `store` is what a restart keeps."""

    def __init__(self, monkeypatch, store, *, hour=12, now=1000.0, notes=NOTES, soul="her soul " * 400, **settings):
        from aerys_v2 import factory, kael_line, oauth_model
        from aerys_v2.config import Settings
        from langgraph.checkpoint.memory import InMemorySaver

        self.asked, self.warmed, self.reached, self.pools = [], [], [], {}
        self.now, self.hour, self.busy = now, hour, False
        s = Settings(**{**dict(
            _env_file=None, anthropic_api_key="t", model_backend="oauth", oauth_tool_backend="oauth",
            oauth_voice_backend="oauth", oauth_deep_backend="oauth", prompt_context_trailing=True, text_one_loop=True,
            owner_person_id=CHRIS, house_control_person_ids=SAM, database_url=URL, memories_database_url=URL,
            ha_token="t", ha_canary_entities="light.lamp", ha_satellite_map=f"{SAT}=assist_satellite.den",
            embeddings_api_key="t", tavily_api_key="t", followups=True, wakeups=True, ha_whole_house=True,
            vault_query_url="http://vault.test", vault_query_token="t" * 32, vault_search_channels="discord_dm,voice,lens,desk",
            her_skills=True, email_draft_gate=False, presence_context=True, voice_house_room=True, worldweave=True,
            worldweave_mood=True, local_fallback_url="http://local.test/v1", home_jobs=True, home_url="http://home.test", home_api_token="t" * 32), **settings})
        monkeypatch.setattr(oauth_model, "_CLIENTS", {})
        monkeypatch.setattr(oauth_model, "warm_client_for", self.pool)
        monkeypatch.setattr(factory, "_OWNER_ID", CHRIS)
        # her database's reads that belong to an opening, each keyed by the person as the real queries are
        monkeypatch.setattr(kael_line, "family_notes_fn_for",
                            lambda s: lambda who: f"\n\n{notes}" if who.get("user_id") == CHRIS else "")
        from langgraph.store.memory import InMemoryStore
        from aerys_v2 import skills
        shelf = InMemoryStore()
        skills.backend_for(shelf).write("/skills/tea/SKILL.md", "---\nname: tea\ndescription: How tea is made here.\n---\nBoil.")
        monkeypatch.setattr(skills, "store_for", lambda s: shelf)
        monkeypatch.setattr(skills, "feed_loader", lambda s, timeout=5: lambda: [])
        # every other way out of the process is counted and fails, as with the network gone
        import httpx
        import psycopg

        def out(*a, **k):
            self.reached.append(str(a[0])[:60] if a else "?")
            raise psycopg.OperationalError("no network in a test")
        for name in ("get", "post", "request"):
            monkeypatch.setattr(httpx, name, out)
        monkeypatch.setattr(httpx.Client, "send", out)
        monkeypatch.setattr(psycopg, "connect", out)
        portable = lambda person: STICK.get(person, "")
        self.saver = InMemorySaver()
        self.settings = s
        self.chat = factory.build_graph(
            factory.build_model(s), soul=soul, checkpointer=self.saver, context_trailing=True,
            context_fn=factory.context_fn_for(s), tier_models=factory.tier_models_for(s), portable_context_fn=portable,
            family_notes_fn=kael_line.family_notes_fn_for(s), guest_overlay_fn=factory.household_chat_overlay)
        _router, self.main = factory.action_stack_for(s, soul, portable_context_fn=portable)
        self.guest = factory.guest_action_graph_for(s, soul)
        self.house = factory.household_action_graph_for(s, soul)
        self.allow = factory.action_allowlist_for(s)
        self.graphs = Graphs(self.chat, self.main, self.guest, self.house, self.allow)
        self.keeper = HeadKeeper(start_hour=7, end_hour=24, idle_stop_h=12, clock=lambda: self.now, hour=lambda: self.hour,
                                 graphs=self.graphs, store=store)
        monkeypatch.setattr(warm_heads, "_KEEPER", self.keeper)
        monkeypatch.setattr(warm_heads.time, "time", lambda: 1_800_000_000.0 + self.now)

    def pool(self, model, tools, timeout=60.0, *, partial=False):
        stack = self

        class Pool:
            def __init__(self):
                self.partial = partial

            def ask(self, blocks):
                stack.asked.append((model, json.dumps(tools), blocks))
                return "Hello there.", [], {"usage": USAGE}

            def ask_stream(self, blocks):
                yield self.ask(blocks)[0]
                yield "Hello there.", [], {"usage": USAGE}

            def refresh(self, blocks):
                if stack.busy:
                    return None
                stack.warmed.append((model, json.dumps(tools), blocks))
                return USAGE
        return self.pools.setdefault((model, json.dumps(tools), partial), Pool())

    def turn(self, name, text="Good morning"):
        """One turn from the door. Returns what the model was asked for it, first call first."""
        from aerys_v2.router import RouteDecision
        from aerys_v2.service import ask

        who, route, tier = TURNS[name]
        before, running = len(self.asked), set(threading.enumerate())
        ask(self.chat, text, identity=dict(who), thread_id=f"person:{who['user_id']}",
            router=lambda _t: RouteDecision(route=route, ack="On it.", tier=tier), action_graph=self.main,
            guest_action_graph=self.guest, household_action_graph=self.house, action_allowlist=self.allow,
            text_one_loop=True, voice_router_parallel=True)
        for t in set(threading.enumerate()) - running:      # a spoken command finishes behind its ack
            if t.name not in ("dj-voice-marks", "satellite-rooms"):       # these two run for good
                t.join(10)
        assert len(self.asked) > before, name
        return self.asked[before:]

    def check(self):
        self.keeper.recall()
        sent = self.keeper.refresh()
        self.keeper.write_down()
        return sent


def opening(call):
    """What the service keeps of a call: the model, the tools in their order, and the first marked block."""
    model, tools, blocks = call
    assert "cache_control" in blocks[0]
    return model, tools, json.dumps(blocks[0])



def restarted(monkeypatch, store, **kw):
    """The service again: nothing left of the old process but what is in the store."""
    return Stack(monkeypatch, store, **kw)


@pytest.mark.parametrize("name", TURNS)
def test_what_is_warmed_after_a_restart_is_what_the_next_turn_sends(monkeypatch, name):
    store = Kept()
    before = Stack(monkeypatch, store)
    used = {opening(c) for c in before.turn(name)}
    before.check()
    again = restarted(monkeypatch, store, now=1300.0)
    assert again.asked == [] and again.check() == len(again.warmed) >= 1        # nobody has spoken yet
    ready = {opening(c) for c in again.warmed}
    again.now += 60
    assert again.check() == 0                                                   # once, not every minute
    assert ready == {opening(c) for c in again.turn(name)} == used
    assert all(blocks[1:] == [ASK] for _m, _t, blocks in again.warmed)


def test_a_spoken_reply_is_warmed_on_the_pool_that_streams(monkeypatch):
    """Her spoken words come from a pool of their own (#147): the process that waits ready must be that one's."""
    store = Kept()
    before = Stack(monkeypatch, store)
    aloud(before, "his voice, talking")
    before.check()
    again = restarted(monkeypatch, store)
    assert again.check() == 1 and [k[2] for k in again.pools] == [True] and again.warmed[0] == (*before.asked[0][:2], [
        before.asked[0][2][0], ASK])


def aloud(stack, name):
    """A turn whose words are streamed, as her spoken answers are."""
    from langchain_core.messages import HumanMessage
    from aerys_v2.factory import TURN_FLAGS

    who = TURNS[name][0]
    token = TURN_FLAGS.set(set())
    try:
        list(stack.main.stream({"messages": [HumanMessage(content="Good morning")]}, stream_mode="messages",
                               config={"configurable": {"identity": dict(who), "thread_id": f"person:{CHRIS}"}}))
    finally:
        TURN_FLAGS.reset(token)


@pytest.mark.parametrize("looked", [True, False])
@pytest.mark.parametrize("order", ["read, then spoken", "spoken, then read"])
def test_an_opening_he_reads_and_hears_is_made_ready_on_the_speaking_pool(monkeypatch, order, looked):
    """The outside review, 12/24: glasses, desk and voice share one opening. The first pool that used it stayed in the
    written list for good, so a glance at the glasses left his spoken answers waiting for a process after every restart."""
    store = Kept()
    s = Stack(monkeypatch, store)
    for how in (["read", "aloud"] if order.startswith("read") else ["aloud", "read"]):
        (aloud if how == "aloud" else Stack.turn)(s, "his voice, talking")
        if looked:                                  # or both within the same minute, before the keeper looked
            s.check()
        s.now += 60
    s.check()
    assert len(s.keeper._heads) == len({opening(c) for c in s.asked}) == 1, "one opening, two pools"
    for _ in range(2):                              # and it holds through the restart after that
        s = restarted(monkeypatch, store, now=s.now + 60)
        assert s.check() == 1 and [k[2] for k in s.pools] == [True]


def test_after_an_update_it_is_the_new_opening_that_is_warmed(monkeypatch):
    from aerys_v2.tools import no_action

    store = Kept()
    before = Stack(monkeypatch, store)
    old = opening(before.turn("his voice, talking")[0])
    before.check()
    real = no_action.build_no_action_tool

    def changed():
        tool = real()
        tool.description += " One more rule."
        return tool
    monkeypatch.setattr(no_action, "build_no_action_tool", changed)
    again = restarted(monkeypatch, store, soul="her newer soul " * 300)
    again.check()
    new = opening(again.turn("his voice, talking")[0])
    assert [opening(c) for c in again.warmed] == [new] and new[1] != old[1] and new[2] != old[2]


EVERYBODY = ["his voice, talking", "his voice, a command", "Sam's voice, talking", "Sam's voice, a command",
             "a voice nobody placed", "Alex's task in a room"]


def test_nobodys_opening_carries_anything_of_somebody_else(monkeypatch):
    store = Kept()
    before = Stack(monkeypatch, store)
    whose = {}
    for name in EVERYBODY:
        whose[opening(before.turn(name, "MY PRIVATE WORDS")[0])] = name
    before.check()
    assert "PRIVATE" not in str(store.rows) and "NOTE" not in str(store.rows) and "STICK" not in str(store.rows)
    again = restarted(monkeypatch, store)
    assert again.check() == len(EVERYBODY)
    for call in again.warmed:
        name, text = whose[opening(call)], json.dumps(call[2])
        his, sams = name.startswith("his "), name.startswith("Sam")
        assert (NOTES in text, STICK[CHRIS] in text, STICK[SAM] in text) == (his, his, sams), name
        assert "PRIVATE" not in text


def test_making_one_again_touches_nothing(monkeypatch):
    """No thread, no write, no paid lookup, no tool, no trace, and nothing asked."""
    from aerys_v2 import kept_db
    from langchain_core.tools import BaseTool
    from langgraph.checkpoint.memory import InMemorySaver
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    s = Stack(monkeypatch, Kept())
    recipes = {}
    monkeypatch.setattr(warm_heads.HeadKeeper, "note", lambda self, key, blocks, ask, kept, recipe: recipes.setdefault(
        warm_heads._key(key, blocks[0]), recipe))
    for name in TURNS:
        s.turn(name)
    asked, done = len(s.asked), []
    for word in ("put", "put_writes", "get_tuple", "list", "delete_thread"):
        monkeypatch.setattr(InMemorySaver, word, lambda self, *a, _w=word, **k: done.append(_w))
    monkeypatch.setattr(BaseTool, "run", lambda self, *a, **k: done.append(self.name))
    monkeypatch.setattr("aerys_v2.tools.home_control.httpx.get", lambda *a, **k: done.append("house"), raising=False)

    class Nothing:                                      # her database, read-only and empty; anything but a SELECT shows
        closed, read_only = False, True

        def execute(self, sql, params=None):
            if not str(sql).lstrip().upper().startswith(("SELECT", "WITH")):
                done.append(str(sql))
            return self

        fetchall = lambda self: []
        fetchone = rollback = close = lambda self: None
    monkeypatch.setattr(kept_db, "_new", lambda url: Nothing())
    monkeypatch.setattr(kept_db, "_kept", lambda key: None)
    import psycopg
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: done.append("a connection that may write"))
    posted = []             # the house may be read (where he is: a template Home Assistant fills in), nothing else is called
    monkeypatch.setattr("httpx.Client.post", lambda self, url, **k: posted.append(url))
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    LangChainInstrumentor().instrument(tracer_provider=provider)
    try:
        assert len(recipes) >= 10
        for key, recipe in recipes.items():
            assert s.graphs.remake(recipe)[0] == key
        assert exporter.get_finished_spans() == ()
    finally:
        LangChainInstrumentor().uninstrument()
    assert done == [] and not [u for u in posted if not u.endswith("/api/template")] and len(s.asked) == asked and s.warmed == []


def test_the_paid_model_is_never_asked_for_a_warm_up(monkeypatch):
    """A room's light chat runs on the metered model: there is nothing of the plan's to keep warm, and the key stays out."""
    from langchain_anthropic import ChatAnthropic

    paid = []
    monkeypatch.setattr(ChatAnthropic, "_generate", lambda self, *a, **k: paid.append(1))
    s = Stack(monkeypatch, Kept())
    s.turn("his words in a room")
    recipe = next(iter(s.keeper._heads.values())).recipe
    assert s.graphs.remake(recipe)
    with pytest.raises(RuntimeError, match="only looks at the plan"):
        s.graphs.remake({**recipe, "conf": {**recipe["conf"], "tier": "fast"}})
    later = Stack(monkeypatch, Kept(), oauth_tool_backend="api", oauth_voice_backend="api")
    with pytest.raises(RuntimeError, match="only looks at the plan"):
        later.graphs.remake({**recipe, "node": "model"})
    assert paid == [] and later.reached == [r for r in later.reached if r.startswith("postgresql")]


def test_an_opening_that_does_not_come_out_the_same_is_not_written_down(monkeypatch):
    store = Kept()
    s = Stack(monkeypatch, store)
    s.turn("his DM, talking")
    monkeypatch.setitem(STICK, CHRIS, "SOMETHING NEWER")
    s.check()
    assert store.rows == {} and len(s.keeper._heads) == 1       # still kept warm in this run, as before
    s.now += 60
    s.turn("his DM, talking")
    s.check()
    assert len(json.loads(store.rows[WHICH])) == 1


def test_a_turn_goes_first_and_the_warm_up_comes_back_a_minute_later(monkeypatch):
    store = Kept()
    before = Stack(monkeypatch, store)
    before.turn("his voice, talking")
    before.check()
    again = restarted(monkeypatch, store)
    again.busy = True
    assert again.check() == 0 and again.warmed == []
    again.busy = False
    again.now += 60
    assert again.check() == 1


def test_it_waits_while_the_machine_has_little_memory_and_her_own_upkeep_does_not(monkeypatch):
    """12/23 20:43 the machine froze from too little memory, in the first minute of a check like an update's own."""
    room, sent = [False], []
    keeper = HeadKeeper(start_hour=7, end_hour=24, idle_stop_h=12, clock=lambda: 5000.0, hour=lambda: 12)
    monkeypatch.setattr(warm_heads, "_room", lambda mb=None: room[0] or mb == warm_heads.SPARE_MB)     # between the two limits
    ask = lambda blocks: sent.append(blocks[0]["text"]) or USAGE         # noqa: E731
    keeper._heads = {("a",): warm_heads._Head({"text": "after a restart"}, ask, 5000.0, 4900.0, cold=True)}
    assert keeper.refresh() == 0 and sent == [], "it waits"
    keeper._heads[("b",)] = warm_heads._Head({"text": "in use"}, ask, 5000.0 - REFRESH_AFTER_S, 4900.0)
    assert keeper.refresh() == 1 and sent == ["in use"], "what is in use already has its process, also behind one that waits"
    room[0] = True
    assert keeper.refresh() == 1 and sent[-1] == "after a restart", "and it goes as soon as there is room"


@pytest.mark.parametrize("said, enough", [("MemTotal: 9\nMemAvailable:  1300000 kB\n", True), ("MemAvailable: 900000 kB\n", False),
                                          ("nothing\n", True)])
def test_how_much_room_there_is(monkeypatch, said, enough):
    import builtins
    import io

    real = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: io.StringIO(said) if f == "/proc/meminfo" else real(f, *a, **k))
    assert warm_heads._room() is enough


def test_one_somebody_used_meanwhile_is_not_sent_again(monkeypatch):
    store = Kept()
    before = Stack(monkeypatch, store)
    before.turn("his voice, talking")
    before.check()
    again = restarted(monkeypatch, store)
    again.turn("his voice, talking")
    assert again.check() == 0 and again.warmed == []


@pytest.mark.parametrize("hours_later,hour,ready", [(0.1, 12, 2), (11, 12, 2), (13, 12, 2), (29, 12, 2), (31, 12, 0), (0.1, 3, 0)])
def test_only_within_her_hours_and_only_what_was_used_lately(monkeypatch, hours_later, hour, ready):
    store = Kept()
    before = Stack(monkeypatch, store)
    before.turn("his voice, a command")
    before.now += 5
    before.turn("his voice, talking")
    before.check()
    again = restarted(monkeypatch, store, now=before.now + hours_later * 3600, hour=hour)
    assert again.check() == ready
    if hour == 3:                                       # a restart in the night: in the morning each way he talks to her, as every day
        monkeypatch.setitem(STICK, CHRIS, "AND WHAT HE SAID ON IT LATER THAT NIGHT")       # made in the morning, not at 3
        again.now, again.hour = again.now + 4 * 3600, 7
        assert again.check() == 2
        warm = [opening(w) for w in again.warmed]
        assert opening(again.turn("his voice, talking")[0]) in warm and opening(again.turn("his voice, a command")[0]) in warm


def test_a_restart_of_a_restart_still_knows(monkeypatch):
    store = Kept()
    before = Stack(monkeypatch, store)
    before.turn("his voice, talking")
    before.check()
    for n in range(3):
        again = restarted(monkeypatch, store, now=1000.0 + 600 * (n + 1))
        assert again.check() == 1


def test_a_turn_sends_the_same_bytes_with_and_without_all_this(monkeypatch):
    """The whole request, not only the opening. The two things that differ by themselves (the clock line and the
    delimiters' random marker) are held still."""
    from aerys_v2 import factory, history

    monkeypatch.setattr(factory, "_where_when_line", lambda *a: "\nNoon.")
    monkeypatch.setattr(history, "new_marker", lambda message=None: "00000000")

    def day(keeper_on, looked):
        s = Stack(monkeypatch, Kept())
        if not keeper_on:
            monkeypatch.setattr(warm_heads, "_KEEPER", None)
        for name in TURNS:
            s.turn(name)
            if looked:
                s.check()
                s.now += REFRESH_AFTER_S + 1
        return [json.dumps(call) for call in s.asked]
    plain = day(False, False)
    for other in (day(True, False), day(True, True)):
        assert len(other) == len(plain) > len(TURNS)
        for a, b in zip(plain, other):
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            if a != b:
                pytest.fail(f"differs at letter {at}: {a[at - 80:at + 80]!r} / {b[at - 80:at + 80]!r}")


def test_two_processes_make_the_same_opening():
    """The service tells openings apart by their bytes: were a set's order in there, no restart could find the old copy."""
    import os
    import subprocess
    import sys

    code = ("import pytest, test_warm_start as t\nwith pytest.MonkeyPatch.context() as m:\n s = t.Stack(m, t.Kept())\n"
            " print('OPENINGS', [__import__('hashlib').sha256(str(t.opening(s.turn(n)[0])).encode()).hexdigest() for n in t.TURNS])")
    said = [next(line for line in subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": os.pathsep.join(["src", ".", "tests"])}).stdout.splitlines()
        if line.startswith("OPENINGS")) for seed in ("1", "2")]
    assert said[0] == said[1] and said[0].count("'") == 2 * len(TURNS)


def test_a_start_never_waits_for_it_and_a_database_that_is_away_only_costs_the_warmth(monkeypatch):
    from aerys_v2 import followups

    hold, asked = threading.Event(), threading.Event()

    class Away:
        def __init__(self, url):
            pass

        def get_state(self, key):
            asked.set()
            hold.wait(5)
            raise OSError("away")
    s = Stack(monkeypatch, Kept())
    monkeypatch.setattr(followups, "PostgresFollowupStore", Away)
    monkeypatch.setattr(warm_heads, "FIRST_CHECK_S", 0.01)
    monkeypatch.setattr(warm_heads, "_KEEPER", None)
    settings = s.settings.model_copy(update={"warm_heads": True, "warm_heads_start_hour": 0})
    keeper = warm_heads.arm(settings, s.graphs)
    try:
        assert asked.wait(5) and not hold.is_set()              # arm came back while the store still hangs
        hold.set()
        s.turn("his voice, talking")
        keeper._stop.set()
        with pytest.raises(OSError):
            keeper.recall()
        assert keeper.refresh() == 0 and len(keeper._heads) == 1        # and the hourly keeping works as before
    finally:
        keeper.stop()
        hold.set()


# ---- what the outside review of 12/24 found ---------------------------------------------------------------------------

def written(store):
    return json.loads(store.rows.get(WHICH, "[]"))


def used(monkeypatch, store, *names):
    s = Stack(monkeypatch, store)
    for name in names:
        s.turn(name)
        s.now += 1
    s.check()
    assert len(written(store)) == len(names)
    return s


def failing(stack, times):
    """The way out is not back yet: the first TIMES warm-ups fail."""
    left = [times]
    real = Graphs.remake

    def remake(self, recipe):
        key, block, ask = real(self, recipe)

        def sent(blocks):
            if left[0]:
                left[0] -= 1
                raise OSError("no way out")
            return ask(blocks)
        return key, block, sent
    return remake, left


def test_a_start_before_the_internet_is_back_tries_again(monkeypatch):
    store = Kept()
    used(monkeypatch, store, "his voice, a command", "his voice, talking")
    again = restarted(monkeypatch, store)
    remake, left = failing(again, 5)
    monkeypatch.setattr(Graphs, "remake", remake)
    counts = []
    for _ in range(4):
        counts.append(again.check())
        again.now += 60
    assert counts == [0, 0, 1, 1] and len(again.warmed) == 2 and len(written(store)) == 2


def test_it_does_not_try_for_ever(monkeypatch):
    store = Kept()
    used(monkeypatch, store, "his voice, talking")
    again = restarted(monkeypatch, store)
    remake, left = failing(again, 1000)
    monkeypatch.setattr(Graphs, "remake", remake)
    for _ in range(warm_heads.COLD_TRIES + 20):
        assert again.check() == 0
        again.now += 60
    assert 1000 - left[0] == warm_heads.COLD_TRIES and again.keeper._heads == {}


@pytest.mark.parametrize("row", ["{", '[{"at": 1', "null", "7", "{}", '"text"', "[1, null, []]", '[{"recipe": {}}]',
                                 '[{"at": "yesterday", "recipe": {}}]', '[{"at": 1800001000.0}]', '[{"at": 1800001000.0, "recipe": 5}]'])
def test_a_list_that_cannot_be_read_is_written_anew(monkeypatch, row):
    store = Kept()
    store.rows[WHICH] = row
    s = Stack(monkeypatch, store)
    assert s.check() == 0
    s.turn("his voice, talking")
    s.check()
    assert len(written(store)) == 1
    assert restarted(monkeypatch, store).check() == 1


@pytest.mark.parametrize("bad", [{"recipe": {}}, {"at": 1_800_001_000.5, "recipe": {"node": "gone"}},
                                 {"at": 1_800_009_000.0, "recipe": {"node": "chat", "partial": False, "conf": {"identity": 5}}}])
def test_one_bad_line_does_not_cost_the_others(monkeypatch, bad):
    store = Kept()
    used(monkeypatch, store, "his voice, a command", "his voice, talking")
    store.rows[WHICH] = json.dumps([bad, *written(store)])
    assert restarted(monkeypatch, store).check() == 2


def test_nothing_is_written_before_the_old_list_was_read(monkeypatch):
    """The database is away at the start and somebody speaks: his one opening must not replace the list nobody read yet."""
    store = Kept()
    used(monkeypatch, store, "his voice, a command", "his voice, talking")
    again = restarted(monkeypatch, store)
    monkeypatch.setattr(store, "get_state", lambda key: (_ for _ in ()).throw(OSError("away")), raising=False)
    again.turn("his DM, a task")
    with pytest.raises(OSError):
        again.keeper.recall()
    again.keeper.write_down()
    assert len(written(store)) == 2
    monkeypatch.undo()


def test_it_writes_only_when_somebody_spoke(monkeypatch):
    store, times = Kept(), []
    real = store.set_state
    monkeypatch.setattr(store, "set_state", lambda *a: times.append(1) or real(*a), raising=False)
    s = used(monkeypatch, store, "his voice, talking")
    for _ in range(5):
        s.now += 60
        s.check()
    assert len(times) == 1
    again = restarted(monkeypatch, store, now=s.now)
    for _ in range(5):
        again.check()
        again.now += 60
    assert len(times) == 1, "a restart alone is no news"


def test_the_loop_itself_reads_sends_writes_and_outlives_a_failure(monkeypatch):
    """The real thread, not its steps by hand: the first read fails, and the next round does all three."""
    import time

    store = Kept()
    used(monkeypatch, store, "his voice, talking")
    old = store.rows[WHICH]
    again = restarted(monkeypatch, store, now=1200.0)
    reads, real, waits = [], store.get_state, []

    def get_state(key):
        reads.append(key)
        if len(reads) == 1:
            raise OSError("away")
        return real(key)
    monkeypatch.setattr(store, "get_state", get_state, raising=False)
    monkeypatch.setattr(warm_heads, "FIRST_CHECK_S", 0.01)
    wait = again.keeper._stop.wait
    monkeypatch.setattr(again.keeper._stop, "wait", lambda s: waits.append(s) or wait(0.01))
    thread = threading.Thread(target=again.keeper.run_forever, args=(0.5,), daemon=True)
    thread.start()

    def until(true):
        end = time.monotonic() + 20
        while not true() and time.monotonic() < end:
            time.sleep(0.01)
        assert true()
    try:
        until(lambda: again.warmed)
        again.now += 5
        again.turn("his voice, a command")
        until(lambda: store.rows[WHICH] != old)
    finally:
        again.keeper.stop()
        thread.join(10)
    assert len(written(store)) == 2 and len(reads) == 2
    assert waits[0] == 0.01 and set(waits[1:]) == {0.5}, "soon after the start, then once a minute"
