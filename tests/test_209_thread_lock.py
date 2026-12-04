"""#209 (Chris 12/04 11:50, "our code"): one writer at a time per conversation thread (aerys_v2.thread_lock).

The library-level repro (test_209_background_write_race.py) stays a strict xfail: LangGraph OSS itself has no
per-thread control. These prove her code closes it: a background line waits for the running turn and lands."""
import contextvars
import threading
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from aerys_v2 import thread_lock as tl


@pytest.fixture(autouse=True)
def _no_db():
    tl.set_lock_database(None)
    yield
    tl.set_lock_database(None)


def _pausing_graph():
    entered, release, armed = threading.Event(), threading.Event(), threading.Event()

    def chat(state):
        if armed.is_set():
            entered.set()
            release.wait(5)
        return {"messages": [AIMessage(content="normal reply")]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    return builder.compile(checkpointer=MemorySaver()), entered, release, armed


def test_a_dj_line_mid_turn_waits_for_the_turn_and_stays_in_his_thread():
    """Codex 11/15's case through her code: the turn holds the thread; the real DJ recorder waits, then lands."""
    from aerys_v2.dj import history_recorder
    graph, entered, release, armed = _pausing_graph()
    conf = {"configurable": {"thread_id": "person:u1"}}
    graph.invoke({"messages": [HumanMessage(content="earlier")]}, conf)
    armed.set()

    def turn():
        with tl.thread_lock("person:u1", what="a turn"):
            graph.invoke({"messages": [HumanMessage(content="question")]}, conf)

    t = threading.Thread(target=turn)
    t.start()
    assert entered.wait(5)
    dj = threading.Thread(target=lambda: history_recorder(graph, "u1")("spotify", "DJ line"))
    dj.start()
    time.sleep(0.3)
    assert dj.is_alive(), "the DJ line must wait while the turn holds his thread"
    release.set()
    t.join(10)
    dj.join(10)
    contents = [m.content for m in graph.get_state(conf).values["messages"]]
    assert contents == ["earlier", "normal reply", "question", "normal reply", "DJ line"]


def test_ask_holds_the_thread_for_the_whole_turn(monkeypatch):
    from aerys_v2 import service
    inside, release = threading.Event(), threading.Event()

    def slow_turn(graph, text, **kw):
        inside.set()
        release.wait(5)
        return "reply"

    monkeypatch.setattr(service, "_ask_turn", slow_turn)
    t = threading.Thread(target=lambda: service.ask(object(), "hi", thread_id="person:u2", identity={}))
    t.start()
    assert inside.wait(5)
    wrote = threading.Event()

    class G:
        def update_state(self, *a, **k):
            wrote.set()

    w = threading.Thread(target=lambda: tl.locked_update_state(G(), {"configurable": {"thread_id": "person:u2"}}, {}))
    w.start()
    time.sleep(0.3)
    assert not wrote.is_set()
    release.set()
    t.join(5)
    w.join(5)
    assert wrote.is_set()


def test_other_threads_never_wait_on_each_other():
    with tl.thread_lock("person:a"):
        done = threading.Event()
        threading.Thread(target=lambda: tl.thread_lock("person:b").__enter__() and None or done.set()).start()
        assert done.wait(2)


def test_re_entrant_on_the_same_os_thread():
    with tl.thread_lock("person:r"):
        with tl.thread_lock("person:r"):
            with tl.thread_lock("person:r"):
                pass
    t = threading.Thread(target=lambda: tl.thread_lock("person:r").__enter__())
    t.start()
    t.join(2)
    assert not t.is_alive(), "released after the outermost exit"


def test_the_turns_own_work_on_another_thread_never_waits_on_the_turn():
    """A tool LangGraph runs on its executor carries the turn's context: no deadlock against its own turn."""
    done = threading.Event()
    with tl.thread_lock("person:t"):
        ctx = contextvars.copy_context()
        threading.Thread(target=lambda: ctx.run(lambda: tl.thread_lock("person:t").__enter__() and None
                                                 or done.set())).start()
        assert done.wait(2), "a tool inside the turn must not wait for the turn"


def test_a_thread_the_turn_spawned_waits_once_the_turn_let_go_and_another_holds():
    spawned_ctx = {}
    with tl.thread_lock("person:s"):
        spawned_ctx["ctx"] = contextvars.copy_context()       # e.g. the background action, started mid-turn
    other_in, other_release = threading.Event(), threading.Event()

    def next_turn():
        with tl.thread_lock("person:s"):
            other_in.set()
            other_release.wait(5)

    n = threading.Thread(target=next_turn)
    n.start()
    assert other_in.wait(2)
    wrote = threading.Event()
    late = threading.Thread(target=lambda: spawned_ctx["ctx"].run(
        lambda: tl.thread_lock("person:s").__enter__() and None or wrote.set()))
    late.start()
    time.sleep(0.3)
    assert not wrote.is_set(), "after its turn ended, the spawned writer waits for the next turn"
    other_release.set()
    n.join(5)
    late.join(5)
    assert wrote.is_set()


def test_a_stuck_holder_never_silences_her_the_writer_goes_on_after_the_wait(caplog):
    held, release = threading.Event(), threading.Event()

    def stuck():
        with tl.thread_lock("person:x"):
            held.set()
            release.wait(5)

    t = threading.Thread(target=stuck)
    t.start()
    assert held.wait(2)
    started = time.monotonic()
    with tl.thread_lock("person:x", wait_s=0.2):
        pass
    assert time.monotonic() - started < 2
    assert "going on unlocked" in caplog.text
    release.set()
    t.join(5)


def test_no_thread_id_is_no_lock():
    with tl.thread_lock(None):
        with tl.thread_lock(""):
            pass


# --- the Postgres layer -----------------------------------------------------------------------------------------

class _Conn:
    def __init__(self, log, fail_on=None):
        self.log, self.fail_on, self.closed = log, fail_on, False

    def execute(self, sql, params=None):
        self.log.append((sql, params))
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("lock timeout")

    def close(self):
        self.closed = True


def test_across_processes_the_advisory_lock_is_taken_and_released(monkeypatch):
    import psycopg
    log, conns = [], []
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: conns.append(_Conn(log)) or conns[-1])
    tl.set_lock_database("postgresql://x/y")
    with tl.thread_lock("person:pg", wait_s=7):
        assert any("pg_advisory_lock" in s and p == (tl._LOCK_CLASS, "person:pg") for s, p in log)
        assert any("lock_timeout" in s for s, _ in log)
    assert any("pg_advisory_unlock" in s for s, _ in log) and conns[0].closed


@pytest.mark.parametrize("failure", ["connect", "lock"])
def test_a_database_problem_never_stops_the_turn(monkeypatch, failure):
    import psycopg
    log = []
    if failure == "connect":
        monkeypatch.setattr(psycopg, "connect", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    else:
        monkeypatch.setattr(psycopg, "connect", lambda *a, **k: _Conn(log, fail_on="pg_advisory_lock"))
    tl.set_lock_database("postgresql://x/y")
    ran = False
    with tl.thread_lock("person:pgfail", wait_s=3):
        ran = True
    assert ran
    if failure == "lock":
        assert any("pg_advisory_lock" in q for q, _ in log), "the failure path really ran"


def test_every_background_writer_takes_the_lock():
    import inspect
    from aerys_v2 import dj, kael_line, service
    assert "locked_update_state(graph" in inspect.getsource(dj.history_recorder)
    src = inspect.getsource(kael_line)
    assert "graph.update_state(" not in src and src.count("_locked_update_state(graph,") == 3
    svc = inspect.getsource(service)
    assert svc.count("_locked_update_state(") >= 4          # the helper + retag + background action + hand-off


# --- Codex review of 3ddd2ba ------------------------------------------------------------------------------------

def test_a_detached_worker_spawned_mid_turn_waits_instead_of_writing_mid_turn():
    """Blocker 1: _in_ctx used to copy the holder's pass into detached workers (the retag, the background action,
    the voice banter worker), so their writes skipped the lock mid-turn and were lost."""
    from aerys_v2.service import _in_ctx
    from aerys_v2.dj import history_recorder
    graph, entered, release, armed = _pausing_graph()
    conf = {"configurable": {"thread_id": "person:u9"}}
    graph.invoke({"messages": [HumanMessage(content="earlier")]}, conf)
    armed.set()
    workers = []

    def turn():
        with tl.thread_lock("person:u9", what="a turn"):
            w = threading.Thread(target=_in_ctx(lambda: history_recorder(graph, "u9")("p", "background line")))
            workers.append(w)
            w.start()                                     # spawned inside the turn, like _complete_action
            graph.invoke({"messages": [HumanMessage(content="question")]}, conf)

    t = threading.Thread(target=turn)
    t.start()
    assert entered.wait(5)
    time.sleep(0.3)
    assert workers and workers[0].is_alive(), "the detached worker must wait for the turn"
    release.set()
    t.join(10)
    workers[0].join(10)
    contents = [m.content for m in graph.get_state(conf).values["messages"]]
    assert contents == ["earlier", "normal reply", "question", "normal reply", "background line"]


def test_the_hand_off_lands_his_words_before_her_late_answer():
    """Blocker 1, the voice hand-off: the worker's late answer waits until the caller has written his words and let go."""
    from aerys_v2.service import _in_ctx
    order, worker_ready = [], threading.Event()

    class G:
        def update_state(self, config, values, **k):
            order.append(values)

    def turn():
        with tl.thread_lock("person:h", what="a voice turn"):
            def late_answer():
                worker_ready.set()
                tl.locked_update_state(G(), {"configurable": {"thread_id": "person:h"}}, "her answer")
            threading.Thread(target=_in_ctx(late_answer)).start()
            assert worker_ready.wait(2)
            time.sleep(0.2)                               # the worker is already trying to write
            G().update_state({}, "his words")              # the caller writes his words at hand-off

    t = threading.Thread(target=turn)
    t.start()
    t.join(5)
    deadline = time.monotonic() + 5
    while len(order) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert order == ["his words", "her answer"]


def test_a_voice_turn_waits_only_briefly_behind_another_turn(monkeypatch):
    """Blocker 2: HA waits 15 s; a voice turn behind a long text turn goes on after VOICE_LOCK_WAIT_S, not 300 s."""
    from aerys_v2 import service
    monkeypatch.setattr(service, "VOICE_LOCK_WAIT_S", 0.2)
    monkeypatch.setattr(service, "_ask_turn", lambda graph, text, **kw: "voice reply")
    held, release = threading.Event(), threading.Event()

    def long_text_turn():
        with tl.thread_lock("person:v", what="a turn"):
            held.set()
            release.wait(5)

    t = threading.Thread(target=long_text_turn)
    t.start()
    assert held.wait(2)
    started = time.monotonic()
    out = service.ask(object(), "hey", thread_id="person:v", identity={"user_id": "u", "voice": True})
    assert out == "voice reply" and time.monotonic() - started < 2
    release.set()
    t.join(5)


# --- Codex review of 927ca4f: one deadline for the in-process wait, the connect and the database wait ----------

def test_the_connect_and_the_database_wait_fit_inside_the_callers_budget(monkeypatch):
    import psycopg
    seen, log = {}, []

    def connect(*a, **k):
        seen.update(k)
        return _Conn(log)

    monkeypatch.setattr(psycopg, "connect", connect)
    tl.set_lock_database("postgresql://x/y")
    with tl.thread_lock("person:budget", wait_s=3):
        pass
    assert seen["connect_timeout"] <= 3
    ms = next(int(q.split("'")[1].rstrip("ms")) for q, _ in log if "lock_timeout" in q)
    assert 0 < ms <= 3000


def test_a_budget_under_a_second_never_tries_the_database(monkeypatch):
    import psycopg
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: pytest.fail("no time to connect"))
    tl.set_lock_database("postgresql://x/y")
    with tl.thread_lock("person:tiny", wait_s=0.5):
        pass


def test_a_voice_turn_behind_a_busy_thread_never_touches_the_database(monkeypatch):
    """The in-process wait used the whole budget: no connect after it (that was 5 s more on a voice turn)."""
    import psycopg
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: pytest.fail("the budget is spent"))
    held, release = threading.Event(), threading.Event()

    def busy():
        with tl.thread_lock("person:vb", wait_s=0.1):     # the holder's own budget makes it skip the db too
            held.set()
            release.wait(5)

    t = threading.Thread(target=busy)
    t.start()
    assert held.wait(2)
    tl.set_lock_database("postgresql://x/y")
    started = time.monotonic()
    with tl.thread_lock("person:vb", wait_s=0.3):
        pass
    assert time.monotonic() - started < 1.0
    release.set()
    t.join(5)


def test_a_typed_turn_waits_a_short_while_then_goes_ahead(monkeypatch):
    """Chris 12/04 12:39: a short delay for his own typed message, not a long one (TURN_LOCK_WAIT_S)."""
    from aerys_v2 import service
    assert service.TURN_LOCK_WAIT_S == 30.0
    monkeypatch.setattr(service, "TURN_LOCK_WAIT_S", 0.2)
    monkeypatch.setattr(service, "_ask_turn", lambda graph, text, **kw: "typed reply")
    held, release = threading.Event(), threading.Event()

    def her_reply_in_progress():
        with tl.thread_lock("person:typed", what="a turn"):
            held.set()
            release.wait(5)

    t = threading.Thread(target=her_reply_in_progress)
    t.start()
    assert held.wait(2)
    started = time.monotonic()
    out = service.ask(object(), "and another thing", thread_id="person:typed",
                      identity={"user_id": "u", "platform": "discord"})
    assert out == "typed reply" and 0.15 < time.monotonic() - started < 2
    release.set()
    t.join(5)
