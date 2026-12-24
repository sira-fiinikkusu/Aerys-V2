"""#350: her threads read once and kept. The rules around the cache are tested here on a stand-in database; the SQL itself and
LangGraph's own reading are checked on a real Postgres (kael-notes/stitch/cachecheck.py)."""
import threading
from contextlib import contextmanager

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.checkpoint.postgres import PostgresSaver

from aerys_v2 import thread_cache as tc


class Db:
    """What the database holds, and how often the whole thread was read."""

    def __init__(self):
        self.stamp, self.messages, self.reads, self.during = ("1", "x1", "b1", None), [HumanMessage("hi", id="a")], 0, None


@pytest.fixture
def world(monkeypatch):
    db = Db()

    def whole(self, config):
        db.reads += 1
        if db.during:
            db.during()
        return CheckpointTuple({"configurable": {"thread_id": "t", "checkpoint_ns": "", "checkpoint_id": db.stamp[0]}},
                               {"id": db.stamp[0], "channel_versions": {"messages": "1"}, "versions_seen": {"chat": {}}, "channel_values": {"messages": list(db.messages)}},
                               {"step": 1}, None, [])
    monkeypatch.setattr(PostgresSaver, "get_tuple", whole)
    monkeypatch.setattr(PostgresSaver, "put", lambda self, config, *a: config)
    monkeypatch.setattr(tc.CachedSaver, "_stamp", lambda self, key: db.stamp)
    monkeypatch.setattr(tc, "READ_AHEAD_S", 0.0)
    saver = tc.CachedSaver.__new__(tc.CachedSaver)
    saver._kept, saver._keeping, saver._reading = tc.OrderedDict(), threading.Lock(), set()
    return db, saver


CFG = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}


def said(saver):
    return [m.content for m in saver.get_tuple(CFG).checkpoint["channel_values"]["messages"]]


def test_an_untouched_thread_is_read_once(world):
    db, saver = world
    assert said(saver) == said(saver) == said(saver) == ["hi"] and db.reads == 1


@pytest.mark.parametrize("part", range(4))
def test_any_change_in_the_database_is_seen_at_once(world, part):
    """A save (another process too), a row edited by hand, a retagged line, a pending write."""
    db, saver = world
    said(saver)
    db.messages.append(AIMessage("hello", id="b"))
    db.stamp = tuple("changed" if i == part else v for i, v in enumerate(db.stamp))
    assert said(saver) == ["hi", "hello"] and db.reads == 2


def test_a_save_while_it_is_being_read_is_never_missed(world):
    db, saver = world

    def another_process_saves():
        db.during, db.stamp = None, ("2", "x2", "b2", None)
    db.during = another_process_saves
    said(saver)
    db.messages.append(AIMessage("hello", id="b"))
    assert said(saver) == ["hi", "hello"] and db.reads == 2


def test_what_a_caller_does_to_its_copy_stays_its_own(world):
    db, saver = world
    got = saver.get_tuple(CFG)
    got.checkpoint["channel_values"]["messages"].append("junk")
    got.checkpoint["channel_versions"]["messages"] = "9"
    got.metadata["step"] = 99
    got.checkpoint["versions_seen"]["chat"]["messages"] = "seen"
    got.config["configurable"]["thread_id"] = "other"
    again = saver.get_tuple(CFG)
    assert said(saver) == ["hi"] and again.checkpoint["channel_versions"] == {"messages": "1"}
    assert again.checkpoint["versions_seen"] == {"chat": {}}
    assert again.metadata == {"step": 1} and again.config["configurable"]["thread_id"] == "t" and db.reads == 1


def test_an_older_checkpoint_by_name_is_never_answered_from_the_newest(world):
    db, saver = world
    said(saver)
    saver.get_tuple({"configurable": {"thread_id": "t", "checkpoint_ns": "", "checkpoint_id": "0"}})
    assert db.reads == 2


def test_after_a_save_the_next_turn_finds_it_ready(world):
    db, saver = world
    said(saver)
    db.stamp, db.messages = ("2", "x2", "b2", None), [HumanMessage("hi", id="a"), AIMessage("hello", id="b")]
    saver.put(CFG, {}, {}, {})
    for thread in threading.enumerate():
        if isinstance(thread, threading.Timer):
            thread.join(5)
    assert db.reads == 2 and said(saver) == ["hi", "hello"] and db.reads == 2


def test_a_thread_that_is_gone_is_gone(world):
    db, saver = world
    said(saver)
    db.stamp = None
    saver._stamp = lambda key: None
    assert saver.get_tuple(CFG) is None


def test_only_the_last_few_threads_stay_in_memory(world):
    db, saver = world
    for n in range(tc.KEEP + 3):
        saver.get_tuple({"configurable": {"thread_id": f"t{n}"}})
    assert len(saver._kept) == tc.KEEP and ("t0", "") not in saver._kept


class Shaky(tc.CachedSaver):
    """The cache over a saver in memory whose saves can fail."""

    def __init__(self):
        from langgraph.checkpoint.memory import InMemorySaver
        self.inner, self.down, self.serde = InMemorySaver(), False, InMemorySaver().serde
        self._kept, self._keeping, self._reading = tc.OrderedDict(), threading.Lock(), set()

    config_specs = []

    def get_next_version(self, current, channel):
        import random
        return f"{int(str(current or '0').split('.')[0]) + 1:032}.{random.random():016}"     # as the Postgres one: random at the end

    def _stamp(self, key):
        got = self.inner.get_tuple({"configurable": {"thread_id": key[0], "checkpoint_ns": key[1]}})
        return None if got is None else (got.config["configurable"]["checkpoint_id"], len(got.pending_writes or ()))

    def put_writes(self, *a, **k):
        return self.inner.put_writes(*a, **k)


def _shaky(monkeypatch):
    monkeypatch.setattr(PostgresSaver, "get_tuple", lambda self, config: self.inner.get_tuple(config))

    def put(self, *a):
        if self.down:
            raise ConnectionError("database blip")
        return self.inner.put(*a)
    monkeypatch.setattr(PostgresSaver, "put", put)
    return Shaky()


def test_the_turn_after_a_failed_save_answers_like_any_other(monkeypatch):
    """Review 12/24: 30 of 40 of these turns came back with nothing, or with his own words as her reply."""
    from test_voice_stream import fake_model

    from aerys_v2.factory import build_graph
    for n in range(25):
        saver, cfg = _shaky(monkeypatch), {"configurable": {"thread_id": f"person:{n}", "identity": {"user_id": "x"}}}
        graph = build_graph(fake_model("one", "two", "three"), soul="s", checkpointer=saver)
        graph.invoke({"messages": [HumanMessage("first")]}, cfg)
        saver.down = True
        with pytest.raises(ConnectionError):
            graph.invoke({"messages": [HumanMessage("second")]}, cfg)
        saver.down = False
        out = graph.invoke({"messages": [HumanMessage("third")]}, cfg)
        assert out is not None and isinstance(out["messages"][-1], AIMessage) and out["messages"][-2].content == "third"


def test_a_save_stands_when_there_is_no_thread_to_spare(world, monkeypatch):
    db, saver = world
    said(saver)

    class NoThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")
    monkeypatch.setattr(tc.threading, "Timer", NoThread)
    assert saver.put(CFG, {}, {}, {}) == CFG and saver._reading == set()


def test_everything_she_is_shown_is_still_cleaned():
    """Cleaning only what the window can keep: at every length, none of her own tags reach the model."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from aerys_v2.factory import build_graph
    seen = []

    class Watching(GenericFakeChatModel):
        def _generate(self, messages, *a, **k):
            seen.append(messages)
            return super()._generate(messages, *a, **k)
    for pairs in (1, 5, 9, 10, 11, 12, 13, 30):
        cfg = {"configurable": {"thread_id": f"person:{pairs}", "identity": {"user_id": "x", "privacy_context": "private"}}}
        graph = build_graph(Watching(messages=iter(["ok"])), soul="s", checkpointer=InMemorySaver(), history_window_messages=20)
        graph.update_state(cfg, {"messages": [m for n in range(pairs) for m in (HumanMessage(f"q{n}"), AIMessage(f"[softly] a{n}"))]}, as_node="chat")
        graph.invoke({"messages": [HumanMessage("now")]}, cfg)
        shown = [m.content for m in seen[-1] if isinstance(m, AIMessage)]
        assert shown and not any("[softly]" in str(c) for c in shown) and len(shown) <= 10
