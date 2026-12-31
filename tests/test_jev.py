"""The one runner under her judges (jev.py). Each judge's own tests say what it asks and how it decides."""
import contextvars
import threading
import time
from types import SimpleNamespace

import pytest

from aerys_v2 import jev


class Jev:
    def __init__(self, wait=None, error=None):
        self.wait, self.error, self.asked = wait, error, []

    def system_one(self, **kw):
        self.asked.append(kw)
        if self.wait is not None:
            self.wait.wait(5)
        if self.error:
            raise self.error
        return SimpleNamespace(answers={"q": SimpleNamespace(noul=.7)})


def read(answers):
    return answers["q"].noul


def judge(client, at_once=2, timeout_s=2.0):
    return jev.Bounded(client, model="m", timeout_s=timeout_s, at_once=at_once)


def free(j):
    """How many could start now."""
    n = 0
    while j._inflight.acquire(blocking=False):
        n += 1
    for _ in range(n):
        j._inflight.release()
    return n


def until(true):
    end = time.monotonic() + 5
    while not true() and time.monotonic() < end:
        time.sleep(.005)
    return true()


@pytest.mark.parametrize("v, want", [(.4, .4), (0, 0.0), (1, 1.0), (True, None), ("0.4", None), (None, None),
                                     (float("nan"), None), (float("inf"), None), (10**1000, None), (1.2, None), (-.1, None)])
def test_what_counts_as_a_score(v, want):
    assert jev.score(v) == want


def test_an_answer_in_time():
    client = Jev()
    assert judge(client)._ask({"s": 1}, {"q": 2}, read) == (.7, "")
    assert client.asked == [{"state": {"s": 1}, "questions": {"q": 2}, "model": "m"}]


def test_a_late_answer_is_never_used_and_gives_its_place_back():
    gate = threading.Event()
    j = judge(Jev(wait=gate), timeout_s=.05)
    assert j._ask({}, {}, read) == (None, "timeout")
    assert free(j) == 1                       # it is still under way
    gate.set()
    assert until(lambda: free(j) == 2)


def test_an_answer_that_landed_late_is_late_even_when_the_caller_woke_later_still(monkeypatch):
    j = judge(Jev(), timeout_s=1.0)
    clock = iter([0.0, 1.5])                  # asked at 0, landed at 1.5
    monkeypatch.setattr(jev.time, "monotonic", lambda: next(clock))
    assert j._ask({}, {}, read) == (None, "timeout")


def test_too_many_at_once_is_busy_and_nothing_is_asked():
    gate = threading.Event()
    client = Jev(wait=gate)
    j = judge(client, at_once=1, timeout_s=.05)
    j._ask({}, {}, read)
    assert j._ask({}, {}, read) == (None, "busy") and len(client.asked) == 1
    gate.set()


def test_an_error_has_its_name_wherever_it_happens(monkeypatch):
    j = judge(Jev(error=ConnectionError("no")))
    assert j._ask({}, {}, read) == (None, "ConnectionError") and until(lambda: free(j) == 2)
    assert judge(Jev())._ask({}, {}, lambda answers: answers["other"]) == (None, "KeyError")

    class NoThread:
        def __init__(self, **kw):
            raise RuntimeError("can't start new thread")
    monkeypatch.setattr(jev.threading, "Thread", NoThread)
    j = judge(Jev())
    assert j._ask({}, {}, read) == (None, "RuntimeError") and free(j) == 2


def test_the_turns_context_goes_along():
    here = contextvars.ContextVar("here", default="nowhere")
    here.set("this turn")
    assert judge(Jev(), at_once=None)._ask({}, {}, lambda answers: here.get()) == ("this turn", "")


def test_no_key_no_client():
    assert jev.client_for(None, model="m", timeout_s=1) is None
    assert jev.client_for(SimpleNamespace(typesafe_api_key=None), model="m", timeout_s=1) is None
