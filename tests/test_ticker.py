"""The one loop under all her watchers (ticker.py), and that each of them really gets onto it."""
import ast
import importlib
import logging
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from aerys_v2 import ticker

LOG = logging.getLogger("test.ticker")
SRC = Path(ticker.__file__).parent


class Enough(BaseException):
    """Ends a loop that has no other end (no ordinary error does)."""


def watchers():
    """(module, class) for every run_forever in her code that stands on the shared loop."""
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef):
                for fn in node.body:
                    if isinstance(fn, ast.FunctionDef) and fn.name == "run_forever" and "tick_forever" in ast.dump(fn):
                        yield ".".join(("aerys_v2", *path.relative_to(SRC).with_suffix("").parts)), node.name


FOUND = list(watchers())


def test_they_are_all_there():
    assert len(FOUND) == 19, FOUND


@pytest.mark.parametrize("module, name", FOUND)
def test_every_watcher_starts_its_loop(monkeypatch, module, name):
    mod, went = importlib.import_module(module), []
    monkeypatch.setattr(mod, "tick_forever", lambda *a, **kw: went.append((a, kw)))
    me = MagicMock()
    getattr(mod, name).run_forever(me)
    (tick, _every, called, _log), kw = went[0]
    assert tick is me.tick and called and set(kw) <= {"stop", "wake", "sleep"}


def test_a_tick_that_fails_costs_only_that_tick(caplog):
    ticks, waits = [], []

    def tick():
        ticks.append(1)
        if len(ticks) == 2:
            raise ValueError("no")

    def sleep(s):
        waits.append(s)
        if len(waits) == 3:
            raise Enough
    with pytest.raises(Enough), caplog.at_level("WARNING", "test.ticker"):
        ticker.tick_forever(tick, 60, "storm watch", LOG, sleep=sleep)
    assert len(ticks) == 3 and waits == [60, 60, 60]
    assert [r.getMessage() for r in caplog.records] == ["storm watch tick failed"] and caplog.records[0].exc_info


def test_stop_ends_it_in_the_middle_of_a_wait():
    stop, begun = threading.Event(), threading.Event()
    t = threading.Thread(target=ticker.tick_forever, args=(begun.set, 60, "x", LOG), kwargs={"stop": stop}, daemon=True)
    t.start()
    assert begun.wait(5)
    stop.set()
    t.join(5)
    assert not t.is_alive()


def test_news_cuts_one_wait_short():
    wake, ticks = threading.Event(), []
    t = threading.Thread(target=ticker.tick_forever, args=(lambda: ticks.append(1), 60, "x", LOG), kwargs={"wake": wake}, daemon=True)
    t.start()
    for want in (1, 2, 3):
        end = time.monotonic() + 5
        while len(ticks) < want and time.monotonic() < end:
            time.sleep(.005)
        assert len(ticks) == want
        time.sleep(.03)
        assert len(ticks) == want                       # one piece of news, one early look
        wake.set()


def test_a_loop_waits_for_one_thing_only():
    """With both, the wake was cleared unheard and its news waited the whole interval (Codex 12/30)."""
    with pytest.raises(ValueError, match="not several"):
        ticker.tick_forever(lambda: None, 1, "x", LOG, stop=threading.Event(), wake=threading.Event())
