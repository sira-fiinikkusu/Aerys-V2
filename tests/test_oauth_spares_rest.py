"""A ready process that nobody uses is let go while memory is short (12/26). No CLI is ever started here."""

import time

import pytest

from aerys_v2 import oauth_model as om
from aerys_v2 import warm_heads


@pytest.fixture
def pools(monkeypatch):
    """make(n) -> n pools with a spare each, the first used longest ago; gone = the pools whose spare was let go."""
    made, gone = [], []

    async def connect(self):
        return (self, len(made)), "/nowhere"

    async def discard(self, entry, *, interrupt=False):
        if self in made:            # not the pool another test file left running in this process (12/31)
            gone.append(self.model)

    monkeypatch.setattr(om._WarmClient, "_connect", connect)
    monkeypatch.setattr(om._WarmClient, "_discard", discard)
    monkeypatch.setattr(om, "_CLIENTS", {})
    monkeypatch.setattr(om, "REST_LOOK_S", 0.02)
    monkeypatch.setattr(warm_heads, "_room", lambda mb=None: mb != om.REST_BELOW_MB)     # short of memory

    def make(n, hours=None):
        for i in range(n):
            pool = om.warm_client_for(f"m{i}", [])
            pool._used = time.monotonic() - 3600 * (hours if hours is not None else 30 - i)
            made.append(pool)
        for pool in made:
            pool._loop.call_soon_threadsafe(pool._prewarm)
        return made

    yield make, gone
    for pool in made:
        pool._loop.call_soon_threadsafe(pool._loop.stop)
        pool._spare = None          # or close() waits for the stopped loop when Python ends


def _until(true, seconds=3.0):
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.01)
    return true()


def test_the_longest_unused_go_and_the_ones_used_last_stay(pools):
    make, gone = pools
    made = make(om.REST_KEEP + 3)
    assert _until(lambda: len(gone) == 3)
    time.sleep(0.2)
    assert sorted(gone) == ["m0", "m1", "m2"]
    assert [p._spare is None for p in made] == [True] * 3 + [False] * om.REST_KEEP


def test_with_memory_to_spare_every_pool_keeps_its_own(pools, monkeypatch):
    make, gone = pools
    monkeypatch.setattr(warm_heads, "_room", lambda mb=None: True)
    made = make(om.REST_KEEP + 3)
    assert _until(lambda: all(p._spare for p in made))
    time.sleep(0.2)
    assert not gone
    monkeypatch.setattr(warm_heads, "_room", lambda mb=None: False)       # it keeps looking: short later is soon enough
    assert _until(lambda: len(gone) == 3)


def test_one_used_within_hours_stays_however_many_there_are(pools):
    make, gone = pools
    made = make(om.REST_KEEP + 3, hours=om.REST_AFTER_S / 3600 - 1)
    assert _until(lambda: all(p._spare for p in made))
    time.sleep(0.2)
    assert not gone


def test_a_turn_after_that_starts_a_process_and_counts_as_use(pools):
    make, gone = pools
    first = make(om.REST_KEEP + 1)[0]
    assert _until(lambda: gone == ["m0"])
    entry = first._run(first._take(), timeout=5)
    assert entry[1] == "/nowhere" and time.monotonic() - first._used < 5
    first._loop.call_soon_threadsafe(first._prewarm)
    assert _until(lambda: "m1" in gone)       # now the one after it is the longest unused
    assert _until(lambda: first._spare is not None) and gone.count("m0") == 1       # its own may be ready a moment after


def test_a_spare_a_turn_has_taken_is_never_let_go_under_it(pools, monkeypatch):
    make, gone = pools
    first = make(om.REST_KEEP + 1, hours=0)[0]
    assert _until(lambda: first._spare is not None)
    old = first._spare
    assert first._run(first._take(), timeout=5) is old
    first._used -= 40 * 3600                   # a very long turn
    time.sleep(0.2)
    assert not gone


def test_room_is_asked_for_the_amount_it_is_given(monkeypatch, tmp_path):
    import io

    monkeypatch.setattr("builtins.open", lambda *a, **k: io.StringIO("MemAvailable:    1500000 kB\n"))
    assert warm_heads._room() is True and warm_heads._room(2000) is False
