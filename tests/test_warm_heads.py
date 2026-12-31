"""#350: her fixed opening is sent once more before it goes cold, and that call touches nothing."""
import pytest

from aerys_v2 import warm_heads
from aerys_v2.warm_heads import ASK, HeadKeeper, KEPT_S, REFRESH_AFTER_S

HERS = {"cache_read_input_tokens": 32_293, "cache_creation_input_tokens": 2_029}      # a real voice action, 12/23 20:35: 11,201 letters of opening
HEAD = {"type": "text", "text": "h" * 11_201, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
TURN = [HEAD, {"type": "text", "text": "his words"}]


class Rig:
    def __init__(self, hour=12, idle_stop_h=10):
        self.now, self.hour, self.sent, self.busy = 1000.0, hour, [], False
        self.keeper = HeadKeeper(start_hour=7, end_hour=24, idle_stop_h=idle_stop_h, clock=lambda: self.now, hour=lambda: self.hour)

    def ask(self, blocks):
        if self.busy:
            return None
        self.sent.append(blocks)
        return {"cache_read_input_tokens": 30000}

    def turn(self, key="a", blocks=TURN, kept=34_322, who=None, thread=None, does=None, **how):
        recipe = who and {"node": "model", "partial": True, "conf": {"identity": {"user_id": who, **how}, "thread_id": thread or f"person:{who}",
                                                                     **({"specialist": True} if does else {})}}
        self.keeper.note((key,), blocks, self.ask, kept, recipe)

    def says(self, who, thread=None, does=None, **how):
        """Somebody talks to her: each one's opening is another text, and so is each way of theirs."""
        way = "".join(f"{w} " for w in (does, *how) if w)
        self.turn(blocks=[{**HEAD, "text": f"{way}{who} {thread} " + HEAD["text"]}, TURN[1]], who=who, thread=thread, does=does, **how)

    def warmed(self):
        return sorted(b[0]["text"].split(" hhhh")[0] for b in self.sent)

    def after(self, seconds):
        self.now += seconds
        return self.keeper.refresh()


def test_it_is_sent_once_before_the_hour_is_up_and_again_an_hour_on():
    rig = Rig()
    rig.turn()
    assert rig.after(REFRESH_AFTER_S - 1) == 0
    assert rig.after(2) == 1 and rig.after(60) == 0
    assert rig.after(REFRESH_AFTER_S) == 1
    assert rig.sent[0] == [HEAD, ASK] and "his words" not in str(rig.sent)      # the opening only, never what was said


def test_a_turn_starts_the_clock_again():
    rig = Rig()
    rig.turn()
    rig.after(REFRESH_AFTER_S - 60)
    rig.turn()
    assert rig.after(120) == 0


def test_gone_cold_is_left_alone():
    rig = Rig()
    rig.turn()
    assert rig.after(KEPT_S) == 0 and rig.after(60) == 0 and rig.sent == []


@pytest.mark.parametrize("hour,sent", [(6, 0), (7, 1), (23, 1), (0, 0)])
def test_only_while_people_are_about(hour, sent):
    rig = Rig(hour=hour)
    rig.turn()
    assert rig.after(REFRESH_AFTER_S + 1) == sent


def test_it_stops_when_nobody_has_talked_to_her_for_long():
    rig = Rig(idle_stop_h=2)
    rig.turn()
    assert [rig.after(REFRESH_AFTER_S + 1) for _ in range(4)] == [1, 1, 0, 0]


def test_a_failure_is_dropped_and_never_tried_again_until_a_turn():
    rig = Rig()
    rig.keeper.note(("a",), TURN, lambda blocks: 1 / 0, 34_322)
    assert rig.after(REFRESH_AFTER_S + 1) == 0 and rig.after(60) == 0
    rig.turn()
    assert rig.after(REFRESH_AFTER_S + 1) == 1


def test_a_turn_during_a_failed_refresh_is_kept():
    rig = Rig()

    def fails_while_he_talks(blocks):
        rig.turn()
        raise RuntimeError("busy")
    rig.keeper.note(("a",), TURN, fails_while_he_talks, 34_322)
    rig.after(REFRESH_AFTER_S + 1)
    assert rig.after(REFRESH_AFTER_S + 1) == 1


@pytest.mark.parametrize("blocks,kept", [([], 34_322), ([HEAD], 34_322),                     # nothing after the opening
                                         ([{"type": "text", "text": "h" * 11_201}, TURN[1]], 34_322),     # not marked
                                         ([{**HEAD, "text": "h" * 6_161}, TURN[1]], 2_765),             # a small helper call
                                         (TURN, 0)])                                                    # the service kept nothing
def test_only_a_marked_opening_the_service_holds_a_lot_for_is_worth_it(blocks, kept):
    rig = Rig()
    rig.turn(blocks=blocks, kept=kept)
    assert rig.after(REFRESH_AFTER_S + 1) == 0


@pytest.mark.parametrize("letters,kept", [(9_342, 30_557), (11_201, 34_322), (15_446, 33_986)])
def test_every_real_opening_of_hers_counts(letters, kept):
    """The sizes of 12/23. The first version wanted 40,000 letters, so it never kept one of them and said nothing."""
    rig = Rig()
    rig.turn(blocks=[{**HEAD, "text": "h" * letters}, TURN[1]], kept=kept)
    assert rig.after(REFRESH_AFTER_S + 1) == 1


def test_only_the_newest_few_are_kept():
    rig = Rig()
    for n in range(warm_heads.MAX_HEADS + 3):
        rig.now += 1
        rig.turn(blocks=[{**HEAD, "text": HEAD["text"] + str(n)}, TURN[1]])
    assert rig.after(REFRESH_AFTER_S + 1) == warm_heads.MAX_HEADS


def test_conversation_and_action_openings_are_both_kept():
    """Same model, same tools, another text: a light command must not make her forget the conversation's opening."""
    rig = Rig()
    rig.turn()
    rig.turn(blocks=[{**HEAD, "text": "action " + HEAD["text"]}, TURN[1]])
    assert rig.after(REFRESH_AFTER_S + 1) == 2 and {b[0]["text"][:6] for b in rig.sent} == {"hhhhhh", "action"}


def test_a_busy_pool_is_left_alone_and_looked_at_again():
    rig = Rig()
    rig.turn()
    rig.busy = True
    assert rig.after(REFRESH_AFTER_S + 1) == 0
    rig.busy = False
    assert rig.after(60) == 1


def test_in_the_morning_the_newest_opening_goes_once_although_it_is_cold():
    rig = Rig(hour=23, idle_stop_h=12)
    rig.turn(blocks=[{**HEAD, "text": "older " + HEAD["text"]}, TURN[1]])
    rig.now += 60
    rig.turn()
    rig.hour = 3
    assert rig.after(6 * 3600) == 0
    rig.hour = 7
    assert rig.after(3600) == 1 and rig.sent == [[HEAD, ASK]]
    assert rig.after(60) == 0 and rig.after(REFRESH_AFTER_S) == 1


def test_a_night_with_nobody_there_is_a_morning_with_nothing_to_send():
    rig = Rig(hour=20, idle_stop_h=4)
    rig.turn()
    rig.hour = 2
    rig.after(6 * 3600)
    rig.hour = 7
    assert rig.after(5 * 3600) == 0


def test_the_morning_is_ready_for_the_people_who_live_here_whoever_spoke_last():
    """12/28: he last spoke at 17:51, a guest at 21:33, her heartbeat at 03:43. His first words at 08:02 were read anew."""
    rig = Rig(hour=17, idle_stop_h=12)
    rig.says("him")
    rig.says("her")
    rig.now += 4 * 3600
    rig.says("voice-guest:pendant:1")
    rig.says("him", "kael:letters")
    rig.says("him", "person:voice-unplaced:a1")                             # a clip nobody placed carries his id too
    rig.says("voice-household")
    rig.says("voice-guest:2")
    rig.hour = 3
    rig.after(6 * 3600)
    rig.says("him", "sentinel:heartbeat")
    rig.hour = 7
    rig.busy = True
    assert rig.after(4 * 3600) == 0                                         # somebody is just talking to her
    rig.busy = False
    assert rig.after(60) == 2 and rig.warmed() == ["her None", "him None"]
    assert rig.after(REFRESH_AFTER_S) == 2                                  # and stays so until they come


def test_the_morning_is_ready_for_each_way_he_talks_to_her():
    """12/30: his last words at night were talk, his first at 09:05 "turn off the fan": another set of tools, all read anew."""
    rig = Rig(hour=20, idle_stop_h=12)
    rig.says("him", does="fan", voice=True)
    rig.now += 60
    rig.says("him", "person:him:older", voice=True)
    rig.now += 60
    rig.says("him", voice=True)
    rig.says("him")
    rig.says("him", voice=True, ambient=True)
    rig.says("her", does="fan", voice=True)
    rig.hour = 3
    rig.after(6 * 3600)
    rig.hour = 7
    assert rig.after(5 * 3600) == 5
    assert rig.warmed() == ["fan voice her None", "fan voice him None", "him None", "voice ambient him None", "voice him None"]


def test_a_guest_never_pushes_out_a_way_of_his():
    rig = Rig()
    for does in ("fan", None):
        rig.says("him", does=does, voice=True)
    for n in range(warm_heads.MAX_HEADS + 2):
        rig.now += 1
        rig.says(f"voice-guest:{n}")
    rig.after(REFRESH_AFTER_S + 1)
    assert len(rig.sent) == warm_heads.MAX_HEADS and {"fan voice him None", "voice him None"} <= set(rig.warmed())


@pytest.mark.parametrize("proven", [True, None])
@pytest.mark.parametrize("order", [("person:voice-unplaced:a1", None), (None, "person:voice-unplaced:a1")])
def test_the_same_opening_from_a_clip_nobody_placed_is_still_his(proven, order):
    rig = Rig(hour=20, idle_stop_h=12)
    for thread in order:
        rig.turn(who="him", thread=thread)
        for head in rig.keeper._heads.values():
            head.proven = head.proven or proven
    rig.says("sam")
    rig.hour = 3
    rig.after(6 * 3600)
    rig.hour = 7
    assert rig.after(5 * 3600) == 2 and HEAD in [b[0] for b in rig.sent]


def test_a_morning_short_of_memory_waits_as_long_as_it_takes(monkeypatch):
    rig = Rig(hour=20, idle_stop_h=12)
    rig.says("him")
    rig.hour = 3
    rig.after(6 * 3600)
    rig.hour = 7
    monkeypatch.setattr(warm_heads, "_room", lambda mb=None: False)
    assert rig.after(5 * 3600) == 0 and rig.after(KEPT_S + 60) == 0
    monkeypatch.setattr(warm_heads, "_room", lambda mb=None: True)
    assert rig.after(60) == 1


def test_short_of_memory_nothing_is_sent_and_the_openings_go_cold(monkeypatch):
    """An opening kept in use keeps its process in use too, about 200 MB, and that is what the machine needs back."""
    rig = Rig()
    rig.says("him")
    asked = []
    monkeypatch.setattr(warm_heads, "_room", lambda mb=None: asked.append(mb) or False)
    assert rig.after(REFRESH_AFTER_S + 1) == 0 and asked == [warm_heads.SPARE_MB]
    assert rig.after(KEPT_S) == 0 and not rig.keeper._heads


def test_a_persons_newest_opening_outlasts_the_others_but_not_for_ever():
    rig = Rig(idle_stop_h=12)
    rig.says("him", "person:him:old")
    rig.now += 60
    rig.says("him")
    rig.says("voice-guest:1")
    for _ in range(15):                                                     # 12.5 hours, a look at every refresh
        rig.after(REFRESH_AFTER_S)
    rig.sent.clear()
    assert rig.after(REFRESH_AFTER_S) == 1 and rig.warmed() == ["him None"]
    for _ in range(21):                                                     # 30.8 hours
        rig.after(REFRESH_AFTER_S)
    assert rig.after(REFRESH_AFTER_S) == 0


# ---- the real model and the real pool --------------------------------------------------------------------------------

def real_model(monkeypatch, refresh, asked):
    from aerys_v2 import oauth_model

    class Pool:
        def ask(self, blocks):
            asked.append(blocks)
            return "Hi.", [], {"usage": HERS}

        def ask_stream(self, blocks):
            asked.append(blocks)
            yield "Hi."
            yield "Hi.", [], {"usage": HERS}

        def __init__(self, partial):
            self.partial = partial

        def refresh(self, blocks):
            return refresh(self.partial, blocks)
    monkeypatch.setattr(oauth_model, "warm_client_for", lambda model, tools, timeout, partial=False: Pool(partial))
    return oauth_model.ClaudeOAuthChatModel(model="claude-sonnet-5-5")


def her_prompt():
    from langchain_core.messages import AIMessage, HumanMessage
    from aerys_v2.history import prompt_with_context
    return prompt_with_context("her soul " + "s" * 11_000, [HumanMessage(content="earlier"), AIMessage(content="yes"),
                                                           HumanMessage(content="PRIVATE WORDS")], "PRIVATE MEMORY", instructions="style")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("talking,kept", [(True, 1), (False, 0)])
def test_a_persons_turn_is_kept_warm_through_its_own_pool_with_the_opening_only(monkeypatch, talking, kept, stream):
    from aerys_v2.factory import TURN_FLAGS
    rig, asked, warmed = Rig(), [], []
    monkeypatch.setattr(warm_heads, "_KEEPER", rig.keeper)
    model = real_model(monkeypatch, lambda partial, blocks: warmed.append((partial, blocks)) or {}, asked)
    token = TURN_FLAGS.set(set() if talking else None)
    try:
        list(model.stream(her_prompt())) if stream else model.invoke(her_prompt())
    finally:
        TURN_FLAGS.reset(token)
    assert rig.after(REFRESH_AFTER_S + 1) == kept and len(asked) == 1
    if kept:
        partial, blocks = warmed[0]
        assert partial is stream and blocks[0] == asked[0][0] and "her soul" in blocks[0]["text"] and blocks[1] == ASK
        assert "PRIVATE" in str(asked) and "PRIVATE" not in str(blocks)


def real_pool(monkeypatch, takes):
    """The real pool and its loop; only what the CLI process does is replaced: TAKES seconds per prompt."""
    import asyncio
    from aerys_v2.oauth_model import _WarmClient

    said = []

    async def turn(self, prompt, on_text=None):
        try:
            await asyncio.sleep(takes[prompt])
        except asyncio.CancelledError:
            said.append(f"{prompt} stopped")
            raise
        said.append(prompt)
        return "ok", [], {"usage": {"cache_read_input_tokens": 9}}
    monkeypatch.setattr(_WarmClient, "_turn", turn)
    return _WarmClient("m", partial=True), said


def test_the_real_pool_never_waits_behind_or_holds_up_a_turn(monkeypatch):
    pool, said = real_pool(monkeypatch, {"warm-up": 0})
    with pool._lock:
        assert pool.refresh("warm-up") is None and said == []
    assert pool.refresh("warm-up") == {"cache_read_input_tokens": 9} and said == ["warm-up"]
    assert not pool._lock.locked()


@pytest.mark.parametrize("stream", [False, True])
def test_a_turn_stops_the_warm_up_that_is_on_its_pool(monkeypatch, stream):
    """After a restart a warm-up can take seconds, and somebody may speak just then: he never waits for it."""
    import threading
    import time
    pool, said = real_pool(monkeypatch, {"warm-up": 15, "his words": 0})
    got = []
    warm = threading.Thread(target=lambda: got.append(pool.refresh("warm-up")))
    warm.start()
    while pool._refreshing is None:
        time.sleep(0.01)
    time.sleep(0.05)
    began = time.monotonic()
    out = list(pool.ask_stream("his words"))[-1] if stream else pool.ask("his words")
    assert out[0] == "ok" and time.monotonic() - began < 3
    warm.join(3)
    assert got == [None] and said == ["warm-up stopped", "his words"] and not pool._lock.locked()


def test_a_warm_up_past_its_limit_is_stopped(monkeypatch):
    import concurrent.futures
    import time
    from aerys_v2 import oauth_model
    assert oauth_model.REFRESH_LIMIT_S <= 20
    monkeypatch.setattr(oauth_model, "REFRESH_LIMIT_S", 0.1)
    pool, said = real_pool(monkeypatch, {"warm-up": 15})
    with pytest.raises(concurrent.futures.TimeoutError):
        pool.refresh("warm-up")
    end = time.monotonic() + 3
    while not said and time.monotonic() < end:
        time.sleep(0.01)
    assert said == ["warm-up stopped"] and not pool._lock.locked()


@pytest.mark.parametrize("stream", [False, True])
def test_a_warm_up_that_slips_in_between_two_turns_is_stopped_too(monkeypatch, stream):
    """The review, 12/24: somebody waits behind another's turn, and the warm-up takes the pool the moment that one lets go."""
    import threading
    import time
    pool, said = real_pool(monkeypatch, {"warm-up": 15, "his words": 0})
    real, waiting, warm_has_it = pool._lock, threading.Event(), threading.Event()

    class Handed:
        """Another person's turn is on the pool; when it lets go, the warm-up gets it first, as the scheduler may choose."""
        def acquire(self, blocking=True, timeout=-1):
            if threading.current_thread() is not his:
                return real.acquire(blocking, timeout) if blocking else real.acquire(False)
            waiting.set()
            if not warm_has_it.wait(None if timeout < 0 else timeout):
                return False
            return real.acquire(True, timeout)

        def __getattr__(self, name):
            return getattr(real, name)

        def __enter__(self):
            return self.acquire()

        def __exit__(self, *a):
            real.release()
    pool._lock = Handed()
    out, got = [], []
    his = threading.Thread(target=lambda: out.append(
        list(pool.ask_stream("his words"))[-1] if stream else pool.ask("his words")))
    his.start()
    assert waiting.wait(5)                  # he looked for a warm-up, there was none, and he waits
    warm = threading.Thread(target=lambda: got.append(pool.refresh("warm-up")))
    warm.start()
    while pool._refreshing is None:
        time.sleep(0.005)
    warm_has_it.set()
    his.join(5)
    assert out and out[0][0] == "ok", "he stands behind a warm-up"
    warm.join(3)
    assert got == [None] and said[-1] == "his words" and not real.locked()


def test_a_process_that_was_starting_when_he_spoke_is_his(monkeypatch):
    """The review, 12/24: he spoke 0.95 s into a start of 1 s, it was thrown away, and he waited for one from the beginning."""
    import asyncio
    import threading
    from aerys_v2.oauth_model import _WarmClient
    started, asked, thrown = [], [], []
    first_begun, may_finish = threading.Event(), threading.Event()

    class Client:
        def __init__(self, number):
            self.number = number

        async def query(self, prompt, session_id=None):
            asked.append((self.number, prompt))

        async def receive_response(self):
            for nothing in ():
                yield nothing

    async def connect(self):
        started.append(Client(len(started) + 1))
        mine = started[-1]
        first_begun.set()
        while not may_finish.is_set():
            await asyncio.sleep(0.01)
        return mine, "/nowhere"

    async def discard(self, entry, *, interrupt=False):
        thrown.append(entry[0].number)
    monkeypatch.setattr(_WarmClient, "_connect", connect)
    monkeypatch.setattr(_WarmClient, "_discard", discard)
    pool, got = _WarmClient("m"), []
    warm = threading.Thread(target=lambda: got.append(pool.refresh("warm-up")))
    warm.start()
    assert first_begun.wait(20)                     # it is starting, for the warm-up
    his = threading.Thread(target=lambda: pool.ask("his words"))
    his.start()                                     # and now he speaks
    warm.join(20)
    assert got == [None]
    may_finish.set()
    his.join(20)
    assert asked == [(1, "his words")], "the very process that was starting answers him, and the warm-up was never sent"
    assert 1 not in thrown[:-1] and len(started) == 2, "his, and the next one's"


def test_off_is_nothing_at_all_and_it_needs_the_trailing_layout(monkeypatch):
    from aerys_v2.config import Settings
    monkeypatch.setattr(warm_heads, "_KEEPER", None)
    monkeypatch.setattr(HeadKeeper, "start", lambda self: None)
    made = lambda **kw: warm_heads.arm(Settings(_env_file=None, anthropic_api_key="t", **kw))
    assert made() is None and not warm_heads.on()
    assert made(warm_heads=True, prompt_context_trailing=False) is None and not warm_heads.on()
    assert made(warm_heads=True, prompt_context_trailing=True) is not None and warm_heads.on()


@pytest.mark.parametrize("out", [None, "ok", ("Hi.", [], None), ("Hi.", [], {"usage": {"cache_read_input_tokens": "?"}})])
def test_nothing_odd_in_the_bookkeeping_costs_her_the_turn(monkeypatch, out):
    from aerys_v2.factory import TURN_FLAGS
    monkeypatch.setattr(warm_heads, "_KEEPER", Rig().keeper)
    model = real_model(monkeypatch, lambda partial, blocks: {}, [])
    token = TURN_FLAGS.set(set())
    try:
        model._note_head(TURN, type("P", (), {"refresh": None})(), out)
    finally:
        TURN_FLAGS.reset(token)
    assert warm_heads._KEEPER._heads == {}
