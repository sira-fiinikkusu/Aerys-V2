"""A start or a change of a home job whose answer got lost (#335 reviews, 12/26): it is one job, it lands on his list, and when
nobody can say what became of it she says that, never that it failed.

Through her real loop, the official tools and the real SDK client; Line is the road to her home server, which loses answers. With
KNOWS the server behind it keeps each start's id as home/server.py does; without, it is one from before the ids."""

from __future__ import annotations

import asyncio
import gc
import weakref
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage
from test_home_checkin import setup_job
from test_home_jobs import (DM_THREAD, HOME_URL, OWNER, START, TEXT, TOKEN, UNSURE, VOICE_THREAD, Box, _ledger_request, call,
                            home, tool_texts)

from aerys_v2 import home_jobs
from aerys_v2.home_jobs import CHANGE_UNSURE, EXTEND_UNSURE, START_UNSURE
from aerys_v2.outside_guard import unwrap_outside

LOST = httpx.RemoteProtocolError("Server disconnected without sending a response.")
NO = "Failed to launch async subagent 'home': "


@pytest.fixture(autouse=True)
def she_asks_once(monkeypatch):
    monkeypatch.setattr(home_jobs, "ASK_S", 0.2)


class Line:
    def __init__(self, home, *, knows=True):
        self.serve, self.runs, self.knows, self.made = home.handler, home.runs, knows, {}
        self.sent, self.looks, self.asked = [], [], 0
        self.lose, self.how, self.then_down, self.away, self.down = [], LOST, False, 99, 0      # DOWN: how many tries find nobody there
        self.paused, self.extended = False, 0
        home.handler = self

    def __call__(self, request):
        path, start_id = request.url.path, request.headers.get("x-home-start")
        if self.down:
            self.down -= 1
            raise httpx.ConnectError("connection refused")
        if path.startswith("/starts/"):
            self.asked += 1
            assert request.headers["authorization"] == f"Bearer {TOKEN}"
            answer = httpx.Response(200, json=self.became(path[8:])) if self.knows else httpx.Response(404, json={"detail": "Not Found"})
        elif request.method != "POST":
            self.looks.append(start_id)
            answer = self.serve(request)
        elif path.endswith("/extend"):
            answer = httpx.Response(200 if self.paused else 409, json={})
            self.extended += self.paused
            self.paused = False
        else:
            self.sent.append((path, start_id))
            again = self.made.get((start_id, path)) if self.knows else None
            answer = httpx.Response(200, json=again) if again else self.serve(request)
            if start_id and answer.status_code == 200:
                self.made[start_id, path] = answer.json()
        if self.lose and path.startswith(self.lose[0][0]) and path.endswith(self.lose[0][1]):
            self.lose.pop(0)
            self.down = self.away if self.then_down else 0
            raise self.how
        return answer

    def became(self, start_id):
        mine = [body for (i, _), body in self.made.items() if i == start_id]
        run = next((self.runs[b["run_id"]] for b in mine if "run_id" in b), {})
        return {"thread_id": next((b["thread_id"] for b in mine), None), "run_id": run.get("run_id"), "status": run.get("status")}


THREADS, RUNS, ASK, EXTEND = ("/threads", "/threads"), ("/threads", "/runs"), ("/starts", ""), ("/threads", "/extend")


def turn(b, name, args, on_loop=False):
    """What she is told. Her own loop is sync; ON_LOOP goes through the async side of the same middleware and tool."""
    if not on_loop:
        return unwrap_outside(tool_texts(b.turn([call(name, args), AIMessage(content="Said.")], TEXT)[0])[0])
    ledger, gate, subagents = b.jobs.middleware[:3]
    official = next(t for t in subagents.tools if t.name == name)

    async def tool(request):
        return await official.coroutine(**args, runtime=request.runtime)

    request = _ledger_request(TEXT, name, args, thread=DM_THREAD)
    result = asyncio.run(ledger.awrap_tool_call(request, lambda r: gate.awrap_tool_call(r, tool)))
    return result if isinstance(result, str) else result.update["messages"][0].content


def statuses(home):
    return [(r["run_id"], r["status"]) for r in home.runs.values()]


@pytest.mark.parametrize("on_loop", [False, True])
@pytest.mark.parametrize("lost, sends", [(THREADS, 2), (RUNS, 2)])
@pytest.mark.parametrize("how", [LOST, httpx.ReadTimeout("timed out"), httpx.ReadError("reset")])
def test_a_start_whose_answer_was_lost_is_one_job_and_on_his_list(home, on_loop, lost, sends, how):
    b, line = Box(), Line(home)
    line.lose, line.how = [lost], how
    assert turn(b, "start_async_task", START, on_loop) == "Launched async subagent. task_id: t-1"
    assert list(home.threads) == ["t-1"] and statuses(home) == [("r-1", "running")]
    job = b.ledger.load(OWNER)["t-1"]
    assert (job["run_id"], job["status"], job["agent_name"], job["asked_on"]) == ("r-1", "running", "home", "discord")
    assert len({i for _, i in line.sent}) == 1 and line.sent[0][1] and line.asked == 1 and len(line.sent) == sends
    assert home.created("run")[0][2]["input"]["messages"] == [{"role": "user", "content": START["description"]}]
    assert "status: running" in turn(b, "list_async_tasks", {})            # and the official tools read that record


@pytest.mark.parametrize("on_loop", [False, True])
def test_a_change_whose_answer_was_lost_stops_the_running_job_once(home, on_loop):
    b, line = Box(), Line(home)
    turn(b, "start_async_task", START, on_loop)
    line.lose = [RUNS]
    change = {"task_id": "t-1", "message": "Make it blue."}
    assert turn(b, "update_async_task", change, on_loop) == "Updated async subagent. task_id: t-1"
    assert statuses(home) == [("r-1", "interrupted"), ("r-2", "running")]
    job = b.ledger.load(OWNER)["t-1"]
    assert (job["run_id"], job["agent_name"], job["asked_on"]) == ("r-2", "home", "discord")
    start, change = line.sent[0][1], line.sent[-1][1]
    assert [i for _, i in line.sent] == [start, start, change] and start != change


@pytest.mark.parametrize("lost", [[RUNS, ASK], [THREADS, RUNS], [THREADS, ASK, RUNS]])
def test_one_lost_answer_after_another_is_still_one_job_that_started(home, monkeypatch, lost):
    """Review 2, finding 1: she knew it had arrived, the repeat's answer was lost too, and she said it failed."""
    monkeypatch.setattr(home_jobs, "ASK_S", 3.0)
    b, line = Box(), Line(home)
    line.lose = list(lost)
    assert "Launched" in turn(b, "start_async_task", START)
    assert not line.lose and statuses(home) == [("r-1", "running")] and list(b.ledger.load(OWNER)) == ["t-1"]


@pytest.mark.parametrize("gone", ["nobody there", "a proxy that says 502"])
def test_a_home_machine_that_is_just_restarting_is_waited_for(home, monkeypatch, gone):
    monkeypatch.setattr(home_jobs, "ASK_S", 3.0)
    b, line = Box(), Line(home)
    line.lose, answers = [RUNS], [httpx.Response(502)]
    if gone == "nobody there":
        line.then_down, line.away = True, 1
    else:
        monkeypatch.setattr(home, "handler", lambda request: answers.pop() if "/starts/" in request.url.path and answers else line(request))
    assert "Launched" in turn(b, "start_async_task", START) and statuses(home) == [("r-1", "running")]


def test_a_job_that_ended_before_its_answer_was_found_is_not_on_record_as_running(home):
    b, line = Box(), Line(home)
    line.lose, line.how = [RUNS], httpx.ReadTimeout("timed out")
    serve = line.serve
    line.serve = lambda request: (serve(request), home.finish())[0]
    assert "Launched" in turn(b, "start_async_task", START) and b.ledger.load(OWNER)["t-1"]["status"] == "success"


def test_the_question_ends_in_time_however_the_home_machine_is_silent(monkeypatch):
    now, given = [100.0], []
    monkeypatch.setattr(home_jobs, "ASK_S", 9.0)
    monkeypatch.setattr(home_jobs, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))
    def silent(timeout):
        given.append(timeout)
        now[0] += 2 * timeout              # it takes all it may to connect, and again to say nothing
        raise httpx.ReadTimeout("timed out")
    assert home_jobs._insist(silent) is None and now[0] <= 109.0 and given == [2.0, 2.0]


@pytest.mark.parametrize("on_loop", [False, True])
@pytest.mark.parametrize("why", ["away", "from before the ids"])
def test_when_nobody_can_say_what_became_of_it_she_says_that(home, on_loop, why):
    b, line = Box(), Line(home, knows=why == "away")
    line.lose, line.then_down = [RUNS], why == "away"
    assert turn(b, "start_async_task", START, on_loop) == START_UNSURE
    assert len(line.sent) == 2 and statuses(home) == [("r-1", "running")] and b.ledger.load(OWNER) == {}
    line.down = 0
    assert "Launched" in turn(b, "start_async_task", {**START, "description": "Something else"}, on_loop)
    (job,) = b.ledger.load(OWNER)
    line.lose = [RUNS]
    assert turn(b, "update_async_task", {"task_id": job, "message": "Make it blue."}, on_loop) == CHANGE_UNSURE
    assert [s for _, s in statuses(home)] == ["running", "interrupted", "running"]


@pytest.mark.parametrize("on_loop", [False, True])
def test_a_start_nobody_could_account_for_is_on_the_list_once_her_home_machine_can_say(home, on_loop):
    b, line = Box(members={"member-1": "home-member"}), Line(home)
    line.lose, line.then_down = [RUNS], True
    assert turn(b, "start_async_task", START, on_loop) == START_UNSURE
    assert turn(b, "list_async_tasks", {}, on_loop) == ("No async subagent tasks tracked.\n1 more may have started: the connection "
                                                      "broke, and the home machine can't say yet.")
    line.down = 0
    hers = b.turn([call("list_async_tasks", {}), AIMessage(content="x")], {**TEXT, "user_id": "member-1"}, thread="person:member-1")
    assert unwrap_outside(tool_texts(hers[0])[0]) == "No async subagent tasks tracked."         # his is nothing to her
    assert "No async" in turn(b, "list_async_tasks", {"status_filter": "success"}, on_loop) and not b.ledger.load(OWNER)
    said = turn(b, "list_async_tasks", {}, on_loop)
    assert "1 tracked task" in said and "t-1" in said and "may have started" not in said
    job, asked = b.ledger.load(OWNER)["t-1"], line.asked
    assert (job["run_id"], job["agent_name"], job["asked_on"]) == ("r-1", "home", "discord")
    turn(b, "list_async_tasks", {}, on_loop)
    assert line.asked == asked                                                 # settled: she doesn't ask again


def test_the_list_asks_a_home_machine_that_is_away_only_once(home):
    b, line = Box(), Line(home)
    line.lose, line.then_down = [RUNS, RUNS], True
    for what in ("Build a page", "Sort the photos"):
        line.down = 0
        assert turn(b, "start_async_task", {**START, "description": what}) == START_UNSURE
    line.down = 99
    assert "\n2 more may have started" in turn(b, "list_async_tasks", {}) and line.down == 98


def test_a_start_that_never_got_there_leaves_the_list_as_it_is(home):
    b, line = Box(), Line(home)
    serve, line.serve = line.serve, lambda request: (_ for _ in ()).throw(httpx.WriteError("broke while sending"))
    line.lose, line.then_down = [ASK], True
    assert turn(b, "start_async_task", START) == START_UNSURE
    line.serve, line.down = serve, 0
    assert turn(b, "list_async_tasks", {}) == "No async subagent tasks tracked." and line.asked == 2
    assert turn(b, "list_async_tasks", {}) == "No async subagent tasks tracked." and line.asked == 2     # answered: not asked again
    line.serve = lambda request: (_ for _ in ()).throw(httpx.WriteError("broke while sending"))
    assert turn(b, "start_async_task", START) == NO + "broke while sending" and not home.runs      # she could ask: it is true


def test_a_job_he_tapped_is_one_job_too_or_he_hears_that_nobody_knows(home):
    b, line = Box(), Line(home)
    told = []
    b.jobs.watcher.owner_notice = lambda key, text: told.append(text)
    def tapped(what):
        b.turn([call("start_async_task", {**START, "description": what}), AIMessage(content="Asked him.")], UNSURE, thread=VOICE_THREAD)
        (row,) = b.actions.waiting()
        b.tap(row.approval_id)
        line.lose = [RUNS]
        return b.jobs.watcher.tick()
    assert tapped("Build a page")["done"] == 1 and statuses(home) == [("r-1", "running")] and "t-1" in b.ledger.load(OWNER) and not told
    line.then_down = True
    assert tapped("Sort the photos")["failed"] == 1
    for text in (told[0], b.notes[-1][1]):
        assert START_UNSURE.rstrip(".") + "." in text and "didn't go through" not in text and "didn't take" not in text
    line.down = 0
    assert "2 tracked task" in turn(b, "list_async_tasks", {})


@pytest.mark.parametrize("lost", [[EXTEND], [RUNS], [EXTEND, EXTEND, RUNS]])
def test_one_keep_going_is_enough_whatever_answer_is_lost(home, monkeypatch, lost):
    """Review 2, finding 2: the job had its time and stood still, and his second "keep going" was refused."""
    monkeypatch.setattr(home_jobs, "ASK_S", 3.0)
    b, tid, line = paused_job(home, monkeypatch)
    line.lose = list(lost)
    assert "Updated" in turn(b, "continue_home_job", {"task_id": tid})
    assert statuses(home) == [("r-1", "check_in"), ("r-2", "running")] and line.extended == 1 and not line.lose


@pytest.mark.parametrize("lost", [EXTEND, RUNS])
def test_a_keep_going_nobody_can_account_for_can_be_said_again(home, monkeypatch, lost):
    b, tid, line = paused_job(home, monkeypatch)
    line.lose, line.then_down = [lost], True
    assert turn(b, "continue_home_job", {"task_id": tid}) == EXTEND_UNSURE
    line.down = 0
    again = turn(b, "continue_home_job", {"task_id": tid})
    assert "Updated" in again if lost == EXTEND else again == "NOT DONE: that job isn't waiting at a check-in."
    assert statuses(home) == [("r-1", "check_in"), ("r-2", "running")] and line.extended == 1


@pytest.mark.parametrize("stands", ["running", "success", "error", "cancelled"])
def test_keep_going_starts_nothing_on_a_job_that_isnt_paused(home, monkeypatch, stands):
    b, tid, line = paused_job(home, monkeypatch)
    line.paused, home.runs["r-1"]["status"] = False, stands
    assert turn(b, "continue_home_job", {"task_id": tid}) == "NOT DONE: that job isn't waiting at a check-in."
    assert len(home.runs) == 1


def paused_job(home, monkeypatch):
    b, tid, _ = setup_job(home, monkeypatch)
    line = Line(home)
    line.paused, home.runs["r-1"]["status"] = True, "check_in"
    plain = httpx.Client(transport=httpx.MockTransport(lambda request: home.handler(request)))
    monkeypatch.setattr(httpx, "get", plain.get)
    monkeypatch.setattr(httpx, "post", plain.post)
    return b, tid, line


@pytest.mark.parametrize("on_loop", [False, True])
@pytest.mark.parametrize("code", [400, 409, 429, 503])
def test_an_answer_that_says_no_is_not_tried_again(home, code, on_loop):
    b, line = Box(), Line(home)
    serve = line.serve
    line.serve = lambda r: httpx.Response(code, json={"detail": "no"}) if r.url.path.endswith("/runs") else serve(r)
    assert turn(b, "start_async_task", START, on_loop) == NO + "no"
    assert [p for p, _ in line.sent] == ["/threads", "/threads/t-1/runs"] and line.asked == 0
    if code < 500:                                   # and so when only the thread's answer was lost
        line.lose = [THREADS]
        assert turn(b, "start_async_task", START, on_loop) == NO + f'HTTP {code} {{"detail":"no"}}' and not home.runs


def test_a_home_machine_that_is_away_isnt_asked(home):
    b, line = Box(), Line(home)
    line.how, line.lose = httpx.ConnectTimeout("timed out"), [THREADS]
    assert turn(b, "start_async_task", START) == NO + "timed out" and line.asked == 0 and len(line.sent) == 1


def test_the_same_words_asked_twice_are_two_jobs(home):
    b, line = Box(), Line(home)
    turn(b, "start_async_task", START)
    turn(b, "start_async_task", START)
    assert len(home.runs) == 2 and len(b.ledger.load(OWNER)) == 2 and len({i for _, i in line.sent}) == 2


def test_nothing_of_one_call_is_left_for_the_next(home):
    """The watcher starts what he tapped one after the other in one thread, where a turn's calls each have their own context."""
    b, line = Box(), Line(home, knows=False)
    tools = {t.name: t.func for t in b.jobs.middleware[2].tools}
    runtime = _ledger_request(TEXT, "start_async_task", START, thread=DM_THREAD).runtime
    line.lose = [RUNS]
    assert tools["start_async_task"](**START, runtime=runtime) == START_UNSURE and line.asked == 1
    line.knows = True
    (job,) = tools["start_async_task"](**START, runtime=runtime).update["async_tasks"].values()
    assert line.asked == 1 and len(line.sent) == 4              # this one's answer came: nothing to ask, nothing sent again
    runtime.state["async_tasks"] = {job["task_id"]: job}
    tools["check_async_task"](task_id=job["task_id"], runtime=runtime)
    tools["cancel_async_task"](task_id=job["task_id"], runtime=runtime)
    assert line.looks and set(line.looks) == {None} and line.sent[-1] == ("/threads/t-2/runs/r-2/cancel", None)


@pytest.mark.parametrize("on_loop", [False, True])
def test_an_id_for_every_start_leaves_no_client_behind(home, monkeypatch, on_loop):
    import deepagents.middleware.async_subagents as official

    made = []
    for name in ("get_sync_client", "get_client"):
        def tracked(*, _make=getattr(official, name), **kw):
            client = _make(**kw)
            made.append(weakref.ref(client))
            return client
        monkeypatch.setattr(official, name, tracked)
    b = Box()
    Line(home)
    for _ in range(3):
        assert "Launched" in turn(b, "start_async_task", START, on_loop)
    gc.collect()
    assert len(made) == 3 and [ref() for ref in made] == [None] * 3
