"""A start or a change of a home job whose answer got lost: she tries once more, and it is still one job (#335 review, 12/26).

Through her real loop, the official tools and the real SDK client; Line is the road to her home server, which loses answers. With
KNOWS the server behind it keeps each start's id as home/server.py does; without, it is one from before the ids."""

from __future__ import annotations

import asyncio
import gc
import weakref

import httpx
import pytest
from langchain_core.messages import AIMessage
from test_home_checkin import setup_job
from test_home_jobs import (DM_THREAD, OWNER, START, TEXT, TOKEN, UNSURE, VOICE_THREAD, Box, _ledger_request, call,
                            home, tool_texts)

LOST = httpx.RemoteProtocolError("Server disconnected without sending a response.")


class Line:
    def __init__(self, home, *, knows=True):
        self.serve, self.knows, self.made, self.sent, self.looks, self.asked = home.handler, knows, {}, [], [], 0
        self.lose, self.how, self.then_down, self.down = [], LOST, False, False
        home.handler = self

    def __call__(self, request):
        path, start_id = request.url.path, request.headers.get("x-home-start")
        if self.down:
            raise httpx.ConnectError("connection refused")
        if path.startswith("/starts/"):
            self.asked += 1
            assert request.headers["authorization"] == f"Bearer {TOKEN}"
            return httpx.Response(200 if self.knows and any(i == path[8:] for i, _ in self.made) else 404, json={})
        if request.method != "POST":
            self.looks.append(start_id)
            return self.serve(request)
        self.sent.append((path, start_id))
        again = self.made.get((start_id, path)) if self.knows else None
        answer = httpx.Response(200, content=again) if again else self.serve(request)
        if start_id and answer.status_code == 200:
            self.made[start_id, path] = answer.content
        if self.lose and path.endswith(self.lose[0]):
            self.lose.pop(0)
            self.down = self.then_down
            raise self.how
        return answer


def turn(b, name, args, on_loop=False):
    """What she is told. Her own loop is sync; ON_LOOP goes through the async side of the same middleware and tool."""
    if not on_loop:
        return tool_texts(b.turn([call(name, args), AIMessage(content="Said.")], TEXT)[0])[0]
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
@pytest.mark.parametrize("lost", ["/threads", "/runs"])
@pytest.mark.parametrize("how", [LOST, httpx.ReadTimeout("timed out"), httpx.ReadError("reset")])
def test_a_start_whose_answer_was_lost_is_one_job_and_on_his_list(home, on_loop, lost, how):
    b, line = Box(), Line(home)
    line.lose, line.how = [lost], how
    assert "Launched" in turn(b, "start_async_task", START, on_loop)
    assert list(home.threads) == ["t-1"] and statuses(home) == [("r-1", "running")]
    assert b.ledger.load(OWNER)["t-1"]["run_id"] == "r-1"
    assert len({i for _, i in line.sent}) == 1 and line.sent[0][1] and line.asked == 1


@pytest.mark.parametrize("on_loop", [False, True])
def test_a_change_whose_answer_was_lost_stops_the_running_job_once(home, on_loop):
    b, line = Box(), Line(home)
    turn(b, "start_async_task", START, on_loop)
    line.lose = ["/runs"]
    assert "Updated" in turn(b, "update_async_task", {"task_id": "t-1", "message": "Make it blue."}, on_loop)
    assert statuses(home) == [("r-1", "interrupted"), ("r-2", "running")] and b.ledger.load(OWNER)["t-1"]["run_id"] == "r-2"
    start, change = line.sent[0][1], line.sent[-1][1]
    assert [i for _, i in line.sent] == [start, start, change, change] and start != change


def test_a_job_he_tapped_is_tried_once_more_too(home):
    b, line = Box(), Line(home)
    b.turn([call("start_async_task", START), AIMessage(content="Asked him.")], UNSURE, thread=VOICE_THREAD)
    (row,) = b.actions.waiting()
    b.tap(row.approval_id)
    line.lose = ["/runs"]
    assert b.jobs.watcher.tick()["done"] == 1 and statuses(home) == [("r-1", "running")] and "t-1" in b.ledger.load(OWNER)


def test_his_keep_going_is_tried_once_more_too(home, monkeypatch):
    b, tid, _ = setup_job(home, monkeypatch)
    line = Line(home)
    line.lose = ["/runs"]
    assert "Updated" in turn(b, "continue_home_job", {"task_id": tid})
    assert statuses(home) == [("r-1", "interrupted"), ("r-2", "running")]


@pytest.mark.parametrize("on_loop", [False, True])
def test_a_home_server_from_before_the_ids_never_gets_it_twice(home, on_loop):
    b, line = Box(), Line(home, knows=False)
    line.lose = ["/runs"]
    assert turn(b, "start_async_task", START, on_loop).startswith("Failed to launch")
    assert len(line.sent) == 2 and statuses(home) == [("r-1", "running")]
    assert "Launched" in turn(b, "start_async_task", START, on_loop)             # nothing lost: as before


@pytest.mark.parametrize("on_loop", [False, True])
@pytest.mark.parametrize("code", [400, 409, 429, 503])
def test_an_answer_that_says_no_is_not_tried_again(home, code, on_loop):
    b, line = Box(), Line(home)
    serve = line.serve
    line.serve = lambda r: httpx.Response(code, json={"detail": "no"}) if r.url.path.endswith("/runs") else serve(r)
    assert turn(b, "start_async_task", START, on_loop) == "Failed to launch async subagent 'home': no"
    assert [p for p, _ in line.sent] == ["/threads", "/threads/t-1/runs"] and line.asked == 0


def test_a_home_machine_that_is_away_isnt_asked_and_one_that_goes_away_gets_nothing_more(home):
    b, line = Box(), Line(home)
    line.how, line.lose = httpx.ConnectTimeout("timed out"), ["/threads"]
    assert turn(b, "start_async_task", START).startswith("Failed to launch") and line.asked == 0 and len(line.sent) == 1
    line.how, line.lose, line.then_down = LOST, ["/runs"], True
    assert turn(b, "start_async_task", START).startswith("Failed to launch") and len(line.sent) == 3


def test_it_is_tried_once_more_and_no_oftener(home):
    b, line = Box(), Line(home)
    line.lose = ["/runs"] * 3
    assert turn(b, "start_async_task", START).startswith("Failed to launch")
    assert len(line.lose) == 1 and statuses(home) == [("r-1", "running")]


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
    line.lose = ["/runs"]
    assert tools["start_async_task"](**START, runtime=runtime).startswith("Failed to launch") and line.asked == 1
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
