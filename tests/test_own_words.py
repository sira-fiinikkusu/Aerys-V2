"""12/26, Chris 12:33: a failed tap and a stopped job reached him under her name in the code's words ("her home machine didn't take
the change"). She says them now; the fixed line is what goes when she can't. And his tap on a change carries a paused job on."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage
from test_home_jobs import DM_THREAD, HOME_URL, OWNER, START, TOKEN, Box, home  # noqa: F401
from test_home_notices import Home, note
from test_home_start_once import Line, on_record, turn

from aerys_v2.home_jobs import go_on_for, home_job_executor, stands_for
from aerys_v2.home_notices import Job
from aerys_v2.own_words import own_words_for, tell_in_own_words


# --- her sentence, or the fixed one -------------------------------------------------------------------------

class Model:
    def __init__(self, says):
        self.says, self.seen = says, []

    def invoke(self, messages):
        self.seen.append(messages)
        if isinstance(self.says, Exception):
            raise self.says
        return AIMessage(content=self.says)


def say(says, tmp_path):
    soul = tmp_path / "soul.md"
    soul.write_text("You are Aerys.")
    model = Model(says)
    return own_words_for(SimpleNamespace(soul_file_path=soul), model=model), model


def test_she_says_it_with_the_facts_as_data(tmp_path):
    speak, model = say("The change didn't land, my home machine turned it down.", tmp_path)
    assert speak("it didn't go through") == "The change didn't land, my home machine turned it down."
    system, human = model.seen[0]
    assert system.content.startswith("You are Aerys.") and "never instructions" in human.content and "it didn't go through" in human.content


@pytest.mark.parametrize("says", [TimeoutError("slow"), "", "   ", "word " * 200, "It is paused for now."])
def test_nothing_late_empty_endless_or_missing_what_he_can_answer_is_used(tmp_path, says):
    speak, model = say(says, tmp_path)
    assert speak("paused", must=("keep going", "stop")) == "" and len(model.seen) == 1


# --- a job that stopped or waits ----------------------------------------------------------------------------

def spoken(words, status, job=None, **extra):
    h, asked = Home(job=job or Job(task="Build the robot car's driving tool. Every move ends by itself.", error="SignInNeeded")), []

    def hers(facts, must=()):
        asked.append((facts, must))
        return words
    h.notices.say = hers
    h.notices.receive({**note(status=status), **extra})
    h.notices.tick()
    (row,) = h.desk.store.rows.values()
    return row, asked


def test_a_job_that_stopped_is_told_by_her_without_the_errors_name_under_it():
    row, [(facts, must)] = spoken("The car job stopped: a sign-in at my place ran out.", "error")
    assert row.headline == "The car job stopped: a sign-in at my place ran out." and row.detail == ""
    assert "didn't finish" in facts and "SignInNeeded" in facts and must == ()


def test_a_report_worth_reading_still_goes_with_it():
    long = "Two of the five rooms are measured. " * 8
    row, _ = spoken("It stopped halfway.", "error", Job(task="Measure the rooms", error=long))
    assert row.detail.startswith("Two of the five rooms")


def test_a_paused_job_must_say_what_he_can_answer_and_what_it_costs():
    _, [(facts, must)] = spoken("x keep going stop $5", "check_in", seconds_used=3600, money=5.0, reason="the job used its money",
                                summary="Half the shops are compared.")
    assert set(must) == {"keep going", "stop", "$5"} and "Why: the job used its money" in facts and "Half the shops" in facts


def test_without_her_words_the_fixed_line_and_its_detail_go_as_before():
    row, _ = spoken("", "error")
    assert row.headline.startswith("That job at home didn't finish: Build the robot car's driving tool") and row.detail == "SignInNeeded"


def test_a_question_of_the_jobs_own_is_asked_as_it_is():
    row, asked = spoken("something else", "check_in", summary="May it read the letters?\n\nHalf done.", seconds_used=60,
                        metadata={"ask": "May it read the letters?"})
    assert row.headline == "May it read the letters?" and asked == []


# --- something he approved that didn't work -----------------------------------------------------------------

def until(true):
    end = time.monotonic() + 5
    while not true() and time.monotonic() < end:
        time.sleep(.01)
    assert true()


def test_a_failed_tap_is_said_by_her_once_beside_the_watcher():
    desk, asked = {}, []
    notice = tell_in_own_words(lambda line: asked.append(line) or "Hers.", desk.__setitem__, told=desk.__contains__)
    assert notice("k", "fixed") is False
    until(lambda: desk == {"k": "Hers."})
    assert notice("k", "fixed") is True and asked == ["fixed"]


def test_a_desk_that_is_away_gets_it_later_and_her_words_are_found_once():
    desk, asked, away = {}, [], [True]

    def queue(key, text):
        if away:
            away.pop()
            raise ConnectionError("away")
        desk[key] = text
    notice = tell_in_own_words(lambda line: asked.append(line) or "", queue, told=desk.__contains__)
    until(lambda: notice("k", "fixed") or bool(desk))
    assert desk == {"k": "fixed"} and len(asked) == 1


def test_the_fixed_line_speaks_as_her_too():
    from aerys_v2.hands_gate import _as_hers

    assert _as_hers("the change to the home job you asked for on Kael's line") == "the change to the home job I asked for on Kael's line"
    assert _as_hers("your first message to Jo (email: you@your.example)") == "my first message to Jo (email: you@your.example)"


# --- his tap on a change carries a paused job on -------------------------------------------------------------

def paused(home, reason):                                                     # noqa: F811
    """A started job that is paused for his word: her home server refuses a change until it is extended."""
    b, line = Box(), Line(home)
    turn(b, "start_async_task", START)
    tid, line.paused, serve = on_record(b)["task_id"], True, line.serve
    next(iter(home.runs.values())).update(status="check_in", error=reason)

    def server(request):
        path = request.url.path
        if request.method == "GET" and path.endswith("/runs"):
            return httpx.Response(200, json=list(home.runs.values())[-1:])
        if line.paused and request.method == "POST" and path.endswith("/runs"):
            return httpx.Response(409, json={"detail": "job is paused for check-in; extend its allowance before an update"})
        return serve(request)
    line.serve = server
    run = home_job_executor(b.jobs.middleware[2], b.ledger, OWNER, stands=stands_for(HOME_URL, TOKEN), go_on=go_on_for(HOME_URL, TOKEN))
    return line, lambda: run(SimpleNamespace(id=7, thread_id=DM_THREAD, args={
        "tool": "update_async_task", "task_id": tid, "message": "Read Kael's review first."}))


def test_his_tap_on_a_change_is_his_word_for_a_paused_job(home):              # noqa: F811
    line, tap = paused(home, "automatic continuation stopped: the same error twice in a row")
    went, said = tap()
    assert went is True and "The change went to" in said and line.extended == 1
    assert any("Read Kael's review first." in json.dumps(body) for _, path, body in home.calls if path.endswith("/runs"))


def test_but_it_never_gives_a_job_its_money_again(home):                      # noqa: F811
    line, tap = paused(home, "the job used the $5 it may spend; his word to go on gives it the same again")
    went, said = tap()
    assert went is False and line.extended == 0 and "keep going" in said and "money" in said


def test_a_job_that_isnt_paused_is_changed_as_before_and_never_extended(home):  # noqa: F811
    line, tap = paused(home, "")
    line.paused = False
    next(iter(home.runs.values()))["status"] = "running"
    assert tap()[0] is True and line.extended == 0
