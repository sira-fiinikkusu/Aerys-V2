"""The chores tool: the per-person chore lists the hallway planner shows, in the planner's own format.

A repeating chore keeps its days and this week's ticks in its description ("repeat:mon,thu|done:2026-11-30");
the week starts on Sunday. The fake below is a small Home Assistant: it keeps the lists and applies the
todo services the tool calls, so every test reads back what really landed.
"""
import json
from datetime import date

import httpx
import pytest

from aerys_v2.tools.chores import build_chores_tool, chore_text, done_dates, dow, parse_days, repeat_of, week_start

MON = date(2026, 11, 30)          # a Monday; that week started Sunday 11/29
LISTS = {"robin": "todo.robin_chores", "chris": "todo.chris_chores"}


class FakeHouse:
    def __init__(self):
        self.items = {e: [] for e in LISTS.values()}
        self.calls, self.fail = [], None

    def handler(self, request):
        service = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content)
        entity = body["entity_id"]
        self.calls.append((service, body))
        if self.fail:
            return httpx.Response(self.fail)
        if entity not in self.items:
            return httpx.Response(400)
        rows = self.items[entity]
        if service == "get_items":
            return httpx.Response(200, json={"service_response": {entity: {"items": rows}}})
        if service == "add_item":
            rows.append({"summary": body["item"], "uid": "u%d" % (len(rows) + 1), "status": "needs_action",
                         **({"description": body["description"]} if "description" in body else {})})
            return httpx.Response(200, json=[])
        hit = [r for r in rows if body["item"] in (r.get("uid"), r.get("summary"))]
        if not hit:
            return httpx.Response(500)
        if service == "remove_item":
            rows.remove(hit[0])
        elif service == "update_item":
            hit[0].update({k: v for k, v in body.items() if k in ("status", "description")})
        return httpx.Response(200, json=[])


@pytest.fixture
def house():
    return FakeHouse()


def tool_for(house, today=MON, lists=LISTS):
    client = httpx.Client(transport=httpx.MockTransport(house.handler))
    return build_chores_tool(base_url="http://ha.test", token="t", lists=lists, today_fn=lambda: today, client=client)


def run(tool, **kw):
    return tool.invoke(kw)


# the planner's format, as its own page writes and reads it
def test_the_week_starts_on_sunday_and_days_count_from_it():
    assert dow(MON) == 1 and dow(date(2026, 11, 29)) == 0 and dow(date(2026, 12, 5)) == 6
    assert week_start(MON) == date(2026, 11, 29) and week_start(date(2026, 11, 29)) == date(2026, 11, 29)


def test_the_stored_text_is_the_planners():
    assert chore_text([4, 1], [], MON) == "repeat:mon,thu"
    assert chore_text([1], ["2026-11-30"], MON) == "repeat:mon|done:2026-11-30"
    assert chore_text([1, 4], ["2026-12-03", "2026-11-30", "2026-11-30"], MON) == "repeat:mon,thu|done:2026-11-30,2026-12-03"
    assert chore_text([1], ["2026-11-23", "2026-11-28"], MON) == "repeat:mon"          # last week's ticks are let go
    assert repeat_of("repeat:mon,thu|done:2026-11-30") == [1, 4] and repeat_of("") is None and repeat_of(None) is None
    assert done_dates("repeat:mon|done:2026-11-30,2026-12-03") == ["2026-11-30", "2026-12-03"]
    assert done_dates("repeat:mon") == [] and done_dates("repeat:mon|done:rubbish") == []


@pytest.mark.parametrize("said, days", [
    ("", []), ("once", []), ("monday", [1]), ("Mondays", [1]), ("mon,thu", [1, 4]), ("Monday and Thursday", [1, 4]),
    ("every day", [0, 1, 2, 3, 4, 5, 6]), ("weekdays", [1, 2, 3, 4, 5]), ("weekends", [0, 6]),
    ("every tuesday", [2]), ("sat; sun", [0, 6]),
])
def test_days_as_people_say_them(said, days):
    assert parse_days(said) == days


@pytest.mark.parametrize("said", ["soonish", "monday and whenever", "the 5th", "weekly", "every", "each week on", "and", "."])
def test_words_that_are_not_days_are_not_guessed(said):
    # "weekly" with no day named is not a one-time chore: she asks which day (review finding, 11/30)
    assert parse_days(said) is None


# adding
def test_a_one_time_chore_has_no_description(house):
    out = run(tool_for(house), action="add", who="Chris", chore="Take out the recycling")
    assert out == "Added to Chris's chores: Take out the recycling (one time)."
    assert house.items["todo.chris_chores"] == [{"summary": "Take out the recycling", "uid": "u1", "status": "needs_action"}]


def test_a_repeating_chore_is_stored_the_planners_way(house):
    out = run(tool_for(house), action="add", who="robin", chore="Litter boxes", days="Monday and Thursday")
    assert out == "Added to Robin's chores: Litter boxes (every Monday, Thursday)."
    assert house.items["todo.robin_chores"][0]["description"] == "repeat:mon,thu"


def test_adding_refuses_what_it_cannot_honour(house):
    t = tool_for(house)
    assert run(t, action="add", who="chris", chore="Bins", days="soonish").startswith("Not added: I could not read")
    assert run(t, action="add", who="nobody", chore="Bins").startswith("Not done: whose chore?")
    assert run(t, action="add", who="chris", chore="").startswith("Not done: 'add' needs")
    assert run(t, action="add", who="chris", chore="x" * 101).startswith("Not done: a chore is a short line")
    run(t, action="add", who="chris", chore="Bins")
    assert run(t, action="add", who="chris", chore="bins").startswith("Not added: Chris already has")
    assert [c[0] for c in house.calls].count("add_item") == 1


# ticking
def test_ticking_a_repeating_chore_adds_today_and_keeps_it_repeating(house):
    t = tool_for(house)
    run(t, action="add", who="robin", chore="Litter boxes", days="mon,thu")
    assert run(t, action="done", who="robin", chore="litter boxes") == "Checked off for today on Robin's chores: Litter boxes"
    row = house.items["todo.robin_chores"][0]
    assert row["status"] == "completed" and row["description"] == "repeat:mon,thu|done:2026-11-30"
    t2 = tool_for(house, today=date(2026, 12, 3))                       # Thursday, same week
    row["status"] = "needs_action"                                      # the planner unticks it for its next day
    run(t2, action="done", who="robin", chore="Litter boxes")
    assert row["description"] == "repeat:mon,thu|done:2026-11-30,2026-12-03"


def test_a_new_week_lets_last_weeks_ticks_go(house):
    t = tool_for(house)
    run(t, action="add", who="robin", chore="Litter boxes", days="mon")
    house.items["todo.robin_chores"][0]["description"] = "repeat:mon|done:2026-11-23"
    run(t, action="done", who="robin", chore="Litter boxes")
    assert house.items["todo.robin_chores"][0]["description"] == "repeat:mon|done:2026-11-30"


def test_unticking_takes_today_off_and_only_today(house):
    t = tool_for(house, today=date(2026, 12, 3))
    run(t, action="add", who="robin", chore="Litter boxes", days="mon,thu")
    row = house.items["todo.robin_chores"][0]
    row.update(status="completed", description="repeat:mon,thu|done:2026-11-30,2026-12-03")
    assert run(t, action="not_done", who="robin", chore="Litter boxes") == "Unticked on Robin's chores: Litter boxes"
    assert row["status"] == "needs_action" and row["description"] == "repeat:mon,thu|done:2026-11-30"


def test_a_one_time_chore_is_simply_ticked(house):
    t = tool_for(house)
    run(t, action="add", who="chris", chore="Fix the gate")
    run(t, action="done", who="chris", chore="Fix the gate")
    row = house.items["todo.chris_chores"][0]
    assert row["status"] == "completed" and "description" not in row
    assert house.calls[-1] == ("update_item", {"entity_id": "todo.chris_chores", "item": "u1", "status": "completed"})


def test_a_chore_that_is_not_there_changes_nothing(house):
    t = tool_for(house)
    run(t, action="add", who="chris", chore="Fix the gate")
    out = run(t, action="done", who="chris", chore="the gate thing")
    assert out.startswith("Not done: there is no chore with exactly the text")
    assert [c[0] for c in house.calls].count("update_item") == 0


def test_remove(house):
    t = tool_for(house)
    run(t, action="add", who="chris", chore="Fix the gate")
    assert run(t, action="remove", who="chris", chore="fix the gate") == "Removed from Chris's chores: Fix the gate"
    assert house.items["todo.chris_chores"] == []


# reading
def test_show_says_what_is_due_today_and_what_was_done(house):
    t = tool_for(house)
    run(t, action="add", who="robin", chore="Litter boxes", days="mon,thu")
    run(t, action="add", who="robin", chore="Vanity cleaning", days="sunday")
    run(t, action="add", who="chris", chore="Fix the gate")
    run(t, action="done", who="robin", chore="Litter boxes")
    out = run(t, action="show")
    assert "Robin's chores:" in out and "Chris's chores:" in out
    assert "[x] Litter boxes (every Monday, Thursday; done today; done 1 of 2 this week)" in out
    assert "[ ] Vanity cleaning (every Sunday; not due today; done 0 of 1 this week)" in out
    assert "[ ] Fix the gate (one time)" in out
    only = run(t, action="show", who="chris")
    assert "Robin" not in only and "Fix the gate" in only
    assert run(t, action="show", who="nobody").startswith("Not available: there is no chore list")


def test_it_touches_only_the_configured_lists(house):
    t = tool_for(house)
    house.items["todo.tasks"] = [{"summary": "A", "uid": "x1", "status": "needs_action"}]      # a real list it must not reach
    for kw in ({"action": "add", "who": "chris", "chore": "A"}, {"action": "show"}, {"action": "done", "who": "chris", "chore": "A"},
               {"action": "done", "who": "todo.tasks", "chore": "A"}, {"action": "add", "who": "tasks", "chore": "B"},
               {"action": "remove", "who": "todo.chris_chores", "chore": "A"}, {"action": "show", "who": "todo.tasks"}):
        run(t, **kw)
    assert {body["entity_id"] for _, body in house.calls} <= set(LISTS.values())
    assert house.items["todo.tasks"] == [{"summary": "A", "uid": "x1", "status": "needs_action"}]
    assert house.items["todo.chris_chores"][0]["status"] == "completed"       # the named one, and only by its person's name


def test_two_chores_of_the_same_name_are_never_guessed_between(house):
    t = tool_for(house)
    house.items["todo.chris_chores"] = [{"summary": "Office cleaning", "uid": "a", "status": "completed"},
                                        {"summary": "Office cleaning", "uid": "b", "status": "needs_action", "description": "repeat:sun"}]
    for act in ("done", "not_done", "remove"):
        assert "2 chores called 'office cleaning'" in run(t, action=act, who="chris", chore="office cleaning")
    assert run(t, action="add", who="chris", chore="Office cleaning").startswith("Not added: Chris already has")
    assert [c[0] for c in house.calls if c[0] != "get_items"] == []


def test_ticking_twice_on_one_day_counts_once_and_unticking_the_last_tick_drops_the_done_part(house):
    t = tool_for(house)
    run(t, action="add", who="robin", chore="Litter boxes", days="mon,thu")
    run(t, action="done", who="robin", chore="Litter boxes")
    run(t, action="done", who="robin", chore="Litter boxes")
    row = house.items["todo.robin_chores"][0]
    assert row["description"] == "repeat:mon,thu|done:2026-11-30"
    run(t, action="not-done", who="robin", chore="Litter boxes")              # said with a hyphen
    assert row["description"] == "repeat:mon,thu" and row["status"] == "needs_action"
    run(t, action="done", who="robin", chore="Litter boxes")
    run(t, action="not done", who="robin", chore="Litter boxes")              # said with a space
    assert row["description"] == "repeat:mon,thu"


def test_a_one_time_chore_can_be_unticked(house):
    t = tool_for(house)
    run(t, action="add", who="chris", chore="Fix the gate")
    run(t, action="done", who="chris", chore="Fix the gate")
    assert run(t, action="not_done", who="chris", chore="Fix the gate") == "Unticked on Chris's chores: Fix the gate"
    row = house.items["todo.chris_chores"][0]
    assert row["status"] == "needs_action" and "description" not in row


def test_show_on_an_empty_house_a_due_chore_and_a_messy_description(house):
    t = tool_for(house)
    assert run(t, action="show") == "Chris has no chores listed.\nRobin has no chores listed."
    house.items["todo.robin_chores"] = [
        {"summary": "Bins", "uid": "a", "status": "needs_action", "description": "repeat:mon,mon|done:2026-11-23,2026-11-23"}]
    out = run(t, action="show", who="robin")
    assert "[ ] Bins (every Monday; due today; done 0 of 1 this week)" in out      # last week's ticks and doubles are not counted
    assert run(t, action="dance", who="robin", chore="Bins").startswith("Not done: unknown action")


def test_no_lists_configured_says_so(house):
    assert run(tool_for(house, lists={}), action="show") == "Not available: no chore lists are set up."


@pytest.mark.parametrize("act, kw", [("add", {"chore": "B"}), ("done", {"chore": "Fix the gate"}),
                                     ("not_done", {"chore": "Fix the gate"}), ("remove", {"chore": "Fix the gate"})])
def test_a_change_the_house_refuses_is_a_failure_not_a_done_and_not_a_refusal(house, act, kw):
    from aerys_v2.service import _one_loop_done_kinds, _one_loop_outcome

    t = tool_for(house)
    run(t, action="add", who="chris", chore="Fix the gate")
    real = house.handler

    def only_writes_fail(request):                       # reads answer; the write itself is what fails
        if request.url.path.endswith("/get_items"):
            return real(request)
        house.calls.append((request.url.path.rsplit("/", 1)[-1], json.loads(request.content)))
        return httpx.Response(500)

    t = build_chores_tool(base_url="http://ha.test", token="t", lists=LISTS, today_fn=lambda: MON,
                          client=httpx.Client(transport=httpx.MockTransport(only_writes_fail)))
    out = run(t, action=act, who="chris", **kw)
    assert out.startswith("The chore list change FAILED — Home Assistant said:")
    assert _one_loop_outcome(out) == "failed"
    assert _one_loop_done_kinds("chores", {"action": act}, out) == frozenset()
    assert len(house.items["todo.chris_chores"]) == 1 and house.items["todo.chris_chores"][0]["status"] == "needs_action"


def test_a_house_that_cannot_be_reached_or_answers_rubbish_is_said_plainly():
    from aerys_v2.service import _one_loop_done_kinds

    def down(request):
        raise httpx.ConnectError("no route")

    t = build_chores_tool(base_url="http://ha.test", token="t", lists=LISTS, today_fn=lambda: MON,
                          client=httpx.Client(transport=httpx.MockTransport(down)))
    out = run(t, action="done", who="chris", chore="x")
    assert out.startswith("Home Assistant is unreachable right now")
    assert _one_loop_done_kinds("chores", {"action": "done"}, out) == frozenset()
    t = build_chores_tool(base_url="http://ha.test", token="t", lists=LISTS, today_fn=lambda: MON,
                          client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<html>oops"))))
    assert run(t, action="show").startswith("Home Assistant is unreachable right now (unreadable answer")


def test_every_real_answer_is_read_right_by_the_one_loop_checks(house):
    """Real outputs of the tool, not copies of them: each change backs "record", each refusal backs nothing."""
    from aerys_v2.service import _one_loop_done_kinds, _one_loop_outcome

    t = tool_for(house, lists={**LISTS, "mary-jane": "todo.mj"})            # a name with a hyphen in it
    house.items["todo.mj"] = []
    done = [("add", dict(who="mary-jane", chore="Bins", days="mon")), ("done", dict(who="mary-jane", chore="Bins")),
            ("not_done", dict(who="mary-jane", chore="Bins")), ("remove", dict(who="mary-jane", chore="Bins")),
            ("add", dict(who="chris", chore="Gate"))]
    for act, kw in done:
        out = run(t, action=act, **kw)
        assert _one_loop_outcome(out) == "completed", out
        assert _one_loop_done_kinds("chores", {"action": act}, out) == frozenset({"record"}), out
    assert _one_loop_done_kinds("chores", {"action": "show"}, run(t, action="show")) == frozenset({"read"})
    refused = [dict(action="add", who="nobody", chore="x"), dict(action="add", who="chris", chore="x", days="weekly"),
               dict(action="done", who="chris", chore="not there"), dict(action="add", who="chris", chore="Gate"),
               dict(action="show", who="nobody")]
    for kw in refused:
        out = run(t, **kw)
        assert _one_loop_done_kinds("chores", {"action": kw["action"]}, out) == frozenset(), out
        assert kw["action"] == "show" or _one_loop_outcome(out) == "refused", out


def test_the_honesty_judge_is_told_what_each_call_was():
    from aerys_v2.honesty_judge import WORDS

    say = WORDS["chores"]
    assert say({"action": "show"}) == "read the chore lists"
    assert say({"action": "done", "who": "robin", "chore": "Litter boxes"}) == "checked off for today on robin's chores: Litter boxes"
    assert say({"action": "not_done", "who": "robin", "chore": "Litter boxes"}) == "unticked on robin's chores: Litter boxes"
    assert say({"action": "add", "who": "chris", "chore": "Gate"}) == "added on chris's chores: Gate"


def test_it_is_on_the_action_stack_only_when_lists_are_configured():
    from aerys_v2.config import Settings
    from aerys_v2.factory import action_tools_for

    base = dict(_env_file=None, anthropic_api_key="placeholder", ha_token="t", ha_base_url="http://ha.test")
    on = Settings(**base, ha_chore_lists="robin=todo.robin_chores,chris=todo.chris_chores")
    assert "chores" in {t.name for t in action_tools_for(on)}
    assert "chores" not in {t.name for t in action_tools_for(on, guest=True)}
    assert "chores" not in {t.name for t in action_tools_for(Settings(**base))}
