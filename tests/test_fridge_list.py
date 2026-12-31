"""A list whose things have an age (owner 12/31, "leftovers idea isnt bad"): hold up a container, "remember this, I made it
today"; later "what's in the fridge, how old is it?". What these prove: the day goes in with the thing and the age is counted
from it, an unreadable day saves nothing, a thing that isn't there is said and nothing else comes off, and a house without such
a list has the tool exactly as before."""
import json
from datetime import date

import httpx
import pytest

from aerys_v2.tools.todo_lists import build_todo_tool, past_day

TODAY = date(2026, 12, 31)          # a Thursday


class House:
    def __init__(self, *items):
        self.items, self.calls = [dict(i) for i in items], []

    def __call__(self, request):
        body, verb = json.loads(request.content), request.url.path.rsplit("/", 1)[1]
        self.calls.append((verb, body))
        if verb == "get_items":
            return httpx.Response(200, json={"service_response": {body["entity_id"]: {"items": self.items}}})
        if verb == "add_item":
            self.items.append({"summary": body["item"], "uid": f"u{len(self.items)}", "status": "needs_action", "description": body.get("description")})
        if verb == "remove_item":
            left = [i for i in self.items if body["item"] not in (i["uid"], i["summary"])]
            if len(left) == len(self.items):
                return httpx.Response(500)
            self.items = left
        return httpx.Response(200, json=[])

    def tool(self, **lists):
        return build_todo_tool(base_url="http://ha.test", token="t", lists=lists or {"shopping": "todo.shopping_list", "fridge": "todo.fridge"},
                               client=httpx.Client(transport=httpx.MockTransport(self)), today_fn=lambda: TODAY)


@pytest.mark.parametrize("said,want", [
    ("", TODAY), ("today", TODAY), ("tonight", TODAY), ("yesterday", date(2026, 12, 30)), ("last night", date(2026, 12, 30)),
    ("monday", date(2026, 12, 28)), ("on Monday", date(2026, 12, 28)), ("last monday", date(2026, 12, 28)), ("Friday", date(2026, 12, 25)),
    ("thursday", TODAY), ("3 days ago", date(2026, 12, 28)), ("two days ago", date(2026, 12, 29)), ("a week ago", date(2026, 12, 24)),
    ("2026-12-28", date(2026, 12, 28)), ("12/28", date(2026, 12, 28)), ("dec 28", date(2026, 12, 28)),
    ("tomorrow", None), ("next monday", None), ("2027-01-02", None), ("a while back", None)])
def test_the_day_it_was_made(said, want):
    assert past_day(said, TODAY) == want


def test_december_said_in_january_is_last_year():
    assert past_day("dec 30", date(2027, 1, 2)) == date(2026, 12, 30)
    assert past_day("nov 20", date(2027, 1, 2)) == date(2026, 11, 20)


def test_in_then_how_old_then_eaten():
    h = House(); t = h.tool()
    assert t.invoke({"action": "add", "list_name": "fridge", "item": "chili", "day": "monday"}) == "Added to the fridge list: chili (since Mon Dec 28)"
    assert "since Thu Dec 31 (today)" in t.invoke({"action": "add", "list_name": "fridge", "item": "rice"})
    assert t.invoke({"action": "show", "list_name": "fridge"}) == ("The fridge list, oldest first:\n- chili (since Mon Dec 28, 3 days old)\n- rice (since today)")
    assert t.invoke({"action": "complete", "list_name": "fridge", "item": "Chili (since Mon Dec 28, 3 days old)"}) == "Removed from the fridge list: chili"
    assert [i["summary"] for i in h.items] == ["rice"]


def test_a_second_pot_is_told_apart_and_the_right_one_goes():
    h = House(); t = h.tool()
    t.invoke({"action": "add", "list_name": "fridge", "item": "chili", "day": "monday"})
    assert "chili (Dec 31)" in t.invoke({"action": "add", "list_name": "fridge", "item": "chili"})
    assert t.invoke({"action": "remove", "list_name": "fridge", "item": "chili (Dec 31)"}).endswith("chili (Dec 31)")
    assert [i["summary"] for i in h.items] == ["chili"]


def test_nothing_is_saved_on_a_day_nobody_can_read():
    h = House()
    assert h.tool().invoke({"action": "add", "list_name": "fridge", "item": "chili", "day": "a while back"}).startswith("Not added")
    assert "add_item" not in [c[0] for c in h.calls]


def test_what_is_not_there_stays_untouched():
    h = House({"summary": "rice", "uid": "u1", "status": "needs_action", "description": "since 2026-12-30"})
    said = h.tool().invoke({"action": "complete", "list_name": "fridge", "item": "soup"})
    assert "not on the fridge list" in said and "rice" in said and "remove_item" not in [c[0] for c in h.calls]


def test_a_thing_typed_on_a_phone_has_no_age_and_says_so():
    h = House({"summary": "soup", "uid": "u1", "status": "needs_action"}, {"summary": "rice", "uid": "u2", "status": "needs_action", "description": "since 2026-12-29"},
              {"summary": "old", "uid": "u3", "status": "completed"})
    assert h.tool().invoke({"action": "show", "list_name": "fridge"}) == "The fridge list, oldest first:\n- rice (since Tue Dec 29, 2 days old)\n- soup (no day noted)"
    assert h.tool().invoke({"action": "remove", "list_name": "fridge", "item": "soup (no day noted)"}) == "Removed from the fridge list: soup"


def test_the_other_lists_are_as_they_were():
    h = House(); t = h.tool()
    t.invoke({"action": "add", "list_name": "shopping", "item": "milk"})
    assert h.calls == [("add_item", {"entity_id": "todo.shopping_list", "item": "milk"})]


def test_the_words_she_reads():
    with_it, without = House().tool().description, House().tool(shopping="todo.a", tasks="todo.b").description
    assert "how old is the" in with_it and "one of fridge, shopping." in with_it
    assert "fridge" not in without and '"shopping" or "tasks"' in without


def test_house_unreachable_is_said():
    t = build_todo_tool(base_url="http://ha.test", token="t", lists={"fridge": "todo.fridge"}, today_fn=lambda: TODAY,
                        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503))))
    assert "FAILED" in t.invoke({"action": "add", "list_name": "fridge", "item": "chili"})
