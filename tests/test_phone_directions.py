"""Directions on his phone (owner 1/1, Jolteon step 0). What these prove: the right command reaches the phone's app, his alone
and only when he asks; what she may say after it is "sent", never "it is running"; nobody writes down where he goes."""
import json
import logging

import httpx
import pytest

from aerys_v2.tools.phone_directions import build_phone_directions_tool

ME = {"configurable": {"thread_id": "person:x", "identity": {"user_id": "x", "platform": "discord"}}}
HOME = {"attributes": {"latitude": 1.25, "longitude": -2.5}}


def build(notify=lambda r: httpx.Response(200, json=[]), home=HOME):
    seen = []

    def answer(r):
        if r.method == "GET":
            assert r.url.path == "/api/states/zone.home"
            return httpx.Response(404 if home is None else 200, json=home)
        seen.append(r)
        return notify(r)
    return build_phone_directions_tool(ha_url="http://ha/", ha_token="T", service="mobile_app_my_phone", client=httpx.Client(transport=httpx.MockTransport(answer))), seen


def sent(seen):
    assert len(seen) == 1 and seen[0].url.path == "/api/services/notify/mobile_app_my_phone" and seen[0].headers["authorization"] == "Bearer T"
    return json.loads(seen[0].content)


@pytest.mark.parametrize("args,uri,says", [
    ({"place": "Publix, Main St & 3rd"}, "google.navigation:q=Publix%2C%20Main%20St%20%26%203rd", 'directions to "Publix, Main St & 3rd"'),
    ({"place": "home"}, "google.navigation:q=1.25,-2.5", 'directions to "home"'),
    ({"place": " My house. ", "let_him_pick": True}, "google.navigation:q=1.25,-2.5", 'directions to "home"'),
    ({"place": "EV fast charger", "let_him_pick": True}, "geo:0,0?q=EV%20fast%20charger", 'the places on a map for "EV fast charger"'),
])
def test_the_way_there(args, uri, says):
    go, seen = build()
    assert go.invoke(args, ME) == f"Sent to his phone: {says}."
    got = sent(seen)
    assert got["message"] == "command_activity" and got["data"] == {"ttl": 0, "priority": "high", "intent_package_name": "com.google.android.apps.maps",
                                                                     "intent_action": "android.intent.action.VIEW", "intent_uri": uri}


@pytest.mark.parametrize("conf", [
    {"thread_id": "x", "identity": {"user_id": "x", "unattended": True}}, {"thread_id": "x", "identity": {"user_id": "x", "home_job_return": True}},
    {"thread_id": "x", "identity": {"user_id": "x", "platform": "wake"}}, {"thread_id": "Kael:aerys-line", "identity": {"user_id": "x"}}])
def test_never_by_herself(conf):
    go, seen = build()
    assert go.invoke({"place": "home"}, {"configurable": conf}).startswith("Not sent") and seen == []


def test_his_alone():
    from aerys_v2.owner_only import refusal_for
    assert refusal_for("x", "phone_directions", {"user_id": "y"}) and refusal_for("x", "phone_directions", {"user_id": "x"}) is None


def _down(r):
    raise httpx.ConnectError("x")


def _slow(r):
    raise httpx.ReadTimeout("x")


@pytest.mark.parametrize("notify,says", [(lambda r: httpx.Response(500), "refused it (500)"), (lambda r: httpx.Response(401), "refused it (401)"),
                                         (_down, "can't be reached"), (_slow, "isn't known")])
def test_a_command_nobody_took_is_told_as_it_is(notify, says):
    from aerys_v2 import service, turns
    args = {"place": "Publix"}
    out = build(notify)[0].invoke(args, ME)
    assert says in out and not out.startswith("Sent") and service._one_loop_done_kinds("phone_directions", args, out, "success") == frozenset()
    assert turns.classify_tool_result(out, "success")                    # a dead door is written down as one


@pytest.mark.parametrize("home", [None, {"attributes": {}}, {"attributes": {"latitude": None, "longitude": 1}}, []])
def test_no_home_no_route(home):
    go, seen = build(home=home)
    assert go.invoke({"place": "home"}, ME).startswith("Not sent") and seen == []


def test_a_broken_character_is_no_crash():
    go, seen = build()
    assert go.invoke({"place": "Caf\udce9"}, ME).startswith("Sent") and sent(seen)["data"]["intent_uri"] == "google.navigation:q=Caf%3F"


@pytest.mark.parametrize("place", ["", " . ", "x" * 201])
def test_no_place_no_route(place):
    go, seen = build()
    assert go.invoke({"place": place}, ME).startswith("Not sent") and seen == []


def test_sent_counts_as_done_and_a_refusal_does_not():
    from aerys_v2 import service
    go, _ = build()
    args = {"place": "Publix"}
    out = go.invoke(args, ME)
    assert service._one_loop_outcome(out, "success") == "completed" and service._one_loop_done_kinds("phone_directions", args, out, "success") == {"device"}
    assert service._one_loop_outcome(go.invoke({"place": ""}, ME), "success") == "refused"


def test_where_he_goes_is_never_logged(caplog):
    go, _ = build()
    with caplog.at_level(logging.DEBUG, logger="aerys_v2"):
        go.invoke({"place": "Secret Cove"}, ME)
        go.invoke({"place": "home"}, ME)
    assert "sent" in caplog.text and "Secret" not in caplog.text and "1.25" not in caplog.text


def test_the_honesty_judge_hears_which_it_was():
    from aerys_v2.honesty_judge import WORDS
    assert "directions to 'Publix'" in WORDS["phone_directions"]({"place": "Publix"}) and "pick from" in WORDS["phone_directions"]({"place": "x", "let_him_pick": True})


@pytest.mark.parametrize("words,ask", [
    ("Take me home", True), ("hey Aerys, can you take me to the airport", True), ("navigate to Publix please", True), ("directions to the vet", True),
    ("yeah it'll take me about twenty minutes to close that ticket", False), ("take me through the outage again", False),
    ("how do we navigate the new dashboard", False), ("that song takes me back", False), ("I was reading it on my phone last night", False)])
def test_talk_around_her_is_still_not_for_her(words, ask):
    """These words also overrule a "not meant for her": only a plain request may (review 1/1)."""
    from aerys_v2 import router
    try:
        router.set_directions(True)
        assert router.plausibly_wants_directions(words) is ask
        router.set_directions(False)
        assert not router.plausibly_wants_directions(words)
    finally:
        router.set_directions(False)


def test_she_knows_of_it_only_where_his_phone_is_set_up():
    from types import SimpleNamespace

    from pydantic import SecretStr

    from aerys_v2 import factory, router

    def has(service, token=SecretStr("t")):
        return factory.directions_from(SimpleNamespace(ha_phone_notify=service, ha_token=token))
    assert has("mobile_app_my_phone") and not any((has(""), has("notify/../x"), has("persistent_notification"), has("mobile_app_my_phone", None)))
    try:
        factory.set_directions(False)
        assert "DIRECTIONS on his phone" not in router._router_system("s").content
        factory.set_directions(True)
        assert "DIRECTIONS on his phone" in router._router_system("s").content
    finally:
        factory.set_directions(False)
