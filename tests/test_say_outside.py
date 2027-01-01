"""She says something to whoever is outside, asked by somebody at home (owner 12/31). What these prove: her words in her voice, once;
"said" only when the camera's side said so; nothing by herself; a broken house or camera is told as it is."""
import json

import httpx
import pytest

from aerys_v2.spoken import spoken
from aerys_v2.tools.say_outside import MOST, build_say_outside_tool

ME = {"configurable": {"thread_id": "person:x", "identity": {"person_id": "x", "platform": "discord"}}}


def build(door=lambda r: httpx.Response(200, json={"said": True, "seconds": 2.0}), tts=None, proxy=b"mp3"):
    seen = []

    def answer(r):
        seen.append(r)
        if r.url.path == "/api/tts_get_url":
            return tts(r) if tts else httpx.Response(200, json={"path": "/api/tts_proxy/a.mp3", "url": "http://elsewhere/a.mp3"})
        if r.url.path.startswith("/api/tts_proxy/"):
            return httpx.Response(200, content=proxy)
        return door(r)
    t = build_say_outside_tool(door_url="http://cam:8098/say", door_key="K", ha_url="http://ha", ha_token="T", engine="tts.e", voice="v", language="en",
                               client=httpx.Client(transport=httpx.MockTransport(answer)), spoken=spoken)
    return t, seen


def test_her_words_in_her_voice_and_once():
    t, seen = build()
    out = t.invoke({"words": "[warmly] Hi there!  Could you leave it at the door? Thank you."}, ME)
    assert out == 'Said outside, out loud.\nYour words: "Hi there! Could you leave it at the door? Thank you."'
    assert [r.url.host for r in seen] == ["ha", "ha", "cam"] and json.loads(seen[0].content)["options"] == {"voice": "v"}
    assert seen[2].content == b"mp3" and seen[2].headers["authorization"] == "Bearer K" and seen[0].headers["authorization"] == "Bearer T"
    assert "authorization" not in seen[1].headers


@pytest.mark.parametrize("who", [{"unattended": True}, {"home_job_return": True}, {"platform": "wake"}])
def test_never_by_herself(who):
    t, seen = build()
    assert t.invoke({"words": "Hello"}, {"configurable": {"thread_id": "x", "identity": {"person_id": "x", **who}}}).startswith("Not said") and seen == []


def test_not_from_kaels_line():
    t, seen = build()
    assert t.invoke({"words": "Hello"}, {"configurable": {"thread_id": "Kael:aerys-line", "identity": {"person_id": "x"}}}).startswith("Not said") and seen == []


def test_what_came_of_it_is_read_right():
    from aerys_v2 import service
    args = {"words": "Sorry, nothing happened"}
    said = build()[0].invoke(args, ME)
    assert service._one_loop_outcome(said, "success") == "completed" and service._one_loop_done_kinds("say_outside", args, said, "success") == {"send"}
    assert service._one_loop_outcome(build()[0].invoke({"words": ""}, ME), "success") == "refused"
    for door in (_slow, lambda r: httpx.Response(200, json={"said": False, "seconds": 1.0, "why": "it broke off on the way"})):
        assert service._one_loop_done_kinds("say_outside", args, build(door)[0].invoke(args, ME), "success") == frozenset()


@pytest.mark.parametrize("words", ["", "  [softly] ", "x" * (MOST + 1)])
def test_nothing_or_too_much_is_not_said(words):
    t, seen = build()
    assert t.invoke({"words": words}, ME).startswith("Not said") and seen == []


def _down(r):
    raise httpx.ConnectError("x")


def _slow(r):
    raise httpx.ReadTimeout("x")


@pytest.mark.parametrize("door,says", [
    (lambda r: httpx.Response(200, json={"said": False, "seconds": 2.1, "why": "it broke off on the way"}), "Only part of it was said outside: it broke off"),
    (lambda r: httpx.Response(409, json={"said": False, "why": "something else is being said out there"}), "something else"),
    (lambda r: httpx.Response(401, json={"said": False}), "Not said"),
    (lambda r: httpx.Response(200, text="ok"), "Not said"),
    (lambda r: httpx.Response(200, json=[1]), "Not said"),
    (_down, "can't be reached"), (_slow, "isn't known")])
def test_said_only_when_it_was(door, says):
    out = build(door)[0].invoke({"words": "Hello"}, ME)
    assert says in out and not out.startswith("Said")


@pytest.mark.parametrize("kw", [dict(tts=lambda r: httpx.Response(500)), dict(tts=lambda r: httpx.Response(200, json={"path": "//evil/a.mp3"})), dict(proxy=b"")])
def test_no_sound_no_claim(kw):
    t, seen = build(**kw)
    assert "couldn't be made into sound" in t.invoke({"words": "Hello"}, ME) and all(r.url.host == "ha" for r in seen)


def test_the_judge_the_router_and_her_chat_side_know_only_where_it_is_set_up():
    from types import SimpleNamespace

    from pydantic import SecretStr

    from aerys_v2 import factory, reflex, router
    off = SimpleNamespace(say_outside_url="", say_outside_key=None, ha_token=SecretStr("t"), ha_tts_voice="v")
    on = SimpleNamespace(say_outside_url="http://cam/say", say_outside_key=SecretStr("k"), ha_token=SecretStr("t"), ha_tts_voice="v")
    before = reflex.route_question()
    try:
        factory.set_say_outside(factory.say_outside_from(off))
        assert reflex.route_question() == before and "SOMEBODY OUTSIDE" not in router._router_system("s").content
        factory.set_say_outside(factory.say_outside_from(on))
        asked = reflex.route_question()["criteria"]
        assert "at the door" in asked["action"] and asked["chat"] == before["criteria"]["chat"] and "SOMEBODY OUTSIDE" in router._router_system("s").content
        reflex.set_look(True)
        both = reflex.route_question()["criteria"]["action"]
        assert "holding up in front" in both and "at the door" in both
    finally:
        factory.set_say_outside(False)
        reflex.set_look(False)
