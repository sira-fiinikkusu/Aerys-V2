"""look_at_this (owner 12/31, "camera yes"): one picture of what somebody holds up, when they ask for it at that screen."""
import base64
import json

import httpx
import pytest

from aerys_v2.tools.look import SEEN, build_look_tool, cameras

JPG = b"\xff\xd8\xff\xe0" + b"soy sauce" * 4000
CSV = "dev-k=camera.k:esphome.k_aerys_look"


class Screen:
    """The screen through Home Assistant: a look begins, is on for two questions, then stands as it should."""

    def __init__(self, phase="taken", why="", status=200, picture=JPG, picture_status=200, busy=False):
        self.phase, self.why, self.status, self.picture, self.picture_status, self.busy = phase, why, status, picture, picture_status, busy
        self.calls, self.asked = [], 0

    def __call__(self, request):
        path = request.url.path
        if request.method == "GET":
            self.calls.append("picture")
            return httpx.Response(self.picture_status, content=self.picture)
        body = json.loads(request.content)
        if path.endswith("_cook"):
            self.calls.append(body["do"])
            return httpx.Response(200, json=[])
        assert path == "/api/services/esphome/k_aerys_look"
        if self.status != 200:
            return httpx.Response(self.status)
        if body["seconds"]:
            self.calls.append("begin")
            return httpx.Response(200, json={"service_response": {"look": 0 if self.busy else 7}})
        self.asked += 1
        return httpx.Response(200, json={"service_response": {"look": 7, "phase": "aim" if self.asked < 3 else self.phase, "why": self.why}})


class Eyes:
    def __init__(self, said="Lee Kum Kee soy sauce\nPremium, 16.9 fl oz. The date can't be read.", status=200):
        self.said, self.status, self.got = said, status, []

    def __call__(self, request):
        self.got.append(json.loads(request.content))
        return httpx.Response(self.status, json={"choices": [{"message": {"content": self.said}}]})


def look(screen, eyes=None, question="What is this, for the list?", **identity):
    web = lambda h: httpx.Client(transport=httpx.MockTransport(h))
    tool = build_look_tool(base_url="http://ha/", token="t", screens=cameras(CSV), api_key="k", vision_url="http://eyes", client=web(screen),
                           vision_client=web(eyes or Eyes()), sleep=lambda s: None)
    who = {"user_id": "p", "device_id": "dev-k", "voice": True} | identity
    return tool.invoke({"question": question}, config={"configurable": {"identity": who, "thread_id": "person:p"}})


def test_she_gets_the_words_and_never_the_picture():
    s, e = Screen(), Eyes()
    out = look(s, e)
    assert out == f"{SEEN}: Lee Kum Kee soy sauce\nPremium, 16.9 fl oz. The date can't be read."
    assert s.calls == ["begin", "picture", "seen:Lee Kum Kee soy sauce"]
    sent = e.got[0]["messages"][0]["content"]
    assert base64.b64decode(sent[0]["image_url"]["url"].split(",")[1]) == JPG and "for the list?" in sent[1]["text"]
    assert isinstance(out, str) and base64.b64encode(JPG).decode()[:40] not in out


@pytest.mark.parametrize("line, name", [("**Heinz ketchup**", "Heinz ketchup"), ("I can't tell \u2014 it is a card", "I can't tell"), ("Dr. Pepper", "Dr. Pepper"),
                                        ("Milk: 2 percent", "Milk")])
def test_the_screen_gets_only_the_name(line, name):
    s = Screen()
    look(s, Eyes(said=line + "\nmore"))
    assert s.calls[-1] == f"seen:{name}"


def test_nothing_of_the_picture_is_logged(caplog):
    caplog.set_level("DEBUG")
    look(Screen())
    assert base64.b64encode(JPG).decode()[:40] not in caplog.text and "soy" not in caplog.text


@pytest.mark.parametrize("who", [{"unattended": True}, {"platform": "wake"}, {"home_job_return": True}, {"device_id": "dev-office"}, {"device_id": None},
                                 {"voice": False}])
def test_never_by_herself_never_typed_and_never_from_somewhere_else(who):
    s, e = Screen(), Eyes()
    assert look(s, e, **who).startswith("Not done:") and not s.calls and not e.got


@pytest.mark.parametrize("screen, eyes, said", [
    (Screen(phase="", why="it was called off on the screen"), None, "no picture was taken: it was called off on the screen"),
    (Screen(phase="aim"), None, "no picture was taken: the screen took too long"), (Screen(busy=True), None, "taking a look already"),
    (Screen(status=500), None, "Couldn't look:"), (Screen(picture_status=500), None, "didn't arrive"), (Screen(picture=b"<html>"), None, "didn't arrive"),
    (Screen(), Eyes(status=503), "reading it failed"), (Screen(), Eyes(said=""), "Couldn't look:")])
def test_what_went_wrong_is_said(screen, eyes, said, monkeypatch):
    if screen.phase == "aim":
        from aerys_v2.tools import look as module
        monkeypatch.setattr(module, "WAIT_S", 0.05)
    out = look(screen, eyes)
    assert said in out and SEEN not in out


def test_the_settings():
    assert cameras(" dev-a = camera.a:esphome.a_look , nonsense, dev-b=light.b:x.y, dev-c=camera.c") == {"dev-a": ("camera.a", "esphome.a_look")}
    assert cameras("") == {}


@pytest.mark.parametrize("csv, there", [(CSV, True), ("", False), ("nonsense", False)])
def test_the_tool_exists_only_with_a_camera(csv, there):
    from aerys_v2 import factory, wakeups
    from aerys_v2.config import Settings

    names = {t.name for t in factory.action_tools_for(Settings(_env_file=None, anthropic_api_key="a", ha_token="t", ha_base_url="http://ha", embeddings_api_key="k", look_cameras=csv))}
    assert ("look_at_this" in names) is there
    assert wakeups.fenced("look_at_this", {}) and "look_at_this" not in factory.HOUSEHOLD_TOOLS


def test_the_words_for_a_look_exist_only_with_a_camera(monkeypatch):
    from aerys_v2 import factory, reflex, router

    for m in (factory, reflex, router):
        monkeypatch.setattr(m, "_LOOK", False)
        monkeypatch.setattr(m, "_COOKBOOK", False)
    assert reflex.route_question() == reflex.QUESTIONS["route"] and "A LOOK" not in router._router_system("s").content
    factory.set_look(True)
    asked = reflex.route_question()["criteria"]["action"]
    assert "holding up in front of the screen" in asked and "cookbook" not in asked and "A LOOK is" in router._router_system("s").content
    factory.set_cookbook(True)
    both = reflex.route_question()["criteria"]["action"]
    assert "holding up in front of the screen" in both and "cookbook" in both and both.count("play or control music") == 1
    said = router._router_system("s").content
    assert "A LOOK is" in said and "THE COOKBOOK is" in said
