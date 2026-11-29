"""His typed line at his desk (the owner, 11/28: "typed lane sounds good ... go on the build, own key").

The window beside her on his desktop sends what he types to POST /desk. The door has a key of its own
(api_token opens every route and must not sit on a desktop), does one thing (a typed turn from the owner on
his own thread, marked as the desk), and fixes who, where and how itself. A desk turn takes the one loop and
the honesty judge like his DMs. The desk window is his own space (11/28 15:42: "desk window is considered my space, so like my DMs"), and
only the desk door can mark a turn as the desk.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

import aerys_v2.factory as factory
from aerys_v2.config import Settings
from aerys_v2.factory import DESK_SURFACE_OVERLAY, LENS_SURFACE_OVERLAY, TEXT_BANTER_OVERLAY, TYPED_SURFACE_STYLE
from aerys_v2.hands_gate import OWNER_ASK, _line, asker
from aerys_v2.rooms import UNSURE, his_private_read, on_his_face
from aerys_v2.state import is_desk_surface
from aerys_v2.service import _action_turn_judged, text_one_loop_eligible
from aerys_v2.services.recall_search import unsure_who
from aerys_v2.transports.discord_gateway import person_thread_key
from aerys_v2.transports.http_api import build_app
from test_d79_text_one_loop import ALLOW, GUEST, OWNER, WIFE, Action, need, run

API, KEY = "api-token", "desk-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
JSON = {"Content-Type": "application/json"}


@pytest.fixture(autouse=True)
def owner(monkeypatch):
    monkeypatch.setattr(factory, "_OWNER_ID", OWNER)


class Heard:
    """Stands in for ask(): keeps what the door handed it."""

    def __init__(self, reply="here"):
        self.calls, self.reply = [], reply

    def __call__(self, text, identity, thread_id):
        self.calls.append((text, dict(identity), thread_id))
        return self.reply


def door(heard, *, key=KEY, owner_id=OWNER, **more) -> TestClient:
    return TestClient(build_app(heard, API, owner_person_id=owner_id, desk_token=key, **more))


def desk(user_id=OWNER, **extra):
    """What the desk door builds."""
    return {"user_id": user_id, "display_name": "Chris (desk)", "privacy_context": "private",
            "surface": "desk", **extra}


# --- the door ---------------------------------------------------------------------------------------

def test_a_typed_line_is_his_turn_on_his_own_thread_marked_as_the_desk():
    heard = Heard("on it")
    r = door(heard).post("/desk", json={"text": "what's on today"}, headers=AUTH)
    assert r.status_code == 200 and r.json() == {"reply": "on it"}
    assert heard.calls == [("what's on today", desk(), person_thread_key(OWNER))]


def test_the_door_takes_words_only_and_fixes_everything_else_itself():
    heard = Heard()
    sent = {"text": "hi", "thread_id": "kael:aerys-line", "voice": True, "surface": "lens", "device_id": "x",
            "display_name": "someone else", "user_id": GUEST, "desk_private": True, "privacy_context": "public",
            "speaker": {"id": "another-voice", "confidence": 0.99}}
    assert door(heard).post("/desk", json=sent, headers=AUTH).status_code == 200
    assert heard.calls == [("hi", desk(), person_thread_key(OWNER))]


def test_only_its_own_key_opens_it():
    heard = Heard()
    c = door(heard)
    assert c.post("/desk", json={"text": "hi"}).status_code == 401
    assert c.post("/desk", json={"text": "hi"}, headers={"Authorization": f"Bearer {API}"}).status_code == 401
    assert c.post("/desk", json={"text": "hi"}, headers={"Authorization": f"Bearer {KEY}x"}).status_code == 401
    assert c.post("/desk", json={"text": "hi"}, headers={"Authorization": KEY}).status_code == 401
    assert heard.calls == []


def test_unarmed_it_is_shut_never_an_anonymous_caller_or_a_shared_thread():
    heard = Heard()
    for key in (None, "", "   "):
        assert door(heard, key=key).post("/desk", json={"text": "hi"}, headers=AUTH).status_code == 503
        blank = {"Authorization": f"Bearer {key or ''}"}
        assert door(heard, key=key).post("/desk", json={"text": "hi"}, headers=blank).status_code == 503
    for nobody in (None, "", "   "):
        assert door(heard, owner_id=nobody).post("/desk", json={"text": "hi"}, headers=AUTH).status_code == 503
    # shut is shut whatever is sent: a bad body or no key at all still learns only that the door is not armed
    for body in ({}, {"text": ""}):
        assert door(heard, key=None).post("/desk", json=body).status_code == 503
    assert door(heard, key=None).post("/desk", content=b"not json").status_code == 503
    assert door(heard, key=None).post("/desk", content=b"not json", headers=JSON).status_code == 503
    assert TestClient(build_app(heard, API, owner_person_id=OWNER)).post(
        "/desk", json={"text": "hi"}, headers=AUTH).status_code == 503
    assert heard.calls == []


def test_the_desk_key_opens_no_other_door():
    heard = Heard()
    c = door(heard)
    for method, path, body in (("post", "/ask", {"text": "hi"}),
                               ("post", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                               ("post", "/kael-note", {"thread_id": "t", "text": "x"}),
                               ("get", "/kael-tickets", None), ("get", "/gaps", None), ("get", "/v1/models", None),
                               ("post", "/voice/hush-or-listen", {"device_id": "d"}),
                               ("post", "/voice/stopped", {"device_id": "d"}),
                               ("get", "/kael-ticket/1", None), ("post", "/kael-ticket/1", {"status": "working"}),
                               ("post", "/home-notice", {"run_id": "r"})):
        r = c.get(path, headers=AUTH) if method == "get" else c.post(path, json=body, headers=AUTH)
        assert r.status_code in (401, 503), (path, r.status_code)
    assert heard.calls == []


def test_the_home_bodys_key_and_the_desk_key_do_not_open_each_others_doors():
    heard, told = Heard(), []
    c = door(heard, home_notice_fn=lambda payload: told.append(payload) or "new", home_webhook_token="home-key")
    home = {"Authorization": "Bearer home-key"}
    assert c.post("/home-notice", json={"run_id": "r"}, headers=AUTH).status_code == 401
    assert c.post("/desk", json={"text": "hi"}, headers=home).status_code == 401
    assert c.get("/desk", headers=home).status_code == 401
    assert heard.calls == [] and told == []


def test_a_key_with_letters_outside_plain_ascii_is_refused_not_a_crash():
    heard = Heard()
    c = door(heard)
    odd = {"Authorization": "Bearer caf\u00e9".encode("utf-8")}
    assert c.post("/desk", json={"text": "hi"}, headers=odd).status_code == 401
    assert c.get("/desk", headers=odd).status_code == 401
    assert heard.calls == []


def test_the_ask_door_cannot_claim_to_be_the_desk():
    """Gemini review 11/28: /ask copied a caller's surface word. 'desk' there would hand a plain caller the one
    loop, the desk's name on an approval, and his private space."""
    heard = Heard()
    c = door(heard)
    api = {"Authorization": f"Bearer {API}"}
    for word in ("desk", "DESK", " desk "):
        heard.calls.clear()
        assert c.post("/ask", json={"text": "hi", "surface": word, "thread_id": "http:default"},
                      headers=api).status_code == 200
        identity = heard.calls[0][1]
        assert "surface" not in identity and not is_desk_surface(identity)
        assert text_one_loop_eligible(identity, ALLOW, OWNER) is False
    heard.calls.clear()
    c.post("/ask", json={"text": "hi", "surface": "lens"}, headers=api)          # the lens word still passes
    assert heard.calls[0][1].get("surface") == "lens"


def test_the_probe_says_only_whether_the_key_is_good_and_starts_no_turn():
    heard = Heard()
    c = door(heard)
    assert c.get("/desk", headers=AUTH).json() == {"ok": True}
    assert c.get("/desk").status_code == 401
    assert c.get("/desk", headers={"Authorization": f"Bearer {API}"}).status_code == 401
    assert door(heard, key=None).get("/desk", headers=AUTH).status_code == 503
    assert door(heard, owner_id=None).get("/desk", headers=AUTH).status_code == 503
    assert heard.calls == []


def test_a_wrong_key_is_refused_before_the_body_is_looked_at():
    heard = Heard()
    c = door(heard)
    wrong = {"Authorization": "Bearer nope"}
    assert c.post("/desk", json={}, headers=wrong).status_code == 401          # not a 422 that describes the body
    assert c.post("/desk", content=b"not json", headers=wrong).status_code == 401
    assert c.post("/desk", content=b"not json", headers={**wrong, **JSON}).status_code == 401
    assert c.post("/desk", content=b"not json", headers=JSON).status_code == 401
    assert c.post("/desk", content=b"not json", headers={**AUTH, **JSON}).status_code == 422       # the right key: told why
    assert c.post("/desk", content=b"[1, 2]", headers={**AUTH, **JSON}).status_code == 422
    assert c.post("/desk", json={"text": "x" * 9000}, headers=wrong).status_code == 401
    assert heard.calls == []


def test_empty_and_oversized_lines_are_refused():
    heard = Heard()
    c = door(heard)
    assert c.post("/desk", json={"text": ""}, headers=AUTH).status_code == 422
    assert c.post("/desk", json={"text": "   \n "}, headers=AUTH).status_code == 422      # ask() would raise on it
    assert c.post("/desk", json={}, headers=AUTH).status_code == 422
    assert c.post("/desk", json={"text": "x" * 8001}, headers=AUTH).status_code == 422
    assert c.post("/desk", json={"text": "x" * 8000}, headers=AUTH).status_code == 200
    assert len(heard.calls) == 1


def test_the_setting_defaults_to_shut_and_a_blank_key_is_no_key(monkeypatch):
    monkeypatch.delenv("DESK_TOKEN", raising=False)
    s = Settings(_env_file=None, anthropic_api_key="k")
    assert s.desk_token is None
    assert Settings(_env_file=None, anthropic_api_key="k", desk_token="   ").desk_token is None
    assert Settings(_env_file=None, anthropic_api_key="k", desk_token="k").desk_token.get_secret_value() == "k"


# --- one her, judged ----------------------------------------------------------------------------------

@pytest.mark.parametrize("identity,allow,owner_id,ok", [
    (desk(), ALLOW, OWNER, True),                          # his desk
    (desk(), None, OWNER, True),                           # dev box: still the owner
    (desk(WIFE), ALLOW, OWNER, False),                     # the door only ever builds the owner; belt and braces
    (desk(GUEST), ALLOW, OWNER, False),
    (desk(voice=True), ALLOW, OWNER, False),               # the desk is typed; a voice flag is not the desk
    (desk(), ALLOW, "", False),                            # no owner configured: nobody
    (desk(""), ALLOW, OWNER, False),
    ({"user_id": OWNER, "privacy_context": "private"}, ALLOW, OWNER, False),   # a plain /ask caller is unchanged
])
def test_only_the_owners_own_desk_turns_take_the_one_loop(identity, allow, owner_id, ok):
    assert text_one_loop_eligible(identity, allow, owner_id) is ok


def test_a_desk_turn_runs_on_the_one_loop_and_an_action_turn_is_judged():
    action = Action("Your first meeting is at ten.")
    out = run("what's on today", identity=desk(), action=action)
    assert out == "Your first meeting is at ten." and len(action.calls) == 1
    assert action.calls[0][1].get("text_one_loop") is True
    assert _action_turn_judged(True, "action", desk(), ALLOW, OWNER) is True
    assert _action_turn_judged(True, "action", {"user_id": OWNER, "privacy_context": "private"}, ALLOW, OWNER) is False


def test_the_desk_prompt_is_typed_and_says_where_it_is_read():
    need()
    from aerys_v2.action_loop import AgentToolModels, build_agent_action_graph
    from test_action_loop_agent import TOOLS, Rec

    def system_for(identity):
        log = []
        conv = Rec(label="conv", script=[AIMessage(content="ok")], log=log)
        std = Rec(label="std", script=[AIMessage(content="ok")], log=log)
        g = build_agent_action_graph(AgentToolModels(conv, (std, False)), "SOUL", TOOLS,
                                     context_fn=lambda *a: "PROFILE", conversational_context_fn=lambda *a: "FULL")
        g.invoke({"messages": [HumanMessage(content="what is it")]},
                 {"configurable": {"thread_id": "person:o", "identity": identity, "text_one_loop": True},
                  "recursion_limit": 10})
        return log[0]["messages"][0][1]

    system = system_for(desk())
    assert DESK_SURFACE_OVERLAY in system and TYPED_SURFACE_STYLE.strip() in system and TEXT_BANTER_OVERLAY in system
    assert LENS_SURFACE_OVERLAY not in system
    assert system.index(DESK_SURFACE_OVERLAY) > system.index(TYPED_SURFACE_STYLE.strip())
    dm = {"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "platform": "discord",
          "channel_kind": "dm"}
    assert DESK_SURFACE_OVERLAY not in system_for(dm)


# --- what she will do and show there ------------------------------------------------------------------

def test_a_line_typed_at_his_desk_is_his_own_typing_like_his_discord_dm():
    # The owner, 2026-11-29, on a card raised for a job he typed for in her window: "stuff from this lane
    # shouldnt require me to approve on discord".
    from aerys_v2.hands_gate import OWNER_TEXT

    thread = person_thread_key(OWNER)
    assert asker(desk(), thread, OWNER) == OWNER_TEXT
    assert asker(desk(user_id="someone-else"), thread, OWNER) != OWNER_TEXT        # only him
    assert asker({"user_id": OWNER}, thread, OWNER) == OWNER_ASK                   # a plain /ask caller: unchanged
    assert asker({"user_id": OWNER, "surface": "lens"}, thread, OWNER) == OWNER_ASK
    assert _line(desk(), thread) == "your desk"
    assert _line({"user_id": OWNER}, thread) == "the panel or Sticky"
    assert _line({"user_id": OWNER, "surface": "lens"}, thread) == "the G2 lens"


def test_a_home_job_he_types_for_at_his_desk_starts_without_a_card():
    from test_hands_gate import OWNER as HIM, START_WRITE, Box

    b = Box()
    thread = person_thread_key(HIM)
    verdict = b.gate.home_job(desk(user_id=HIM), thread, "start_async_task", dict(START_WRITE), {})
    assert verdict.go and not b.approval_store.rows
    # A plain /ask caller with his id still gets a card.
    b2 = Box()
    waits = b2.gate.home_job({"user_id": HIM}, thread, "start_async_task", dict(START_WRITE), {})
    assert not waits.go and len(b2.approval_store.rows) == 1


def test_after_she_reads_something_his_typed_desk_ask_still_starts_the_job_as_on_discord():
    from langchain_core.messages import ToolMessage
    from aerys_v2.outside_guard import outside_guard
    from test_hands_gate import OWNER as HIM, Box
    from test_outside_guard import _home_job_request

    b = Box()
    web = [ToolMessage(content="page words", name="read_web_page", tool_call_id="w")]
    assert outside_guard(_home_job_request(desk(user_id=HIM), web), lambda r: "started", gate=b.gate) == "started"
    assert not b.approval_store.rows


def test_the_desk_window_is_his_own_space_like_his_dms():
    thread = person_thread_key(OWNER)
    assert on_his_face(desk()) is True
    assert his_private_read(desk(), thread, OWNER) is None
    assert unsure_who(desk(), thread) == ""
    assert his_private_read(desk(WIFE), thread, OWNER) is not None            # his space, nobody else's


def test_only_the_desk_surface_is_the_desk():
    thread = person_thread_key(OWNER)
    plain = {"user_id": OWNER, "privacy_context": "private"}                   # a plain /ask caller: unchanged
    assert on_his_face(plain) is False and his_private_read(plain, thread, OWNER) == UNSURE
    assert unsure_who(plain, thread) != ""
    stale = {**plain, "desk_private": True}                                     # a leftover word means nothing
    assert on_his_face(stale) is False and unsure_who(stale, thread) != ""
    sticky = {**plain, "surface": "sticky"}
    assert unsure_who(sticky, thread) == "this is a shared screen in the house"


def test_she_is_told_it_is_his_desk_not_a_discord_dm():
    from aerys_v2.factory import _channel_phrase, _surface_thread_for_phrase

    thread = person_thread_key(OWNER)
    assert "desktop" in _channel_phrase(_surface_thread_for_phrase(thread, desk()))
    assert "desktop" not in _channel_phrase("desk")            # a thread that happens to be named "desk" is not it
    assert _surface_thread_for_phrase(thread, desk(voice=True)) == "voice"
    assert _channel_phrase(_surface_thread_for_phrase(thread, {"user_id": OWNER})) == "a direct message"


def test_the_chat_side_and_a_judged_action_pass_also_say_where_it_is_read():
    need()
    from aerys_v2.action_loop import AgentToolModels, build_agent_action_graph
    from aerys_v2.factory import build_graph
    from test_action_loop_agent import TOOLS, Rec

    log = []
    conv = Rec(label="conv", script=[AIMessage(content="ok")], log=log)
    std = Rec(label="std", script=[AIMessage(content="ok")], log=log)
    g = build_agent_action_graph(AgentToolModels(conv, (std, False)), "SOUL", TOOLS,
                                 context_fn=lambda *a: "PROFILE", conversational_context_fn=lambda *a: "FULL")
    g.invoke({"messages": [HumanMessage(content="turn the lamp on")]},
             {"configurable": {"thread_id": "person:o", "identity": desk(), "specialist": True},
              "recursion_limit": 10})
    assert DESK_SURFACE_OVERLAY in log[0]["messages"][0][1]
    from test_lens_surface import chat_system               # the switch-off path: the old chat side

    assert DESK_SURFACE_OVERLAY in chat_system(desk())
    assert DESK_SURFACE_OVERLAY not in chat_system({"user_id": OWNER, "display_name": "Chris"})
