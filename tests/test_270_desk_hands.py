"""#270 (owner 12/08 17:11 "yes to all 6", 17:16 gates): her hands on his desktop. The fake below is her ear on his
desktop: it records what reached it and answers the way the ear does (200 with what it read back, 400 with the
choices, 403 for a wrong key, 423 when his switch is off)."""
import httpx
from pydantic import SecretStr

from aerys_v2.tools.desk_hands import ACTIONS, SWITCHED_OFF, build_desk_hands_tool

URL = "http://desk.local:8377/state"


class FakeEar:
    def __init__(self, status=200, answer=None, down=False):
        self.status, self.answer, self.down, self.got = status, answer or {}, down, []

    def __call__(self, url, body, headers):
        self.got.append((url, body, headers))
        if self.down:
            raise httpx.ConnectError("no route")
        return httpx.Response(self.status, json=self.answer)


def tool(ear):
    return build_desk_hands_tool(mirror_url=URL, key="k" * 40, post=ear)


def test_she_sends_only_names_with_her_key_and_says_what_the_desktop_saw():
    ear = FakeEar(answer={"done": True, "saw": "Spotify opened on the bottom screen"})
    out = tool(ear).func(action="open_app", app="spotify", screen="bottom")
    assert out == "DONE: Spotify opened on the bottom screen."
    assert ear.got == [(URL, {"act": {"name": "open_app", "app": "spotify", "screen": "bottom"}}, {"X-Aerys-Key": "k" * 40})]


def test_anything_off_her_list_never_leaves_her():
    ear = FakeEar()
    for a in ("type_text", "click", "unlock", ""):
        assert tool(ear).func(action=a).startswith("NOT DONE:")
    assert ear.got == []
    assert "unlock" not in ACTIONS and "lock" in ACTIONS


def test_his_switch_a_wrong_key_and_a_dark_desktop_are_each_said():
    assert tool(FakeEar(423, {"done": False})).func(action="lock") == SWITCHED_OFF
    assert "didn't accept my key" in tool(FakeEar(403, {"done": False})).func(action="lock")
    assert "couldn't be reached" in tool(FakeEar(down=True)).func(action="lock")


def test_a_name_not_on_the_desktop_comes_back_with_the_choices():
    ear = FakeEar(400, {"done": False, "why": "no such app here", "apps": {"firefox": "Firefox", "spotify": "Spotify"}})
    out = tool(ear).func(action="open_app", app="itunes")
    assert out == "NOT DONE: no such app here. apps: firefox (Firefox), spotify (Spotify)."
    lst = tool(FakeEar(answer={"done": True, "apps": {"firefox": "Firefox"}, "screens": ["bottom", "left"]})).func(action="list")
    assert lst == "DONE: what I can use on his desktop. apps: firefox (Firefox); screens: bottom, left."


def test_a_move_that_did_not_land_is_not_done_with_where_it_is():
    out = tool(FakeEar(409, {"done": False, "saw": "firefox is on the left screen"})).func(action="move_window", app="firefox", screen="bottom")
    assert out.startswith("NOT DONE:") and "It shows: firefox is on the left screen." in out


def test_armed_only_with_her_key_and_only_for_him():
    import inspect

    from aerys_v2 import factory
    from aerys_v2.owner_only import OWNER_ONLY
    assert "desktop" in OWNER_ONLY
    src = inspect.getsource(factory)
    assert 'getattr(settings, "desk_hands_key", None)' in src and "build_desk_hands_tool" in src


def test_the_one_loop_reads_it_as_a_device_act_and_list_as_a_read():
    from aerys_v2 import honesty_judge, service
    assert service.ONE_LOOP_BY_OPERATION["desktop"] == {"arg": "action", "reads": {"list"}, "default": {"device"}}
    assert service.ONE_LOOP_ACT_WORDS["desktop"] == "the change on his desktop"
    ((pat, kinds),) = service._ONE_LOOP_DONE_WORDS["desktop"]
    import re
    assert kinds == {"device"} and re.search(pat, "DONE: firefox is on the bottom screen.") and not re.search(pat, "NOT DONE: x")
    assert honesty_judge.WORDS["desktop"]({"action": "move_window", "app": "firefox", "screen": "bottom"}) == \
        "on his desktop: move_window firefox on the bottom screen"


def test_a_health_probe_turn_keeps_no_record_of_what_she_saw(monkeypatch):
    from aerys_v2 import factory, service
    me = "00000000-0000-4000-8000-0000000000a1"
    monkeypatch.setattr(factory, "_OWNER_ID", me)
    assert service._keeps_seen({"user_id": me}, "person:" + me)
    assert not service._keeps_seen({"user_id": me}, "sentinel")


def test_done_without_what_the_desktop_saw_is_never_done():
    """Codex #270 r1 #1: {"done": true} with no read-back used to come back as "DONE: lock."."""
    for answer in ({"done": True}, {"done": True, "saw": ""}, {"done": True, "saw": 7}):
        out = tool(FakeEar(answer=answer)).func(action="lock")
        assert out.startswith("NOT SURE:") and not out.startswith("DONE")
    assert tool(FakeEar(answer={"done": True})).func(action="list").startswith("NOT SURE:")


def test_a_reply_that_isnt_an_answer_is_said_never_raised():
    """Codex #270 r1 #3: [] used to raise AttributeError; bad JSON used to read as an empty answer."""
    class Raw(FakeEar):
        def __init__(self, content):
            super().__init__(); self.raw = content
        def __call__(self, url, body, headers):
            return httpx.Response(200, content=self.raw)
    for content in (b"[]", b"not json", b'"done"', b"null"):
        out = tool(Raw(content)).func(action="lock")
        assert out.startswith("NOT SURE:"), content


def test_armed_without_home_assistant_and_never_for_a_guest():
    """Codex #270 r1 #2: it sat inside the Home Assistant block; the desktop needs no Home Assistant."""
    from aerys_v2 import factory
    from aerys_v2.config import Settings
    s = Settings(anthropic_api_key="x", panel_mirror_url=URL, desk_hands_key=SecretStr("k" * 40))
    assert s.ha_token is None
    assert "desktop" in {t.name for t in factory._action_tools_armed(s)}
    assert "desktop" not in {t.name for t in factory._action_tools_armed(s, guest=True)}
    assert "desktop" not in {t.name for t in factory._action_tools_armed(Settings(anthropic_api_key="x", panel_mirror_url=URL))}


def test_when_the_desktop_couldnt_read_back_she_says_not_sure():
    out = tool(FakeEar(answer={"done": False, "unknown": True,
                               "why": "Firefox was started, but no window of it appeared in 8 seconds"})).func(action="open_app", app="firefox")
    assert out == "NOT SURE: Firefox was started, but no window of it appeared in 8 seconds."


def test_she_can_close_a_window_and_only_a_closed_one_is_done():
    """His 12/08 19:00 "yeah she can close windows"."""
    from aerys_v2.tools.desk_hands import ACTIONS
    assert "close_window" in ACTIONS
    ear = FakeEar(answer={"done": True, "saw": "Spotify is closed"})
    assert tool(ear).func(action="close_window", app="spotify") == "DONE: Spotify is closed."
    assert ear.got[0][1] == {"act": {"name": "close_window", "app": "spotify"}}
    still = tool(FakeEar(409, {"done": False, "saw": "Kate is still open (it may be asking something first)"})).func(action="close_window", app="kate")
    assert still.startswith("NOT DONE:") and "still open" in still
