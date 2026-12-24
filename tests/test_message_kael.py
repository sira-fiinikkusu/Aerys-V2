"""Offline tests for the message_kael tool — fake desk-channel server
(httpx.MockTransport), no network. Same stance as test_home_control: every
path must come back as an honest string, never a raise.
"""

from __future__ import annotations

import json

import httpx

from aerys_v2.tools.message_kael import LINE_DOWN, build_message_kael_tool

URL = "http://desk.test:8399/aerys/message"
TOKEN = "test-token"


def make_tool(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return build_message_kael_tool(URL, TOKEN, client=client)


class TestDelivery:
    def test_delivered_on_202(self):
        seen = {}

        def handler(req):
            seen["auth"] = req.headers.get("authorization")
            seen["body"] = req.read().decode()
            return httpx.Response(202, json={"ok": True})

        tool = make_tool(handler)
        out = tool.invoke({"message": "the office satellite dropped offline"})
        assert "Delivered" in out
        assert seen["auth"] == f"Bearer {TOKEN}"
        assert "office satellite" in seen["body"]

    def test_whitespace_collapsed_and_a_long_message_goes_whole(self):
        # 12/24: it was cut at 3,700 characters while she was told "Delivered"
        seen = []

        def handler(req):
            seen.append(json.loads(req.read().decode())["message"])
            return httpx.Response(202)

        tool = make_tool(handler)
        assert "Delivered" in tool.invoke({"message": "  a \n\n b  " + "what I saw " * 460 + "END"})
        assert seen[0].startswith("a b what I saw") and seen[0].endswith("END") and seen[0].count("what I saw") == 460
        tool.invoke({"message": "what I saw " * 2000 + "END"})
        assert len(seen) == 3 and seen[1].startswith("(part 1 of 2) ") and seen[2].endswith("END")


class TestHonestFailures:
    def test_empty_message_never_sends(self):
        def handler(req):  # pragma: no cover - must not be reached
            raise AssertionError("no request should be made for empty input")

        tool = make_tool(handler)
        out = tool.invoke({"message": "   "})
        assert out.startswith("NOT DELIVERED")

    def test_connection_error_is_line_down(self):
        def handler(req):
            raise httpx.ConnectError("refused")

        tool = make_tool(handler)
        out = tool.invoke({"message": "hello"})
        assert out == LINE_DOWN
        assert "log_gap" in out

    def test_cooldown_429_is_honest(self):
        tool = make_tool(lambda req: httpx.Response(429, json={}))
        out = tool.invoke({"message": "hello"})
        assert out.startswith("NOT DELIVERED")
        assert "busy right now" in out and "30s" not in out

    def test_unexpected_status_is_line_down(self):
        tool = make_tool(lambda req: httpx.Response(404))
        out = tool.invoke({"message": "hello"})
        assert out == LINE_DOWN

    def test_never_raises(self):
        def handler(req):
            raise httpx.ReadTimeout("slow")

        tool = make_tool(handler)
        out = tool.invoke({"message": "hello"})
        assert isinstance(out, str) and out  # honest string, no exception


class TestFactoryWiring:
    def test_armed_only_with_both_settings(self):
        # 12/14 trim: the MESSAGE_KAEL_OVERLAY paragraph is gone; the tool's own description teaches
        # restraint and the log_gap split, word for word what the paragraph repeated.
        from aerys_v2.tools.message_kael import build_message_kael_tool

        from aerys_v2.config import Settings
        from aerys_v2.factory import action_tools_for

        def armed(guest=False, **kw):     # review 12/15 (r2): the arming itself, not only the description
            s = Settings(_env_file=None, anthropic_api_key="sk-test", **kw)
            return "message_kael" in {t.name for t in action_tools_for(s, guest=guest)}

        assert not armed()
        assert not armed(kael_desk_url="http://desk.example")
        assert not armed(kael_desk_token="placeholder")
        assert armed(kael_desk_url="http://desk.example", kael_desk_token="placeholder")
        assert not armed(guest=True, kael_desk_url="http://desk.example", kael_desk_token="placeholder")
        described = " ".join(build_message_kael_tool("http://desk.example", "placeholder").description.split())
        assert "30 seconds" not in described                       # his #324 answer 7: that cap is gone
        assert "use log_gap instead" in described and "tap on the shoulder" in described
        assert "never claim he got a message that didn't send" in described
