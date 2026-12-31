"""#361: a late answer for a device with no speaker of its own (a watch, a phone) goes out as a Home Assistant event. The
house takes that event whether or not an app is there to say it, so "the house took it" was recorded as "said"."""
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from aerys_v2 import service
from aerys_v2.config import Settings
from aerys_v2.factory import followup_router_for
from tests_support_1224 import SENT, Loop, thread, wait_for

OWNER = {"user_id": "11111111-1111-1111-1111-111111111111", "display_name": "Owner", "privacy_context": "private"}

LISTENS = [{"event": "state_changed", "listener_count": 9}, {"event": "aerys_followup", "listener_count": 1}]
NOBODY = [{"event": "state_changed", "listener_count": 9}]


@pytest.fixture
def house(monkeypatch):
    """Home Assistant: what it says about its listeners (a list, a status code or an error), and what it was sent."""
    h = SimpleNamespace(listeners=LISTENS, gets=[], posts=[])

    def get(url, **kw):
        h.gets.append(url)
        if isinstance(h.listeners, Exception):
            raise h.listeners
        code, body = (h.listeners, {}) if isinstance(h.listeners, int) else (200, h.listeners)
        return httpx.Response(code, json=body, request=httpx.Request("GET", url))

    def post(url, **kw):
        h.posts.append((url, kw["json"]))
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    return h


def router():
    return followup_router_for(Settings(_env_file=None, anthropic_api_key="x", ha_token="t", ha_base_url="http://ha.example",
                                        ha_satellite_map="sat=assist_satellite.example",
                                        ha_display_followups="ink=esphome.example_show"))


def deliver(device):
    return service._deliver_followup("Rain after six.", device, router(), None, None)


@pytest.mark.parametrize("device", [None, "a-device-nobody-mapped"])
def test_an_answer_no_app_listens_for_is_not_said(house, device):
    house.listeners = NOBODY
    assert deliver(device) == "unlistened" and house.posts == []
    house.listeners = [{"event": "aerys_followup", "listener_count": 0}]
    assert deliver(device) == "unlistened" and house.posts == []


@pytest.mark.parametrize("device", [None, "his-phone"])
def test_a_phone_that_listens_still_speaks_it(house, device):
    assert deliver(device) == "sent"
    assert house.gets == ["http://ha.example/api/events"]
    assert house.posts == [("http://ha.example/api/events/aerys_followup", {"text": "Rain after six."})]


@pytest.mark.parametrize("answer", [httpx.ReadTimeout("slow"), httpx.ConnectError("away"), 500, {"odd": 1}])
def test_when_the_house_cant_tell_it_goes_one_way_only(house, answer):
    house.listeners = answer
    assert deliver(None) == "failed" and house.posts == []      # as text then: never both, and never neither


def test_speakers_and_screens_are_not_asked_about(house):
    house.listeners = NOBODY
    assert deliver("sat") == deliver("ink") == "sent" and house.gets == []


@pytest.mark.parametrize("sent,how", [(True, "it went to them as a message instead"), (False, "it went no other way")])
def test_a_late_answer_to_his_watch_comes_as_text(house, monkeypatch, sent, how):
    from aerys_v2.factory import build_graph
    from aerys_v2.router import RouteDecision
    from test_turns import fake_model

    house.listeners, brought, rows = NOBODY, [], []
    monkeypatch.setattr(service, "UNHEARD", lambda who, words: brought.append(words) or sent)
    graph = build_graph(fake_model("unused"), soul="s")
    service.ask(graph, "rain?", identity={**OWNER, "voice": True}, thread_id="v:361",
                router=lambda _t: RouteDecision(route="action", ack="Let me check"), action_graph=Loop([SENT, "Rain after six."]),
                followup_router=router(), activity_registry={}, confirm_writes=True, record_turn=rows.append)
    wait_for(lambda: rows and len(thread(graph, "v:361")) > 1)
    last = thread(graph, "v:361")[-1].content
    assert brought == ["Rain after six."]
    assert last.startswith("Rain after six.") and "(That wasn't heard: nothing was listening there to say it" in last and how in last
    assert "followup_unsaid_unlistened" in str(rows[-1]) and "followup_unsaid_failed" not in str(rows[-1])


def test_the_text_doesnt_blame_a_speaker_he_never_used():
    from aerys_v2.reach import MemoryReachStore, unheard_for

    now, desk = datetime(2026, 12, 30, 17, tzinfo=timezone.utc), SimpleNamespace(store=MemoryReachStore())
    assert unheard_for(SimpleNamespace(owner_person_id=OWNER["user_id"]), desk, clock=lambda: now)(OWNER, "Rain after six.")
    (row,) = desk.store.rows.values()
    assert row.headline == "I couldn't say my answer where you asked me. Here it is:" and "speaker" not in row.reason


def test_what_she_starts_herself_goes_as_text_too(house, monkeypatch):
    """The same event carried her own messages when his last turn came from such a device."""
    from aerys_v2 import kael_line
    from aerys_v2.reach import Decision, Reach

    texts = []
    monkeypatch.setattr(kael_line, "_owner_last_surface", lambda s: ("device", "his-watch"))
    monkeypatch.setattr(kael_line, "_owner_platform_id", lambda s, surface: "77")
    monkeypatch.setattr(kael_line, "_discord_dm_send", lambda token, chat, body, **kw: texts.append(body))
    desk = kael_line.reach_desk_for(Settings(_env_file=None, anthropic_api_key="x", database_url="postgresql://db.invalid/x",
                                             owner_person_id=OWNER["user_id"], discord_bot_token="t", ha_token="h",
                                             ha_base_url="http://ha.example"), None)
    desk.deliverer.may_speak = lambda row: True           # its own check reads the database
    row = Reach(id=1, source="x", topic="x", urgency="routine", owed=False, headline="The dryer is done.")
    assert desk.deliverer.deliver(row, Decision("send")).spoken and texts == [] and len(house.posts) == 1   # an app is there
    house.listeners = NOBODY
    out = desk.deliverer.deliver(row, Decision("send"))
    assert len(house.posts) == 1 and out.status == "sent" and out.texted and not out.spoken and texts == ["The dryer is done."]


def test_her_night_reads_why_and_it_is_no_fault():
    from aerys_v2 import sleep
    from aerys_v2.workers.capability_requests import BY_DESIGN_MARKERS

    assert sleep.UNSAID_WHY["unlistened"] == "nothing was listening there to say it"
    assert "followup_unsaid_unlistened" in BY_DESIGN_MARKERS and "followup_unsaid_failed" not in BY_DESIGN_MARKERS
