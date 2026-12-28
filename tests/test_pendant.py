"""The pendant (12/27): a small round screen the owner wears, spoken to by touch. Decided by him: her judgment there, no
wall ("not everything needs a hard switch"), so her memory stays whole and one paragraph tells her where she is. Anybody
near it can touch it, so whose voice it was decides whose turn it is, and nothing is carried over to him. Placeholder ids."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from aerys_v2.factory import PENDANT_OVERLAYS, build_action_graph, build_graph, followup_router_for
from aerys_v2.state import VOICE_OWNER_ASSUMED_KEY
from aerys_v2.transports.http_api import build_app

OWNER, ROBIN = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"
HIM, HER = {"id": "owner", "confidence": .8}, {"id": "robin", "confidence": .7}
STRAY, LEANS_HIM = {"id": "unknown", "confidence": .1}, {"id": "unknown", "confidence": .31, "scores": {"owner": .31, "robin": .1}}


def settings(**kw):
    from aerys_v2.config import Settings
    return Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER, voice_speaker_persons=f"owner={OWNER},robin={ROBIN}", **kw)


class Door:
    def __init__(self):
        self.seen = []
        def ask(text, identity, thread_id):
            self.seen.append((dict(identity), thread_id)); return "ok"
        self.c = TestClient(build_app(ask, "sekrit", owner_person_id=OWNER, settings=settings()))
    def say(self, **body):
        r = self.c.post("/ask", json={"text": "hi", "surface": "pendant", **body}, headers={"Authorization": "Bearer sekrit"})
        assert r.status_code == 200; return self.seen[-1]


def test_his_voice_is_him_with_his_whole_memory():
    who, thread = Door().say(speaker=HIM)
    assert thread == f"person:{OWNER}" and who["privacy_context"] == "private" and who["voice"] is True and who["pendant"] == "hanging"
    assert who["device_id"] == "pendant" and not who.get(VOICE_OWNER_ASSUMED_KEY)


@pytest.mark.parametrize("held,want", [(True, "held"), (False, "hanging"), (None, "hanging"), ("true", "hanging"), (1, "hanging")])
def test_held_only_by_a_plain_true(held, want):
    assert Door().say(speaker=HIM, held=held)[0]["pendant"] == want


def test_somebody_else_gets_themselves_or_a_guest_never_him():
    d = Door()
    who, thread = d.say(speaker=HER, held=True)
    assert thread == f"person:{ROBIN}" and who["pendant"] == "other"
    for clip in (STRAY, None):                                     # an unknown voice, and no verdict at all
        who, thread = d.say(speaker=clip, held=True)
        assert thread.startswith("person:voice-guest:") and who["user_id"] != OWNER and who["pendant"] == "other"


def test_nothing_is_carried_over_from_him():
    d = Door(); d.say(speaker=HIM)
    who, thread = d.say(speaker=STRAY)
    assert who["user_id"] != OWNER and thread != f"person:{OWNER}"
    office = d.c.post("/ask", json={"text": "hi", "voice": True, "device_id": "office", "speaker": HIM}, headers={"Authorization": "Bearer sekrit"}); assert office.status_code == 200
    d.c.post("/ask", json={"text": "hi", "voice": True, "device_id": "office", "speaker": STRAY}, headers={"Authorization": "Bearer sekrit"})
    assert d.seen[-1][0]["user_id"] == OWNER                       # at the speakers the old rule stands


def test_an_unsure_clip_that_leans_him_is_never_just_the_two_of_them():
    who, _ = Door().say(speaker=LEANS_HIM, held=True)
    assert who[VOICE_OWNER_ASSUMED_KEY] is True and who["pendant"] == "hanging"


@pytest.mark.parametrize("sent", [{"voice": False}, {"device_id": "office"}, {"ambient": True}, {"surface": " Pendant "}])
def test_the_door_fixes_the_rest_itself(sent):
    who, _ = Door().say(**{"speaker": HIM, **sent})
    assert who["voice"] is True and who["device_id"] == "pendant" and who["surface"] == "pendant" and not who.get("ambient")


def test_held_means_nothing_anywhere_else():
    d = Door()
    d.c.post("/ask", json={"text": "hi", "voice": True, "device_id": "office", "speaker": HIM, "held": True}, headers={"Authorization": "Bearer sekrit"})
    assert "pendant" not in d.seen[-1][0] and "held" not in d.seen[-1][0]


class Recorder:
    def __init__(self): self.systems = []
    def invoke(self, messages): self.systems.append(str(messages[0].content)); return AIMessage(content="hey")


def prompt(build, identity):
    m = Recorder(); g = build(m, "SOUL", tools=[]) if build is build_action_graph else build(m, "SOUL")
    g.invoke({"messages": [HumanMessage(content="hey")]}, {"configurable": {"thread_id": "t", "identity": identity}}); return m.systems[0]


@pytest.mark.parametrize("build", [build_graph, build_action_graph])
def test_both_of_her_minds_know_where_she_is(build):
    me = {"user_id": OWNER, "display_name": "Owner", "voice": True}
    for how, text in PENDANT_OVERLAYS.items():
        p = prompt(build, {**me, "surface": "pendant", "pendant": how})
        assert text in p and sum(t in p for t in PENDANT_OVERLAYS.values()) == 1
    assert PENDANT_OVERLAYS["hanging"] in prompt(build, {**me, "surface": "pendant"})          # unclear = among others
    for other in ({}, {"surface": "lens"}, {"surface": "desk", "voice": False}, {"pendant": "held"}):
        assert not any(t in prompt(build, {**me, **other}) for t in PENDANT_OVERLAYS.values())


@pytest.fixture
def door_says(monkeypatch):
    """Every POST is written down; the door answers with what the test puts in `reply`."""
    import httpx
    calls, reply = [], {"code": 200, "json": {"said": True}}
    def post(url, **kw):
        calls.append((url, kw))
        if isinstance(reply["code"], Exception): raise reply["code"]
        return httpx.Response(reply["code"], json=reply["json"], request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", post)
    return calls, reply


def deliver(**kw):
    from aerys_v2.service import _deliver_followup
    return _deliver_followup("done", "pendant", followup_router_for(settings(ha_token="tok", **kw)), None, None)


WAY = {"pendant_say_url": "http://door/say", "pendant_say_key": "k2"}


def test_a_late_answer_goes_to_the_pendant_or_is_recorded_as_unsaid(door_says):
    import httpx
    calls, reply = door_says
    assert deliver() == "failed" and calls == []                   # no way back: not a room's speaker, not the phone event
    assert deliver(**WAY) == "sent" and calls[0][0] == "http://door/say" and calls[0][1]["json"] == {"text": "done"} and calls[0][1]["headers"]["Authorization"] == "Bearer k2"
    reply["json"] = {"said": False}; assert deliver(**WAY) == "hushed"                       # he stopped her
    for odd in ({}, {"said": None}, {"said": "true"}): reply["json"] = odd; assert deliver(**WAY) == "failed"    # no clear yes or no
    reply["code"] = 409; assert deliver(**WAY) == "unworn"                                   # nobody wears it: ordinary, no fault
    reply["code"] = 502; assert deliver(**WAY) == "failed"
    reply["code"] = httpx.ReadTimeout("slow"); assert deliver(**WAY) == "failed"             # not "still talking": she may never have begun


def test_no_mapping_sends_it_to_a_room(door_says):
    calls, _ = door_says
    assert deliver(**WAY, ha_satellite_map="pendant=assist_satellite.office") == "sent" and [c[0] for c in calls] == ["http://door/say"]


@pytest.mark.parametrize("clip", [None, STRAY, {"id": "unknown", "confidence": .29}])
def test_the_rooms_setting_for_unknown_voices_is_not_the_pendants(clip):
    from aerys_v2.config import Settings
    def ask(rule, **body):
        seen = []
        s = Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER, voice_speaker_persons=f"owner={OWNER}", voice_unknown_speaker=rule)
        c = TestClient(build_app(lambda t, who, th: seen.append((dict(who), th)) or "ok", "sekrit", owner_person_id=OWNER, settings=s))
        assert c.post("/ask", json={"text": "hi", "speaker": clip, **body}, headers={"Authorization": "Bearer sekrit"}).status_code == 200
        return seen[0]
    who, thread = ask("owner", surface="pendant")
    assert who["user_id"] != OWNER and OWNER not in thread and who["pendant"] == "other"
    usual, as_usual = ask("guest", surface="pendant")            # the same person as under the usual rule (each guest thread ends in a tag of its own)
    assert (who["user_id"], thread.rpartition(":")[0]) == (usual["user_id"], as_usual.rpartition(":")[0])
    assert ask("owner", voice=True, device_id="office")[0]["user_id"] == OWNER                                    # in the rooms his setting stands


@pytest.mark.parametrize("device,want", [("pendant", ("discord", None)), ("office", ("device", "office"))])
def test_she_does_not_reach_out_by_herself_on_the_pendant(monkeypatch, device, want):
    import contextlib
    from types import SimpleNamespace
    import psycopg
    from aerys_v2 import kael_line
    class Conn:
        read_only = False
        def execute(self, *a): return SimpleNamespace(fetchone=lambda: ("voice", device, 5))
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: contextlib.nullcontext(Conn()))
    assert kael_line._owner_last_surface(SimpleNamespace(database_url="x", owner_person_id=OWNER)) == want
