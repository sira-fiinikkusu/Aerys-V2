"""What the read-through of 12/24 found in the small rooms around her turn."""
import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from aerys_v2 import intro
from aerys_v2.kael_line import _said_to_owner
from aerys_v2.services.content_privacy import gate_for_room
from aerys_v2.services.live_room import LiveRoomReader
from aerys_v2.services.said_when import with_said_dates
from aerys_v2.workers import __main__ as worker

PUBLIC = {"privacy_context": "public"}
BRIEF = "Good morning. Today: a follow-up at 2, and the bank wrote."


def his(text, tag="public", **kw):
    return HumanMessage(content=text, additional_kwargs={"content_privacy": tag, **kw})


def kept_line(text=BRIEF, row=SimpleNamespace(topic="brief", source="brief")):
    got = []
    _said_to_owner(SimpleNamespace(update_state=lambda c, s: got.extend(s["messages"])), SimpleNamespace(owner_person_id="p"), text, row)
    return got[0]


@pytest.mark.parametrize("line", [
    kept_line(), kept_line(row=None),
    AIMessage(content=BRIEF, additional_kwargs={"reach_topic": "brief", "reach_source": "brief"}),        # already in his thread
    AIMessage(content=BRIEF, additional_kwargs={"content_privacy": "private", "dj_player": "x"}),
])
def test_what_she_tells_him_on_her_own_never_reaches_a_shared_room(line):
    thread = [his("nice weather"), AIMessage(content="It is."), line, AIMessage(content="It really is."), his("hey all", said_at=None)]
    shown = [m.content for m in gate_for_room(thread, PUBLIC)]
    assert not any("the bank wrote" in c for c in shown) and "It is." in shown and "It really is." in shown
    assert any("the bank wrote" in m.content for m in gate_for_room(thread, {"privacy_context": "private"}))


def test_her_own_line_of_an_earlier_day_says_when_and_a_reply_stays_bare():
    monday = datetime(2026, 12, 21, 23, 0, tzinfo=timezone.utc).isoformat()
    own = AIMessage(content="Your dentist is tomorrow at 9.", additional_kwargs={"unprompted": True, "said_at": monday})
    reply = AIMessage(content="Sure, tomorrow.", additional_kwargs={"said_at": monday})
    now = datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc)
    shown = [m.content for m in with_said_dates([his("hi"), reply, own, his("what's on?")], now)]
    assert shown[2] == "[you told them this on your own, Mon Dec 21, 6:00 PM]\nYour dentist is tomorrow at 9."
    assert shown[1] == "Sure, tomorrow."
    today = own.model_copy(update={"additional_kwargs": {"unprompted": True, "said_at": now.isoformat()}})
    assert with_said_dates([today, his("x")], now)[0].content == own.content


def test_a_broken_memory_pass_is_said(monkeypatch):
    told = []
    monkeypatch.setattr(worker, "_stall_alarm", told.append)
    monkeypatch.setattr(worker, "_broken_passes", 0)

    def broken(*a, **kw):
        raise RuntimeError("credit used up")
    monkeypatch.setattr(worker, "_run_once", broken)
    for _ in range(worker.STALL_PASSES + 1):
        worker._pass_that_speaks(None, live=True)
    assert len(told) == 1 and "RuntimeError" in told[0]
    monkeypatch.setattr(worker, "_run_once", lambda *a, **kw: {})
    worker._pass_that_speaks(None, live=True)
    assert worker._broken_passes == 0


def test_a_picture_posted_in_the_room_is_there_for_her():
    url = "https://cdn.discordapp.com/attachments/1/2/p.png?ex=1&is=2&hm=3"

    def m(text, name="Sam", files=()):
        return SimpleNamespace(clean_content=text, content=text, author=SimpleNamespace(id=name, display_name=name, name=name),
                               attachments=[SimpleNamespace(url=u) for u in files], created_at=None)

    class Channel:
        guild = None

        def history(self, limit):
            async def walk():
                for x in (m("@Aerys what do you think of it?"), m("", files=(url,)), m("look what I built")):
                    yield x
            return walk()
    reader = LiveRoomReader.__new__(LiveRoomReader)
    reader._limit, reader._owner_ids, reader._speaker_names = 30, set(), {}
    client = SimpleNamespace(get_channel=lambda i: Channel(), user=SimpleNamespace(id="me", name="Aerys", display_name="Aerys"))
    rows = asyncio.run(reader._read(client, "1")) if "client" in LiveRoomReader._read.__code__.co_varnames[:3] else None
    if rows is None:
        reader._client = client
        rows = asyncio.run(reader._read("1"))
    assert [t for _, t in rows] == ["look what I built", f"[posted: {url} ]", "@Aerys what do you think of it?"]


@pytest.mark.parametrize("text,opens", [("Aerys, introduce yourself", True), ("please don't introduce yourself again", False),
                                        ("do not introduce yourself", False)])
def test_only_an_ask_opens_her_introduction(text, opens):
    assert bool(intro.TRIGGER.search(text)) is opens
    assert "film" not in intro.INTRO_BLOCK and "one per turn" not in intro.INTRO_BLOCK
