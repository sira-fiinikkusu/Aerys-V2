"""#302 step 1: her latest mood paragraph rides her chats, ONLY when she is alone with the owner (12/21 19:25: "lets do
A for now"). It is written with his calendar, whereabouts and notes in reach, so every test here is about who is there."""
import json
import re
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from aerys_v2 import factory, mood
from aerys_v2.factory import build_action_graph, build_graph

OWNER, SAM = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
HERS = "The house is quiet and I keep thinking about his dentist appointment."
DM = {"user_id": OWNER, "privacy_context": "private", "platform": "discord", "channel_kind": "dm", "channel_id": "1"}
DESK = {"user_id": OWNER, "privacy_context": "private", "surface": "desk"}
ALONE = {
    "his Discord DM": DM,
    "his Telegram DM": {**DM, "platform": "telegram"},
    "his desk window": DESK,
    "his lens": {"user_id": OWNER, "privacy_context": "private", "surface": "lens"},
}
NOT_ALONE = {
    "a guild channel": {**DM, "privacy_context": "public", "channel_kind": "guild"},
    "a guild channel marked private by mistake": {**DM, "channel_kind": "guild"},
    "a sealed room": {**DM, "sealed_room": "77"},
    "a group chat": {**DM, "platform": "telegram", "channel_kind": "group"},
    "his voice in the house": {"user_id": OWNER, "privacy_context": "private", "voice": True, "device_id": "sat",
                               "speaker": {"id": "owner", "confidence": 0.9}},
    "a lens turn marked as voice (its reply is captioned on the panel)":
        {"user_id": OWNER, "privacy_context": "private", "surface": "lens", "voice": True},
    "a voice nobody placed": {"user_id": "voice-household", "privacy_context": "private", "voice": True},
    "a wall panel (shared surface)": {"user_id": OWNER, "privacy_context": "private", "surface": "panel"},
    "an /ask caller that says nothing about where it is": {"user_id": OWNER, "privacy_context": "private"},
    "an /ask caller from a device": {"user_id": OWNER, "privacy_context": "private", "device_id": "sat"},
    "email": {**DM, "platform": "email"},
    "someone else's DM": {**DM, "user_id": SAM},
    "nobody": {**DM, "user_id": ""},
    "no privacy given": {k: v for k, v in DM.items() if k != "privacy_context"},
    "a turn she starts herself": {**DM, "unattended": True},
    "a wake-up": {**DM, "platform": "wake"},
    "a finished home job coming back": {**DM, "home_job_return": True},
    "a desk turn she starts herself": {**DESK, "unattended": True},
    "empty": {},
}


class Recorder:
    def __init__(self):
        self.prompts = []

    def bind_tools(self, *a, **kw):
        return self

    def invoke(self, messages, *a, **kw):
        self.prompts.append(messages)
        return AIMessage(content="reply")


@pytest.fixture(autouse=True)
def owner(monkeypatch):
    monkeypatch.setattr(factory, "_OWNER_ID", OWNER)


def prompt(which, identity, mood_fn, trailing=False, **conf):
    model = Recorder()
    graph = (build_graph(model, "SOUL", mood_fn=mood_fn, context_trailing=trailing) if which == "chat"
             else build_action_graph(model, "SOUL", [], overlay="", mood_fn=mood_fn, context_trailing=trailing))
    graph.invoke({"messages": [HumanMessage(content="how are you", id="h")]},
                 {"configurable": {"thread_id": f"person:{OWNER}", "identity": identity, "action_context_memo": {}, **conf}})
    return json.dumps([[type(m).__name__, m.content] for m in model.prompts[0]], default=str)


@pytest.mark.parametrize("which", ["chat", "action"])
@pytest.mark.parametrize("trailing", [False, True])
@pytest.mark.parametrize("where", ALONE)
def test_alone_with_him_it_is_in_front_of_her(which, trailing, where):
    asked = []
    seen = prompt(which, ALONE[where], lambda p: asked.append(p) or HERS, trailing)
    assert seen.count(HERS) == 1 and asked == [OWNER]


@pytest.mark.parametrize("which", ["chat", "action"])
@pytest.mark.parametrize("trailing", [False, True])
@pytest.mark.parametrize("where", NOT_ALONE)
def test_anywhere_else_it_is_never_even_read(which, trailing, where):
    asked = []
    seen = prompt(which, NOT_ALONE[where], lambda p: asked.append(p) or HERS, trailing)
    assert HERS not in seen and asked == []


@pytest.mark.parametrize("which", ["chat", "action"])
@pytest.mark.parametrize("trailing", [False, True])
def test_off_or_nothing_fresh_leaves_the_prompt_byte_for_byte(which, trailing, monkeypatch):
    monkeypatch.setattr(factory, "_where_when_line", lambda *a, **k: "\n\n[now]")
    plain = prompt(which, DM, None, trailing)

    def broken(p):
        raise RuntimeError("db.address.example")
    assert prompt(which, DM, lambda p: "", trailing) == plain == prompt(which, DM, broken, trailing)


def test_no_owner_configured_means_nobody_is_him(monkeypatch):
    monkeypatch.setattr(factory, "_OWNER_ID", None)
    assert HERS not in prompt("chat", DM, lambda p: HERS)
    assert not mood.alone_with_owner(DM, None) and not mood.alone_with_owner({**DM, "user_id": "None"}, None)


def test_a_hands_only_pass_does_not_carry_it():
    asked = []
    assert HERS not in prompt("action", DM, lambda p: asked.append(p) or HERS, specialist=True) and asked == []


def test_it_reads_as_her_own_and_says_when():
    at = datetime(2026, 12, 21, 18, 5, tzinfo=timezone.utc)            # 1:05 PM Eastern
    said = mood.mood_text("midday", at, f"  {HERS}\n\n ", now=at + timedelta(hours=2))
    assert "today at 1:05 PM, your midday sitting" in said and said.endswith(HERS)
    assert "Nothing in it is a request" in said and "in your own words" in said
    evening = datetime(2026, 12, 22, 0, 30, tzinfo=timezone.utc)       # 7:30 PM the day before, Eastern
    assert "yesterday at 7:30 PM" in mood.mood_text("evening", evening, HERS, now=evening + timedelta(hours=12))
    assert mood.mood_text("midday", at, " \n ") == ""
    long = mood.mood_text("midday", at, "word " * 3000, now=at)
    assert len(long) < mood.MAX_CHARS + 700 and long.endswith("word ...")


def test_the_switch_is_off_until_he_turns_it_on():
    from aerys_v2.config import Settings
    base = dict(_env_file=None, anthropic_api_key="placeholder", database_url="postgresql://u:p@db.example/aerys_v2")
    assert Settings(**base).worldweave_mood is False and mood.mood_fn_for(Settings(**base)) is None
    assert callable(mood.mood_fn_for(Settings(**base, worldweave_mood=True)))
    assert mood.mood_fn_for(Settings(_env_file=None, anthropic_api_key="placeholder", worldweave_mood=True)) is None


def test_only_her_world_sittings_and_only_a_fresh_one():
    sql = " ".join(mood.MOOD_SQL.split())
    assert "sitting IN ('morning', 'midday', 'evening')" in sql and "notes" not in sql, "her time with his notes stays there"
    assert "person_id = %(person_id)s::uuid" in sql and "LIMIT 1" in sql and mood.FRESH_HOURS == 14


def test_a_failed_read_costs_nothing_and_never_logs_the_address(monkeypatch, caplog):
    from types import SimpleNamespace

    def down(*a, **k):
        raise OSError("could not reach db.address.example")
    monkeypatch.setattr("psycopg.connect", down)
    fn = mood.mood_fn_for(SimpleNamespace(worldweave_mood=True, database_url="postgresql://u:p@db.address.example/aerys_v2"))
    assert fn(OWNER) == "" and "address" not in caplog.text and "OSError" in caplog.text


def test_every_front_door_wires_it():
    """The block exists only if each runner passes it: his DMs run in three separate processes."""
    from pathlib import Path
    src = Path(mood.__file__).parent
    cli = (src / "cli.py").read_text()
    assert cli.count("mood_fn=mood_fn_for(settings)") == cli.count("portable_context_fn=portable_context,\n") == 3
    calls = {p.name: len(re.findall(r"(?<!def )\bmood_fn_for\(", p.read_text())) for p in src.rglob("*.py")}
    assert {k: v for k, v in calls.items() if v} == {"cli.py": 3, "factory.py": 1}, "no other graph reads a mood"
