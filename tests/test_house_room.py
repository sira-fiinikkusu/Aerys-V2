"""#343 (Chris 12/21): voice as a room. The house is one room, each satellite a place in it. Behind VOICE_HOUSE_ROOM.

Off: byte-identical to eec14ec (the door's verdicts, the threads, the turn rows and both minds' prompts). On:
- a line goes to his thread only when voice ID placed it as him; his walk from the office to the kitchen keeps one
  thread and the office lines in view;
- a guest's line, or a clip his by default only, never lands in his thread as his words;
- privacy is per place: the kitchen can be shared while the office stays private at the same moment;
- in a shared place her private memories and his private history stay out (the guild fence);
- her ambient quiet choices are room lines she heard and did not answer; voices nobody placed say "unknown voice".
Placeholder ids, names and text only.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

import house_room_off_cases as cases
from aerys_v2.factory import build_action_graph, set_owner_id
from aerys_v2.house_room import (HOUSE_PLACE_KEY, HOUSE_ROOM_TURNS_SQL, HOUSE_UNPLACED_KEY, PRIVATE_PLACE,
                                 QUIET_LINE, SHARED_PLACE, UNKNOWN_VOICE, HIS, OTHER, format_house_room,
                                 house_room_block, place_posture, speaker_label)
from aerys_v2.state import VOICE_OWNER_ASSUMED_KEY
from aerys_v2.transports.http_api import build_app
from aerys_v2.turns import build_turn_row

OWNER, SAM = cases.OWNER, cases.SAM
HIM, SAM_SURE, STRAY = cases.HIM, cases.SAM_SURE, cases.STRAY
MAP = "office=media_player.office,kitchen=media_player.kitchen"
GOLDEN = Path(__file__).parent / "fixtures" / "house_room_off_golden.json"
NAMES = {OWNER: "Chris", SAM: "Sam"}


@pytest.fixture(autouse=True)
def _owner():
    set_owner_id(OWNER)
    yield
    set_owner_id(None)


# ── off = byte-identical ────────────────────────────────────────────────────


def _roundtrip(value):
    return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str))


def test_off_is_byte_identical_to_eec14ec():
    """The door's verdict and thread for every kind of clip, the turn row, and both minds' prompts around a real
    voice_room_block, in both layouts: the exact bytes eec14ec produced (fixture written there)."""
    assert _roundtrip(cases.golden()) == json.loads(GOLDEN.read_text())


def test_on_but_outside_the_satellite_map_is_unchanged():
    """With the setting on, a device that is not a mapped satellite (no map at all here) is not in the house: the
    door behaves exactly as with it off."""
    golden = json.loads(GOLDEN.read_text())
    assert _roundtrip(cases.door_outputs(voice_house_room=True)) == golden["door_guest"]
    assert _roundtrip(cases.door_outputs(voice_house_room=True, voice_unknown_speaker="owner")) == golden["door_owner_mode"]


# ── the house, on ───────────────────────────────────────────────────────────


class Gate(cases.PassGate):
    """Lets a judged line in unless its words say 'not for you' (a sentence she was never meant to hear)."""

    def judge(self, device_id, heard, *, strict=False):
        from aerys_v2.ambient import Verdict

        return Verdict("not for you" not in heard, "test", 0.9)


class House:
    """The real /ask door with the house room on, plus an in-memory v2_turns that the house reader filters the way
    HOUSE_ROOM_TURNS_SQL does (the SQL text itself is pinned below)."""

    def __init__(self, **kw):
        self.now = {"t": 1000.0}
        self.seen: list = []
        self.rows: list = []
        self.reply = "ok"
        settings = cases._settings(voice_house_room=True, ha_satellite_map=MAP, **kw)
        self.settings = settings

        def ask(text, identity, thread_id):
            self.seen.append((dict(identity), thread_id))
            quiet = identity.get("ambient") and self.reply == ""
            row = build_turn_row(thread_id=thread_id, identity=identity, input_text="" if quiet else text,
                                 latency_ms=None, emitted_reply=self.reply,
                                 extra_degraded=["ambient_quiet"] if quiet else None)
            self.rows.append({**row, "created_at": self.now["t"]})
            return self.reply

        self.client = TestClient(build_app(ask, "sekrit", owner_person_id=OWNER, settings=settings,
                                           guest_clock=lambda: self.now["t"], ambient_gate=Gate(),
                                           heard_cue_fn=lambda *_: None))

    def say(self, speaker, device, text="hello there", after=5, **extra):
        self.now["t"] += after
        body = {"text": text, "thread_id": "voice:beta", "voice": True, "display_name": "Chris (Voice)",
                "device_id": device, **extra}
        if speaker is not None:
            body["speaker"] = speaker
        before = len(self.seen)
        self.client.post("/ask", json=body, headers={"Authorization": "Bearer sekrit"})
        return self.seen[-1] if len(self.seen) > before else None

    def house_fn(self):
        """(device, whole_house) -> lines, filtered as HOUSE_ROOM_TURNS_SQL filters."""
        s = self.settings

        def read(device, whole):
            minutes = s.voice_house_room_minutes if whole else s.voice_house_shared_minutes
            devices = {"office", "kitchen"} if whole else {device}
            keep = []
            for r in self.rows:
                marks = json.loads(r["degraded"])
                if (r["channel"] == "voice" and r["channel_id"] in devices
                        and self.now["t"] - r["created_at"] < minutes * 60
                        and "dropped_unaddressed" not in marks
                        and (r["input_text"] or "ambient_quiet" in marks)
                        and (whole or "house_shared" in marks)):
                    keep.append((r["channel_id"], r["display_name"], r["person_id"], r["platform_identity"],
                                 r["input_text"], r["emitted_reply"], r["degraded"], r["created_at"]))
            keep = sorted(keep, key=lambda t: t[-1], reverse=True)[: s.voice_house_room_turns]
            return format_house_room(keep, lambda d: d, NAMES)

        read.house_room = True
        return read


class Recorder:
    def __init__(self):
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return AIMessage(content="reply")


def prompt_for(identity, house_fn, prior=(), trailing=True) -> str:
    """The action mind's prompt (every voice turn runs it) for this identity, flattened to text."""
    model = Recorder()
    graph = build_action_graph(
        model, "SOUL", [], overlay="OVERLAY", context_trailing=trailing, voice_room_fn=house_fn,
        context_fn=lambda pid, q, priv="public": ("PRIVATE_MEMORY_SENTINEL; " if priv == "private" else "")
        + "PUBLIC_MEMORY_SENTINEL")
    # The per-invoke memo live voice turns carry: the house reader reaches the block through its memo wrapper.
    config = {"configurable": {"thread_id": "t-prompt", "identity": identity, "action_context_memo": {}}}
    # The voice action seed is gated for the room the way service._action_history_seed gates it (gate_for_room).
    from aerys_v2.services.content_privacy import gate_for_room

    seed = gate_for_room([*prior, HumanMessage(content="what now?", id="h-now")], identity)
    graph.invoke({"messages": seed}, config)
    return "\n".join(str(m.content) for m in model.prompts[-1])


def test_continuity_office_to_kitchen_keeps_his_thread_and_the_office_lines():
    """"what happens if i start a conversation in the office and continue through the house?": his verified voice
    writes to his one thread wherever he is, and the kitchen turn reads what was said in the office."""
    h = House()
    first = h.say(HIM, "office", "lets plan the trip")
    h.say(HIM, "office", "the coast road or the highway")
    kitchen = h.say(HIM, "kitchen", "ok so which one", after=60)
    threads = {thread for _, thread in h.seen}
    assert threads == {f"person:{OWNER}"}
    assert all(identity[HOUSE_PLACE_KEY] == PRIVATE_PLACE for identity, _ in h.seen)
    assert first[0]["privacy_context"] == "private" and HOUSE_UNPLACED_KEY not in first[0]
    text = prompt_for(kitchen[0], h.house_fn())
    assert "[office] Chris: lets plan the trip" in text
    assert "[office] Chris: the coast road or the highway" in text
    assert "[office] Aerys: ok" in text
    assert "PRIVATE_MEMORY_SENTINEL" in text, "his private place keeps his private memory, as before"


def test_a_guest_line_in_the_kitchen_never_reaches_his_thread():
    """A clip voice ID could not place, moments after him on the same satellite (D43 made it his by default: on
    eec14ec it was written into his thread as his words), and a stranger's clip: neither is in his thread, and the
    house room labels both 'unknown voice'."""
    h = House()
    h.say(HIM, "kitchen", "set a timer")
    carried = h.say(STRAY, "kitchen", "can I have some", after=20)
    stranger = h.say(STRAY, "kitchen", "where are the cups", after=90)
    assert carried[1] != f"person:{OWNER}" and carried[1].startswith("person:voice-unplaced:kitchen")
    assert carried[0][VOICE_OWNER_ASSUMED_KEY] is True, "D43 still decides the tools, as before"
    assert stranger[1].startswith("person:voice-guest:kitchen")
    later = h.say(HIM, "kitchen", "what did they ask", after=5)
    assert later[1] == f"person:{OWNER}"
    lines = h.house_fn()("kitchen", True)
    assert "[kitchen] unknown voice: can I have some" in lines
    assert "[kitchen] unknown voice: where are the cups" in lines
    assert "Chris: can I have some" not in lines and "Chris: where are the cups" not in lines
    unplaced_rows = [r for r in h.rows if r["input_text"] in ("can I have some", "where are the cups")]
    assert all(r["thread_id"] != f"person:{OWNER}" for r in unplaced_rows)
    assert all("voice_unplaced" in json.loads(r["degraded"]) for r in unplaced_rows)


def test_the_kitchen_is_shared_while_the_office_stays_private_at_the_same_moment():
    """Someone else heard near the kitchen (a sentence the room gate skipped: never answered, never recorded, but
    heard there) makes the kitchen shared; the office, where only he spoke, stays private."""
    h = House()
    h.say(HIM, "office", "morning")
    assert h.say(STRAY, "kitchen", "not for you, just talking", ambient=True) is None, "skipped, never a turn"
    kitchen = h.say(HIM, "kitchen", "whats on today", after=1)
    office = h.say(HIM, "office", "and the weather", after=1)
    assert kitchen[0][HOUSE_PLACE_KEY] == SHARED_PLACE and kitchen[0]["privacy_context"] == "public"
    assert office[0][HOUSE_PLACE_KEY] == PRIVATE_PLACE and office[0]["privacy_context"] == "private"
    assert kitchen[1] == office[1] == f"person:{OWNER}", "his verified voice keeps his thread in either place"
    later = h.say(HIM, "kitchen", "anything else", after=11 * 60)
    assert later[0][HOUSE_PLACE_KEY] == PRIVATE_PLACE, "past the window, only his voice was heard there"


def test_a_household_member_named_is_shared_and_never_his():
    h = House()
    sam = h.say(SAM_SURE, "kitchen", "is there coffee")
    assert sam[1] == f"person:{SAM}" and sam[0][HOUSE_PLACE_KEY] == SHARED_PLACE
    assert HOUSE_UNPLACED_KEY not in sam[0]
    assert "[kitchen] Sam: is there coffee" in h.house_fn()("kitchen", False)


def test_private_memories_and_his_private_history_are_fenced_in_a_shared_place():
    """The guild fence, on voice: in a shared place she gets no private memory, no private-tagged line from his
    thread, and only THIS place's lines (never '[office] Chris: ...' read out in the kitchen)."""
    from aerys_v2.service import _human_turn

    h = House()
    h.say(HIM, "office", "my test results came back")
    h.say(SAM_SURE, "kitchen", "is there coffee", after=60)
    shared = h.say(HIM, "kitchen", "morning", after=5)
    private = h.say(HIM, "office", "back at the desk", after=5)
    prior = [_human_turn("my private worry", "private", "p1"), AIMessage(content="noted", id="p2")]
    assert shared[0][HOUSE_PLACE_KEY] == SHARED_PLACE and private[0][HOUSE_PLACE_KEY] == PRIVATE_PLACE
    for trailing in (True, False):
        text = prompt_for(shared[0], h.house_fn(), prior, trailing)
        assert "PRIVATE_MEMORY_SENTINEL" not in text and "PUBLIC_MEMORY_SENTINEL" in text
        assert "my private worry" not in text
        assert "my test results came back" not in text, "the office's lines stay out of the shared kitchen"
        assert "[kitchen] Sam: is there coffee" in text
        mine = prompt_for(private[0], h.house_fn(), prior, trailing)
        assert "PRIVATE_MEMORY_SENTINEL" in mine and "my private worry" in mine
        assert "[office] Chris: my test results came back" in mine and "[kitchen] Sam: is there coffee" in mine


def test_his_private_exchange_never_reaches_the_room_once_someone_else_walks_in():
    """Alone in the kitchen he asks something private and she answers from his private memory; then another voice is
    heard there. Neither line is read back into the now-shared kitchen, for him or for the other person."""
    h = House()
    h.reply = "your appointment is on the ninth"
    h.say(HIM, "kitchen", "when is my appointment")
    h.reply = "ok"
    sam = h.say(SAM_SURE, "kitchen", "is there coffee", after=30)
    him = h.say(HIM, "kitchen", "and the weather", after=5)
    assert sam[0][HOUSE_PLACE_KEY] == him[0][HOUSE_PLACE_KEY] == SHARED_PLACE
    for identity in (sam[0], him[0]):
        text = prompt_for(identity, h.house_fn())
        assert "when is my appointment" not in text and "ninth" not in text
        assert "[kitchen] Sam: is there coffee" in text, "what was said with others there is the room"
    assert "[kitchen] Chris: when is my appointment" in h.house_fn()("kitchen", True), "his own whole-house view"


def test_the_real_voice_seed_drops_his_private_history_in_a_shared_place():
    """Not a simulation of the gate: service._action_history_seed, banter and specialist (ACTION_CONTEXT=full)."""
    from aerys_v2.service import _action_history_seed, _human_turn

    class Graph:
        history_window_messages, action_context = 200, "full"
        action_context_messages = voice_action_context_messages = 12

        def get_state(self, config):
            return type("S", (), {"values": {"messages": [_human_turn("my private worry", "private", "p1"),
                                                          AIMessage(content="noted", id="p2")]}})()

    shared = {"voice": True, "user_id": OWNER, "privacy_context": "public", HOUSE_PLACE_KEY: SHARED_PLACE}
    private = {**shared, "privacy_context": "private", HOUSE_PLACE_KEY: PRIVATE_PLACE}
    for specialist in (False, True):
        seen = _action_history_seed(Graph(), {"identity": shared, "thread_id": "t"}, "now", specialist=specialist,
                                    voice=True)
        assert "my private worry" not in " ".join(str(m.content) for m in seen)
        mine = _action_history_seed(Graph(), {"identity": private, "thread_id": "t"}, "now", specialist=specialist,
                                    voice=True)
        assert "my private worry" in " ".join(str(m.content) for m in mine)


def test_his_words_in_a_shared_place_stay_private_tagged():
    """Shared is a posture for her answer, not a publication: his kitchen line is still house voice, tagged private
    at ingest (never public-by-origin, which would let it surface in a Discord channel)."""
    from aerys_v2.service import _origin_privacy

    assert _origin_privacy({"voice": True, "privacy_context": "public", HOUSE_PLACE_KEY: SHARED_PLACE}) == "private"
    assert _origin_privacy({"privacy_context": "public"}) == "public", "a guild line is unchanged"


def test_her_quiet_choices_show_as_heard_not_answered():
    """A sentence let in with no wake word that she judged wasn't for her: the row keeps no words (12/18), and the
    house room shows it as a line she heard and didn't answer."""
    h = House()
    h.say(HIM, "office", "morning")
    h.reply = ""
    h.say(SAM_SURE, "office", "did you feed them", ambient=True)
    h.reply = "ok"
    lines = h.house_fn()("office", True)
    assert f"[office] Sam: {QUIET_LINE}" in lines
    assert "did you feed them" not in lines, "nothing kept that isn't for her"
    him = h.say(HIM, "office", "what was that")
    assert f"[office] Sam: {QUIET_LINE}" in prompt_for(him[0], h.house_fn()), "in front of her on the next turn"


def test_voices_nobody_placed_are_labelled_unknown_voice():
    rows = [
        ("office", "Chris (Voice)", OWNER, None, "a", "", "[]", 1),
        ("office", "Chris (Voice)", OWNER, None, "b", "", '["voice_owner_assumed"]', 2),
        ("kitchen", "Guest (Voice)", None, "voice-guest", "c", "", "[]", 3),
        ("kitchen", "Household (Voice)", None, "voice-household", "d", "", "[]", 4),
        ("kitchen", "Sam (Voice)", SAM, None, "e", "", '["voice_unplaced"]', 5),
        ("kitchen", "Sam (Voice)", SAM, None, "f", "", "[]", 6),
    ]
    out = format_house_room(list(reversed(rows)), lambda d: d, NAMES).splitlines()
    assert out == ["[office] Chris: a", f"[office] {UNKNOWN_VOICE}: b", f"[kitchen] {UNKNOWN_VOICE}: c",
                   f"[kitchen] {UNKNOWN_VOICE}: d", f"[kitchen] {UNKNOWN_VOICE}: e", "[kitchen] Sam: f"]
    assert speaker_label(SAM, "", [], {}) == UNKNOWN_VOICE, "a person with no configured or captured name"


def test_place_posture():
    assert place_posture([], 100, 60) == SHARED_PLACE, "nobody verified him"
    assert place_posture([(90, HIS), (95, HIS)], 100, 60) == PRIVATE_PLACE
    assert place_posture([(90, HIS), (95, OTHER)], 100, 60) == SHARED_PLACE
    assert place_posture([(10, OTHER), (95, HIS)], 100, 60) == PRIVATE_PLACE, "the other voice was long ago"


def test_the_block_gate():
    calls = []

    def fn(device, whole):
        calls.append((device, whole))
        return "[office] Chris: hi"

    fn.house_room = True
    his = {"voice": True, "user_id": OWNER, "device_id": "office", "privacy_context": "private",
           HOUSE_PLACE_KEY: PRIVATE_PLACE}
    assert "around the house" in house_room_block(his, fn, OWNER) and calls[-1] == ("office", True)
    guest = {"voice": True, "user_id": "voice-guest", "device_id": "office", "privacy_context": "public",
             HOUSE_PLACE_KEY: SHARED_PLACE, HOUSE_UNPLACED_KEY: True}
    assert "in this room" in house_room_block(guest, fn, OWNER) and calls[-1] == ("office", False)
    assert house_room_block({**his, VOICE_OWNER_ASSUMED_KEY: True}, fn, OWNER) and calls[-1][1] is False
    assert house_room_block({**his, "voice": False}, fn, OWNER) == ""
    assert house_room_block(his, lambda d, w: "x", OWNER) == "", "only the house reader"
    assert house_room_block(his, None, OWNER) == ""


def test_the_house_read_is_every_mapped_satellite_and_keeps_quiet_rows():
    assert "channel = 'voice'" in HOUSE_ROOM_TURNS_SQL and "channel_id = ANY(%(devices)s)" in HOUSE_ROOM_TURNS_SQL
    assert "thread_id" not in HOUSE_ROOM_TURNS_SQL, "a room, not anyone's thread"
    assert "dropped_unaddressed" in HOUSE_ROOM_TURNS_SQL and '["ambient_quiet"]' in HOUSE_ROOM_TURNS_SQL
    assert "%(whole_house)s OR" in HOUSE_ROOM_TURNS_SQL and '["house_shared"]' in HOUSE_ROOM_TURNS_SQL


def test_the_reader_is_wired_only_when_on():
    from aerys_v2.config import Settings
    from aerys_v2.factory import voice_room_fn_for

    base = dict(_env_file=None, anthropic_api_key="x", database_url="postgresql://x/y", ha_satellite_map=MAP)
    off = voice_room_fn_for(Settings(**base))
    on = voice_room_fn_for(Settings(**base, voice_house_room=True))
    assert not getattr(off, "house_room", False)
    assert getattr(on, "house_room", False) and on.legacy is not None
