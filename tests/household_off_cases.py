"""#344 off = byte-identical: every surface the household shelf touches, captured from 9a3e147 (live before it).

The golden file (tests/fixtures/household_off_golden.json) was written by running this file on a fresh copy of
9a3e147. With HOUSEHOLD_SHELF off (the default), every case here must still produce exactly those bytes:
- the voice door with the house room ON (who spoke, the place posture, the thread, the turn row);
- the memory block build_context makes, and every statement it runs;
- every statement triage_memory runs (insert, update, replace, append, a portable write, an explicit replace);
- the remember tool's name, description, arguments, the record it hands its writer, and its reply;
- the extractor's system prompt, schema and key pattern, and the live pass's LLM calls and writes;
- /aerys-forget, /aerys-correct and the portable tombstone, statement by statement;
- the place posture over a set of ledgers;
- both minds' calls into the memory seam (the exact arguments) for owner, member and guest identities;
- her search_memory: each identity's scope, the statements, the re-check and the formatted answer.

Regenerated on purpose once since (12/21, fix/extractor-errands): the only change is two inserted REJECT lines in the
extractor's system prompt (errands and action receipts) and one inserted paragraph in the remember tool's
description; every other byte is 9a3e147's.

And once more (12/24, the read-through): an undated fact gets no made-up date, so two extractor writes lose their
"(Jul 3)" and carry no event_date; and the remember tool's sentence about places names the household. Every other byte
is unchanged.

And 12/30 (#324, she agreed): the extractor's aerys.told line no longer keeps what is only so that day. One line, nothing else.
The same day the profile's query got a last sort key (its lines came in a random order): that line, nothing else.

Regenerate only on purpose:  PYTHONPATH=src:tests python -m household_off_cases > tests/fixtures/household_off_golden.json
Placeholder ids, names and text only.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

OWNER = "11111111-1111-1111-1111-111111111111"
MEMBER = "22222222-2222-2222-2222-222222222222"
MAP = "office=media_player.office,kitchen=media_player.kitchen"
T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)


def _plain(value):
    return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str))


class Cursor:
    def __init__(self, rows):
        self.rows = list(rows)

    def fetchall(self):
        return list(self.rows)

    def fetchone(self):
        return self.rows[0] if self.rows else None


class Conn:
    """Routes by SQL substring (first match wins) and records every statement with its parameters."""

    def __init__(self, routes=()):
        self.routes = list(routes)
        self.log = []

    def execute(self, sql, params=None):
        self.log.append([sql, _plain(params)])
        for needle, rows in self.routes:
            if needle in sql:
                return Cursor(rows)
        return Cursor([])

    def commit(self):
        self.log.append(["COMMIT", None])

    def rollback(self):
        self.log.append(["ROLLBACK", None])


def _memory_row(i, content, *, key=None, person=OWNER, level="private", category=None, platform="discord"):
    return (f"m-{i}", person, content, platform, level, T0, 0.9 - i / 100, key, None, category)


class _FixedClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW if tz is not None else NOW.replace(tzinfo=None)


def context_outputs() -> dict:
    from unittest import mock

    with mock.patch("aerys_v2.services.memory.datetime", _FixedClock):
        return _context_outputs()


def _context_outputs() -> dict:
    from aerys_v2.services.context import build_context

    rows = [_memory_row(1, "pet.cat.names: The cats are Alpha and Beta", key="pet.cat.names"),
            _memory_row(2, "basic.location: Lives in Exampleville", key="basic.location", level="public"),
            _memory_row(3, "aerys.told.x: Aerys told him the shift is 8-4", key="aerys.told.x")]
    out = {}
    for privacy in ("private", "public"):
        for person in (OWNER, MEMBER, "voice-guest"):
            conn = Conn([("combined_score", rows)])
            block = build_context(person, "what are the cats called", conn, embed=lambda t: [0.1, 0.2, 0.3],
                                  privacy_context=privacy)
            out[f"{privacy}:{person}"] = {"block": block, "log": conn.log}
    return out


def _triage(**kw):
    from aerys_v2.workers.extraction import triage_memory

    base = dict(person_id=OWNER, key_label="basic.pets", value_text="Has two cats",
                content="basic.pets: Has two cats", context=None, event_date=None, embedding="[0.1,0.2]",
                source_platform="discord", privacy_level="private", created_at="2026-12-01 12:00:00+00")
    base.update(kw.pop("over", {}))
    conn = Conn(kw.pop("routes", ()))
    outcome: dict = {}
    action = triage_memory(conn, outcome=outcome, **base, **kw)
    return {"action": action, "outcome": outcome, "log": conn.log}


def triage_outputs() -> dict:
    new_id = [("new-id",)]
    return {
        "insert": _triage(routes=[("RETURNING id", new_id)]),
        "update": _triage(routes=[("LIMIT 1", [("old-id", "basic.pets: Has two cats")]),
                                  ("RETURNING id", new_id)]),
        "replace": _triage(routes=[("LIMIT 1", [("old-id", "basic.pets: Has a dog")]), ("RETURNING id", new_id)]),
        "append": _triage(over={"key_label": "event.vet", "value_text": "Took the cat to the vet",
                                "content": "event.vet: Took the cat to the vet"},
                          routes=[("RETURNING id", new_id)]),
        "portable": _triage(category=["trust:owner", "source:portable"], channel="portable:stick",
                            routes=[("RETURNING id", new_id)]),
        "explicit_replace": _triage(replace_id="old-id", routes=[("RETURNING id, key_label", [("old-id", "basic.pets")]),
                                                                 ("RETURNING id", new_id)]),
        "pet_prefix": _triage(over={"key_label": "pet.cat.names", "value_text": "The cats are Alpha and Beta",
                                    "content": "pet.cat.names: The cats are Alpha and Beta"},
                              routes=[("RETURNING id", new_id)]),
    }


def remember_outputs() -> dict:
    from aerys_v2.tools.remember import CURRENT_TURN_TEXT, build_remember_tool

    records = []

    def writer(record):
        records.append(dict(record))
        return "insert"

    tool = build_remember_tool(writer, key_labeler=lambda fact: "basic.pets", owner_person_id=OWNER)
    out = {"name": tool.name, "description": tool.description, "args": _plain(tool.args),
           "schema": _plain(tool.tool_call_schema.model_json_schema())}
    replies = {}
    identities = {
        "owner_dm": {"user_id": OWNER, "privacy_context": "private", "platform": "discord", "channel_kind": "dm",
                     "display_name": "Chris", "channel_id": "dm-1"},
        "member_voice": {"user_id": MEMBER, "privacy_context": "private", "voice": True, "device_id": "kitchen",
                         "display_name": "Sam (Voice)", "speaker": {"id": "sam", "confidence": 0.8}},
        "guild": {"user_id": OWNER, "privacy_context": "public", "platform": "discord", "channel_kind": "guild",
                  "channel_id": "g-1", "display_name": "Chris"},
    }
    for name, identity in identities.items():
        token = CURRENT_TURN_TEXT.set("remember that we have two cats")
        try:
            replies[name] = tool.invoke({"fact": "We have two cats"},
                                        config={"configurable": {"identity": identity, "thread_id": f"t-{name}"}})
        finally:
            CURRENT_TURN_TEXT.reset(token)
    out["replies"] = replies
    out["records"] = _plain(records)
    return out


def extraction_outputs() -> dict:
    from test_extraction import FakeConn, FakeLlm, lease_conn, row

    from aerys_v2.workers import extraction as ex

    obs = json.dumps([
        {"key_label": "pet.cat.names", "value_text": "The cats are Alpha and Beta", "context": None,
         "event_date": None, "privacy_level": "public", "asserted_by": "self", "confidence": 0.9,
         "source_text": "the cats are Alpha and Beta"},
        {"key_label": "basic.location", "value_text": "Lives in Exampleville", "context": None,
         "event_date": None, "privacy_level": "public", "asserted_by": "self", "confidence": 0.9,
         "source_text": "I live in Exampleville"},
    ])
    prod = FakeConn([("FROM n8n_chat_histories",
                      [row(OWNER, "the cats are Alpha and Beta and I live in Exampleville")])])
    staging = lease_conn(holder="brain")
    prod_write = FakeConn([("RETURNING id", [("new-id",)])])
    llm = FakeLlm([obs])
    summary = ex.run_live_extraction(prod, staging, prod_write, llm, lambda t: [0.1, 0.2, 0.3],
                                     owner_person_id=OWNER)
    return {"prompt": ex.EXTRACTION_SYSTEM_PROMPT, "schema": ex._RESPONSE_FORMAT,
            "key_pattern": ex.KEY_LABEL_PATTERN, "llm_calls": _plain(llm.calls),
            "writes": _plain(prod_write.calls), "summary": _plain(summary)}


def commands_outputs() -> dict:
    from aerys_v2.transports import discord_commands as cmds
    from aerys_v2.workers.extraction import soft_delete_memory

    out = {}
    for who in (OWNER, MEMBER):
        conn = Conn([("ILIKE", [("m-1", "pet.cat.names: The cats are Alpha and Beta", "pet.cat.names", None,
                                 "private", T0)])])
        out[f"forget:{who}"] = {"reply": cmds.forget(conn, who, "cats"), "log": conn.log}
        conn = Conn()
        out[f"forget_none:{who}"] = {"reply": cmds.forget(conn, who, "dogs"), "log": conn.log}
        conn = Conn([("ILIKE", [("m-1", "pet.cat.names: The cats are Alpha and Beta", "pet.cat.names", None,
                                 "private", T0)])])
        out[f"correct:{who}"] = {"reply": cmds.correct(conn, who, "cats", "The cats are Alpha, Beta and Gamma",
                                                       lambda t: [0.1, 0.2], owner=who == OWNER),
                                 "log": conn.log}
    conn = Conn()
    out["tombstone"] = {"action": soft_delete_memory(conn, person_id=OWNER, key_label="pet.cat.names"),
                        "log": conn.log}
    return out


def posture_outputs() -> dict:
    from aerys_v2.house_room import HIS, MEMBER as MEMBER_KIND, NEUTRAL, OTHER, PlaceLedger, place_posture

    ledgers = {
        "him_alone": [(100.0, HIS, OWNER)],
        "member_alone": [(100.0, MEMBER_KIND, MEMBER)],
        "both": [(100.0, HIS, OWNER), (110.0, MEMBER_KIND, MEMBER)],
        "both_and_neutral": [(100.0, HIS, OWNER), (105.0, NEUTRAL, f"unplaced:{OWNER}"), (110.0, MEMBER_KIND, MEMBER)],
        "both_and_stranger": [(100.0, HIS, OWNER), (110.0, MEMBER_KIND, MEMBER), (115.0, OTHER, "unplaced:x")],
        "boot": [(0.0, OTHER, "boot"), (100.0, HIS, OWNER)],
        "old_stranger": [(-900.0, OTHER, "unplaced:x"), (100.0, HIS, OWNER), (110.0, MEMBER_KIND, MEMBER)],
    }
    out = {}
    for name, events in ledgers.items():
        for person in (OWNER, MEMBER, "voice-guest"):
            out[f"{name}:{person}"] = place_posture(events, 120.0, 600.0, person)
    clock = {"t": 0.0}
    ledger = PlaceLedger(clock=lambda: clock["t"], devices=["office"], window_s=600.0)
    clock["t"] = 1000.0
    ledger.note("office", HIS, OWNER)
    ledger.note("office", MEMBER_KIND, MEMBER)
    out["ledger:both"] = [ledger.posture("office", 600.0, OWNER), ledger.posture("office", 600.0, MEMBER)]
    return out


def graph_outputs() -> dict:
    """Both minds' exact calls into the memory seam (positional and keyword arguments), per identity."""
    from unittest import mock

    from langchain_core.messages import AIMessage, HumanMessage

    from aerys_v2.factory import build_action_graph, build_graph, set_owner_id

    class Recorder:
        def invoke(self, messages):
            return AIMessage(content="reply")

    set_owner_id(OWNER)
    clock = mock.patch("aerys_v2.factory._where_when_line", lambda *_: "\nCLOCK_SENTINEL")
    clock.start()
    identities = {
        "owner_dm": {"user_id": OWNER, "privacy_context": "private", "platform": "discord", "channel_kind": "dm",
                     "display_name": "Chris"},
        "member_voice": {"user_id": MEMBER, "privacy_context": "private", "voice": True, "device_id": "kitchen",
                         "display_name": "Sam (Voice)", "speaker": {"id": "sam", "confidence": 0.8}},
        "member_household_place": {"user_id": MEMBER, "privacy_context": "public", "voice": True,
                                   "device_id": "kitchen", "display_name": "Sam (Voice)", "house_place": "shared",
                                   "speaker": {"id": "sam", "confidence": 0.8}},
        "guest_voice": {"user_id": "voice-guest", "privacy_context": "private", "voice": True,
                        "device_id": "kitchen", "display_name": "Guest (Voice)",
                        "speaker": {"id": "unknown", "confidence": 0.1, "demoted": True}},
    }
    out = {}
    try:
        for kind in ("action", "chat"):
            for name, identity in identities.items():
                calls = []

                def context_fn(*args, **kwargs):
                    calls.append([list(args), kwargs])
                    return ""

                if kind == "action":
                    graph = build_action_graph(Recorder(), "SOUL", [], overlay="OVERLAY", context_fn=context_fn)
                else:
                    graph = build_graph(Recorder(), "SOUL", context_fn=context_fn)
                config = {"configurable": {"thread_id": f"golden-{kind}-{name}", "identity": identity}}
                graph.invoke({"messages": [HumanMessage(content="what are the cats called", id="h1")]}, config)
                out[f"{kind}:{name}"] = _plain(calls)
    finally:
        clock.stop()
        set_owner_id(None)
    return out


def search_outputs() -> dict:
    """Her search_memory: the scope each identity gets, the statements search_memories runs, the Python re-check and
    the formatted answer."""
    from aerys_v2.services.memory import search_memories
    from aerys_v2.services.recall_search import format_memories, memory_allowed, memory_people, scope_for

    identities = {
        "owner_dm": ({"user_id": OWNER, "privacy_context": "private", "platform": "discord", "channel_kind": "dm",
                      "display_name": "Chris"}, "person:x"),
        "member_voice": ({"user_id": MEMBER, "privacy_context": "private", "voice": True, "device_id": "kitchen",
                          "display_name": "Sam (Voice)", "speaker": {"id": "sam", "confidence": 0.8}}, "voice:beta"),
        "member_household_place": ({"user_id": MEMBER, "privacy_context": "public", "voice": True,
                                    "device_id": "kitchen", "display_name": "Sam (Voice)", "house_place": "shared",
                                    "house_household": True, "speaker": {"id": "sam", "confidence": 0.8}},
                                   "voice:beta"),
        "guild": ({"user_id": OWNER, "privacy_context": "public", "platform": "discord", "channel_kind": "guild",
                   "channel_id": "g-1", "channel_name": "general", "display_name": "Chris"}, "guild:g-1"),
    }
    rows = [("m-1", OWNER, "pet.cat.names: The cats are Alpha and Beta -- came up at dinner (Dec 1)",
             "pet.cat.names", "discord", "private", T0, 0.9, "Chris", None, None),
            ("m-2", MEMBER, "home.thermostat: The heat runs at 68", "home.thermostat", "voice", "private", T0, 0.8,
             "Sam", None, None),
            ("m-3", MEMBER, "basic.location: Lives in Exampleville", "basic.location", "voice", "public", T0, 0.7,
             "Sam", None, None)]
    out = {}
    for name, (identity, thread) in identities.items():
        scope = scope_for(identity, thread)
        tool_scope = scope_for(identity, thread, **({"household_ok": True} if _has_household_ok() else {}))
        people = memory_people(scope, [MEMBER])
        conn = Conn([("FROM memories m", rows)])
        found = search_memories(conn, people, scope.levels, "cats", caller=scope.person_id,
                                query_embedding=[0.1, 0.2])
        kept = [r for r in found if memory_allowed(r, scope, people)]
        out[name] = {"scope": [scope.person_id, scope.own, list(scope.levels), scope.room_id, scope.unsure],
                     "tool_scope_same": [tool_scope.person_id, tool_scope.own, list(tool_scope.levels),
                                         tool_scope.room_id, tool_scope.unsure] ==
                                        [scope.person_id, scope.own, list(scope.levels), scope.room_id, scope.unsure],
                     "people": people, "log": conn.log, "kept": [r["id"] for r in kept],
                     "text": format_memories(kept, "cats", scope)}
    return out


def _has_household_ok() -> bool:
    import inspect

    from aerys_v2.services.recall_search import scope_for

    return "household_ok" in inspect.signature(scope_for).parameters


def door_outputs() -> list:
    import house_room_off_cases as cases

    return cases.door_outputs(voice_house_room=True, ha_satellite_map=MAP)


def golden() -> dict:
    return {"context": context_outputs(), "triage": triage_outputs(), "remember": remember_outputs(),
            "extraction": extraction_outputs(), "commands": commands_outputs(), "posture": posture_outputs(),
            "graphs": graph_outputs(), "door": door_outputs(), "search": search_outputs()}


if __name__ == "__main__":
    json.dump(_plain(golden()), sys.stdout, indent=1, sort_keys=True, ensure_ascii=False)
    sys.stdout.write("\n")
