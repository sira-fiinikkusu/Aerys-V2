"""#344 (Chris 12/21 12:19): the household shelf, behind HOUSEHOLD_SHELF (default off).

Off: byte-identical to 9a3e147 (tests/household_off_cases.py; the golden was written there). On:
- the gate opens only for a verified roster member on a private turn or in a household-only room;
- a household-only room is a third place posture: every voice heard there lately a verified member, two or more;
- other members' household rows come under their own heading, each marked with who told her (name from config);
- privacy: a key deny-list and a content veto at write AND at read; the model's private call keeps a fact personal;
- the extractor files new pet./home. facts on the shelf, after the checks; a restatement only tightens;
- her remember tool may put a fact on the shelf, on an open turn, with the same checks;
- only Chris may make her forget a household row (any author's); others get a polite no;
- the backfill takes only approved ids, refuses anything else, and logs ids only;
- migration 043 is idempotent (pinned: no Postgres in this suite, and never the NAS).
Placeholder ids, names and text only.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pytest

import household_off_cases as cases
from aerys_v2.config import Settings
from aerys_v2.factory import set_owner_id
from aerys_v2.services import household as hh
from aerys_v2.services.household import (FORGET_REFUSAL, HOUSEHOLD_HEAD, HOUSEHOLD_SCOPE, PERSON_SCOPE, Household,
                                         clamp_scope, closed_because, format_household, household_allowed,
                                         household_shelf, key_denied)

OWNER, MEMBER = cases.OWNER, cases.MEMBER
STRANGER = "33333333-3333-3333-3333-333333333333"
ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).parent / "fixtures" / "household_off_golden.json"
HOUSE = Household(enabled=True, owner_id=OWNER, roster=(OWNER, MEMBER), names=((OWNER, "Chris"), (MEMBER, "Sam")))
T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    hh._CURRENT = Household()
    hh._PROBED.clear()
    # the boot probe (migration 043 present?) has its own tests below; everywhere else the schema is there
    monkeypatch.setattr(hh, "schema_ready", lambda settings: True)
    set_owner_id(OWNER)
    yield
    hh._CURRENT = Household()
    hh._PROBED.clear()
    set_owner_id(None)


def _on():
    hh._CURRENT = HOUSE


# ── off = byte-identical ────────────────────────────────────────────────────


def test_off_is_byte_identical_to_9a3e147():
    """Every surface the shelf touches, with the setting off: the exact bytes 9a3e147 produced."""
    assert cases._plain(cases.golden()) == json.loads(GOLDEN.read_text())


def test_off_with_a_roster_configured_is_still_byte_identical():
    """HOUSEHOLD_PERSON_IDS set but HOUSEHOLD_SHELF off: the household config stays disabled, nothing changes."""
    settings = Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER, household_person_ids=MEMBER)
    assert settings.household_shelf is False
    assert hh.configure(settings) == Household() and hh.ensure(settings).enabled is False
    assert cases._plain(cases.golden()) == json.loads(GOLDEN.read_text())


def test_the_settings_default_off():
    settings = Settings(_env_file=None, anthropic_api_key="x")
    assert settings.household_shelf is False and settings.household_person_ids == ""


def test_roster_and_names_come_from_config():
    settings = Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER, household_shelf=True,
                        household_person_ids=f"{MEMBER}, not-an-id,{MEMBER}",
                        voice_speaker_persons=f"chris={OWNER},sam={MEMBER},guest={STRANGER}")
    house = hh.household_from(settings)
    assert house.enabled and house.roster == (OWNER, MEMBER)
    assert house.name_of(MEMBER) == "Sam" and house.name_of(OWNER) == "Chris"
    assert house.name_of(STRANGER) == hh.UNNAMED_MEMBER          # enrolled, but not on the roster: never named here
    bare = hh.household_from(Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER,
                                      household_shelf=True, household_person_ids=MEMBER))
    assert bare.name_of(OWNER) == "Chris" and bare.name_of(MEMBER) == hh.UNNAMED_MEMBER


# ── the gate ────────────────────────────────────────────────────────────────

SURE = {"id": "sam", "confidence": 0.8}


def _voice(user=MEMBER, **kw):
    ident = {"user_id": user, "privacy_context": "private", "voice": True, "device_id": "kitchen",
             "display_name": "Sam (Voice)", "speaker": dict(SURE)}
    ident.update(kw)
    return ident


OPEN = {
    "owner private DM": ({"user_id": OWNER, "privacy_context": "private", "platform": "discord",
                          "channel_kind": "dm"}, "person:x"),
    "owner sure voice": (_voice(OWNER, speaker={"id": "chris", "confidence": 0.8}), "voice:beta"),
    "member private voice (alone in a place)": (_voice(house_place="private"), "voice:beta"),
    "member private DM": ({"user_id": MEMBER, "privacy_context": "private", "platform": "telegram",
                           "channel_kind": "dm"}, "person:y"),
    "household-only room": (_voice(privacy_context="public", house_place="shared", house_household=True),
                            "voice:beta"),
    "owner in a household-only room": (_voice(OWNER, privacy_context="public", house_place="shared",
                                              house_household=True, speaker={"id": "chris", "confidence": 0.8}),
                                       "voice:beta"),
}
CLOSED = {
    "shared room (a stranger heard)": (_voice(privacy_context="public", house_place="shared"), "voice:beta"),
    "guild channel": ({"user_id": OWNER, "privacy_context": "public", "platform": "discord",
                       "channel_kind": "guild", "channel_id": "g-1"}, "guild:g-1"),
    "household key on a guild turn": ({"user_id": OWNER, "privacy_context": "public", "platform": "discord",
                                       "channel_kind": "guild", "house_place": "shared", "house_household": True},
                                      "guild:g-1"),
    "guest voice": (_voice("voice-guest", speaker={"id": "unknown", "confidence": 0.1, "demoted": True}),
                    "voice:beta"),
    "household-tier pseudo voice": (_voice("voice-household", speaker={"id": "unknown", "household": True}),
                                    "voice:beta"),
    "an enrolled voice not on the roster": (_voice(STRANGER), "voice:beta"),
    "unsure voice": (_voice(speaker={"id": "unknown", "confidence": 0.35, "unsure": True}), "voice:beta"),
    "unsure band": (_voice(speaker={"id": "sam", "confidence": 0.45, "band": "unsure"}), "voice:beta"),
    "demoted voice": (_voice(speaker={"id": "sam", "confidence": 0.8, "demoted": True}), "voice:beta"),
    "carried clip": (_voice(OWNER, speaker={"id": "unknown", "confidence": 0.1, "carried": True},
                            voice_owner_assumed=True), "voice:beta"),
    "carried, flagged neutral": (_voice(OWNER, speaker={"id": "unknown", "carried": True}, house_neutral=True,
                                        house_place="private"), "voice:beta"),
    "leans him": (_voice(OWNER, speaker={"id": "unknown", "confidence": 0.31, "leans_owner": True}),
                  "voice:beta"),
    "owner assumed (untagged)": (_voice(OWNER, speaker={}, voice_owner_assumed=True), "voice:beta"),
    "placed as nobody": (_voice(house_unplaced=True), "voice:beta"),
    "household room, unplaced caller": (_voice(privacy_context="public", house_place="shared",
                                               house_household=True, house_unplaced=True), "voice:beta"),
    "Kael's line": ({"user_id": OWNER, "privacy_context": "private", "platform": "discord",
                     "channel_kind": "dm"}, "kael:aerys-line"),
    "a wake-up (even his own scope)": ({"user_id": OWNER, "privacy_context": "private", "platform": "wake",
                                        "unattended": True, "wake_scope": "own"}, "wake:1"),
    "a shared screen": ({"user_id": OWNER, "privacy_context": "private", "surface": "sticky", "voice": True,
                         "speaker": {"id": "chris", "confidence": 0.8}}, "voice:beta"),
    "an /ask line that is none of his own": ({"user_id": OWNER, "privacy_context": "private",
                                              "platform": "http"}, "http:1"),
}


@pytest.mark.parametrize("name", sorted(OPEN))
def test_the_gate_opens(name):
    identity, thread = OPEN[name]
    assert closed_because(identity, thread, HOUSE) == ""
    assert household_shelf(identity, thread, household=HOUSE) == (OWNER, MEMBER)


@pytest.mark.parametrize("name", sorted(CLOSED))
def test_the_gate_stays_closed(name):
    identity, thread = CLOSED[name]
    assert closed_because(identity, thread, HOUSE) != ""
    assert household_shelf(identity, thread, household=HOUSE) == ()


@pytest.mark.parametrize("name", sorted(OPEN))
def test_the_gate_is_closed_with_the_setting_off(name):
    identity, thread = OPEN[name]
    assert household_shelf(identity, thread) == ()              # the process default: Household() (off)
    assert household_shelf(identity, thread, household=Household()) == ()


# ── the household-only posture ──────────────────────────────────────────────


def test_household_only_posture():
    from aerys_v2.house_room import (HIS, HOUSEHOLD_PLACE, MEMBER as MEMBER_KIND, NEUTRAL, OTHER, PRIVATE_PLACE,
                                     SHARED_PLACE, household_only, place_posture)

    roster = (OWNER, MEMBER)
    both = [(100.0, HIS, OWNER), (110.0, MEMBER_KIND, MEMBER)]
    assert household_only(both, 120.0, 600.0, roster)
    assert place_posture(both, 120.0, 600.0, OWNER, roster) == HOUSEHOLD_PLACE
    assert place_posture(both, 120.0, 600.0, MEMBER, roster) == HOUSEHOLD_PLACE
    assert place_posture(both, 120.0, 600.0, OWNER) == SHARED_PLACE              # no roster given: as before
    assert place_posture(both, 120.0, 600.0, "voice-guest", roster) == SHARED_PLACE   # the caller must be one of them
    neutral = both + [(115.0, NEUTRAL, f"unplaced:{OWNER}")]
    assert place_posture(neutral, 120.0, 600.0, MEMBER, roster) == HOUSEHOLD_PLACE
    for extra in ((115.0, OTHER, "unplaced:x"), (115.0, OTHER, "boot"), (115.0, MEMBER_KIND, STRANGER)):
        assert place_posture(both + [extra], 120.0, 600.0, MEMBER, roster) == SHARED_PLACE
    assert place_posture([(100.0, MEMBER_KIND, MEMBER)], 120.0, 600.0, MEMBER, roster) == PRIVATE_PLACE
    assert place_posture([(100.0, HIS, OWNER)], 120.0, 600.0, MEMBER, roster) == SHARED_PLACE
    assert not household_only([], 120.0, 600.0, roster) and not household_only(both, 120.0, 600.0, ())


def test_the_voice_door_marks_a_household_only_room():
    """The real /ask door, house room on and the shelf on: him then her at the kitchen makes the place household-only
    for both (privacy stays public, house_place stays shared); a stranger closes it; a carried clip never gets it."""
    from test_house_room import House

    import house_room_off_cases as hr

    house = House(household_shelf=True, household_person_ids=hr.SAM)
    him = house.say(hr.HIM, "kitchen")[0]
    assert him["privacy_context"] == "private" and "house_household" not in him       # alone: private for him
    her = house.say(hr.SAM_SURE, "kitchen")[0]
    assert her["house_place"] == "shared" and her["privacy_context"] == "public" and her["house_household"] is True
    assert household_shelf(her, "voice:beta") == hh.current().roster
    him = house.say(hr.HIM, "kitchen")[0]
    assert him["house_household"] is True and him["privacy_context"] == "public"
    carried = house.say(hr.STRAY, "kitchen", after=10)[0]                             # carried from him
    assert "house_household" not in carried
    stranger = house.say(hr.STRAY, "kitchen", after=300)[0]
    assert "house_household" not in stranger
    her = house.say(hr.SAM_SURE, "kitchen")[0]
    assert "house_household" not in her and household_shelf(her, "voice:beta") == ()


def test_the_voice_door_never_marks_it_with_the_shelf_off():
    from test_house_room import House

    import house_room_off_cases as hr

    house = House(household_person_ids=hr.SAM)
    house.say(hr.HIM, "kitchen")
    her = house.say(hr.SAM_SURE, "kitchen")[0]
    assert "house_household" not in her and her["house_place"] == "shared"


# ── retrieval ───────────────────────────────────────────────────────────────


class Conn(cases.Conn):
    pass


def _own(i, content, key):
    return (f"own-{i}", MEMBER, content, "voice", "private", T0, 0.9, key, None, None)


def _shelf(i, content, key, person=OWNER, scope="household"):
    return (f"hh-{i}", person, content, "discord", "private", T0, 0.8, key, ["trust:owner"], scope)


def _build(rows_own, rows_shelf, privacy="private"):
    from aerys_v2.services.context import RECALLED, build_context

    conn = Conn([("m.scope = 'household'", rows_shelf), ("combined_score", rows_own)])
    sink: list = []
    token = RECALLED.set(sink)
    try:
        block = build_context(MEMBER, "what are the cats called", conn, embed=lambda t: [0.1, 0.2],
                              privacy_context=privacy, household=(OWNER, MEMBER))
    finally:
        RECALLED.reset(token)
    return block, conn, sink


def test_household_rows_come_under_their_own_heading_marked_with_who_told_her():
    _on()
    block, conn, recalled = _build(
        [_own(1, "basic.location: Lives in Exampleville", "basic.location")],
        [_shelf(1, "pet.cat.names: The cats are Alpha and Beta", "pet.cat.names"),
         _shelf(2, "home.thermostat: The heat runs at 68 overnight", "home.thermostat", person=MEMBER)])
    head, _, shelf = block.partition(HOUSEHOLD_HEAD)
    assert "Lives in Exampleville" in head and "Alpha" not in head
    assert "* The cats are Alpha and Beta (from Chris) (2026-12-01" in shelf
    assert "* The heat runs at 68 overnight (from Sam)" in shelf
    household_sql = [(s, p) for s, p in conn.log if "m.scope = 'household'" in s]
    assert len(household_sql) == 1 and household_sql[0][1]["household_ids"] == [OWNER, MEMBER]
    # the embedding is computed once and both reads use it; nothing else changed in the caller's own read
    memory_sql = [p for s, p in conn.log if "combined_score" in s and "m.scope" not in s]
    assert memory_sql[0]["embedding"] == household_sql[0][1]["embedding"] == "[0.1,0.2]"
    # #291: only the caller's own rows count as recalled about them, never the other member's fact
    assert "hh-1" not in recalled and "hh-2" in recalled and "own-1" in recalled


def test_the_shelf_dedups_caps_and_vetoes_at_read(caplog):
    _on()
    rows = [_shelf(0, "basic.location: Lives in Exampleville", "basic.location"),   # same words as her own line
            _shelf(1, "pet.cat.vet: The cat sees the vet for her anxiety meds", "pet.cat.vet"),   # content veto
            _shelf(2, "home.wifi: The wifi password is on the router", "home.wifi"),               # content veto
            _shelf(3, "home.x: A not-household row", "home.x", scope="person"),                 # not household
            _shelf(4, "aerys.told.x: Aerys told them the cats eat at 6", "aerys.told.x"),         # her own words
            # an approved row under a key a NEW write could not take stays readable (Chris's list decides)
            _shelf(5, "relationship.family: The whole family hosts the holiday dinner", "relationship.family")]
    rows += [_shelf(10 + i, f"home.fact{i}: Home fact number {i}", f"home.fact{i}") for i in range(8)]
    with caplog.at_level(logging.WARNING):
        block, _, _ = _build([_own(1, "basic.location: Lives in Exampleville", "basic.location")], rows)
    shelf = block.partition(HOUSEHOLD_HEAD)[2]
    assert "Exampleville" not in shelf and "anxiety" not in shelf and "password" not in shelf
    assert "not-household" not in shelf and "eat at 6" not in shelf
    assert "* The whole family hosts the holiday dinner (from Chris)" in shelf
    assert shelf.count("\n* ") == hh.HOUSEHOLD_CAP
    assert "hh-1" in caplog.text and "anxiety" not in caplog.text          # ids only in the log, never the words


def test_the_shelf_never_shows_the_authors_context_line():
    """An extractor row is 'key: value -- context (date)' (extraction._compose_content): only the value is shown."""
    from aerys_v2.workers.extraction import _compose_content

    _on()
    content, _ = _compose_content({"key_label": "pet.cat.names", "value_text": "The cats are Alpha and Beta",
                                   "context": "came up while she talked about her sister's visit", "event_date": "Dec 1"})
    block, _, _ = _build([], [_shelf(1, content, "pet.cat.names")])
    shelf = block.partition(HOUSEHOLD_HEAD)[2]
    assert "* The cats are Alpha and Beta (from Chris)" in shelf
    assert "sister" not in shelf and "came up" not in shelf and "Dec 1" not in shelf


def test_no_household_argument_means_no_shelf_read():
    from aerys_v2.services.context import build_context

    conn = Conn([("combined_score", [_own(1, "basic.location: Lives in Exampleville", "basic.location")])])
    block = build_context(MEMBER, "q", conn, embed=lambda t: [0.1], privacy_context="private")
    assert HOUSEHOLD_HEAD not in block and not any("scope" in s for s, _ in conn.log)


def test_a_failed_shelf_read_costs_only_the_shelf():
    from aerys_v2.services.context import build_context

    class Broken(Conn):
        def execute(self, sql, params=None):
            if "m.scope" in sql:
                raise RuntimeError("column scope does not exist")
            return super().execute(sql, params)

    conn = Broken([("combined_score", [_own(1, "basic.location: Lives in Exampleville", "basic.location")])])
    block = build_context(MEMBER, "q", conn, embed=lambda t: [0.1], privacy_context="private", household=(OWNER,))
    assert "Lives in Exampleville" in block and HOUSEHOLD_HEAD not in block


def test_the_household_sql_is_pinned():
    sql = " ".join(hh.HOUSEHOLD_SQL.split())
    for part in ("WHERE m.scope = 'household'", "AND m.person_id = ANY(%(household_ids)s::uuid[])",
                 "AND m.deleted_at IS NULL", "AND m.embedding IS NOT NULL", "m.key_label NOT LIKE 'a2a\\_%%'",
                 "m.key_label NOT LIKE 'skill.%%'", "m.key_label NOT LIKE 'aerys.%%'",
                 "AND m.source_platform IS DISTINCT FROM 'kael_line'", f"LIMIT {hh.HOUSEHOLD_LIMIT}"):
        assert part in sql, part
    assert "privacy_level =" not in sql and " OR TRUE" not in sql.upper()


def test_both_minds_pass_the_shelf_only_when_the_turn_opens_it():
    from langchain_core.messages import AIMessage, HumanMessage

    from aerys_v2.factory import build_action_graph, build_graph

    class Model:
        def invoke(self, messages):
            return AIMessage(content="reply")

    _on()
    for kind in ("action", "chat"):
        for name, (identity, thread, expect) in {
            "member": (OPEN["member private voice (alone in a place)"][0], "voice:beta", {"household": HOUSE.roster}),
            "household room": (OPEN["household-only room"][0], "voice:beta", {"household": HOUSE.roster}),
            "shared": (CLOSED["shared room (a stranger heard)"][0], "voice:beta", {}),
            "guest": (CLOSED["guest voice"][0], "voice:beta", {}),
        }.items():
            calls = []

            def context_fn(*args, **kwargs):
                calls.append(kwargs)
                return ""

            graph = (build_action_graph(Model(), "SOUL", [], overlay="O", context_fn=context_fn) if kind == "action"
                     else build_graph(Model(), "SOUL", context_fn=context_fn))
            graph.invoke({"messages": [HumanMessage(content="cats?", id="h1")]},
                         {"configurable": {"thread_id": f"{kind}-{name}", "identity": identity}})
            assert calls and calls[0] == expect, (kind, name, calls)


# ── privacy at write ────────────────────────────────────────────────────────


@pytest.mark.parametrize("key,text,private,expect", [
    ("pet.cat.names", "The cats are Alpha and Beta", False, HOUSEHOLD_SCOPE),
    ("home.thermostat", "The heat runs at 68 overnight", False, HOUSEHOLD_SCOPE),
    ("relationship.pet_cat", "The newest cat is Gamma", False, HOUSEHOLD_SCOPE),
    ("basic.pets", "Has three cats", False, HOUSEHOLD_SCOPE),
    ("pet.cat.names", "The cats are Alpha and Beta", True, PERSON_SCOPE),          # the model called it private
    ("health.allergy", "Allergic to cats", False, PERSON_SCOPE),
    ("relationship.spouse", "Married in April", False, PERSON_SCOPE),
    ("work.commute", "Drives to the office", False, PERSON_SCOPE),
    ("basic.address", "Lives on a quiet street", False, PERSON_SCOPE),
    ("basic.birth_date", "Born in the spring", False, PERSON_SCOPE),
    ("aerys.told.x", "Aerys told them the cats eat at 6", False, PERSON_SCOPE),
    ("session.note", "A note", False, PERSON_SCOPE),
    ("home.mood", "Has been feeling lonely at home", False, PERSON_SCOPE),              # feelings
    ("home.money", "The mortgage is due on the first", False, PERSON_SCOPE),           # money
    ("home.medicine", "Keeps the therapy notes in the hall", False, PERSON_SCOPE),     # health marker
    ("home.door", "The garage code is on the fridge", False, PERSON_SCOPE),           # codes
    ("pet.x", "Works at the vet clinic downtown", False, PERSON_SCOPE),               # work
    (None, "The cats are Alpha and Beta", False, PERSON_SCOPE),                        # no key, no way to judge
])
def test_clamp_scope(key, text, private, expect):
    assert clamp_scope(HOUSEHOLD_SCOPE, key, text, private=private) == expect
    assert clamp_scope(PERSON_SCOPE, key, text) == PERSON_SCOPE                       # never promotes on its own


def _triage(**kw):
    from aerys_v2.workers.extraction import triage_memory

    base = dict(person_id=OWNER, key_label="pet.cat.names", value_text="The cats are Alpha and Beta",
                content="pet.cat.names: The cats are Alpha and Beta", context=None, event_date=None,
                embedding="[0.1]", source_platform="discord", privacy_level="private",
                created_at="2026-12-01 12:00:00+00")
    base.update(kw.pop("over", {}))
    conn = Conn(kw.pop("routes", ()))
    action = triage_memory(conn, **base, **kw)
    return action, [(s, p) for s, p in conn.log if "scope" in s]


NEW = ("RETURNING id", [("new-id",)])


def test_triage_scope_on_insert():
    from aerys_v2.workers.extraction import SCOPE_SET_SQL

    action, scoped = _triage(scope=HOUSEHOLD_SCOPE, routes=[NEW])
    assert action == "insert" and scoped == [(SCOPE_SET_SQL, {"scope": "household", "id": "new-id"})]
    for kw in ({"scope": PERSON_SCOPE}, {"scope": HOUSEHOLD_SCOPE, "scope_private": True},
               {"scope": HOUSEHOLD_SCOPE, "over": {"context": "came up while talking about her therapy"}},
               {"scope": HOUSEHOLD_SCOPE, "over": {"key_label": "health.cats"}}):
        assert _triage(routes=[NEW], **kw) == ("insert", [])                  # default 'person', nothing to set


def test_triage_restatement_only_tightens():
    from aerys_v2.workers.extraction import SCOPE_SET_SQL, SCOPE_TIGHTEN_SQL

    same = ("LIMIT 1", [("old-id", "pet.cat.names: The cats are Alpha and Beta")])
    # a routine restatement keeps the row's scope (the model's 'person' never undoes the backfill)
    assert _triage(scope=PERSON_SCOPE, routes=[same]) == ("update", [])
    assert _triage(scope=HOUSEHOLD_SCOPE, routes=[same]) == ("update", [])
    # new words that fail a check take it off the shelf; the model calling it private does too
    vetoed = _triage(scope=PERSON_SCOPE, over={"context": "came up while she talked about her salary"},
                     routes=[same])
    assert vetoed == ("update", [(SCOPE_TIGHTEN_SQL, {"id": "old-id"})])
    # privacy review of cb0c636: a person's own life never rides a restatement onto the shelf
    for words in ("I'm pregnant and the cats are Alpha and Beta", "The vet found a tumor on Alpha",
                  "Lonely and sad since the cats are Alpha and Beta", "Splitting up but the cats are Alpha and Beta",
                  "The alarm code is by the cats' food"):
        action, scoped = _triage(scope=PERSON_SCOPE, over={"value_text": words, "content": f"pet.cat.names: {words}"},
                                 routes=[same, NEW])
        # a restatement is taken off the shelf; a new value never inherits it (the new row stays 'person')
        assert (action, scoped) in (("update", [(SCOPE_TIGHTEN_SQL, {"id": "old-id"})]), ("replace", [])), words
        action, scoped = _triage(scope=PERSON_SCOPE, over={"context": words}, routes=[same])
        assert (action, scoped) == ("update", [(SCOPE_TIGHTEN_SQL, {"id": "old-id"})]), words
    # an approved row is judged by its words, never its key: a relationship. key restated cleanly stays
    family = ("LIMIT 1", [("old-id", "relationship.family: The family hosts the holiday dinner")])
    assert _triage(scope=PERSON_SCOPE, over={"key_label": "relationship.family",
                                             "value_text": "The family hosts the holiday dinner",
                                             "content": "relationship.family: The family hosts the holiday dinner"},
                   routes=[family]) == ("update", [])
    assert _triage(scope=HOUSEHOLD_SCOPE, scope_private=True, routes=[same])[1] == [(SCOPE_TIGHTEN_SQL,
                                                                                     {"id": "old-id"})]
    # only an explicit remember on an open turn may put an existing row on the shelf
    assert _triage(scope=HOUSEHOLD_SCOPE, scope_explicit=True, routes=[same])[1] == [
        (SCOPE_SET_SQL, {"scope": "household", "id": "old-id"})]
    assert "scope = 'person'" in SCOPE_TIGHTEN_SQL and "AND scope = 'household'" in SCOPE_TIGHTEN_SQL


def test_triage_value_change_carries_the_old_rows_scope():
    from aerys_v2.workers.extraction import SCOPE_CARRY_SQL

    changed = ("LIMIT 1", [("old-id", "pet.cat.names: The cats are Delta")])
    action, scoped = _triage(scope=PERSON_SCOPE, routes=[changed, NEW])
    assert action == "replace" and scoped == [(SCOPE_CARRY_SQL, {"id": "new-id", "old_id": "old-id"})]
    assert _triage(scope=PERSON_SCOPE, over={"context": "while talking about the mortgage"},
                   routes=[changed, NEW]) == ("replace", [])
    retired = ("RETURNING id, key_label", [("old-id", "pet.cat.names")])
    action, scoped = _triage(scope=PERSON_SCOPE, replace_id="old-id", routes=[retired, NEW])
    assert action == "replace" and scoped == [(SCOPE_CARRY_SQL, {"id": "new-id", "old_id": "old-id"})]
    assert "o.scope = 'household'" in SCOPE_CARRY_SQL


def _extract(person, obs_list, household=HOUSE, *, channel="voice", marks=(), source="v2_turns"):
    """One live pass over one turn of PERSON's, from v2_turns (channel, degraded marks) or the old n8n history."""
    from test_extraction import FakeConn, FakeLlm, lease_conn, row

    from aerys_v2.workers import extraction as ex

    said = row(person, " and ".join(o["source_text"] for o in obs_list), id="101", platform=channel,
               thread=f"person:{person}")
    if source == "v2_turns":
        prod = FakeConn()
        staging = lease_conn(holder="brain", routes=[("household_verify", [("101", channel, list(marks))]),
                                                     ("FROM v2_turns t", [said])])
    else:
        prod = FakeConn([("FROM n8n_chat_histories", [said])])
        staging = lease_conn(holder="brain")
    write = FakeConn([("RETURNING id", [("new-id",)])])
    llm = FakeLlm([json.dumps(obs_list)])
    ex.run_live_extraction(prod, staging, write, llm, lambda t: [0.1], owner_person_id=OWNER, household=household)
    return llm, [(s, p) for s, p in write.calls if "scope" in s]


def _obs(key, value, source, privacy="public"):
    return {"key_label": key, "value_text": value, "context": None, "event_date": None, "privacy_level": privacy,
            "asserted_by": "self", "confidence": 0.9, "source_text": source}


def test_the_extractor_files_new_pet_and_home_facts_on_the_shelf():
    from aerys_v2.workers.extraction import EXTRACTION_SYSTEM_PROMPT, HOUSEHOLD_PROMPT_ADDENDUM, SCOPE_SET_SQL

    llm, scoped = _extract(MEMBER, [_obs("pet.cat.names", "The cats are Alpha and Beta", "the cats are Alpha"),
                                    _obs("basic.location", "Lives in Exampleville", "I live in Exampleville")])
    assert llm.calls[0][0] == EXTRACTION_SYSTEM_PROMPT + HOUSEHOLD_PROMPT_ADDENDUM
    assert "pet.<subject>" in HOUSEHOLD_PROMPT_ADDENDUM and "home.<subject>" in HOUSEHOLD_PROMPT_ADDENDUM
    assert scoped == [(SCOPE_SET_SQL, {"scope": "household", "id": "new-id"})]        # the pet fact only


@pytest.mark.parametrize("person,obs", [
    (MEMBER, _obs("pet.cat.health", "The cat has a chronic illness", "the cat has a chronic illness")),
    (MEMBER, _obs("pet.cat.names", "The cats are Alpha and Beta", "the cats are Alpha", privacy="private")),
    (MEMBER, _obs("home.job", "Works from the home office for her employer", "I work from home")),
    (STRANGER, _obs("pet.cat.names", "The cats are Alpha and Beta", "the cats are Alpha")),     # not on the roster
])
def test_the_extractor_keeps_the_rest_personal(person, obs):
    _llm, scoped = _extract(person, [obs])
    assert scoped == []


CATS = _obs("pet.cat.names", "The cats are Alpha and Beta", "the cats are Alpha")


@pytest.mark.parametrize("name,kw", [
    # a guest's line answered in his thread (voice ID placed it as nobody): never his, never the household's
    ("a guest's line in his thread", {"person": OWNER, "marks": ["voice_unplaced"]}),
    ("a voice his by default only", {"person": OWNER, "marks": ["voice_owner_assumed"]}),
    ("a portable body's transcript", {"person": OWNER, "channel": "portable"}),
    ("an /ask line", {"person": OWNER, "channel": "http"}),
    ("Kael's line", {"person": OWNER, "channel": "kael"}),
    ("the old n8n history (voice mixed in)", {"person": OWNER, "channel": "discord", "source": "prod_chat"}),
])
def test_the_extractor_shelves_only_what_a_verified_speaker_said(name, kw):
    person = kw.pop("person")
    _llm, scoped = _extract(person, [CATS], **kw)
    assert scoped == [], name


def test_the_extractor_shelves_a_verified_voice_and_a_resolved_account():
    from aerys_v2.workers.extraction import SCOPE_SET_SQL

    for channel in ("voice", "discord_dm", "telegram_dm", "guild"):
        _llm, scoped = _extract(MEMBER, [CATS], channel=channel)
        assert scoped == [(SCOPE_SET_SQL, {"scope": "household", "id": "new-id"})], channel


def test_the_extractor_check_fails_closed():
    """No row back, or a failing read: personal."""
    from aerys_v2.workers.extraction import household_verified

    class Broken:
        def execute(self, sql, params=None):
            raise RuntimeError("down")

    group = {"messages": [{"id": "101", "source_platform": "voice"}]}
    assert household_verified(Broken(), "v2_turns", group) is False
    assert household_verified(Conn(), "v2_turns", group) is False
    assert household_verified(Conn([("household_verify", [("101", "voice", [])])]), "v2_turns", group) is True
    assert household_verified(Conn([("household_verify", [("101", "voice", '["voice_unplaced"]')])]),
                              "v2_turns", group) is False


def test_the_extractor_with_the_shelf_off_writes_no_scope():
    from aerys_v2.workers.extraction import EXTRACTION_SYSTEM_PROMPT

    llm, scoped = _extract(MEMBER, [_obs("pet.cat.names", "The cats are Alpha", "the cats are Alpha")],
                           household=Household())
    assert llm.calls[0][0] is EXTRACTION_SYSTEM_PROMPT and scoped == []


# ── remember ────────────────────────────────────────────────────────────────


def _public(text):
    return "public"


def _remember(identity, fact, household=None, thread="voice:beta", label="pet.cat.names", judge=_public):
    from aerys_v2.tools.remember import CURRENT_TURN_TEXT, build_remember_tool

    records = []

    def writer(record):
        records.append(dict(record))
        return "insert"

    tool = build_remember_tool(writer, key_labeler=lambda f: label, owner_person_id=OWNER, household_shelf=True,
                               privacy_judge=judge)
    args = {"fact": fact} if household is None else {"fact": fact, "household": household}
    token = CURRENT_TURN_TEXT.set(fact)
    try:
        reply = tool.invoke(args, config={"configurable": {"identity": identity, "thread_id": thread}})
    finally:
        CURRENT_TURN_TEXT.reset(token)
    return tool, reply, records[0] if records else None


def test_remember_may_put_a_fact_on_the_shelf():
    from aerys_v2.tools.remember import HOUSEHOLD_KEPT

    _on()
    tool, reply, record = _remember(OPEN["member private voice (alone in a place)"][0],
                                    "The cats are Alpha and Beta", household=True)
    assert "household" in tool.args and "household=true" in tool.description
    assert record["scope"] == HOUSEHOLD_SCOPE and record["scope_explicit"] is True
    assert reply == f"Kept: The cats are Alpha and Beta {HOUSEHOLD_KEPT}"
    _, reply, record = _remember(OPEN["household-only room"][0], "The cats are Alpha and Beta", household=True)
    assert record["scope"] == HOUSEHOLD_SCOPE


def test_remember_keeps_it_personal_when_the_turn_or_the_fact_doesnt_qualify():
    from aerys_v2.tools.remember import HOUSEHOLD_NOT_OPEN, HOUSEHOLD_REFUSED

    _on()
    _, reply, record = _remember(CLOSED["shared room (a stranger heard)"][0], "The cats are Alpha",
                                 household=True)
    assert record["scope"] == PERSON_SCOPE and not record["scope_explicit"] and reply.endswith(HOUSEHOLD_NOT_OPEN)
    _, reply, record = _remember(OPEN["member private voice (alone in a place)"][0],
                                 "I am worried about my job interview", household=True, label="event.interview")
    assert record["scope"] == PERSON_SCOPE and reply.endswith(HOUSEHOLD_REFUSED)
    _, reply, record = _remember(OPEN["member private voice (alone in a place)"][0], "The cats are Alpha",
                                 household=False)
    assert record["scope"] == PERSON_SCOPE and reply == "Kept: The cats are Alpha"
    _, reply, record = _remember(OPEN["member private voice (alone in a place)"][0], "The cats are Alpha")
    assert record["scope"] == PERSON_SCOPE and reply == "Kept: The cats are Alpha"
    assert record["scope_private"] is False                  # unjudged: no verdict, so it never demotes a row


def _boom(text):
    raise RuntimeError("judge down")


@pytest.mark.parametrize("judge,why", [(lambda t: "private", "the judge calls it private"), (None, "no judge"),
                                       (_boom, "the judge fails"), (lambda t: "unsure", "no clear verdict")])
def test_remember_needs_a_public_privacy_verdict(judge, why):
    from aerys_v2.tools.remember import HOUSEHOLD_REFUSED

    _on()
    _, reply, record = _remember(OPEN["member private voice (alone in a place)"][0], "The cats are Alpha",
                                 household=True, judge=judge)
    assert record["scope"] == PERSON_SCOPE and not record["scope_explicit"], why
    assert reply.endswith(HOUSEHOLD_REFUSED), why


@pytest.mark.parametrize("label", ["home.alarm", "home.wifi", "home.door_code", "home.security.cameras",
                                   "home.garage_code", "home.lockbox", "home.address", "home.street", "home.gate_pin",
                                   "pet.address", "pet.therapy", "pet.surgery", "remember.security",
                                   "remember.password", "basic.zip"])
def test_the_private_key_check_covers_every_key(label):
    """No exemption for home., pet. or remember.: a NEW household row never carries one of these keys."""
    assert key_denied(label) and clamp_scope(HOUSEHOLD_SCOPE, label, "The cats are Alpha") == PERSON_SCOPE


@pytest.mark.parametrize("label,fact", [
    ("basic.alarm", "The alarm is set at night"), ("preference.wifi", "The network is the blue one"),
    ("user.address", "The cats were adopted nearby"), ("interest.security", "The cameras are on"),
    ("basic.cats", "The alarm code is in the drawer"), ("basic.mail", "The spare key is under the mat"),
    ("basic.home", "We live on Example Street"), ("basic.house", "The wifi is the blue network"),
])
def test_remember_never_shelves_security_or_addresses(label, fact):
    _on()
    _, _, record = _remember(OPEN["member private voice (alone in a place)"][0], fact, household=True, label=label)
    assert record["scope"] == PERSON_SCOPE, (label, fact)


def test_the_remember_writer_passes_scope_only_when_the_tool_set_it():
    """The house writer's call into triage_memory: scope rides only a flag-on record (the off record has no key)."""
    import inspect

    from aerys_v2 import factory

    src = inspect.getsource(factory.remember_writer_for)
    assert '"scope": record["scope"], "scope_explicit": record.get("scope_explicit") is True' in src
    assert '"scope_private": record.get("scope_private") is True' in src
    assert "if record.get(\"scope\") else {}" in src


# ── forget ──────────────────────────────────────────────────────────────────

HOUSEHOLD_ROW = ("m-1", "pet.cat.names: The cats are Alpha and Beta", "household", MEMBER)
PERSON_ROW = ("m-2", "basic.pets: Has two cats", "person", MEMBER)


def test_only_chris_may_make_her_forget_a_household_row():
    from aerys_v2.transports import discord_commands as cmds

    conn = Conn([("ILIKE", [HOUSEHOLD_ROW])])
    assert cmds.forget(conn, MEMBER, "cats", household=HOUSE) == FORGET_REFUSAL
    assert not any(s.lstrip().upper().startswith(("UPDATE", "INSERT")) for s, _ in conn.log)

    conn = Conn([("ILIKE", [PERSON_ROW])])
    assert cmds.forget(conn, MEMBER, "cats", household=HOUSE).startswith("Done")      # her own personal row: yes

    conn = Conn([("ILIKE", [(*HOUSEHOLD_ROW[:3], OWNER)])])
    assert cmds.forget(conn, OWNER, "cats", household=HOUSE).startswith("Done")        # his own household row
    assert any(s == cmds.FORGET_SQL for s, _ in conn.log)


def test_chris_may_forget_another_members_household_row():
    from aerys_v2.transports import discord_commands as cmds

    class Routed(Conn):
        def execute(self, sql, params=None):
            self.log.append([sql, cases._plain(params)])
            if sql == cmds.FIND_HOUSEHOLD_SQL:
                return cases.Cursor([("m-1", "pet.cat.names", "household", MEMBER)])
            return cases.Cursor([])

    conn = Routed()
    reply = cmds.forget(conn, OWNER, "cats", household=HOUSE)
    assert reply.startswith("Done") and "household fact" in reply and "pet.cat.names" in reply
    assert "Alpha" not in reply
    forget = [p for s, p in conn.log if s == cmds.FORGET_HOUSEHOLD_SQL]
    assert forget == [{"id": "m-1", "author": MEMBER}]
    audit = [json.loads(p["details"]) for s, p in conn.log if "audit_log" in s]
    assert audit[0]["forgotten_by"] == OWNER and audit[0]["person_id"] == MEMBER
    assert audit[0]["key_label"] == "pet.cat.names" and "content" not in audit[0] and "Alpha" not in str(audit)
    assert "content" not in cmds.FIND_HOUSEHOLD_SQL.split("FROM")[0]          # her words are never even read
    find = [p for s, p in conn.log if s == cmds.FIND_HOUSEHOLD_SQL]
    assert find[0]["roster"] == [MEMBER]
    assert "AND scope = 'household'" in cmds.FORGET_HOUSEHOLD_SQL

    conn = Routed()                                   # she never reaches his rows: no roster search for her
    assert cmds.forget(conn, MEMBER, "cats", household=HOUSE).startswith("I couldn't find")
    assert not any(s == cmds.FIND_HOUSEHOLD_SQL for s, _ in conn.log)


def test_only_chris_may_change_a_household_row():
    from aerys_v2.transports import discord_commands as cmds

    found = ("ILIKE", [("m-1", "pet.cat.names: The cats are Alpha", "pet.cat.names", None, "private", T0)])
    for value, expect in (("The cats are Alpha and Beta", True), ("The cat's therapy bill is due", False)):
        conn = Conn([found, ("SELECT scope", [("household",)]), ("RETURNING id", [("new-id",)])])
        cmds.correct(conn, OWNER, "cats", value, lambda t: [0.1], owner=True, household=HOUSE)
        assert any(s == cmds.SCOPE_HOUSEHOLD_SQL for s, _ in conn.log) is expect, value
    # a member's correction of a household row: refused, nothing written, the row untouched
    conn = Conn([found, ("SELECT scope", [("household",)]), ("RETURNING id", [("new-id",)])])
    assert cmds.correct(conn, MEMBER, "cats", "The cats are Alpha and Beta", lambda t: [0.1],
                        household=HOUSE) == cmds.CORRECT_REFUSAL
    assert not any(s.lstrip().upper().startswith(("UPDATE", "INSERT", "WITH")) for s, _ in conn.log)
    # her own person row: corrected as before, and lands 'person'
    conn = Conn([found, ("SELECT scope", [("person",)]), ("RETURNING id", [("new-id",)])])
    assert cmds.correct(conn, MEMBER, "cats", "The cats are Alpha and Beta", lambda t: [0.1],
                        household=HOUSE).startswith("Updated")
    assert not any(s == cmds.SCOPE_HOUSEHOLD_SQL for s, _ in conn.log)


def test_a_portable_tombstone_leaves_household_rows():
    from aerys_v2.workers.extraction import soft_delete_memory

    conn = Conn()
    soft_delete_memory(conn, person_id=OWNER, key_label="pet.cat.names", keep_household=True)
    assert "AND scope = 'person'" in conn.log[0][0]
    _on()                                     # the default follows this process's shelf: on = keep them
    conn = Conn()
    soft_delete_memory(conn, person_id=OWNER, key_label="pet.cat.names")
    assert "AND scope = 'person'" in conn.log[0][0]


# ── the backfill ────────────────────────────────────────────────────────────


def _backfill():
    import importlib.util

    spec = importlib.util.spec_from_file_location("household_backfill", ROOT / "scripts" / "household_backfill.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A, B, C = ("aaaaaaaa-0000-0000-0000-00000000000a", "bbbbbbbb-0000-0000-0000-00000000000b",
           "cccccccc-0000-0000-0000-00000000000c")


def test_backfill_reads_only_an_approved_list():
    bf = _backfill()
    assert bf.read_approved([f"{A}  # the cats", "", "# a note", A.upper(), B]) == [A, B]
    with pytest.raises(bf.Refused):
        bf.read_approved([A, "DELETE FROM memories"])
    with pytest.raises(bf.Refused):
        bf.read_approved(["# nothing here"])


def _bf_conn(rows, changed=None):
    class C2(Conn):
        def execute(self, sql, params=None):
            self.log.append([sql, cases._plain(params)])
            if sql.startswith("SELECT"):
                return cases.Cursor(rows)
            if sql.startswith("UPDATE"):
                return cases.Cursor([(i,) for i in (changed if changed is not None else params["ids"])])
            return cases.Cursor([])
    return C2()


def test_backfill_changes_exactly_the_listed_rows():
    bf = _backfill()
    rows = [(A, OWNER, "person", False, "pet.cat.names", "The cats are Alpha"),
            (B, MEMBER, "household", False, "pet.x", "x"),
            (C, MEMBER, "person", True, "pet.y", "y")]
    conn = _bf_conn(rows)
    result = bf.apply(conn, [A, B, C], {OWNER, MEMBER})
    assert result["changed"] == [A] and result["already"] == [B] and result["deleted"] == [C]
    update = [p for s, p in conn.log if s.startswith("UPDATE")]
    assert update == [{"ids": [A]}]
    assert "WHERE id = ANY(%(ids)s::uuid[]) AND deleted_at IS NULL AND scope = 'person'" in bf.UPDATE_SQL
    audit = [json.loads(p["details"]) for s, p in conn.log if "audit_log" in s]
    assert audit == [{"ids": [A], "count": 1}]
    report = bf._report(result, dry_run=False)
    assert A in report and "Alpha" not in report                    # ids and counts only, never the words


def test_backfill_refuses_anything_not_in_the_file():
    bf = _backfill()
    with pytest.raises(bf.Refused):                                   # the database changed an unlisted id
        bf.apply(_bf_conn([(A, OWNER, "person", False, "pet.a", "a")], changed=[A, C]), [A], {OWNER, MEMBER})
    with pytest.raises(bf.Refused):                                   # a row returned that was not asked for
        bf.plan(_bf_conn([(C, OWNER, "person", False, "pet.c", "c")]), [A], {OWNER, MEMBER})
    with pytest.raises(bf.Refused):                                   # an author not on the roster
        bf.plan(_bf_conn([(A, STRANGER, "person", False, "pet.a", "a")]), [A], {OWNER, MEMBER})


def test_backfill_dry_run_only_reads():
    bf = _backfill()
    conn = _bf_conn([(A, OWNER, "person", False, "pet.cat.names", "The cats are Alpha"),
                     (B, OWNER, "person", False, "health.x", "therapy on Tuesdays")])
    result = bf.plan(conn, [A, B], {OWNER})
    assert result["change"] == [A] and result["skipped_hidden_at_read"] == [B]
    assert all(s.startswith("SELECT") for s, _ in conn.log)
    assert "SKIPPED 1 row(s)" in bf._report(result, dry_run=True) and "therapy" not in bf._report(result, dry_run=True)


def test_backfill_main_refuses_without_an_out_file(tmp_path, monkeypatch):
    bf = _backfill()
    ids = tmp_path / "approved.txt"
    ids.write_text(A + "\n")
    with pytest.raises(SystemExit):
        bf.main(["--ids", str(ids)])
    out = tmp_path / "backfilled.txt"
    out.write_text("an earlier run's rollback list\n")
    with pytest.raises(SystemExit):                            # never overwrite an earlier rollback list
        bf.main(["--ids", str(ids), "--out", str(out)])
    assert out.read_text() == "an earlier run's rollback list\n"


# ── the migration ───────────────────────────────────────────────────────────


def test_the_migration_is_additive_and_idempotent():
    """No Postgres in this suite (and never the NAS): the statements are pinned to their idempotent forms."""
    sql = (ROOT / "db" / "migrations" / "043_memory_scope.sql").read_text()
    body = " ".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    body = " ".join(body.split())
    assert ("ALTER TABLE memories ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL DEFAULT 'person' "
            "CONSTRAINT memories_scope_chk CHECK (scope IN ('person', 'household'));") in body
    assert ("CREATE INDEX IF NOT EXISTS idx_memories_household ON memories (person_id) "
            "WHERE deleted_at IS NULL AND scope = 'household';") in body
    statements = [s.strip() for s in body.split(";") if s.strip()]
    assert len(statements) == 2
    import re

    for word in ("CONCURRENTLY", "DROP", "DELETE", "UPDATE", "TRUNCATE", "ADD CONSTRAINT", "RENAME"):
        assert not re.search(rf"\b{word}\b", body, re.I), word
    assert "PROD `aerys` DATABASE" in sql                               # the header names its database
    numbers = [p.name[:3] for p in (ROOT / "db" / "migrations").glob("*.sql")]
    assert numbers.count("043") == 1                                   # no other migration took its number


def test_household_helpers():
    assert key_denied("relationship.pet_cat") is False and key_denied("relationship.friend") is True
    assert household_allowed("pet.cat", "Alpha sleeps on the couch")
    assert hh.may_forget("household", OWNER, HOUSE) and not hh.may_forget("household", MEMBER, HOUSE)
    assert hh.may_forget("person", MEMBER, HOUSE) and hh.may_forget(None, MEMBER, HOUSE)
    assert format_household([], household=HOUSE) == ""


# ── her search_memory ───────────────────────────────────────────────────────


def test_search_scope_carries_the_shelf_only_for_her_search_tool():
    from aerys_v2.services.recall_search import scope_for

    _on()
    identity, thread = OPEN["household-only room"]
    assert scope_for(identity, thread).household == ()                         # every other caller: as before
    assert scope_for(identity, thread, household_ok=True).household == (OWNER, MEMBER)
    for name in ("guest voice", "shared room (a stranger heard)", "carried clip"):
        identity, thread = CLOSED[name]
        scope = scope_for(identity, thread, household_ok=True)
        assert scope is None or scope.household == (), name
    hh._CURRENT = Household()
    assert scope_for(*OPEN["household-only room"], household_ok=True).household == ()


def test_search_finds_other_members_household_facts_under_their_own_heading():
    from aerys_v2.services import memory as mem
    from aerys_v2.services.recall_search import format_memories, memory_allowed, memory_people, scope_for

    _on()
    identity, thread = OPEN["household-only room"]                              # public turn: levels ('public',)
    scope = scope_for(identity, thread, household_ok=True)
    rows = [("m-1", OWNER, "pet.cat.names: The cats are Alpha and Beta -- came up at dinner (Dec 1)",
             "pet.cat.names", "discord", "private", T0, 0.9, "Chris", None, None, "household"),
            ("m-2", OWNER, "basic.job: His private fact", "basic.job", "discord", "private", T0, 0.8, "Chris", None,
             None, "person"),
            ("m-3", MEMBER, "home.thermostat: The heat runs at 68", "home.thermostat", "voice", "private", T0, 0.7,
             "Sam", None, None, "household"),
            ("m-4", OWNER, "home.x: The wifi password is taped to the router", "home.x", "discord", "private", T0,
             0.6, "Chris", None, None, "household")]
    people = memory_people(scope, [])
    conn = Conn([("FROM memories m", rows)])
    found = mem.search_memories(conn, people, scope.levels, "cats", caller=scope.person_id,
                                query_embedding=[0.1], household=scope.household)
    assert all(s in (mem.SEARCH_KEYWORD_HOUSEHOLD_SQL, mem.SEARCH_SEMANTIC_HOUSEHOLD_SQL) for s, _ in conn.log)
    assert all(p["household"] == [OWNER, MEMBER] for _, p in conn.log)
    kept = [r for r in found if memory_allowed(r, scope, people)]
    assert [r["id"] for r in kept] == ["m-1", "m-3"]          # never his person row, never the vetoed one
    text = format_memories(kept, "cats", scope)
    head, _, shelf = text.partition(hh.HOUSEHOLD_SEARCH_HEAD)
    assert "The heat runs at 68" in head                       # her own household row, as her own
    assert "Chris: The cats are Alpha and Beta" in shelf and "dinner" not in shelf


def test_search_household_sql_is_pinned():
    from aerys_v2.services import memory as mem

    for sql in (mem.SEARCH_KEYWORD_HOUSEHOLD_SQL, mem.SEARCH_SEMANTIC_HOUSEHOLD_SQL):
        flat = " ".join(sql.split())
        assert ("WHERE ((m.person_id = ANY(%(person_ids)s::uuid[]) AND m.privacy_level = ANY(%(levels)s)) "
                "OR (m.scope = 'household' AND m.person_id = ANY(%(household)s::uuid[])))") in flat
        assert "AND m.deleted_at IS NULL" in flat and "m.key_label NOT LIKE 'a2a\\_%%'" in flat
        assert "AND m.source_platform IS DISTINCT FROM 'kael_line'" in flat and "m.category, m.scope FROM" in flat
    assert mem._SEARCH_WHERE not in mem.SEARCH_KEYWORD_HOUSEHOLD_SQL


def test_search_never_files_another_members_fact_as_recalled_about_the_caller():
    from aerys_v2.services.context import RECALLED
    from aerys_v2.tools.recall import build_search_memory_tool
    from contextlib import contextmanager

    _on()
    rows = [("m-1", OWNER, "pet.cat.names: The cats are Alpha", "pet.cat.names", "discord", "private", T0, 0.9,
             "Chris", None, None, "household"),
            ("m-3", MEMBER, "home.thermostat: The heat runs at 68", "home.thermostat", "voice", "private", T0, 0.7,
             "Sam", None, None, "household")]

    @contextmanager
    def db():
        yield Conn([("FROM memories m", rows)])

    tool = build_search_memory_tool(db)
    identity, thread = OPEN["member private voice (alone in a place)"]
    sink: list = []
    token = RECALLED.set(sink)
    from types import SimpleNamespace

    try:
        out = tool.func(runtime=SimpleNamespace(config={"configurable": {"identity": identity, "thread_id": thread}}),
                        query="cats")
    finally:
        RECALLED.reset(token)
    assert "Chris: The cats are Alpha" in out
    assert sink == ["m-3"]


def test_search_never_lets_a_non_roster_household_row_through():
    """The roster check in memory_allowed's household branch: a household row by someone not on the roster is
    refused even when the SQL hands it back."""
    from aerys_v2.services.recall_search import memory_allowed, scope_for

    _on()
    scope = scope_for(*OPEN["household-only room"], household_ok=True)
    row = {"id": "x", "person_id": STRANGER, "content": "pet.cat.names: The cats are Alpha", "key_label": "pet.cat",
           "privacy_level": "private", "scope": "household"}
    assert memory_allowed(row, scope, [MEMBER, STRANGER]) is False
    assert memory_allowed({**row, "person_id": OWNER}, scope, [MEMBER]) is True


# ── the boot probe ──────────────────────────────────────────────────────────


class _ProbeConn:
    def __init__(self, answer):
        self.answer, self.read_only = answer, False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        return cases.Cursor([self.answer])


def _probe_settings():
    return Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER, household_shelf=True,
                    household_person_ids=MEMBER, memories_database_url="postgresql://probe.invalid/aerys")


@pytest.mark.parametrize("answer,ready", [((1, 1), True), ((0, 0), False), ((1, 0), False), ((0, 1), False)])
def test_the_boot_probe_needs_the_column_and_the_check(monkeypatch, caplog, answer, ready):
    import psycopg

    real = hh.__dict__.get("_real_schema_ready") or hh.schema_ready
    monkeypatch.undo()
    calls = []
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: calls.append(1) or _ProbeConn(answer))
    with caplog.at_level(logging.ERROR):
        house = hh.configure(_probe_settings())
        again = hh.configure(_probe_settings())
    assert house.enabled is ready and again.enabled is ready
    assert len(calls) == 1                                               # probed once, never per turn
    if not ready:
        assert house == Household() and "migration 043 is not applied" in caplog.text
        assert "probe.invalid" not in caplog.text                       # never the url
    del real


def test_the_boot_probe_fails_closed(monkeypatch, caplog):
    import psycopg

    monkeypatch.undo()

    def down(*a, **k):
        raise psycopg.OperationalError("no route to postgresql://probe.invalid/aerys")

    monkeypatch.setattr(psycopg, "connect", down)
    with caplog.at_level(logging.ERROR):
        assert hh.configure(_probe_settings()) == Household()
    assert "OperationalError" in caplog.text and "probe.invalid" not in caplog.text
    bare = Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER, household_shelf=True)
    assert hh.configure(bare) == Household()                             # no memories database at all
