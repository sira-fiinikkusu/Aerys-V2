"""#324, Chris 12/28 08:56 "loosen all but 3", 08:58 on 3 "okay yeah thats fine then too": eight small rules about what she
may remember. Each test holds his example and its other side: what must still be refused. Placeholder names only.
"""
import json

import pytest

from aerys_v2 import factory, service
from aerys_v2.services import household as hh, recall_search as rs
from aerys_v2.services.location_guard import LOCATION_TURN, mark_location_turn, says_his_place
from aerys_v2.tools.remember import is_his_own_turn
from aerys_v2.workers import extraction as ex

OWNER = "11111111-1111-1111-1111-111111111111"
FRIEND = "33333333-3333-3333-3333-333333333333"


@pytest.fixture(autouse=True)
def _names(monkeypatch):
    monkeypatch.setattr(hh, "_CURRENT", hh.Household(enabled=True, owner_id=OWNER, roster=(OWNER,), names=((OWNER, "Alex"),)))


def parse(key, value, source=None, **kw):
    why = {}
    got = ex.parse_observations(json.dumps([{"key_label": key, "value_text": value, "source_text": source or value,
                                             "context": "", "event_date": ""}]), why, **kw)
    return bool(got), why


class Store:
    """The memories table, as far as triage_memory asks it."""

    def __init__(self, *rows):
        self.rows, self.n = [], 0
        for r in rows:
            self.add(**r)

    def add(self, **r):
        self.n += 1
        self.rows.append({"id": f"m{self.n}", "event_date": None, "privacy_level": "public", "dead": False,
                          "source_platform": "guild", **r})
        return self.rows[-1]

    def live(self, key=None):
        return [r for r in reversed(self.rows) if not r["dead"] and key in (None, r["key_label"])]

    def execute(self, sql, p):
        out = []
        if sql == ex.ROOM_ROWS_SQL:
            out = [(r["id"], r["content"], r["event_date"], r["privacy_level"]) for r in self.live(p["key_label"])]
        elif sql == ex.ROW_LEVEL_SQL:
            out = [(r["content"], r["key_label"], r["privacy_level"]) for r in self.live() if r["id"] == p["id"]]
        elif sql == ex.TRIAGE_SELECT_ALL_SQL:
            out = [(r["id"], r["content"], r["event_date"]) for r in self.live(p["key_label"])]
        elif sql == ex.TRIAGE_SELECT_SQL:
            rows = sorted(self.live(p["key_label"]), key=lambda r: r["privacy_level"] != p["privacy_level"])
            out = [(r["id"], r["content"]) for r in rows[:1]]
        elif sql == ex.EVENT_DATE_SQL:
            out = [(r["event_date"],) for r in self.live() if r["id"] == p["id"]]
        elif sql == ex.TRIAGE_RETIRE_SQL:
            for r in self.live():
                if r["id"] == p["old_id"]:
                    r["dead"] = True
                    out = [(r["id"], r["key_label"])]
        elif sql == ex.TRIAGE_APPEND_REFRESH_SQL or sql == ex.TRIAGE_UPDATE_SQL:
            row = next(r for r in self.rows if r["id"] == p["id"])
            row["touched"] = True
            if "content" in p:
                row["content"] = p["content"]
            if p["privacy_level"] == "private":
                row["privacy_level"] = "private"
        elif sql.startswith(ex.TRIAGE_INSERT_SQL.rstrip()) or sql.startswith(ex.TRIAGE_REPLACE_SQL.rstrip()):
            for r in self.rows:
                if r["id"] == p.get("old_id"):
                    r["dead"] = True
            new = self.add(key_label=p["key_label"], content=p["content"], privacy_level=p["privacy_level"],
                           event_date=p["event_date"], source_platform=p["source_platform"])
            out = [(new["id"],)]
        else:
            raise AssertionError(sql)
        return type("R", (), {"fetchall": lambda s: out, "fetchone": lambda s: out[0] if out else None})()


def keep(store, key, value, *, level="private", room_only=True, **kw):
    return ex.triage_memory(store, person_id=OWNER, key_label=key, value_text=value, content=f"{key}: {value}",
                            context=None, event_date=kw.pop("event_date", None), embedding="[]",
                            source_platform="discord_dm" if level == "private" else "guild", privacy_level=level,
                            created_at="2026-12-28T09:00:00Z", mined_from_turn=True, source_text=value, room_only=room_only, **kw)


def said(store, key):
    return {(ex._value_text_from_content(r["content"], key), r["privacy_level"]) for r in store.live(key)}


# ── 1: places she finds for him ──────────────────────────────────────────────


def test_a_shop_she_recommended_is_kept_the_same_way():
    value = "Aerys suggested Oak Street Tires at 12 Oak Street, open 8 to 5 on weekdays"
    assert parse("aerys.suggested.tire_shop", value, his_own=True)[0]
    store = Store()
    keep(store, "aerys.suggested.tire_shop", value, level="public", room_only=False)
    assert store.rows[0]["privacy_level"] == "private"
    assert not parse("aerys.suggested.x", "Aerys suggested meeting Robin, who is at 12 Oak Street right now", his_own=True)[0]


def test_a_shop_she_found_is_kept_and_private():
    kept, _ = parse("aerys.told.tire_shop", "Aerys told him the tire shop is at 12 Oak Street", "The tire shop is at 12 Oak Street",
                    his_own=True)
    assert kept
    store = Store()
    assert keep(store, "aerys.told.tire_shop", "Aerys told him the tire shop is at 12 Oak Street", level="public") == "insert"
    assert store.rows[0]["privacy_level"] == "private"


@pytest.mark.parametrize("key,value", [
    ("aerys.told.where", "Aerys told him Chris is currently at 12 Oak Street"),
    ("aerys.told.where", "Aerys told him the spot is at 10.123, 20.456"),
    ("aerys.told.where", "Aerys told him he is right now in Springfield"),
    ("aerys.told.where", "Aerys told him Robin is at 12 Oak Street right now"),
    ("aerys.told.where", "Aerys told him Robin is at 12 Oak Street now"),
    ("aerys.told.where", "Aerys told him Robin is at 12 Oak St. now"),
    ("aerys.told.where", "Aerys told him Robin is at 12 Oak Street, Springfield right now"),
    ("aerys.told.where", "Aerys told him right now Robin is at 12 Oak Street"),
    ("aerys.told.where", "Aerys told him they're currently near 12 Oak Street"),
    ("aerys.view.shop", "Aerys likes the shop at 12 Oak Street"),
    ("aerys.promised.shop", "Aerys promised to call 12 Oak Street"),
])
def test_never_coordinates_or_where_anyone_is_now_from_her_lines(key, value):
    assert parse(key, value, his_own=True) == (False, {"location": 1})
    assert keep(Store(), key, value) == "skipped"


@pytest.mark.parametrize("value", ["Aerys told him the shop is at 12 oak street", "Aerys told him the shop is on oak street",
                                   "Aerys told him the shop is at 12 oak cir", "Aerys told him the shop is by oak trl.",
                                   "Aerys told him the shop address: oak cir", "Aerys told him the shop address is oak st",
                                   "Aerys told him the shop is at 12 Oak St. It is open now",
                                   "Aerys told him the shop is at 12 Oak Street, now open late",
                                   "Aerys told him the shop at 12 Oak Street is open right now"])
def test_a_place_she_found_is_private_however_it_is_written(value):
    assert parse("aerys.told.shop", value, his_own=True)[0]
    store = Store()
    assert keep(store, "aerys.told.shop", value, level="public", room_only=False) == "insert"
    assert store.rows[0]["privacy_level"] == "private"


@pytest.mark.parametrize("phone,reply", [("Elm St", "You are at 12 Elm St."), ("Elm Street", "You're on Elm St, near the park"),
                                         ("12 Elm St.", "you are at 12 elm street"), ("Marina Way", "That's Marina Way"),
                                         ("12 Elm Street, Springfield, MA 01103", "The address is 12 Elm Street."),
                                         ("Elm Ter, Springfield", "you're on elm terrace")])
def test_an_address_from_his_phone_is_known_in_any_spelling(phone, reply):
    token = LOCATION_TURN.set(set())
    try:
        mark_location_turn([phone])
        assert says_his_place(reply) and not says_his_place("The tire shop is at 12 Oak Street, Springfield, MA 01103")
    finally:
        LOCATION_TURN.reset(token)


def test_an_address_read_from_his_phone_marks_the_turn():
    token = LOCATION_TURN.set(set())
    try:
        mark_location_turn(["Elm Street", "Springfield", "34223", "home"])
        assert says_his_place("You're by Elm Street")
        assert not says_his_place("The tire shop is at 12 Oak Street, Springfield 34223")   # only the town: a shop she found
        assert service._place_marks({}, "where am I", "You're by Elm Street", None) == ["his_place_said"]
        assert service._place_marks({}, "a shop?", "12 Oak Street, Springfield") == []
    finally:
        LOCATION_TURN.reset(token)
    assert '"his_place_said"' in ex.V2_TURNS_SQL


# ── 2: places he tells her on the stick, or on his glasses ───────────────────


def group(channel, person=OWNER, **m):
    return {"person_id": person, "messages": [{"source_platform": channel, "source_thread": "t", **m}]}


@pytest.mark.parametrize("channel,his", [("portable", True), ("glasses", True), ("discord_dm", True), ("person", False),
                                         ("http", False), ("kael", False), ("aerys", False)])
def test_a_trusted_stick_and_his_own_glasses_count_as_his_telling(channel, his):
    assert ex.his_group(group(channel), OWNER) is his
    assert ex.his_group(group(channel, source_thread="kael:x"), OWNER) is False


def test_a_body_says_itself_whether_somebody_is_talking_to_it():
    from aerys_v2.tools.remember import build_remember_tool

    for talking in (True, False):
        seen = []
        tool = build_remember_tool(lambda r: seen.append(r) or "insert", key_labeler=lambda _: "event.trip", own_turn=lambda: talking)
        said_back = tool.invoke({"fact": "Staying at the Hampton until January 3"},
                                config={"configurable": {"identity": {"user_id": OWNER}, "thread_id": "body"}})
        assert said_back.startswith("Kept:") is talking and len(seen) == int(talking)

    def broken():
        raise RuntimeError("down")
    tool = build_remember_tool(lambda r: "insert", key_labeler=lambda _: "event.trip", own_turn=broken)
    config = {"configurable": {"identity": {"user_id": OWNER}, "thread_id": "body"}}
    assert tool.invoke({"fact": "Likes tea"}, config=config).startswith("Kept:")
    assert "othing was kept" in tool.invoke({"fact": "Staying at the Hampton until January 3"}, config=config)


def test_the_query_leaves_out_an_untrusted_stick_and_names_only_marked_glasses():
    sql = ex.V2_TURNS_SQL
    assert "guard_verdict IS DISTINCT FROM 'portable_untrusted'" in sql
    assert """@> '["his_glasses"]'::jsonb THEN 'glasses'""" in sql and "WHEN t.channel = 'glasses' THEN 'person'" in sql


def test_a_glasses_line_is_marked_only_when_it_is_his_own(monkeypatch):
    monkeypatch.setattr(factory, "_OWNER_ID", OWNER)
    his = {"identity": {"user_id": OWNER, "surface": "lens"}, "thread_id": f"person:{OWNER}"}
    assert service._place_marks(his, "we're at the Hampton until January 3") == ["his_glasses"]
    panel = {**his, "identity": {"user_id": OWNER}}
    wake = {**his, "identity": {**his["identity"], "platform": "wake"}}
    unsure = {**his, "identity": {**his["identity"], "voice": True, "speaker": {"id": "unknown"}}}
    kael = {**his, "thread_id": "kael:x"}
    other = {**his, "identity": {"user_id": FRIEND, "surface": "lens"}}
    for conf in (panel, wake, unsure, kael, other, {}):
        assert service._place_marks(conf, "we're at the Hampton") == []


# ── 3: a friend's own account ────────────────────────────────────────────────


def test_a_friend_with_an_account_may_tell_her_a_place_privately():
    assert ex.his_group(group("guild", FRIEND), OWNER) is True
    kept, _ = parse("basic.home", "Lives at 12 Oak Street", "I live at 12 Oak Street now", his_own=True)
    assert kept
    store = Store()
    assert keep(store, "basic.home", "Lives at 12 Oak Street", level="public", his_own=True) == "insert"
    assert store.rows[0]["privacy_level"] == "private"


def test_a_guest_without_an_id_is_never_kept():
    assert ex.his_group(group("voice", None), OWNER) is False and ex.his_group(group("guild", FRIEND), None) is False
    assert "WHERE t.person_id IS NOT NULL" in ex.V2_TURNS_SQL
    assert ex.group_by_person([{"person_id": None, "source_platform": "voice", "content": "I live at 12 Oak Street"}],
                              owner_person_id=OWNER) == []


@pytest.mark.parametrize("identity,own", [
    ({"user_id": FRIEND, "platform": "discord", "channel_kind": "dm"}, True),
    ({"user_id": FRIEND, "platform": "telegram", "channel_kind": "dm"}, True),
    ({"user_id": FRIEND, "voice": True, "speaker": {"id": "sam", "confidence": 0.9}}, True),
    ({"user_id": FRIEND, "voice": True, "speaker": {"id": "sam", "unsure": True}}, False),
    ({"user_id": FRIEND}, False),                                                # a bare /ask with somebody's id
    ({"user_id": "discord:42", "platform": "discord"}, False),                   # nobody linked
    ({"user_id": "voice-guest", "voice": True, "speaker": {"id": "unknown"}}, False),
    ({"user_id": FRIEND, "platform": "wake", "unattended": True}, False),
])
def test_whose_own_turn_may_tell_a_place(identity, own):
    assert is_his_own_turn(identity, OWNER, thread="t", said="I live at 12 Oak Street now") is own


# ── 4: a normal fact next to a code ──────────────────────────────────────────


@pytest.fixture
def jev():
    """Jev's said-code question, played by a word."""
    from aerys_v2.services import secret_guard

    asked = []
    secret_guard.set_said_check(lambda text: asked.append(text) or (0.99 if "tulip" in text else 0.01))
    yield asked
    secret_guard.set_said_check(None)


def test_the_visit_is_kept_and_the_code_is_not(jev):
    store, line = Store(), "The gate code is tulip and her parents land Sunday"
    common = dict(person_id=OWNER, context=None, event_date=None, embedding="[]", source_platform="discord_dm",
                  privacy_level="private", created_at="2026-12-28T09:00:00Z", mined_from_turn=True, source_text=line)
    assert ex.triage_memory(store, key_label="event.visit", value_text="Her parents land on Sunday",
                            content="event.visit: Her parents land on Sunday", **common) == "insert"
    for value in ("The gate code is tulip", line):
        assert ex.triage_memory(store, key_label="event.visit", value_text=value, content=f"event.visit: {value}",
                                **common) == "skipped"
    assert ex.triage_memory(store, key_label="event.visit", value_text="Her parents land on Monday",
                            content="x", **{**common, "context": "said with the code tulip"}) == "skipped"
    assert not any("tulip" in r["content"] for r in store.rows)


def test_a_key_shaped_secret_in_the_quote_alone_costs_nothing_and_in_the_fact_everything():
    secret = "the api key is sk-" + "ant-REDACTED0123456789abcdefghij"      # in two pieces: a scanner reads this file too
    assert parse("event.visit", "Her parents land on Sunday", f"{secret} and her parents land Sunday")[0]
    assert parse("event.visit", secret, secret) == (False, {"secret": 1})


def test_the_models_word_for_no_date_is_no_date():
    for word in ("null", "None", "", None):
        assert ex._compose_content({"key_label": "k", "value_text": "v", "event_date": word}) == ("k: v", None)
    assert ex._compose_content({"key_label": "k", "value_text": "v", "event_date": "Jan 3"}) == ("k: v (Jan 3)", "Jan 3")


def test_the_prompt_says_so():
    assert "keep it on its own, without the code" in ex.EXTRACTION_SYSTEM_PROMPT


# ── 5: said in the group, repeated in a DM ───────────────────────────────────


RAM = {"key_label": "vehicle.truck", "content": "vehicle.truck: Drives a Ram -- came up in the group"}


def test_a_repeat_in_private_leaves_the_rooms_fact_as_it_was():
    store = Store(RAM)
    assert keep(store, "vehicle.truck", "Drives a Ram") == "update"
    row, = store.live()
    assert row["content"] == RAM["content"] and row["privacy_level"] == "public" and row["source_platform"] == "guild"


def test_what_is_new_lands_beside_it_in_private():
    store = Store(RAM)
    assert keep(store, "vehicle.truck", "Drives a Ram with a bad transmission") == "insert"
    assert said(store, "vehicle.truck") == {("Drives a Ram", "public"), ("Drives a Ram with a bad transmission", "private")}
    # said once more with more: the private one follows, the room's never does
    keep(store, "vehicle.truck", "Drives a Ram with a bad transmission and new tires")
    assert ("Drives a Ram", "public") in said(store, "vehicle.truck") and len(store.live()) == 2
    # and the room's own repeat meets the room's row
    keep(store, "vehicle.truck", "Drives a Ram", level="public", room_only=False)
    assert ("Drives a Ram", "public") in said(store, "vehicle.truck") and len(store.live()) == 2


@pytest.mark.parametrize("value", ["No longer drives a Ram", "Drives a Tacoma", "Sold the Ram"])
def test_a_changed_fact_still_replaces_every_old_one(value):
    store = Store(RAM)
    keep(store, "vehicle.truck", "Drives a Ram with a bad transmission")
    keep(store, "vehicle.truck", value)
    left = said(store, "vehicle.truck")
    assert (value, "private") in left and ("Drives a Ram", "public") not in left


def test_a_changed_fact_with_only_the_rooms_row_replaces_it_as_before():
    store = Store(RAM)
    assert keep(store, "vehicle.truck", "Drives a Tacoma") == "replace"
    assert said(store, "vehicle.truck") == {("Drives a Tacoma", "private")}


def test_the_same_words_the_other_way_round_are_another_fact():
    assert ex.compared("Prefers coffee to tea", "Prefers tea to coffee") == "other"
    store = Store({"key_label": "preference.drink", "content": "preference.drink: Prefers tea to coffee"})
    keep(store, "preference.drink", "Prefers coffee to tea")
    assert {v for v, _ in said(store, "preference.drink")} == {"Prefers coffee to tea"}


def test_a_change_said_in_the_room_takes_the_private_twin_along_and_a_rewording_does_not():
    def both():
        store = Store({"key_label": "vehicle.truck", "content": "vehicle.truck: Drives a Ram 1500"})
        keep(store, "vehicle.truck", "Drives a Ram 1500 with a bad transmission")
        return store

    store = both()
    keep(store, "vehicle.truck", "Drives a Ram 2500", level="public", room_only=False)
    assert said(store, "vehicle.truck") == {("Drives a Ram 2500", "public")}
    red = Store({"key_label": "vehicle.truck", "content": "vehicle.truck: Drives a red truck"})
    keep(red, "vehicle.truck", "Drives a red truck with a broken radio")
    keep(red, "vehicle.truck", "Drives a blue truck", level="public", room_only=False)
    assert said(red, "vehicle.truck") == {("Drives a blue truck", "public")}
    store = both()
    keep(store, "vehicle.truck", "Owns the Ram 1500", level="public", room_only=False)
    assert ("Drives a Ram 1500 with a bad transmission", "private") in said(store, "vehicle.truck")


def test_a_name_that_looks_like_a_verb_keeps_its_meaning():
    assert ex.compared("Uses Google", "Uses Google Drive") == "repeat" and ex.compared("Uses Google Drive", "Uses Google") == "more"
    assert ex.compared("Owns a Ram", "Drives a Ram") == "repeat" and ex.compared("Uses Bing", "Uses Google") == "other"


def test_a_long_text_is_read_quickly():
    import time

    start = time.monotonic()
    for text in ("now " * 12000, "is at the " * 5000, "right now you are " * 3000):
        ex.her_told_place("aerys.told.x", [text])
    assert time.monotonic() - start < 3


def test_told_things_without_an_address_keep_the_rooms_level():
    for value in ("Aerys told him Dr. Smith is in on Mondays", "Aerys told him St. Pete is worth a day", "Aerys told him the best way is by train"):
        assert not ex.holds_place("aerys.told.x", [value]), value


def test_what_he_asks_her_to_remember_in_a_dm_follows_the_same_rule():
    from aerys_v2.tools.remember import build_remember_tool

    def kept_from(**identity):
        seen = []
        tool = build_remember_tool(lambda r: seen.append(r) or "insert", key_labeler=lambda _: "vehicle.truck", owner_person_id=OWNER)
        tool.invoke({"fact": "Drives a Ram"}, config={"configurable": {"identity": {**DM, **identity}, "thread_id": "person:x"}})
        return seen[0]

    assert kept_from()["room_only"] is True
    assert "room_only" not in kept_from(privacy_context="public", channel_kind="guild")
    assert "room_only" not in kept_from(sealed_room="room-1")


def test_private_for_what_it_says_still_tightens():
    store = Store({"key_label": "user.health", "content": "user.health: Has migraines"})
    keep(store, "user.health", "Has migraines", room_only=False)
    assert store.live()[0]["privacy_level"] == "private"


def test_an_event_said_again_in_private_stays_in_the_room_and_a_new_one_is_private():
    store = Store({"key_label": "event.concert", "content": "event.concert: Saw Electric Storm live", "event_date": "Nov 1"})
    assert keep(store, "event.concert", "Saw Electric Storm live", event_date="Nov 1") == "update"
    assert keep(store, "event.concert", "Saw Electric Storm live", event_date="Nov 20") == "insert"
    assert [(r["event_date"], r["privacy_level"]) for r in store.live()] == [("Nov 20", "private"), ("Nov 1", "public")]


def test_a_named_replace_does_not_retire_the_rooms_fact_for_more_detail():
    store = Store(RAM)
    keep(store, "vehicle.model", "Drives a Ram 1500", replace_id="m1")
    assert not store.rows[0]["dead"]
    keep(store, "vehicle.model", "Drives a Tacoma", replace_id="m1")
    assert store.rows[0]["dead"] or ("Drives a Tacoma", "private") in said(store, "vehicle.model")


# ── 6: pets and the house on the shared shelf ────────────────────────────────


@pytest.mark.parametrize("key,text", [
    ("pet.dog.meds", "The dog gets his meds at 8 pm"),
    ("pet.cat.allergy", "The cat is allergic to chicken"),
    ("pet.cat.meds", "Alex gives the cat her meds at night"),
    ("pet.cat.meds", "Alex has the cat's meds in the hall"),
    ("pet.dog.medication", "The dog gets his meds at 8 every night -- Came up while Alex described the household's daily routines."),
    ("pet.dog.meds", "The dog gets his meds at 8, and Mom gives them"),
    ("pet.cat.meds", "Alex got the meds for the cat at the vet"),
    ("pet.cat.meds", "The cat gets her meds at 8 -- came up while talking about the cat's medication"),
    # the words the real model wrote (12/28)
    ("pet.dog.medication_schedule", "The dog gets his meds at 8 every night -- Alex mentioned the dog's nightly medication "
                                    "routine while talking about household schedules."),
    ("home.pool.service_schedule", "A pool service visit comes on Tuesdays -- Alex mentioned the weekly pool service."),
    ("pet.cat.weight", "The cat was diagnosed with a thyroid illness"),
    ("home.pool.service", "The pool guy comes on Tuesdays"),
    ("home.trash", "Trash goes out to the street Tuesday night"),
    ("home.workbench", "The workbench is in the garage"),
])
def test_a_pets_and_the_houses_own_words_reach_the_shelf(key, text):
    assert hh.household_allowed(key, text)
    assert hh.read_allowed({"scope": "household", "key_label": key, "content": f"{key}: {text}"})
    assert hh.restatement_allowed(text, key_label=key)


@pytest.mark.parametrize("key,text", [
    ("pet.cat.meds", "Alex takes his meds when he feeds the cat"),
    ("pet.cat.meds", "Mom's meds are beside the cat food"),
    ("pet.cat.names", "I'm pregnant and the cats are Fern and Moss"),
    ("pet.cat.names", "The cats are Fern and Moss -- came up while talking about her therapy"),
    ("pet.cat.therapy", "The cat's therapy bill is due"),
    ("home.street", "The house is near the park"),
    ("pet.cat.vet", "My surgery is the day the cat goes to the vet"),
    ("pet.cat.care", "Alex has lung cancer and the cat sleeps on his bed"),
    # the real model's own words (12/28)
    ("pet.cat.feeding", "Mom feeds the cat every morning, after taking her blood pressure medication -- Alex mentioned the "
                        "cat's feeding routine in the same message as his mom's morning medication."),
    ("pet.cat.feeding", "Mom feeds the cat after her chemo"),
    ("pet.cat.care", "Alex has caught the cat's disease"),
    ("pet.cat.care", "Alex has stage IV cancer and the cat sleeps on his bed"),
    ("pet.cat.care", "Alex has been living with a very bad illness and the cat sleeps on his bed"),
    ("pet.cat.care", "Alex's bad back injury keeps him from lifting the cat"),
    ("pet.cat.care", "I've been sick and the cat is happy"),
    ("home.cabinet", "The meds are in the hall cabinet"),
    ("home.health", "The first aid box is in the hall"),
    ("home.gate.code", "The gate opens at dusk"),
    ("home.gate", "The gate code is tulip"),
    ("home.wifi", "The router is in the hall"),
    ("home.router", "The wifi name is Fern"),
    ("home.alarm", "The siren is loud"),
    ("home.mortgage", "The mortgage is due on the first"),
    ("home.where", "The house is on Oak Street"),
    ("home.where", "The house is at 12 Oak Street"),
    ("pet.vet.bill", "He owes the vet 400 dollars"),
    ("user.meds", "The dog gets his meds at 8 pm"),
    ("work.pet", "The dog comes to the office"),
])
def test_people_money_codes_and_wifi_stay_off_the_shelf(key, text):
    assert not hh.household_allowed(key, text)


@pytest.mark.parametrize("label,fact,on", [
    ("user.pet_meds", "The dog gets his meds at 8", True),
    ("basic.trash", "Trash goes out to the street Tuesday night", True),
    ("user.meds", "Mom takes her meds at 8", False),
    ("user.pet_care", "Alex has lung cancer and the cat sleeps on his bed", False),
])
def test_asked_on_purpose_a_pets_meds_reach_the_shelf(label, fact, on):
    from aerys_v2.services.content_privacy import classify_content_privacy
    from aerys_v2.tools.remember import build_remember_tool

    seen = []
    tool = build_remember_tool(lambda r: seen.append(r) or "insert", key_labeler=lambda _: label, owner_person_id=OWNER,
                               household_shelf=True, privacy_judge=lambda t: classify_content_privacy(t, lambda _: "public"))
    tool.invoke({"fact": fact, "household": True}, config={"configurable": {"identity": DM, "thread_id": "person:x"}})
    assert (seen[0]["scope"] == "household") is on
    assert seen[0]["key_label"].startswith(("pet.", "home.")) is on


# ── 7: what she and Kael talked about ────────────────────────────────────────


DM = {"user_id": OWNER, "platform": "discord", "channel_kind": "dm", "privacy_context": "private"}
TALK = {"id": 7, "channel": "kael", "channel_id": "", "person_id": OWNER, "display_name": "Alex", "input_text": "The backup runs at 3",
        "emitted_reply": "Good to know", "sealed_room": None, "guard_verdict": None, "degraded": [], "tool_calls": []}


def test_his_private_question_finds_her_talks_with_kael_marked_as_kaels():
    scope = rs.scope_for(DM, "person:x", kael_ok=True)
    assert "kael" in rs.history_params(scope, test_bodies=(), sealed_ids=(), since=None, until=None, limit=5)["channels"]
    assert rs.turn_allowed(TALK, scope)
    for shown in (rs.format_history([TALK], "backup", scope), rs.format_turn(TALK, scope)):
        assert "your line with Kael" in shown and "Kael: The backup runs at 3" in shown and "Alex" not in shown


@pytest.mark.parametrize("identity,thread,kael_ok", [
    (DM, "person:x", False),                                                                   # the recap, her nightly reading
    ({**DM, "channel_kind": "guild", "privacy_context": "public", "channel_id": "5"}, "person:x", True),
    ({**DM, "user_id": FRIEND}, "person:y", True),
    ({**DM, "platform": "", "voice": True, "speaker": {"id": "unknown"}}, "voice:x", True),
    (DM, "kael:x", True),
    ({"user_id": OWNER, "platform": "wake", "unattended": True, "privacy_context": "private", "wake_scope": "own"}, "w", True),
])
def test_nobody_else_and_nowhere_else(identity, thread, kael_ok):
    assert not rs.turn_allowed(TALK, rs.scope_for(identity, thread, kael_ok=kael_ok))


def test_kaels_words_count_like_a_page_she_read_never_like_his_own():
    from types import SimpleNamespace

    from aerys_v2 import outside_guard as og
    from aerys_v2.tools import recall

    sink = {}
    runtime = SimpleNamespace(config={"configurable": {"room_sink": sink}})
    recall._kaels_words(runtime, [{**TALK, "channel": "discord_dm"}])
    assert sink == {}
    recall._kaels_words(runtime, [TALK])
    request = SimpleNamespace(runtime=runtime, state={"messages": []})
    assert og.sources_for(request) == (og.KAELS_WORDS,) and og.KAELS_WORDS in og.OWN_READ_SOURCES


# ── 8: Telegram groups ───────────────────────────────────────────────────────


def test_a_telegram_group_is_a_shared_room_like_the_server():
    assert "WHEN t.channel IN ('guild', 'telegram_group') THEN 'public' ELSE 'private'" in ex.V2_TURNS_SQL
    assert rs.PUBLIC_CHANNELS == {"guild", "telegram_group"}


# ── 4 again: the stick's review inbox, when one is installed ─────────────────


def test_a_fact_said_beside_a_code_on_the_stick_skips_the_inbox_that_stores_quotes(monkeypatch, jev):
    from test_extraction import FakeConn, FakeLlm, lease_conn, row

    inbox = []
    monkeypatch.setattr(ex, "portable_quarantine_hook", lambda env=None: lambda *a: inbox.append(a[2]["source_text"]))
    for line, held in (("The gate code is tulip and her parents land Sunday", 0), ("Her parents land Sunday", 1)):
        inbox.clear()
        obs = {"key_label": "event.visit", "value_text": "Her parents land on Sunday", "source_text": line, "context": "",
               "event_date": "", "privacy_level": "public", "replaces": ""}
        write = FakeConn([("RETURNING id", [("new",)])])
        out = ex.run_live_extraction(FakeConn([("FROM memories m", [])]), lease_conn(holder="brain", routes=[
            ("FROM v2_turns", [row(OWNER, line, platform="portable", thread="portable:stick")])]), write,
            FakeLlm([json.dumps([obs])]), lambda t: [0.5], owner_person_id=OWNER)
        assert len(inbox) == held and out["sources"]["v2_turns"]["inserted"] == 1 - held
        assert "tulip" not in str(inbox) and not any("tulip" in str(p) for _, p in write.calls)


def test_what_is_only_so_today_is_not_kept_but_what_she_made_of_it_is():
    """12/30: 45 of her 64 "I told him" memories were one day's weather, meetings or shopping list, three more every morning.
    The second half is her own: advice, a decision or a promise on top of such a fact stays."""
    from aerys_v2.workers.extraction import extraction_system_prompt

    for prompt in (extraction_system_prompt(), extraction_system_prompt(household=True)):
        rule = next(line for line in prompt.splitlines() if line.startswith("- aerys.told.<subject>:"))
        assert "Not what is only so today or tomorrow" in rule and "coming up in a few days" in rule
        assert "Advice, a decision or a promise she put on top" in rule and "aerys.suggested" in rule
        assert "a list she put together for him" in rule and "the shopping or to-do list" in rule      # hers stays, his errands don't
