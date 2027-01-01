"""What the house put on his phone is in front of her when he reacts to it (owner 1/1). What these prove: the recent ones, newest first,
as information; nothing old, broken or empty; only on his own private turns; off without the setting; still one call to the house."""
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from aerys_v2 import factory, phone_notes as pn
from aerys_v2.config import Settings

NOON = 1_798_822_800.0          # 1/1/2027, 12:00 in the house
OWNER = "00000000-0000-0000-0000-000000000001"


def note(ago, title="📬 Mail's here", text="The mailbox just moved, looks like a delivery."):
    return {"title": title, "text": text, "at": NOON - ago}


def test_the_recent_ones_in_plain_words():
    out = pn.lately([note(60), note(3600, "Plug in Jolteon?", "Jolteon's at 31%\nand not plugged in."), note(4 * 3600)], now=NOON)
    assert out.splitlines() == [pn.LEAD, "- 11:59 AM: 📬 Mail's here: The mailbox just moved, looks like a delivery.", "- 11:00 AM: Plug in Jolteon?: Jolteon's at 31% and not plugged in."]


def test_never_more_than_a_few_and_never_long():
    out = pn.lately([note(i, text="word " * 100) for i in range(6)], now=NOON)
    assert len(out.splitlines()) == 1 + pn.MOST and max(map(len, out.splitlines()[1:])) < pn.CHARS + 60 and out.endswith("…")


@pytest.mark.parametrize("notes", [None, [], "x", {"a": 1}, [None, 3, "x", {}], [{"at": "x", "text": "y"}], [{"at": NOON, "text": ""}], [note(-600)], [note(4 * 3600)]])
def test_nothing_recent_or_readable_is_nothing(notes):
    assert pn.lately(notes, now=NOON) == ""


def _house(monkeypatch, asked, phone):
    class Client:
        def __init__(self, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

        def post(self, url, headers=None, json=None):
            asked.append(json["template"])
            return SimpleNamespace(status_code=200, text=globals()["json"].dumps({"rooms": [], "person": "home", "room": "Office", "city": {}, "local_zone": {}, "geocoded_state": "", "phone": phone}))
    monkeypatch.setattr(httpx, "Client", Client)
    base = dict(_env_file=None, anthropic_api_key="k", ha_token="t", ha_base_url="http://h", presence_context=True, presence_rooms="office=binary_sensor.o", presence_person_entity="person.x", owner_person_id=OWNER)
    return lambda **kw: factory.presence_fn_for(Settings(**base, **kw))


def test_only_on_his_private_turns_and_in_the_one_call(monkeypatch):
    asked = []
    make = _house(monkeypatch, asked, [{"title": "Mail's here", "text": "The mailbox just moved", "at": time.time() - 30}])
    on, me = make(phone_notes_entity="sensor.notes"), {"user_id": OWNER, "privacy_context": "private"}
    shown = factory.presence_block(me, on)
    assert pn.LEAD in shown and "Mail's here: The mailbox just moved" in shown and len(asked) == 1
    assert asked[0].endswith(", 'phone': state_attr('sensor.notes', 'notes')} | to_json }}")
    assert factory.presence_block({**me, "privacy_context": "public"}, on) == "" and factory.presence_block({**me, "user_id": "someone"}, on) == ""
    assert pn.LEAD not in factory.presence_block(me, make()) and "'phone'" not in asked[-1]
