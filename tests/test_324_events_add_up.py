"""#324, 12/25: for keys that add up (event.*, aerys.*), two things that are only spelled alike stay two things: the same
names, numbers and days, or a new row. Made-up people (the repo is public)."""

from __future__ import annotations

from aerys_v2.workers import extraction as ex
from aerys_v2.workers.extraction import triage_memory
from test_extraction import CHRIS, FakeConn


def write(key, old, new, *, old_date=None, new_date=None):
    conn = FakeConn([("SELECT id, content, event_date FROM memories", [("e1", f"{key}: {old}", old_date)]),
                     ("SELECT id, content FROM memories", [("e1", f"{key}: {old}")]), ("RETURNING id", [("e2",)])])
    return triage_memory(conn, person_id=CHRIS, key_label=key, value_text=new, content=f"{key}: {new}", context=None,
                         event_date=new_date, embedding="[0.1]", source_platform="discord_dm", privacy_level="private",
                         created_at="2026-12-20 15:00:00+00", mined_from_turn=True, source_text=new)


TWO_THINGS = [
    ("event.beach", "Went to the beach with Jenna", "Went to the beach with Sam"),
    ("event.lunch", "Had lunch at the diner with Mary", "Had lunch at the diner with Mark"),
    ("event.visit", "Jenna visited the beach house", "Priya visited the beach house"),
    ("event.run", "Ran 5 miles along the river", "Ran 6 miles along the river"),
    ("event.trip", "Went to the lake house in March", "Went to the lake house in May"),
    ("event.surgery", "Has knee surgery on Nov 3", "Has knee surgery on Nov 5"),
    ("event.surgery", "Has knee surgery at the clinic on Jan 6", "Has knee surgery at the clinic on 1/7"),
    ("event.surgery", "Has knee surgery at the clinic on 1/6", "Has knee surgery at the clinic on 6/1"),
    ("aerys.promised.check", "Aerys promised to look at the furnace filter again at noon", "Aerys promised to look at the furnace filter again at 12 am"),
    ("aerys.told.shift", "Aerys told him the Sunday shift is 8 to 4", "Aerys told him the Monday shift is 8 to 4"),
    ("aerys.told.shift", "Aerys told him the shift starts at 8 am", "Aerys told him the shift starts at 8 pm"),
    ("aerys.told.dogs", "Aerys told him the shelter has two dogs", "Aerys told him the shelter has three dogs"),
]
SAID_AGAIN = [
    ("event.concert", "Saw Bruno Mars at the Arena", "Saw Bruno Mars at the arena"),
    ("event.concert", "Saw The Electric Storm at the Riverfront", "Saw Electric Storm at the Riverfront"),
    ("event.concert", "Saw the band live at the park", "Watched the band live at the park"),
    ("event.beach", "Went to the beach with Jenna's sister", "Went to the beach with Jenna\u2019s sister"),
    ("event.surgery", "Has knee surgery on November 3rd", "Has knee surgery on Nov 3"),
    ("event.surgery", "Has knee surgery on Nov 3", "Has knee surgery on Nov 3, 2026"),
    ("event.surgery", "Has knee surgery on Jan 6", "Has knee surgery on 1/6"),
    ("event.surgery", "Has knee surgery on Jan 6", "Has knee surgery on 6 January"),
    ("event.surgery", "Has knee surgery at the clinic downtown on Jan 6, 2027", "Has knee surgery at the clinic downtown on 1/6/27"),
    ("aerys.promised.check", "Aerys promised to look at the furnace filter again at noon", "Aerys promised to look at the furnace filter again at 12 pm"),
    ("aerys.promised.check", "Aerys promised to look at the furnace filter again at midnight", "Aerys promised to look at the furnace filter again at 12 am"),
    ("event.dogs", "Adopted two dogs in Ohio", "Adopted 2 dogs in Ohio"),
    ("event.dinner", "Booked a table for two on Friday", "Booked a table for 2 on Fri"),
    ("aerys.told.shift", "Aerys told him the Sunday shift is 8 AM - 4 PM", "Aerys told him the Sunday shift is 8:00 am - 4:00 pm"),
    ("aerys.promised.furnace", "Aerys promised to check the furnace part by noon", "Aerys promised she'd check the furnace part by noon"),
]


def test_two_events_spelled_alike_are_two_rows_and_the_same_one_said_again_is_one():
    assert all(ex.values_similar(old, new) for _, old, new in TWO_THINGS), "the spelling alone calls these the same"
    assert [i for i in TWO_THINGS if write(*i) != "insert"] == []
    assert [i for i in SAID_AGAIN if write(*i) != "update"] == []


def test_an_undated_event_beside_a_dated_one_with_somebody_else_is_written():
    assert write("event.concert", "Went to the concert with Jenna", "Went to the concert with Sam", old_date="Nov 1") == "insert"
    assert write("event.concert", "Went to the concert with Jenna", "Went to the concert with Jenna", old_date="Nov 1") == "update"


def test_a_fact_with_one_current_value_still_goes_by_its_spelling():
    key, old, new = "work.shift", "Works the Sunday shift from 8 to 4", "Works the Monday shift from 8 to 4"
    assert not ex.same_particulars(old, new) and write(key, old, new) == "update"
