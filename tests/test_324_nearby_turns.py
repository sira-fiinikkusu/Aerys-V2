"""#324, 12/25: a turn that looked up where he is. Such a turn used to vanish whole, from her memory and from her history
search, and took his news with it ("Any good tacos near me? By the way, I got the promotion."). Now his line is read like
any other, and only her reply, which can hold his live position, stays out everywhere. Made-up places (the repo is public)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from aerys_v2.services import recall_search as rs
from aerys_v2.sleep import SECOND_LINES_SQL
from aerys_v2.workers import extraction as ex
from test_extraction import CHRIS, FakeConn, FakeLlm, lease_conn, row
from test_recall_search import ALEX, CHRIS as OWNER, ROOM, Conn, as_row, db, dm, guild, history_tool, runtime, strict_conn, turn

NEARBY = "where_is_chris_nearby"
TACOS = "Any good tacos near me? By the way, I got the promotion."
HERE = "You're two blocks from Example Taqueria on Sample Street."


def test_history_finds_his_line_of_a_nearby_turn_and_never_her_reply():
    near = turn(TACOS, HERE, tools=[NEARBY])
    out = history_tool(strict_conn([near])).func(runtime=runtime(dm()), query="promotion")
    assert "I got the promotion" in out
    assert "Taqueria" not in out and "Sample Street" not in out and rs.REPLY_WITHHELD in out


def test_reading_that_turn_whole_or_from_the_room_shows_no_position_either():
    class OneTurn(Conn):
        def execute(self, sql, params=None):
            got = super().execute(sql, params)
            got.fetchone = lambda: next(iter(got.fetchall()), None)
            return got

    near = turn(TACOS, HERE, tools=[NEARBY])
    out = history_tool(OneTurn({rs.HISTORY_TURN_SQL: [as_row(near)]})).func(runtime=runtime(dm()), turn=1)
    assert "I got the promotion" in out and "Sample Street" not in out
    in_room = turn(TACOS, HERE, tools=[NEARBY], channel="guild", channel_id=ROOM)
    out = history_tool(strict_conn([in_room])).func(runtime=runtime(guild(ALEX)), query="tacos")
    assert "I got the promotion" in out and "Sample Street" not in out


def test_her_second_spoken_line_on_a_nearby_turn_stays_out_and_another_turns_does_not():
    near = turn(TACOS, "Let me look.", tools=[NEARBY], channel="voice", channel_id="satellite-1") | {"id": 7}
    other = turn("what's on Friday", "Let me look.", channel="voice", channel_id="satellite-1") | {"id": 8}
    conn = Conn({rs.HISTORY_STRICT_SQL: [as_row(near), as_row(other)],
                 SECOND_LINES_SQL: [(7, HERE, "action"), (8, "Dinner with Sam at six.", "action")]})
    out = history_tool(conn).func(runtime=runtime(dm()), query="look")
    assert "I got the promotion" in out and "Sample Street" not in out and "Dinner with Sam at six." in out
    assert [p["ids"] for s, p in conn.calls if s == SECOND_LINES_SQL] == [[8]]


def test_the_database_never_hands_her_nearby_reply_over_or_matches_on_it():
    for sql in (rs.HISTORY_STRICT_SQL, rs.HISTORY_LOOSE_SQL, rs.HISTORY_DATES_SQL, rs.HISTORY_TURN_SQL):
        table, search = sql.split("FROM v2_turns v", 1)
        assert '@> \'[{"name":"where_is_chris_nearby"}]\'::jsonb THEN NULL' in table
        assert NEARBY not in search and "v.emitted_reply" not in search


def test_her_nightly_note_and_her_recap_still_leave_a_nearby_turn_out():
    from aerys_v2.sleep import day_turns
    from aerys_v2.tools.recall import build_recap_recent_tool

    now = datetime.now(timezone.utc)
    near, other = (turn(TACOS, None, tools=[NEARBY], at=now) | {"id": 7}, turn("lights off", "Done.", at=now) | {"id": 8})
    conn = Conn({rs.HISTORY_DATES_SQL: [as_row(near), as_row(other)], SECOND_LINES_SQL: [(7, HERE, "action")]})
    assert [t["id"] for t in day_turns(conn, OWNER, now.date())] == [8]
    out = build_recap_recent_tool(db(conn)).func(runtime=runtime(dm()))
    assert "lights off" in out and "tacos" not in out and "Sample Street" not in out
    assert rs.turn_allowed(near, rs.scope_for(dm()))     # it is the search alone that finds it now


def test_his_news_on_a_nearby_turn_becomes_a_memory():
    # The query itself leaves her reply out (test_location_168); the row comes back with his line and no reply.
    assert NEARBY not in ex.V2_TURNS_SQL.split("FROM v2_turns t")[1]
    fact = {"key_label": "work.promotion", "value_text": "Got the promotion", "source_text": "I got the promotion"}
    staging = lease_conn(holder="brain", routes=[("FROM v2_turns", [row(CHRIS, TACOS, platform="discord_dm")])])
    write, llm = FakeConn([("RETURNING id", [("n1",)]), ("FROM memories", [])]), FakeLlm([json.dumps([fact])])
    ex.run_live_extraction(FakeConn(), staging, write, llm, lambda t: [0.5])
    written = [p for s, p in write.calls if s.lstrip().startswith("INSERT INTO memories")]
    assert [p["key_label"] for p in written] == ["work.promotion"] and "[Aerys]" not in llm.calls[0][1]
