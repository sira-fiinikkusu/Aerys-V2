"""While he was out (desk_away.py): what her desktop shows when he is back at his desk."""
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from aerys_v2.desk_away import (EMPTY, LINE_CHARS, MAX_AWAY, MAX_LINES, DeskReturn, PostgresAwaySource, clip_line,
                                desk_return_for, room_reader_for, summary)

NOW = datetime(2026, 11, 29, 16, 0, tzinfo=timezone.utc)          # 11:00 AM Eastern


def ago(minutes):
    return NOW - timedelta(minutes=minutes)


# --- what may be on the card ------------------------------------------------------------------------------

def test_only_what_she_said_aloud_on_her_own_is_listed_newest_first():
    rows = [("home-job", "Wordle 1,989 4/6, solved in four guesses.", ago(28)),
            ("wakeup", "The dryer finished.", ago(10)),
            ("brief", "Morning. Your first meeting is at nine.", ago(40)),          # a greeting: never
            ("welcome", "Welcome home.", ago(5)),
            ("email", "An email arrived.", ago(3))]                                  # not a kind the card shows
    out = summary(rows, waiting=2, approvals=1, company=False, since=ago(60), now=NOW)
    assert [(l["kind"], l["at"], l["text"]) for l in out["lines"]] == [
        ("check", "10:50 AM", "The dryer finished."), ("job", "10:32 AM", "Wordle 1,989 4/6, solved in four guesses.")]
    assert out["waiting"] == 2 and out["approvals"] == 1 and out["away_s"] == 3600


def test_nothing_from_before_he_left_is_listed():
    rows = [("home-job", "After he left.", ago(5)), ("home-job", "Before he left.", ago(30))]
    out = summary(rows, 0, 0, False, since=ago(10), now=NOW)
    assert [l["text"] for l in out["lines"]] == ["After he left."]


def test_never_more_than_a_handful():
    rows = [("home-job", f"Job {i} finished.", ago(i)) for i in range(1, 12)]
    out = summary(rows, 0, 0, False, since=ago(60), now=NOW)
    assert len(out["lines"]) == MAX_LINES and out["lines"][0]["text"] == "Job 1 finished."


def test_with_company_set_the_card_holds_nothing_at_all():
    assert summary([("home-job", "A private job finished.", ago(5))], 3, 2, True, since=ago(60), now=NOW) == EMPTY


def test_the_card_shows_what_the_room_heard_not_what_was_written():
    # A link's address is never spoken, so it is never shown.
    out = summary([("home-job", "The guide is at https://example.test/private/path and [the notes](https://example.test/n).",
                    ago(5))], 0, 0, False, ago(60), NOW)
    assert "example.test" not in out["lines"][0]["text"] and "the notes" in out["lines"][0]["text"]


def test_a_long_line_is_clipped_at_a_word_and_an_empty_one_is_left_out():
    long = "word " * 80
    assert len(clip_line(long)) <= LINE_CHARS + 1 and clip_line(long).endswith("…")
    assert clip_line("  two   spaces\nand a break ") == "two spaces and a break"
    rows = [("home-job", "   ", ago(1)), ("home-job", None, ago(2)), ("home-job", "No time on it.", None)]
    assert summary(rows, 0, 0, False, ago(10), NOW)["lines"] == []


class Conn:
    def __init__(self, company_until=None, rows=(), waiting=0, approvals=0, prefs=True):
        self.company_until, self.rows, self.waiting, self.approvals = company_until, list(rows), waiting, approvals
        self.prefs, self.asked = prefs, []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, args=()):
        self.asked.append((sql, args))
        if "v2_reach_prefs" in sql:
            return SimpleNamespace(fetchone=lambda: (self.company_until,) if self.prefs else None)
        if "v2_approvals" in sql:
            return SimpleNamespace(fetchone=lambda: (self.approvals,))
        if "status = 'queued'" in sql:
            return SimpleNamespace(fetchone=lambda: (self.waiting,))
        return SimpleNamespace(fetchall=lambda: self.rows)


def test_the_source_reads_only_lines_said_on_a_speaker_in_a_room_of_the_house():
    conn = Conn(rows=[("home-job", "Done at home.", ago(5))], waiting=1, approvals=2)
    out = PostgresAwaySource("unused", approver=lambda: 4242, connect=lambda: conn).read(ago(30), NOW)
    assert [l["text"] for l in out["lines"]] == ["Done at home."] and out["waiting"] == 1 and out["approvals"] == 2
    sql, args = next(x for x in conn.asked if "spoken_at >=" in x[0])
    # A line that went to his phone or a note display is "spoken" to the desk but the house never heard it.
    assert "surface LIKE 'room:%%'" in sql and "NOT text_only" in sql and "status = 'sent'" in sql
    assert "detail" not in sql                                                # the text that followed is never read
    assert args[0] == ago(30) and "brief" not in args[1] and "welcome" not in args[1] and "home-job" in args[1]
    assert next(x for x in conn.asked if "v2_approvals" in x[0])[1] == (NOW, "4242")


def test_her_welcome_home_about_to_be_said_is_not_something_held_for_him():
    # 12/12 13:41: the card was read in the 14 s between her hello being queued and said, and showed it as held.
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE v2_reachouts (source TEXT, status TEXT, expires_at TEXT)")

    class Queue(Conn):
        def execute(self, sql, args=()):
            if "status = 'queued'" in sql:                    # the real count, run on real rows
                return db.execute(sql.replace("%s", "?"), [str(a) for a in args])
            return super().execute(sql, args)

    def waiting():
        return PostgresAwaySource("unused", connect=Queue).read(ago(30), NOW)["waiting"]

    db.execute("INSERT INTO v2_reachouts VALUES ('welcome', 'queued', ?)", (str(NOW + timedelta(hours=1)),))
    assert waiting() == 0
    db.executemany("INSERT INTO v2_reachouts VALUES (?, ?, ?)", [
        ("home-job", "queued", None), ("brief", "queued", str(NOW + timedelta(hours=1))),
        ("wakeup", "queued", str(ago(1))), ("home-job", "sent", None)])        # one expired, one already said
    assert waiting() == 2                                     # what is really held is still counted


def test_with_company_set_nothing_else_is_even_read_and_no_settings_row_is_not_company():
    conn = Conn(company_until=NOW + timedelta(hours=2), rows=[("home-job", "x", ago(1))], waiting=5, approvals=5)
    assert PostgresAwaySource("unused", connect=lambda: conn).read(ago(30), NOW) == EMPTY
    assert len(conn.asked) == 1
    for quiet in (Conn(company_until=NOW - timedelta(minutes=1), rows=[("home-job", "x", ago(1))]),
                  Conn(prefs=False, rows=[("home-job", "x", ago(1))])):
        assert len(PostgresAwaySource("unused", connect=lambda q=quiet: q).read(ago(30), NOW)["lines"]) == 1


def test_an_approver_lookup_that_fails_counts_only_what_is_addressed_to_no_one():
    def boom():
        raise RuntimeError("identities away")

    conn = Conn(approvals=1)
    PostgresAwaySource("unused", approver=boom, connect=lambda: conn).read(ago(30), NOW)
    assert next(x for x in conn.asked if "v2_approvals" in x[0])[1] == (NOW, "")


# --- when the card goes: his phone's room, read in her brain ------------------------------------------------

class Desk:
    """His settled room as the house reports it, what happened, and the desktop's listener."""

    def __init__(self, room="office", card=None):
        self.now, self.room, self.changed = NOW, room, NOW - timedelta(hours=3)
        self.card = card if card is not None else {"lines": [{"kind": "job", "at": "10:32 AM", "text": "Done."}],
                                                    "waiting": 0, "approvals": 0, "away_s": 0}
        self.posts, self.asked, self.down, self.room_fails, self.summary_fails = [], [], False, False, False

    def read_room(self):
        if self.room_fails:
            raise ConnectionError("the house is away")
        return self.room, self.changed

    def read_summary(self, since, now):
        if self.summary_fails:
            raise ConnectionError("database away")
        self.asked.append((since, now))
        return dict(self.card)

    def post(self, url, body):
        if self.down:
            raise ConnectionError("desktop dark")
        self.posts.append((url, body))

    def go(self, room, minutes=0):
        if room != self.room:
            self.changed = self.now + timedelta(minutes=minutes)
        self.room = room
        self.now += timedelta(minutes=minutes)

    def watcher(self, away=15):
        return DeskReturn("http://desk/state", self.read_room, self.read_summary, room="office",
                          away=timedelta(minutes=away), post=self.post, clock=lambda: self.now)


def test_the_card_goes_when_his_phone_settles_back_in_the_office_after_long_enough_elsewhere():
    d = Desk(); w = d.watcher()
    assert w.tick() == "there" and d.posts == []
    d.go("kitchen"); left = d.now
    assert w.tick() == "away"
    d.go("kitchen", 40); assert w.tick() == "away"
    d.go("office")
    assert w.tick() == "back: sent"
    assert d.posts == [("http://desk/state", {"away": d.card})]
    assert d.asked == [(left, d.now)]                         # everything since he left the desk's room
    assert w.tick() == "there" and len(d.posts) == 1          # once


def test_a_short_trip_is_no_absence():
    d = Desk(); w = d.watcher()
    w.tick(); d.go("kitchen"); w.tick(); d.go("office", 5)
    assert w.tick() == "there" and d.posts == [] and d.asked == []


def test_nothing_happened_nothing_is_sent(caplog):
    d = Desk(card={"lines": [], "waiting": 0, "approvals": 0, "away_s": 0}); w = d.watcher()
    w.tick(); d.go("bedroom"); w.tick(); d.go("office", 60)
    with caplog.at_level("INFO", logger="aerys_v2.desk_away"):
        assert w.tick() == "back: nothing to show" and d.posts == []
    # a card that stays down is said in the log, so it can be told from one that broke
    assert [r.getMessage() for r in caplog.records] == ["desk return: back after 60 min, nothing to show"]
    assert w.tick() == "there"
    held = Desk(card={"lines": [], "waiting": 1, "approvals": 0, "away_s": 0}); w2 = held.watcher()
    w2.tick(); held.go("bedroom"); w2.tick(); held.go("office", 60)
    assert w2.tick() == "back: sent"                          # a count alone is something to show


def test_started_while_he_is_already_elsewhere_the_houses_own_time_of_leaving_is_used():
    d = Desk(room="away"); d.changed = NOW - timedelta(hours=2); w = d.watcher()
    assert w.tick() == "away"
    d.room = "office"; d.now += timedelta(minutes=1)
    assert w.tick() == "back: sent" and d.asked[0][0] == NOW - timedelta(hours=2)


def test_started_while_he_is_at_his_desk_nothing_is_sent():
    d = Desk(); w = d.watcher()
    for _ in range(3):
        assert w.tick() == "there"
    assert d.posts == [] and d.asked == []


def test_a_very_long_absence_is_read_no_further_back_than_a_day():
    d = Desk(room="away"); d.changed = NOW - timedelta(days=9); w = d.watcher()
    w.tick(); d.room = "office"
    w.tick()
    assert d.asked[0][0] == d.now - MAX_AWAY


def test_a_dark_desktop_gets_the_same_card_when_it_is_back_and_only_once():
    d = Desk(); w = d.watcher()
    w.tick(); d.go("kitchen"); w.tick(); d.go("office", 30)
    d.down = True
    assert w.tick() == "failed" and w.tick() == "failed" and d.posts == []
    d.down = False
    assert w.tick() == "back: sent" and len(d.posts) == 1 and len(d.asked) == 1      # read once, sent once
    assert w.tick() == "there"


def test_if_he_leaves_again_before_the_desktop_took_it_the_card_is_dropped_for_the_longer_absence():
    d = Desk(); w = d.watcher()
    w.tick(); d.go("kitchen"); w.tick(); d.go("office", 30)
    d.down = True; assert w.tick() == "failed"
    d.down = False; d.go("garage"); assert w.tick() == "away"
    d.go("office", 20)
    assert w.tick() == "back: sent" and len(d.posts) == 1


def test_a_house_that_cannot_say_where_he_is_decides_nothing():
    d = Desk(); w = d.watcher()
    w.tick(); d.go("kitchen"); w.tick()
    for unknown in ("", "unknown", "unavailable"):
        d.room = unknown; d.now += timedelta(minutes=30)
        assert w.tick() == "failed"
    d.room_fails = True; assert w.tick() == "failed"
    d.room_fails = False; d.room = "office"
    assert w.tick() == "back: sent"                           # the absence was kept through the gap


def test_a_failed_read_of_what_happened_is_tried_again_not_lost():
    d = Desk(); w = d.watcher()
    w.tick(); d.go("kitchen"); w.tick(); d.go("office", 30)
    d.summary_fails = True; assert w.tick() == "failed"
    d.summary_fails = False; assert w.tick() == "back: sent"


def test_the_room_is_read_with_one_template_call_and_the_time_it_changed():
    seen = {}

    def post(url, headers, body):
        seen.update(url=url, auth=headers["Authorization"], template=body["template"])
        return SimpleNamespace(raise_for_status=lambda: None,
                               text='{"room": "office", "changed": ["2026-11-29T15:10:00+00:00"]}')

    settings = SimpleNamespace(presence_settled_entity="sensor.his_settled_room", ha_base_url="http://ha.example/",
                               ha_token=SimpleNamespace(get_secret_value=lambda: "tok"))
    room, changed = room_reader_for(settings, post=post)()
    assert room == "office" and changed == datetime(2026, 11, 29, 15, 10, tzinfo=timezone.utc)
    assert seen["url"] == "http://ha.example/api/template" and seen["auth"] == "Bearer tok"
    assert "sensor.his_settled_room" in seen["template"]


def test_it_arms_only_with_everything_it_needs_and_the_switch_on():
    on = dict(desk_away=True, panel_mirror_url="http://desk/state", ha_token=SimpleNamespace(get_secret_value=lambda: "t"),
              ha_base_url="http://ha", database_url="postgresql://x/y", presence_settled_entity="sensor.room",
              desk_away_room="Office", desk_away_minutes=20, approvals_owner_discord_id="1")
    w = desk_return_for(SimpleNamespace(**on))
    assert w is not None and w.room == "office" and w.away == timedelta(minutes=20) and w.url == "http://desk/state"
    for off in (dict(desk_away=False), dict(panel_mirror_url=None), dict(ha_token=None), dict(database_url=None),
                dict(presence_settled_entity="")):
        assert desk_return_for(SimpleNamespace(**{**on, **off})) is None, off


def test_the_desk_key_can_still_read_nothing():
    from test_desk_door import AUTH, Heard, door

    assert door(Heard()).get("/desk/away", headers=AUTH).status_code == 404


def test_her_evening_heads_up_is_listed_as_a_heads_up_and_voice_tags_never_reach_the_screen():
    rows = [("evening", "[warmly] Tomorrow is light: nothing before noon. [laughs] Dinner is on you.", ago(20))]
    out = summary(rows, 0, 0, False, since=ago(60), now=NOW)
    assert [(l["kind"], l["text"]) for l in out["lines"]] == [("heads-up", "Tomorrow is light: nothing before noon. Dinner is on you.")]

