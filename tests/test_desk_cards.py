"""Her evening heads-up as a card on his desktop (desk_cards.py)."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from aerys_v2.desk_cards import (CARD_CHARS, GIVE_UP, LOOKBACK, SHOWN, DeskCards, PostgresCardSource, card_for,
                                 desk_cards_for, heard)

NOW = datetime(2026, 12, 2, 0, 5, tzinfo=timezone.utc)            # 7:05 PM Eastern


def ago(minutes):
    return NOW - timedelta(minutes=minutes)


HEADS_UP = "[warmly] Tomorrow you have a dentist visit at **ten**. Dinner is pasta night."


# --- what is on the card ------------------------------------------------------------------------------------

def test_the_card_is_the_words_the_room_heard_with_when_she_said_them():
    card = card_for("evening", HEADS_UP, ago(3))
    assert card == {"size": "small", "importance": "normal", "from": "evening heads-up", "title": "7:02 PM",
                    "items": [{"t": "line", "text": "Tomorrow you have a dentist visit at ten. Dinner is pasta night."}]}


def test_voice_tags_and_markdown_never_reach_the_screen():
    text = heard("[softly] Rain [laughs] after **four**.\n- umbrella by the door")
    assert "[" not in text and "*" not in text and "Rain" in text and "umbrella by the door" in text


def test_a_long_heads_up_is_a_medium_card_and_clipped_at_a_word():
    long = " ".join(["word"] * 400)
    card = card_for("evening", long, ago(1))
    assert card["size"] == "medium"
    line = card["items"][0]["text"]
    assert len(line) <= CARD_CHARS + 1 and line.endswith("…") and not line[:-1].endswith(" ")


def test_only_the_evening_heads_up_is_shown():
    assert SHOWN == {"evening": "evening heads-up"}
    for source in ("brief", "welcome", "home-job", "email_watch", "ticket", "relay"):
        assert card_for(source, "Something said aloud.", ago(1)) is None


def test_nothing_is_shown_for_empty_words():
    assert card_for("evening", "  [warmly]  ", ago(1)) is None


# --- when a card is sent ----------------------------------------------------------------------------------

class Feed:
    def __init__(self, rows=None):
        self.rows, self.calls, self.fail = list(rows or []), [], False

    def __call__(self, since, now):
        self.calls.append((since, now))
        if self.fail:
            raise OSError("database down")
        return list(self.rows)


class Desk:
    def __init__(self):
        self.posts, self.fail = [], False

    def __call__(self, url, body):
        if self.fail:
            raise OSError("desktop asleep")
        self.posts.append((url, body))


def cards(feed, desk, clock=lambda: NOW):
    return DeskCards("http://desk:8377/state", feed, post=desk, clock=clock)


def test_what_was_already_said_at_start_is_never_sent():
    feed, desk = Feed([(41, "evening", HEADS_UP, ago(4))]), Desk()
    dc = cards(feed, desk)
    assert dc.tick() == [] and desk.posts == []
    assert dc.tick() == [] and desk.posts == []          # still not: it was said before this started


def test_a_new_heads_up_is_sent_once_with_its_own_id():
    feed, desk = Feed(), Desk()
    dc = cards(feed, desk)
    dc.tick()
    feed.rows = [(42, "evening", HEADS_UP, ago(0))]
    assert dc.tick() == ["sent 42"]
    assert dc.tick() == []
    assert len(desk.posts) == 1
    url, body = desk.posts[0]
    assert url == "http://desk:8377/state" and body["card"]["id"] == "reach-42"
    assert body["card"]["from"] == "evening heads-up" and set(body) == {"card"}


def test_the_read_looks_back_far_enough_for_a_row_written_after_its_time():
    feed = Feed()
    cards(feed, Desk()).tick()
    since, now = feed.calls[0]
    assert now == NOW and since == NOW - LOOKBACK and LOOKBACK >= timedelta(minutes=5)


def test_a_failed_read_changes_nothing():
    feed, desk = Feed(), Desk()
    dc = cards(feed, desk)
    feed.fail = True
    assert dc.tick() == ["failed"] and desk.posts == [] and dc.done == []
    feed.fail, feed.rows = False, [(43, "evening", HEADS_UP, NOW)]
    assert dc.tick() == ["sent 43"]


def test_a_restart_while_he_has_company_never_replays_the_card_when_it_ends():
    # 7:00 said aloud, 7:01 company set, 7:02 the brain restarts (the read is empty: company), 7:05 company ends.
    t = [NOW]
    feed, desk = Feed(), Desk()
    dc = cards(feed, desk, clock=lambda: t[0])
    assert dc.tick() == []
    t[0] = NOW + timedelta(minutes=3)
    feed.rows = [(50, "evening", HEADS_UP, NOW - timedelta(minutes=2))]
    assert dc.tick() == [] and desk.posts == []


def test_a_row_first_seen_late_is_not_posted():
    # read outage (or company) until well after she said it: no card, however recent the read
    t = [NOW]
    feed, desk = Feed(), Desk()
    dc = cards(feed, desk, clock=lambda: t[0])
    dc.tick()
    t[0] = NOW + GIVE_UP + timedelta(minutes=1)
    feed.rows = [(51, "evening", HEADS_UP, NOW + timedelta(seconds=30))]
    assert dc.tick() == ["gave up 51"] and desk.posts == []
    assert dc.tick() == []


def test_a_card_the_desktop_did_not_take_is_tried_again():
    feed, desk = Feed(), Desk()
    dc = cards(feed, desk)
    dc.tick()
    feed.rows = [(44, "evening", HEADS_UP, NOW)]
    desk.fail = True
    assert dc.tick() == ["failed 44"]
    desk.fail = False
    assert dc.tick() == ["sent 44"] and len(desk.posts) == 1


def test_a_card_the_desktop_never_takes_is_given_up_not_shown_late():
    t = [NOW]
    feed, desk = Feed(), Desk()
    dc = cards(feed, desk, clock=lambda: t[0])
    dc.tick()
    feed.rows = [(45, "evening", HEADS_UP, NOW)]
    desk.fail = True
    assert dc.tick() == ["failed 45"]
    t[0] = NOW + GIVE_UP + timedelta(seconds=1)
    assert dc.tick() == ["gave up 45"]
    desk.fail = False
    assert dc.tick() == [] and desk.posts == []


def test_a_kind_not_shown_is_passed_over_quietly():
    feed, desk = Feed(), Desk()
    dc = cards(feed, desk)
    dc.tick()
    feed.rows = [(46, "brief", "Morning.", ago(1))]
    assert dc.tick() == [] and desk.posts == []


# --- what is read -----------------------------------------------------------------------------------------

class Conn:
    def __init__(self, company_until=None, rows=()):
        self.company_until, self.rows, self.sql = company_until, list(rows), []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.sql.append((sql, params))
        if "v2_reach_prefs" in sql:
            return SimpleNamespace(fetchone=lambda: (self.company_until,))
        return SimpleNamespace(fetchall=lambda: list(self.rows))


def test_only_what_the_room_heard_is_read_under_the_away_cards_rule():
    conn = Conn(rows=[(47, "evening", HEADS_UP, ago(1))])
    out = PostgresCardSource("postgres://x", connect=lambda: conn).read(ago(10), NOW)
    assert out == [(47, "evening", HEADS_UP, ago(1))]
    sql, params = conn.sql[-1]
    for rule in ("status = 'sent'", "spoken_at >= %s", "surface LIKE 'room:%%'", "NOT text_only", "source = ANY(%s)"):
        assert rule in sql
    assert params == (ago(10), ["evening"])


def test_nothing_is_read_while_he_has_company():
    conn = Conn(company_until=NOW + timedelta(hours=1), rows=[(48, "evening", HEADS_UP, ago(1))])
    assert PostgresCardSource("postgres://x", connect=lambda: conn).read(ago(10), NOW) == []
    assert not any("v2_reachouts" in s for s, _ in conn.sql)


def test_company_that_has_ended_does_not_hold_cards():
    conn = Conn(company_until=NOW - timedelta(minutes=1), rows=[(49, "evening", HEADS_UP, ago(1))])
    assert len(PostgresCardSource("postgres://x", connect=lambda: conn).read(ago(10), NOW)) == 1


# --- arming -----------------------------------------------------------------------------------------------

def test_off_unless_switched_on_and_then_armed_only_with_the_mirror_and_a_database():
    base = dict(panel_mirror_url="http://desk:8377/state", database_url="postgres://x", desk_cards=True)
    assert isinstance(desk_cards_for(SimpleNamespace(**base)), DeskCards)
    assert desk_cards_for(SimpleNamespace(**dict(base, desk_cards=False))) is None
    assert desk_cards_for(SimpleNamespace(panel_mirror_url="http://desk:8377/state", database_url="postgres://x")) is None
    assert desk_cards_for(SimpleNamespace(**dict(base, panel_mirror_url=None))) is None
    assert desk_cards_for(SimpleNamespace(**dict(base, database_url=None))) is None


def test_the_setting_exists_and_defaults_off():
    # 12/02 19:05, the owner after the first real card: "basically a text regurgitation of what was in her chat window"
    from aerys_v2.config import Settings

    assert Settings.model_fields["desk_cards"].default is False
