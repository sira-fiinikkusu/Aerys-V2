"""While he was out (desk_away.py): what her desktop may show when someone sits down at his desk."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from aerys_v2.desk_away import (EMPTY, LINE_CHARS, MAX_AWAY, MAX_LINES, PostgresAwaySource, away_for, clip_line,
                                since_from, summary)
from test_desk_door import AUTH, Heard, door

NOW = datetime(2026, 11, 29, 16, 0, tzinfo=timezone.utc)          # 11:00 AM Eastern


def ago(minutes):
    return NOW - timedelta(minutes=minutes)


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


def test_nothing_from_before_the_room_emptied_and_never_more_than_a_handful():
    rows = [("home-job", f"Job {i} finished.", ago(i)) for i in range(1, 12)]
    out = summary(rows, 0, 0, False, since=ago(8), now=NOW)
    assert len(out["lines"]) == MAX_LINES and out["lines"][0]["text"] == "Job 1 finished."
    assert all(int(l["text"].split()[1]) <= 8 for l in out["lines"])


def test_with_company_set_the_card_holds_nothing_at_all():
    rows = [("home-job", "A private job finished.", ago(5))]
    assert summary(rows, 3, 2, True, since=ago(60), now=NOW) == EMPTY


def test_a_long_line_is_clipped_at_a_word_and_an_empty_one_is_left_out():
    long = "word " * 80
    assert len(clip_line(long)) <= LINE_CHARS + 1 and clip_line(long).endswith("…")
    assert clip_line("  two   spaces\nand a break ") == "two spaces and a break"
    out = summary([("home-job", "   ", ago(1)), ("home-job", None, ago(2))], 0, 0, False, ago(10), NOW)
    assert out["lines"] == []


def test_how_long_the_room_was_empty_is_taken_from_the_desktop_but_bounded():
    assert since_from(600, NOW) == NOW - timedelta(seconds=600)
    assert since_from("600", NOW) == NOW - timedelta(seconds=600)
    assert since_from(10 ** 9, NOW) == NOW - MAX_AWAY                               # never further back than a day
    for bad in (None, "", "soon", -5, 0, float("nan")):
        assert since_from(bad, NOW) == NOW, bad                                     # unreadable: nothing is shown


class Conn:
    def __init__(self, company_until=None, rows=(), waiting=0, approvals=0):
        self.company_until, self.rows, self.waiting, self.approvals, self.asked = company_until, list(rows), waiting, approvals, []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, args=()):
        self.asked.append((sql, args))
        if "v2_reach_prefs" in sql:
            return SimpleNamespace(fetchone=lambda: (self.company_until,))
        if "v2_approvals" in sql:
            return SimpleNamespace(fetchone=lambda: (self.approvals,))
        if "status = 'queued'" in sql:
            return SimpleNamespace(fetchone=lambda: (self.waiting,))
        return SimpleNamespace(fetchall=lambda: self.rows)


def test_the_source_asks_only_for_what_was_spoken_and_never_for_text_only_rows():
    conn = Conn(rows=[("home-job", "Done at home.", ago(5))], waiting=1, approvals=2)
    out = PostgresAwaySource("unused", approver=lambda: 4242, connect=lambda: conn).read(ago(30), NOW)
    assert [l["text"] for l in out["lines"]] == ["Done at home."] and out["waiting"] == 1 and out["approvals"] == 2
    spoken_sql, spoken_args = next(x for x in conn.asked if "spoken_at >=" in x[0])
    assert "NOT text_only" in spoken_sql and "status = 'sent'" in spoken_sql and "detail" not in spoken_sql
    assert spoken_args[0] == ago(30) and "brief" not in spoken_args[1] and "home-job" in spoken_args[1]
    approval_args = next(x for x in conn.asked if "v2_approvals" in x[0])[1]
    assert approval_args == (NOW, "4242")


def test_with_company_set_nothing_else_is_even_read():
    conn = Conn(company_until=NOW + timedelta(hours=2), rows=[("home-job", "x", ago(1))], waiting=5, approvals=5)
    assert PostgresAwaySource("unused", connect=lambda: conn).read(ago(30), NOW) == EMPTY
    assert len(conn.asked) == 1
    over = Conn(company_until=NOW - timedelta(minutes=1), rows=[("home-job", "x", ago(1))])
    assert len(PostgresAwaySource("unused", connect=lambda: over).read(ago(30), NOW)["lines"]) == 1


def test_anything_that_goes_wrong_is_an_empty_card_never_an_error(monkeypatch):
    import aerys_v2.desk_away as da

    class Broken:
        def __init__(self, *a, **k):
            pass

        def read(self, since, now):
            raise ConnectionError("database away")

    monkeypatch.setattr(da, "PostgresAwaySource", Broken)
    fn = away_for(SimpleNamespace(database_url="postgresql://x/y", approvals_owner_discord_id="1"), clock=lambda: NOW)
    assert fn(600) == EMPTY
    assert away_for(SimpleNamespace(database_url=None)) is None


# --- the door ---------------------------------------------------------------------------------------------

def test_the_desk_key_reads_the_card_and_what_the_desktop_said_is_passed_on():
    seen = []
    client = door(Heard(), desk_away_fn=lambda ago_s: (seen.append(ago_s), {"lines": [], "waiting": 0, "approvals": 1,
                                                                            "away_s": 600})[1])
    r = client.get("/desk/away?ago=600", headers=AUTH)
    assert r.status_code == 200 and r.json()["approvals"] == 1 and seen == ["600"]


def test_no_key_a_wrong_key_or_her_other_key_reads_nothing():
    called = []
    client = door(Heard(), desk_away_fn=lambda ago_s: called.append(ago_s) or {})
    assert client.get("/desk/away?ago=600").status_code == 401
    assert client.get("/desk/away?ago=600", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/desk/away?ago=600", headers={"Authorization": "Bearer api-token"}).status_code == 401
    assert called == []


def test_unarmed_it_says_so_and_a_door_with_no_key_stays_shut():
    assert door(Heard()).get("/desk/away?ago=600", headers=AUTH).status_code == 503
    assert door(Heard(), key=None, desk_away_fn=lambda a: {}).get("/desk/away", headers=AUTH).status_code == 503
