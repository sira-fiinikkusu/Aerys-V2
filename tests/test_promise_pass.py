"""#337, her design (12/22): a short nightly pass over what she said she'd do, her standing ones kept apart."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from aerys_v2 import followups as fu
from aerys_v2 import promise_pass as pp
from aerys_v2 import sleep as sl
from aerys_v2.tools import promises as pm
from test_d100_sleep import ME, ReflectDb, turn
from test_recall_search import dm, runtime

STORM, BAND, TATTOO, PLAIN = ("aaaaaaaa-1111-4111-8111-111111111111", "bbbbbbbb-2222-4222-8222-222222222222",
                              "cccccccc-3333-4333-8333-333333333333", "dddddddd-4444-4444-8444-444444444444")
DAY = date(2026, 12, 16)
SAID = datetime(2026, 12, 14, 1, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 12, 17, 8, 30, tzinfo=timezone.utc)          # 03:30 Eastern, the night after
TOLD = 'The day:\n10:00 (discord) He said: heading out\n  You answered: The band is on by now, I hope it went smoothly.'
OPEN = [(STORM, "aerys.promised.storm_checks: Aerys promised to check for storms through Dec 15 -- he asked", "Dec 15, 2026", SAID),
        (BAND, "aerys.promised.banding: Aerys said she'll remind him before the banding", "Dec 16", SAID),
        (TATTOO, "aerys.promised.tattoo: Aerys promised to check in about the tattoo", "Dec 23, 2026", SAID)]
STANDING = [(PLAIN, "aerys.standing.plain: Aerys said she will tell him plainly what works -- on Dec 19", None, SAID)]


class Db:
    def __init__(self, open_rows=OPEN, standing=STANDING, wakeups=(), tickets=(), checkins=(), jobs=(), broken=()):
        self.rows = {pm.OPEN_SQL: list(open_rows), pm.STANDING_SQL: list(standing), pp.WAKEUPS_SQL: list(wakeups),
                     pp.TICKETS_SQL: list(tickets), pp.CHECKINS_SQL: list(checkins),
                     getattr(pp, "JOBS_SQL", "jobs"): list(jobs)}
        self.broken, self.closed, self.sql = broken, [], []

    def execute(self, sql, params=None):
        self.sql.append(sql)
        if sql in self.broken:
            raise RuntimeError("no such table")
        if sql == pm.CLOSE_SQL:
            self.closed.append((params["id"], params["tag"]))
            return SimpleNamespace(fetchone=lambda: (params["id"],))
        return SimpleNamespace(fetchall=lambda: self.rows.get(sql, []), fetchone=lambda: None)


def db(conn):
    @contextmanager
    def connect():
        yield conn
    return connect


class Model:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.answer)


WAKE = [(SAID, "check for storms every 30 minutes", "ended", 61, SAID + timedelta(days=1),
         {"outcome": "quiet", "summary": "No warnings for the county tonight."})]


def agrees(promise, words, line):
    return True


def look(answer, conn=None, store=None, day=DAY, told=TOLD, done=agrees):
    conn, model = conn or Db(wakeups=WAKE), Model(answer)
    return pp.look_back(db(conn), db(conn), ME, day, told, model=model, done=done, ask=store,
                        clock=lambda: NIGHT), conn, model


def test_one_the_record_shows_done_is_kept_and_one_she_cant_tell_stays_open_and_is_said():
    note, conn, model = look('[aaaaaaaa] KEPT | watch for storms | "over; ran 61 times"\n[bbbbbbbb] OPEN | remind you before the banding | no sign of a reminder')
    assert conn.closed == [(STORM, "promise:kept")]
    assert note == ("My promises:\n- Kept: watch for storms.\n"
                    "- Still open: remind you before the banding (no sign of a reminder).")
    assert "check for storms every 30 minutes -> over; ran 61 times" in model.calls[0][1].content


def test_one_for_a_day_that_hasnt_come_isnt_even_looked_at():
    note, conn, model = look('[cccccccc] KEPT | "I hope it went smoothly"')
    assert "tattoo" not in model.calls[0][1].content and "tattoo" not in note and conn.closed == []
    note, conn, model = look('[cccccccc] KEPT | "I hope it went smoothly"', day=date(2026, 12, 23))
    assert conn.closed == [(TATTOO, "promise:kept")]


@pytest.mark.parametrize("quote", ['"check for storms every 30 minutes"',        # that it was set is not that it was done
                                   '"I reminded him at nine and he left"', '""', '"went"', "", '"ran 61 times, all quiet"'])
def test_kept_without_its_words_in_the_record_stays_open(quote):
    note, conn, _ = look(f"[aaaaaaaa] KEPT | {quote}")
    assert conn.closed == [] and "Still open: check for storms" in note and "couldn't point to where" in note


def test_real_words_that_only_make_the_promise_again_never_close_it():
    """12/16, replayed: the banding reminder was marked kept on the brief that said it would come."""
    told = "The day:\n08:00 You told him, unasked: I'll nudge you about the banding at four.\n15:13 (dm) He said: heading out"
    asked = []

    def reader(promise, words, line):
        asked.append((words, line))
        return False
    answer = '[bbbbbbbb] KEPT | remind you before the banding | "I\'ll nudge you about the banding at four"'
    note, conn, _ = look(answer, told=told, done=reader)
    assert conn.closed == [] and "Still open: remind you before the banding" in note
    assert asked == [("I'll nudge you about the banding at four", told.splitlines()[1])]
    note, conn, _ = look(answer, told=told, done=lambda *_: None)          # no reader tonight
    assert conn.closed == [] and "couldn't get that checked tonight" in note


def test_the_second_reader_is_wired_and_a_low_answer_is_no():
    from aerys_v2.sleep import DONE_AT, QUESTIONS, Judge
    client = SimpleNamespace(system_one=lambda state, questions, model: SimpleNamespace(
        answers={"promise_done": SimpleNamespace(noul=0.4)}))
    assert Judge(client, budget=5).ask("promise_done", {}) == 0.4 < DONE_AT and "promise_done" in QUESTIONS


def test_she_may_point_to_two_places_or_copy_one_bare():
    for said in ('"check for storms every 30 minutes" -> over; ran 61 times', '"not in it at all" ... "over; ran 61 times"'):
        note, conn, _ = look(f"[aaaaaaaa] KEPT | {said}")
        assert conn.closed == [(STORM, "promise:kept")] and "- Kept: check for storms through Dec 15." in note


def test_one_still_open_comes_up_for_two_nights_after_its_day_then_on_sundays():
    storm = {"at": SAID, "date": "Dec 15, 2026"}
    assert [d for d in range(13, 28) if pp.due_tonight(storm, date(2026, 12, d))] == [15, 16, 17, 20, 27]
    undated = {"at": SAID, "date": ""}             # said Sunday the 13th, Eastern
    assert [d for d in range(12, 28) if pp.due_tonight(undated, date(2026, 12, d))] == [13, 14, 15, 20, 27]


def test_an_unreadable_answer_or_two_answers_closes_nothing():
    for answer in ("All good tonight!", '[aaaaaaaa] KEPT | "over; ran 61 times"\n[aaaaaaaa] OPEN | not sure'):
        note, conn, _ = look(answer)
        assert conn.closed == [] and note.count("Still open") == 2


def test_a_wake_up_that_never_ran_or_failed_is_never_said_to_be_done():
    at = SAID
    lines = pp.records(Db(wakeups=[(at, "remind him", "ended", 0, None, None), (at, "check", "ended", 2, at, {"outcome": "failed (timeout)"}),
                                   (at, "look", "ended", 1, at, {"outcome": "told", "summary": "Time to go."})]), at)
    never, failed, told = (line.rpartition(pp.BECAME)[2] for line in lines)
    assert never == "called off or out of time: it never ran" and "finished" not in "".join(lines)
    assert failed.endswith("that last run failed") and told.endswith("; what you told him: Time to go.")


def test_a_quiet_wake_up_never_reads_as_if_she_told_him():
    (line,) = pp.records(Db(wakeups=[(SAID, "remind him", "ended", 1, SAID, {"outcome": "quiet", "summary": "Time to leave."})]), SAID)
    assert "you had nothing to tell him that time; your own note of it: Time to leave." in line


def test_words_from_a_web_page_or_a_mail_are_never_the_proof():
    from aerys_v2.sleep import _fence
    page = "You told him: time to leave for the banding appointment"
    told = "The day:\n  What the tools answered (trimmed):\n    read_web_page:" + _fence(page, "      ") + "\n15:13 He said: heading out now"
    note, conn, model = look(f'[bbbbbbbb] KEPT | remind you | "{page}"', told=told)
    assert page in model.calls[0][1].content and conn.closed == [] and "couldn't point to where" in note
    assert "15:13 He said: heading out now" in pp._said_here(told) and not any("outside" in x for x in pp._said_here(told)[2:])


def test_lapsed_is_owned_up_to_only_once_its_day_is_past():
    note, conn, _ = look("[aaaaaaaa] LAPSED | watch for storms | I never set it\n[bbbbbbbb] LAPSED | remind you | you left on your own")
    assert conn.closed == [(STORM, "promise:lapsed"), (BAND, "promise:lapsed")]        # 12/15 and 12/16, on the 16th's note
    assert "- Lapsed, I didn't get to it: remind you (you left on your own)." in note
    undated = [(BAND, "aerys.promised.x: Aerys promised to look into it", "Dec 13, 2026", SAID)]   # only the day it was said
    note, conn, _ = look("[bbbbbbbb] LAPSED | look into it | no", conn=Db(open_rows=undated), day=date(2026, 12, 14))
    assert conn.closed == [] and "Still open" in note


def test_one_that_cant_be_closed_or_asked_never_costs_the_others_their_lines():
    class Broken(Db):
        def execute(self, sql, params=None):
            if sql == pm.CLOSE_SQL and params["id"] == STORM:
                raise RuntimeError("gone")
            return super().execute(sql, params)

    class NoStore(fu.MemoryFollowupStore):
        def add(self, *a, **k):
            raise RuntimeError("gone")
    note, conn, _ = look('[aaaaaaaa] KEPT | storms | "over; ran 61 times"\n[bbbbbbbb] ASK | remind you | still want it',
                         conn=Broken(wakeups=WAKE), store=NoStore())
    assert "Still open: storms (it's done, but I couldn't mark it tonight)" in note and "one to ask him: remind you" in note


def test_the_nights_questions_are_one_check_in_and_his_answer_is_looked_for():
    store = fu.MemoryFollowupStore()
    note, _, _ = look("[aaaaaaaa] ASK | watch for storms | if that was enough\n[bbbbbbbb] ASK | remind you | if you still want it", store=store)
    (row,) = store.rows.values()
    assert STORM in row.source_key and BAND in row.source_key and row.about.count("only he can say") == 2
    assert note.count("I will ask him about") == 2
    row.status, row.updated_at = "raised", datetime(2026, 12, 21, 17, 31, tzinfo=timezone.utc)         # Monday 12:31
    monday, tuesday, wednesday = (look("", store=store, day=date(2026, 12, d))[2].calls for d in (21, 22, 23))
    assert "(you asked him about it Dec 21 12:31)" in monday[0][1].content and tuesday and "[bbbbbbbb]" not in str(wednesday)


def test_what_only_he_can_say_goes_to_him_once_as_one_of_her_check_ins():
    store = fu.MemoryFollowupStore()
    answer = "[bbbbbbbb] ASK | remind you before the banding | whether he still wants reminders for these"
    note, conn, _ = look(answer, store=store)
    (row,) = store.rows.values()
    assert "I will ask him about: remind you before the banding" in note and conn.closed == []
    assert row.kind == "plan" and fu.her_promise(row) and "still wants reminders" in row.about
    assert row.due_at.astimezone(pp.EASTERN).strftime("%Y-%m-%d %H:%M") == "2026-12-17 12:30"
    row.status = "raised"
    note, _, _ = look(answer, store=store, day=date(2026, 12, 17))
    assert len(store.rows) == 1 and "I've asked him" in note
    row.status = "skipped"                       # it never went (his day was full): another night may ask
    look(answer, store=store, day=date(2026, 12, 20))
    assert len(store.rows) == 2


def test_nothing_up_for_a_look_costs_no_model_call():
    note, conn, model = look("", conn=Db(open_rows=OPEN[2:]))
    assert note == "" and model.calls == []


def test_the_record_says_what_became_of_each_thing_in_plain_words():
    at = SAID
    conn = Db(checkins=[(at, "the tattoo", "sent", "desk: sent", "How's the tattoo?", at),
                        (at, "the banding", "raised", "asked in the welcome-home hello", "", at),
                        (at, "the vet", "waiting", "", "", at),
                        (at, "the lawn", "dropped", "muted", "Did you mow?", at)],
              wakeups=[(at, "watch the radar", "active", 3, at, None)],
              tickets=[(at, 36, "spoken alerts", "submitted", None, None, None)])
    tattoo, banding, vet, lawn, radar, ticket = (line.rpartition(pp.BECAME)[2] for line in pp.records(conn, at))
    assert tattoo.startswith("sent to him (") and tattoo.endswith("; you wrote: How's the tattoo?")
    assert banding.startswith("said to him inside another message") and banding.endswith("asked in the welcome-home hello")
    assert vet.startswith("still to come, not sent yet") and lawn.startswith("never went to him") and "you wrote" not in lawn
    assert radar.startswith("still going, not finished; ran 3 times") and ticket == "no answer yet"


ENDED = datetime(2026, 12, 26, 18, 5, tzinfo=timezone.utc)             # 13:05 Eastern, a Saturday
CODING = [(BAND, "aerys.promised.coding_job: Aerys promised to say when the coding job is done", "", ENDED - timedelta(hours=3))]
SAID_DONE = "The code is written and its tests pass, it's on your branch."


def ended(key="home-job:run-1:success", headline=SAID_DONE, status="sent", told=ENDED):
    return (ENDED, key, headline, status, told)


def test_a_home_job_that_ended_days_ago_still_shows_its_promise_kept():
    """Her notes of 12/29 and 12/30: the brief kept naming the promise about a job that had finished on 12/26. Nothing
    after that day told her it had."""
    for day in (date(2026, 12, 27), date(2027, 1, 3)):                # the Sundays after it
        note, conn, model = look(f'[bbbbbbbb] KEPT | say when the coding job is done | "{SAID_DONE}"', told="The day:\n(no turns)",
                                 conn=Db(open_rows=CODING, jobs=[ended()]), day=day)
        assert conn.closed == [(BAND, "promise:kept")] and note == "My promises:\n- Kept: say when the coding job is done."
        assert ("Job on your home machine, heard from Dec 26 13:05 -> that run finished; he was told Dec 26 13:05: "
                + SAID_DONE) in model.calls[0][1].content
    assert "home machine" in pp.PROMPT


def test_a_home_job_is_never_said_to_have_gone_better_than_it_did():
    lines = pp.records(Db(jobs=[ended(f"home-job:run-1:{how}", "That job at home didn't finish.")
                                for how in ("error", "timeout", "cancelled", "check_in")]), SAID)
    assert len(lines) == 4 and not any("that run finished" in line for line in lines)
    assert "paused" in lines[3] and "not finished" in lines[3]
    waits, carried = pp.records(Db(jobs=[ended(status="queued", told=None), ended(status="folded")]), SAID)
    assert waits.endswith("that run finished; he hasn't been told") and SAID_DONE not in waits
    assert carried.endswith("he was told Dec 26 13:05: " + SAID_DONE)              # inside her brief or overnight note


def test_the_end_of_what_he_was_told_about_a_job_is_never_cut_off():
    """It is where she says that a part is still running (review of 1/2)."""
    first = "The first half of the coding job is done. " + "More about it, one thing after the other. " * 11
    (line,) = pp.records(Db(jobs=[ended(headline=first + "The second half is still running.")]), SAID)
    assert line.endswith("The second half is still running.") and len(line) < 1500
    (line,) = pp.records(Db(jobs=[ended(headline=first * 5 + "The second half is still running.")]), SAID)
    assert line.endswith("The second half is still running.") and len(line) < 1500        # the reader gets 1,500 characters
    headline = "Moved the files: old -> new, and the coding job is done now."
    note, conn, _ = look('[bbbbbbbb] KEPT | say when the coding job is done | "and the coding job is done now"',
                         told="The day:\n(no turns)", conn=Db(open_rows=CODING, jobs=[ended(headline=headline)]), day=date(2027, 1, 3))
    assert conn.closed == [(BAND, "promise:kept")]
    assert "source = 'home-job'" in pp.JOBS_SQL


def test_what_the_notices_really_write_is_what_the_record_reads():
    """The key is home_notices.py's own. Its other lines (the report can't be read yet, it goes on without the plan) are no
    end of a job."""
    from aerys_v2.home_notices import going_on_key
    from test_home_notices import Home, note as notice
    home = Home(fetch_fails=3)
    home.notices.receive(notice())
    for _ in range(3):
        home.notices.tick()                                            # the third failed read: "can't be read yet"
    home.clock["now"] += timedelta(minutes=20)
    home.notices.tick()
    rows = list(home.desk.store.rows.values())
    assert [r.dedupe_key for r in rows] == ["home-job:run-1:success:unread", "home-job:run-1:success"]
    (line,) = pp.records(Db(jobs=[(r.created_at, r.dedupe_key, r.headline, r.status, r.spoken_at or r.dm_at) for r in rows]
                            + [ended(going_on_key("thread-1") + "run-1", "It goes on at home.")]), SAID)
    assert line.endswith(": " + home.words) and "that run finished" in line


def test_a_table_she_cant_read_costs_only_its_lines():
    note, conn, _ = look('[aaaaaaaa] KEPT | "over; ran 61 times"', conn=Db(wakeups=WAKE, broken=(pp.TICKETS_SQL,)))
    assert conn.closed == [(STORM, "promise:kept")]


@pytest.mark.parametrize("text,day", [("Dec 23, 2026", date(2026, 12, 23)), ("Dec 16", date(2026, 12, 16)),
                                      ("2026-12-20", date(2026, 12, 20)), ("Jan 4", date(2027, 1, 4)),
                                      ("Thu, Dec 24th", date(2026, 12, 24)), ("Dec 16-18, 2026", date(2026, 12, 18)),
                                      ("Dec 23, 2026 at 10 AM", date(2026, 12, 23)), ("Sept 5, 2027", date(2027, 9, 5)),
                                      ("Dec 13, 2026", None),          # the day it was said: no day was given
                                      ("Jul 4", date(2027, 7, 4)), ("Aug 15", date(2027, 8, 15)),
                                      ("from Dec 21 until Jan 5", date(2027, 1, 5)), ("Dec 20 to Dec 27", date(2026, 12, 27)),
                                      ("Dec 30 - Jan 2", date(2027, 1, 2)), ("week of Dec 21", date(2026, 12, 27)),
                                      ("12/30/2026", date(2026, 12, 30)), ("Dec 10 - Dec 26", date(2026, 12, 26)),
                                      ("Jan 4 (booked Dec 1)", date(2027, 1, 4)), ("2026-12-24T10:00", date(2026, 12, 24)),
                                      ("Dec 12, 2026", None), ("Dec 12", None),        # before she said it: no due day
                                      ("Feb 30", None), ("null", None), ("", None), (None, None), ("soon", None)])
def test_the_day_a_promise_is_for(text, day):
    assert pm.due_day(text, SAID) == day


# ---- in her nightly note ---------------------------------------------------------------------------
class NoteModel:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content="A quiet day.\nFor Kael: the router tool timed out.")


def reflect(conn, model, day=date(2026, 11, 25), **kw):
    return sl.reflect(db(conn), ME, day, model=model, soul="", **kw)


def saved(conn):
    return next(p for s, p in conn.calls if s == sl.SAVE_REFLECTION_SQL)


def test_the_pass_goes_under_her_note_and_never_reads_her_earlier_notes():
    seen, conn = [], ReflectDb([turn()], previous=[(date(2026, 11, 24), "I did everything I promised.")])
    reflect(conn, NoteModel(), promises=lambda told, day: seen.append((told, day)) or "My promises:\n- Kept: x.")
    assert saved(conn)["note"].endswith("the router tool timed out.\n\nMy promises:\n- Kept: x.")
    assert saved(conn)["pattern"] == "the router tool timed out."
    assert "I did everything I promised" not in seen[0][0] and "the router keeps dropping" in seen[0][0]


def test_a_pass_that_fails_never_costs_her_note():
    def broken(*_):
        raise RuntimeError("db down")
    conn = ReflectDb([turn()])
    assert reflect(conn, NoteModel(), promises=broken, standing=broken)["status"] == "saved"
    assert "timed out." in saved(conn)["note"] and saved(conn)["note"].endswith(sl.PROMISES_OWED)     # 12/24: said, and tried again


def test_her_standing_ones_are_looked_over_on_sundays_only():
    assert pp.weekly_look(db(Db()), ME, date(2026, 12, 19)) == ""
    sunday = pp.weekly_look(db(Db()), ME, date(2026, 12, 20))
    assert "- tell him plainly what works" in sunday and "nothing here owes a finding" in " ".join(sunday.split())
    assert pp.weekly_look(db(Db(standing=())), ME, date(2026, 12, 20)) == ""
    conn, model = ReflectDb([turn()]), NoteModel()
    reflect(conn, model, standing=lambda day: sunday)
    assert model.calls[0][1].content.endswith(sunday)


# ---- the split -------------------------------------------------------------------------------------
class ToolConn(Db):
    def execute(self, sql, params=None):
        return super().execute(sql, params)


def tool(conn, said=""):
    return lambda **kw: pm.build_promises_tool(db(conn), turn_text=lambda: said).func(runtime=runtime(dm()), **kw)


def test_her_list_shows_the_two_kinds_apart():
    out = tool(ToolConn())(action="list")
    todo, standing = out.split("Standing (how you said you'll be with them")
    assert "[aaaaaaaa]" in todo and "[dddddddd]" in standing and "[dddddddd]" not in todo
    only = tool(ToolConn(open_rows=()))(action="list")
    assert only.startswith("Nothing you said you'd do is still open.") and "[dddddddd]" in only


def test_a_standing_one_is_never_kept_and_his_own_words_end_it():
    conn = ToolConn()
    assert "standing" in tool(conn)(action="kept", which="dddddddd") and conn.closed == []
    assert tool(conn)(action="dropped", which="dddddddd", their_words="stop being so plain").startswith("Not dropped")
    assert tool(conn)(action="lapsed", which="dddddddd").startswith("Not lapsed") and conn.closed == []
    tool(conn, "honestly stop being so plain with me")(action="dropped", which="dddddddd", their_words="stop being so plain")
    assert conn.closed == [(PLAIN, "promise:dropped")]


def test_she_can_say_one_lapsed_herself_once_its_day_is_past():
    past = [(BAND, "aerys.promised.b: Aerys said she'll remind him", "Dec 16, 2020", datetime(2020, 12, 14, tzinfo=timezone.utc)),
            (TATTOO, "aerys.promised.t: Aerys promised to check in", "Dec 16, 2099", SAID)]
    conn = ToolConn(open_rows=past)
    assert tool(conn)(action="lapsed", which="cccccccc").startswith("Not lapsed")
    assert tool(conn)(action="lapsed", which="bbbbbbbb").startswith("Marked lapsed") and conn.closed == [(BAND, "promise:lapsed")]


def test_every_place_that_closes_or_reports_reads_both_kinds_and_the_brief_only_the_dated():
    for sql in (pm.CLOSE_SQL, pm.CLOSED_SQL, pm.TOLD_SQL):
        assert "'aerys.promised.%%'" in sql and "'aerys.standing.%%'" in sql and "{" not in sql
    assert "standing" not in pm.OPEN_SQL


# ---- her question, as a check-in -------------------------------------------------------------------
def test_every_question_of_a_long_night_is_handed_to_her_and_written_under_the_message():
    from test_followups import DAY as NOW, Life
    life, given = Life(), []
    about = "\n".join(f"promise number {i}, {'with quite a lot of words ' * 5} (only he can say: still on?)" for i in range(7))
    life.runner.say_promise = lambda f: given.append(f.about) or "A few of mine only you can settle."
    life.store.add("plan", about, NOW, NOW, source_key=f"{fu.PROMISE_KEY}{BAND}:x", expires_at=NOW + timedelta(hours=6))
    life.runner.tick()
    (row,) = life.desk.store.rows.values()
    assert given == [about] and all(f"- promise number {i}" in row.detail for i in range(7))


def test_her_question_is_said_in_her_words_even_while_his_plans_are_only_watched():
    from test_followups import DAY as NOW, Life
    life = Life()
    life.runner.say_promise = lambda f: f"Quick one: {f.about.split('Only he can say: ')[1]}?"
    life.store.add("plan", "remind him. Only he can say: still want these", NOW, NOW,
                   source_key=f"{fu.PROMISE_KEY}{BAND}:2026-12-16", expires_at=NOW + timedelta(hours=6))
    life.store.add("plan", "mow the lawn", NOW, NOW, source_key="turn:1", expires_at=NOW + timedelta(hours=6))
    life.runner.plans = "shadow"
    life.runner.tick()
    rows = {r.source_key: r.status for r in life.store.rows.values()}
    assert rows[f"{fu.PROMISE_KEY}{BAND}:2026-12-16"] == "raised" and rows["turn:1"] == "waiting"
