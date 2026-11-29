"""Her desktop's two counts (desk_signals.py): what she is working on, and what waits on him."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from aerys_v2.desk_signals import (MAX_JOBS, PAUSED_FOR, STALE_AFTER, DeskSignals, JobRow, NoticeRow,
                                   PostgresSignalSource, Signals, count, desk_signals_for, job_state)

NOW = datetime(2026, 11, 29, 6, 0, tzinfo=timezone.utc)


def job(thread="t1", status="running", ago_h=1.0, his=True):
    return JobRow(thread_id=thread, status=status, since=NOW - timedelta(hours=ago_h), his=his)


def notice(n, status, thread="t1", ago_h=0.5):
    return NoticeRow(id=n, thread_id=thread, status=status, received_at=NOW - timedelta(hours=ago_h))


def test_a_job_with_no_notice_yet_is_working():
    assert job_state(job(), [], NOW) == "working"


def test_her_record_says_running_but_the_home_body_said_it_ended():
    # The staleness the owner felt: her record is only rewritten when she next looks.
    for ended in ("success", "error", "cancelled", "timeout"):
        assert job_state(job(), [notice(1, ended)], NOW) == "over", ended


def test_a_long_job_is_followed_by_its_thread_not_a_run_id():
    # Hourly runs get new run ids; the notice that ends the job carries the last one. Nothing here
    # knows a run id at all: the thread is the job.
    assert job_state(job(ago_h=5), [notice(9, "success", ago_h=0.1)], NOW) == "over"
    assert job_state(job(ago_h=5), [notice(9, "success", thread="another job", ago_h=0.1)], NOW) == "working"


def test_a_notice_from_before_she_restarted_the_job_does_not_end_the_new_run():
    # It finished, then he changed it ("make it blue"): the same thread runs again.
    assert job_state(job(ago_h=1), [notice(1, "success", ago_h=3)], NOW) == "working"


def test_a_replaced_run_leaves_the_job_working():
    assert job_state(job(), [notice(1, "interrupted")], NOW) == "working"
    assert job_state(job(), [notice(1, "interrupted", ago_h=0.6), notice(2, "success", ago_h=0.2)], NOW) == "over"


def test_a_check_in_pauses_the_job_until_it_is_continued_or_stopped():
    paused = [notice(1, "check_in", ago_h=0.5)]
    assert job_state(job(ago_h=25), paused, NOW) == "paused"
    # "keep going": she updates the job, so the check-in is now before her last change.
    assert job_state(job(ago_h=0.1), paused, NOW) == "working"
    # "stop": her record no longer calls it unfinished.
    assert job_state(job(status="cancelled", ago_h=0.1), paused, NOW) == "over"
    # or the home body says how it ended.
    assert job_state(job(ago_h=25), paused + [notice(2, "cancelled", ago_h=0.1)], NOW) == "over"


def test_a_job_whose_notice_never_came_does_not_stay_lit_for_good():
    just_under = STALE_AFTER - timedelta(minutes=1)
    just_over = STALE_AFTER + timedelta(minutes=1)
    assert job_state(JobRow("t1", "running", NOW - just_under), [], NOW) == "working"
    assert job_state(JobRow("t1", "running", NOW - just_over), [], NOW) == "over"


def test_a_job_her_record_calls_ended_is_never_counted():
    for status in ("success", "error", "cancelled", "timeout", "interrupted", ""):
        assert job_state(job(status=status), [], NOW) == "over", status


def test_her_record_itself_can_say_a_job_waits_on_him():
    # She checked on a job at its check-in: the official tool wrote the home body's word into her
    # record and moved its "last changed" time past the notice. It still waits on him.
    checked = job(status="check_in", ago_h=0.1)
    assert job_state(checked, [notice(1, "check_in", ago_h=0.5)], NOW) == "paused"
    assert job_state(checked, [], NOW) == "paused"
    assert job_state(job(status="waiting"), [], NOW) == "paused"
    assert count([checked], [], 0, 0, NOW) == Signals(jobs=0, attn=1)
    assert job_state(JobRow("t1", "check_in", NOW - PAUSED_FOR - timedelta(hours=1)), [], NOW) == "over"
    # The home body ended it after she looked: that is newer than her record.
    assert job_state(job(status="check_in", ago_h=1), [notice(2, "timeout", ago_h=0.5)], NOW) == "over"
    assert job_state(job(status="check_in", ago_h=0.1), [notice(2, "timeout", ago_h=0.5)], NOW) == "paused"


def test_an_odd_word_in_her_record_never_keeps_a_finished_job_lit():
    # A check on a long job can leave a word that is neither running nor ended, with a fresh
    # "last changed" time. The notices on its thread still decide, whatever their time.
    odd = job(status="continued", ago_h=0.1)
    assert job_state(odd, [notice(1, "success", ago_h=2)], NOW) == "over"
    assert job_state(odd, [], NOW) == "working"
    assert job_state(odd, [notice(1, "check_in", ago_h=2)], NOW) == "paused"


def test_the_two_counts():
    jobs = [job("a"), job("b"), job("c", ago_h=25), job("d")]
    notices = [notice(1, "success", thread="b"), notice(2, "check_in", thread="c")]
    assert count(jobs, notices, wakeups_running=1, approvals_waiting=2, now=NOW) == Signals(jobs=3, attn=3)
    # A paused job waits on him; it is not also shown as work in progress.
    assert count([job("c", ago_h=25)], [notice(2, "check_in", thread="c")], 0, 0, NOW) == Signals(jobs=0, attn=1)
    assert count([], [], 0, 0, NOW) == Signals(0, 0)


def test_the_job_lights_stop_at_what_the_desktop_can_show():
    assert count([job(str(i)) for i in range(9)], [], 3, 0, NOW).jobs == MAX_JOBS


def test_only_counts_go_out():
    assert Signals(2, 1).body() == {"signals": {"jobs": 2, "attn": 1}}


class Desk:
    def __init__(self):
        self.posts, self.down, self.now, self.value, self.read_fails = [], False, NOW, Signals(), False

    def read(self, now):
        if self.read_fails:
            raise RuntimeError("database away")
        return self.value

    def post(self, url, body):
        if self.down:
            raise RuntimeError("desktop dark")
        self.posts.append((url, body))

    def watcher(self):
        return DeskSignals("http://desk/state", self.read, post=self.post, clock=lambda: self.now,
                           heartbeat_s=60)


def test_it_sends_on_a_change_and_on_the_heartbeat_and_not_in_between():
    d = Desk(); w = d.watcher()
    assert w.tick() == "sent"                               # the first read always goes
    assert w.tick() == "same"
    d.now += timedelta(seconds=10); assert w.tick() == "same"
    d.value = Signals(jobs=1); assert w.tick() == "sent"    # a change goes at once
    d.now += timedelta(seconds=59); assert w.tick() == "same"
    d.now += timedelta(seconds=1); assert w.tick() == "sent"  # the heartbeat
    assert d.posts == [("http://desk/state", {"signals": {"jobs": 0, "attn": 0}}),
                       ("http://desk/state", {"signals": {"jobs": 1, "attn": 0}}),
                       ("http://desk/state", {"signals": {"jobs": 1, "attn": 0}})]


def test_a_dark_desktop_is_told_again_as_soon_as_it_is_back():
    d = Desk(); w = d.watcher()
    d.value = Signals(attn=1); d.down = True
    assert w.tick() == "failed" and d.posts == []
    d.down = False
    assert w.tick() == "sent" and d.posts[-1][1] == {"signals": {"jobs": 0, "attn": 1}}


def test_a_failed_read_sends_nothing_and_never_raises():
    d = Desk(); w = d.watcher()
    d.read_fails = True
    assert w.tick() == "failed" and d.posts == []
    d.read_fails = False
    assert w.tick() == "sent"


def test_it_arms_only_with_a_mirror_a_database_and_the_switch_on():
    on = dict(panel_mirror_url="http://desk/state", database_url="postgresql://x/y", desk_signals=True,
              owner_person_id="o")
    assert desk_signals_for(SimpleNamespace(**on)) is not None
    for off in (dict(panel_mirror_url=None), dict(database_url=None), dict(desk_signals=False)):
        assert desk_signals_for(SimpleNamespace(**{**on, **off})) is None, off


def test_after_a_post_that_may_have_landed_the_desktop_is_told_where_things_stand():
    # The post timed out on the way back: the desktop may be showing the new number. If the count
    # then returns to what was last confirmed, "nothing changed" would leave the desktop wrong.
    d = Desk(); w = d.watcher()
    assert w.tick() == "sent"                               # confirmed: 0 and 0
    d.value = Signals(attn=1); d.down = True
    assert w.tick() == "failed"
    d.value = Signals(); d.down = False
    assert w.tick() == "sent" and d.posts[-1][1] == {"signals": {"jobs": 0, "attn": 0}}


def test_a_job_not_started_yet_counts_as_working():
    assert job_state(job(status="pending"), [], NOW) == "working"


def test_a_late_resent_interrupted_never_outranks_how_the_job_ended():
    # The home body resends from an outbox: the replaced run's notice can land after the newer run's.
    late = [notice(1, "success", ago_h=0.4), notice(2, "interrupted", ago_h=0.1)]
    assert job_state(job(), late, NOW) == "over"
    assert job_state(job(ago_h=25), [notice(1, "check_in", ago_h=0.4), notice(2, "interrupted", ago_h=0.1)],
                     NOW) == "paused"


def test_a_replaced_run_whose_follow_up_never_reports_does_not_stay_lit_for_good():
    old = STALE_AFTER + timedelta(hours=1)
    stale = [NoticeRow(1, "t1", "interrupted", NOW - old)]
    assert job_state(JobRow("t1", "running", NOW - old - timedelta(hours=1)), stale, NOW) == "over"


def test_a_check_in_nobody_answers_stops_counting_in_the_end():
    asked = NOW - PAUSED_FOR
    assert job_state(JobRow("t1", "running", asked - timedelta(hours=24)),
                     [NoticeRow(1, "t1", "check_in", asked + timedelta(minutes=1))], NOW) == "paused"
    assert job_state(JobRow("t1", "running", asked - timedelta(hours=24)),
                     [NoticeRow(1, "t1", "check_in", asked - timedelta(minutes=1))], NOW) == "over"


def test_a_household_members_job_lights_her_work_but_does_not_wait_on_him():
    theirs = job("m", ago_h=25, his=False)
    assert count([theirs], [notice(1, "check_in", thread="m")], 0, 0, NOW) == Signals(jobs=0, attn=0)
    assert count([job("m2", his=False)], [], 0, 0, NOW) == Signals(jobs=1, attn=0)


def test_counts_never_go_below_nothing():
    assert count([], [], -3, -1, NOW) == Signals(0, 0)


def test_a_failed_read_after_a_good_send_keeps_what_was_confirmed():
    d = Desk(); w = d.watcher()
    assert w.tick() == "sent"
    d.read_fails = True; assert w.tick() == "failed"
    d.read_fails = False; assert w.tick() == "same" and len(d.posts) == 1


class Conn:
    """Stands in for a database connection: answers each of the four reads from a canned table."""

    def __init__(self, tasks, notices, wakeups, approvals):
        self.tables, self.asked = dict(tasks=tasks, notices=notices, wakeups=wakeups, approvals=approvals), []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, args=()):
        self.asked.append((sql, args))
        name = next(k for k, t in (("tasks", "v2_home_tasks"), ("notices", "v2_home_notices"),
                                   ("wakeups", "v2_wakeups"), ("approvals", "v2_approvals")) if t in sql)
        rows = self.tables[name]
        return SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: (rows,))


def test_the_source_reads_her_record_the_notices_and_asks_approvals_by_his_approval_id():
    hour = timedelta(hours=1)
    tasks = [("t1", "running", (NOW - hour).strftime("%Y-%m-%dT%H:%M:%SZ"), None, NOW, "owner-person"),
             ("t2", "running", "not a time", (NOW - 30 * hour).strftime("%Y-%m-%dT%H:%M:%SZ"), NOW, "owner-person"),
             ("t3", "running", None, None, NOW - hour, "someone else"),
             (None, "running", None, None, NOW, "owner-person")]
    tasks.append(("t4", "running", (NOW - hour).strftime("%Y-%m-%dT%H:%M:%SZ"), None, NOW, "someone else"))
    notices = [(7, "t1", "check_in", NOW - timedelta(minutes=5)), (8, "t4", "check_in", NOW - timedelta(minutes=5))]
    conn = Conn(tasks, notices, wakeups=1, approvals=2)
    asked = []
    source = PostgresSignalSource("unused", "owner-person", approver=lambda: asked.append(1) or 4242,
                                  connect=lambda: conn)
    # t1 paused and his; t2 fell back to created_at, 30 h old with no notice: over; t3 works on the
    # row's own time; t4 is paused but someone else's, so it does not wait on him; the row with no
    # thread is skipped.
    assert source.read(NOW) == Signals(jobs=2, attn=3)
    notice_sql, notice_args = next(x for x in conn.asked if "v2_home_notices" in x[0])
    assert notice_args == (["t1", "t2", "t3", "t4"],)
    task_sql, task_args = next(x for x in conn.asked if "v2_home_tasks" in x[0])
    assert "NOT (" in task_sql and "success" in task_args[0] and "check_in" not in task_args[0]
    approval_sql, approval_args = next(x for x in conn.asked if "v2_approvals" in x[0])
    assert approval_args == (NOW, "4242") and "owner-person" not in approval_args
    source.read(NOW + timedelta(seconds=10))
    assert asked == [1]                                     # his approval id is not looked up on every read


def test_with_no_unfinished_job_the_notices_are_not_read_at_all():
    conn = Conn([], [], wakeups=0, approvals=0)
    assert PostgresSignalSource("unused", "o", connect=lambda: conn).read(NOW) == Signals(0, 0)
    assert not any("v2_home_notices" in sql for sql, _ in conn.asked)


def test_a_failed_lookup_of_his_approval_id_keeps_the_last_answer_and_tries_again():
    answers = [4242, None, RuntimeError("identities away"), 77]

    def approver():
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    source = PostgresSignalSource("unused", "o", approver=approver, connect=lambda: Conn([], [], 0, 0))
    later = NOW + timedelta(seconds=PostgresSignalSource.APPROVER_FOR_S + 1)
    retry = timedelta(seconds=PostgresSignalSource.APPROVER_RETRY_S + 1)
    assert source._approver(NOW) == "4242"
    assert source._approver(later) == "4242" and len(answers) == 2     # found nothing: the last answer stands
    assert source._approver(later + timedelta(seconds=10)) == "4242" and len(answers) == 2   # not asked on every read
    assert source._approver(later + retry) == "4242" and len(answers) == 1                   # asked again soon; it fails
    assert source._approver(later + retry + retry) == "77" and answers == []
