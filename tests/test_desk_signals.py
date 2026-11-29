"""Her desktop's two counts (desk_signals.py): what she is working on, and what waits on him."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from aerys_v2.desk_signals import (MAX_JOBS, STALE_AFTER, DeskSignals, JobRow, NoticeRow, Signals, count,
                                   desk_signals_for, job_state)

NOW = datetime(2026, 11, 29, 6, 0, tzinfo=timezone.utc)


def job(thread="t1", status="running", ago_h=1.0):
    return JobRow(thread_id=thread, status=status, since=NOW - timedelta(hours=ago_h))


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


def test_a_status_her_record_does_not_call_working_is_never_counted():
    for status in ("waiting", "success", "error", "", "anything"):
        assert job_state(job(status=status), [], NOW) == "over", status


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
