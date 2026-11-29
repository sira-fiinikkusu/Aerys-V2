"""Board #276, first stage: her home jobs as her own work. Her record of a job closes when the home
body's notice arrives, not when she next looks."""
from __future__ import annotations

from datetime import timedelta, timezone
from types import SimpleNamespace

from aerys_v2.desk_signals import JobRow, NoticeRow, ended_by
from aerys_v2.home_jobs import MemoryHomeTaskLedger
from aerys_v2.home_notices import CLOSE_TRIES, Notice, home_notices_for, record_closer_for
from test_home_notices import DAY, Home, note

NOW = DAY.astimezone(timezone.utc)
Z = "%Y-%m-%dT%H:%M:%SZ"


def ledger_with(status="running", ago_h=2.0, thread="thread-1", owner="him", **extra):
    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    stamp = (NOW - timedelta(hours=ago_h)).strftime(Z)
    ledger.save(owner, {"task-1": {"task_id": "task-1", "agent_name": "home", "thread_id": thread, "run_id": "run-0",
                                   "status": status, "created_at": stamp, "last_checked_at": stamp,
                                   "last_updated_at": stamp, **extra}})
    return ledger


def a_notice(status="success", ago_h=0.5, thread="thread-1", run="run-9", nid=1):
    return Notice(id=nid, run_id=run, thread_id=thread, status=status, received_at=NOW - timedelta(hours=ago_h))


def task_of(ledger, owner="him"):
    return ledger.rows["task-1"][1]


# --- her record closes -----------------------------------------------------------------------------

def test_her_record_closes_when_the_home_body_says_the_job_ended():
    for status in ("success", "error", "cancelled", "timeout"):
        ledger = ledger_with(asked_on="discord")
        assert record_closer_for(ledger)(a_notice(status), NOW) == "closed", status
        task = task_of(ledger)
        assert task["status"] == status and task["last_updated_at"] == NOW.strftime(Z)
        # Nothing else in her record moved: the run id she holds, where he asked, when she last looked.
        assert task["run_id"] == "run-0" and task["asked_on"] == "discord"
        assert task["last_checked_at"] == (NOW - timedelta(hours=2)).strftime(Z)


def test_a_long_jobs_last_run_closes_the_record_though_its_run_id_is_not_the_one_she_holds():
    # Hourly runs: the notice carries the last run's id, her record the first. The thread is the job.
    ledger = ledger_with(ago_h=5)
    assert record_closer_for(ledger)(a_notice(run="the-fifth-run"), NOW) == "closed"


def test_a_notice_from_before_she_restarted_the_job_closes_nothing():
    ledger = ledger_with(ago_h=1)
    assert record_closer_for(ledger)(a_notice(ago_h=3), NOW) == "kept"
    assert task_of(ledger)["status"] == "running"


def test_a_pause_or_a_replaced_run_never_closes_the_record():
    for status in ("check_in", "interrupted"):
        ledger = ledger_with()
        assert record_closer_for(ledger)(a_notice(status), NOW) == "kept", status
        assert task_of(ledger)["status"] == "running"


def test_a_record_that_already_says_ended_is_left_as_it_is():
    ledger = ledger_with(status="success")
    before = dict(task_of(ledger))
    assert record_closer_for(ledger)(a_notice("error"), NOW) == "kept"
    assert task_of(ledger) == before


def test_a_job_nobody_has_on_record_is_unknown():
    assert record_closer_for(ledger_with())(a_notice(thread="some other thread"), NOW) == "unknown"


def test_a_household_members_record_is_closed_under_her_own_name():
    ledger = ledger_with(owner="a member")
    assert record_closer_for(ledger)(a_notice(), NOW) == "closed"
    assert ledger.rows["task-1"][0] == "a member" and task_of(ledger)["status"] == "success"


def test_the_rule_that_closes_a_record_is_the_one_the_desktop_lights_read():
    since = NOW - timedelta(hours=1)
    after, before = NoticeRow(1, "t", "success", NOW), NoticeRow(1, "t", "success", NOW - timedelta(hours=2))
    assert ended_by(JobRow("t", "running", since), after) and not ended_by(JobRow("t", "running", since), before)
    assert ended_by(JobRow("t", "check_in", since), after) and not ended_by(JobRow("t", "check_in", since), before)
    assert ended_by(JobRow("t", "continued", since), before)            # an odd word: a notice of any time
    assert not ended_by(JobRow("t", "running", since), NoticeRow(1, "another", "success", NOW))
    assert not ended_by(JobRow("t", "running", since), NoticeRow(1, "t", "check_in", NOW))


class Closing(Home):
    """The notices worker with a record closer that keeps a diary."""

    def __init__(self, *, fails=0, **kw):
        super().__init__(**kw)
        self.diary, self.fails = [], fails
        told = self.desk.reach_out
        self.desk.reach_out = lambda event: (self.diary.append("told"), told(event))[1]
        self.notices.close_record = self.close

    def close(self, notice, now):
        self.diary.append(f"close {notice.status}")
        if self.fails:
            self.fails -= 1
            raise TimeoutError("his jobs are held by another call")
        return "closed"


def test_he_is_told_first_and_then_her_record_is_closed():
    h = Closing()
    h.notices.receive(note())
    assert h.notices.tick()["handed"] == 1
    assert h.diary == ["told", "close success"]
    h.notices.tick()
    assert h.diary == ["told", "close success"]                      # once per notice


def test_a_record_that_cannot_be_closed_never_holds_his_notice_up_and_is_tried_again():
    h = Closing(fails=2)
    h.notices.receive(note())
    assert h.notices.tick()["handed"] == 1                           # told on the first pass regardless
    h.notices.tick(); h.notices.tick(); h.notices.tick()
    assert h.diary == ["told", "close success", "close success", "close success"]


def test_it_gives_up_on_a_record_after_a_few_tries():
    h = Closing(fails=99)
    h.notices.receive(note())
    for _ in range(CLOSE_TRIES + 3):
        h.notices.tick()
    assert h.diary.count("close success") == CLOSE_TRIES


def test_only_an_ending_asks_for_the_record_to_be_closed():
    h = Closing()
    h.notices.receive(note("check_in", run="r1", metadata={}))
    h.notices.receive(note("interrupted", run="r2"))
    h.notices.tick()
    assert not any(line.startswith("close") for line in h.diary)


def test_without_the_switch_nothing_touches_her_record():
    h = Home()
    assert h.notices.close_record is None
    h.notices.receive(note())
    assert h.notices.tick()["handed"] == 1 and h.notices._to_close == {}


def test_a_notice_still_waiting_to_be_told_does_not_close_her_record_yet():
    # The home body can't be read for the job's details: the notice waits, and so does her record.
    h = Closing(fetch_fails=2)
    h.notices.receive(note())
    assert h.notices.tick()["waiting"] == 1 and h.diary == []
    assert h.notices.tick()["waiting"] == 1 and h.diary == []
    assert h.notices.tick()["handed"] == 1 and h.diary == ["told", "close success"]


def test_a_record_with_no_readable_time_is_never_closed_on_a_guess():
    ledger = ledger_with()
    ledger.rows["task-1"][1].update(last_updated_at="not a time", created_at="")
    assert record_closer_for(ledger)(a_notice(), NOW) == "kept"
    ledger = ledger_with()
    assert record_closer_for(ledger)(Notice(id=1, run_id="r", thread_id="thread-1", status="success"), NOW) == "kept"


class OnlyLoadAndSave:
    """What the database ledger hands out under its lock: load and save, nothing else."""

    def __init__(self, ledger):
        self._ledger = ledger

    def load(self, owner):
        return self._ledger.load(owner)

    def save(self, owner, tasks):
        return self._ledger.save(owner, tasks)


def test_under_the_lock_it_uses_only_load_and_save():
    import contextlib

    ledger = ledger_with()
    held = ledger.locked

    @contextlib.contextmanager
    def locked(owner):
        with held(owner):
            yield OnlyLoadAndSave(ledger)

    ledger.locked = locked
    assert record_closer_for(ledger)(a_notice(), NOW) == "closed" and task_of(ledger)["status"] == "success"


def test_an_error_while_telling_still_surfaces_with_the_closer_on():
    import pytest

    h = Closing()
    h.notices.receive(note())

    def away():
        raise ConnectionError("database away")

    real_tell = h.notices._tell

    def tell_then_lose_the_database(seen, out):
        h.notices.store.open = away              # the same outage hits the second read too
        raise ConnectionError("database away")

    h.notices._tell = tell_then_lose_the_database
    with pytest.raises(ConnectionError):
        h.notices.tick()
    assert real_tell is not None and h.diary == []


def test_closing_agrees_with_what_the_desktop_lights_call_over():
    from aerys_v2.desk_signals import job_state

    since = NOW - timedelta(hours=1)
    for status in ("running", "pending", "check_in", "continued"):
        for when in (NOW, NOW - timedelta(hours=2)):
            job, n = JobRow("t", status, since), NoticeRow(1, "t", "success", when)
            assert ended_by(job, n) == (job_state(job, [n], NOW) == "over"), (status, when)


def test_the_setting_itself_is_off_by_default():
    from aerys_v2.config import Settings

    assert Settings.model_fields["home_job_close_record"].default is False


def test_it_is_off_unless_switched_on():
    base = dict(home_notices=True, home_webhook_token=object(), database_url="postgresql://x/y", owner_person_id="o",
                home_url="", home_api_token=None, discord_bot_token=None, soul_file_path="")
    assert home_notices_for(SimpleNamespace(**base), desk=object()).close_record is None
    assert home_notices_for(SimpleNamespace(**base, home_job_close_record=True), desk=object()).close_record is not None
