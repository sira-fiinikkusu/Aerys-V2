"""#276 part 2 option A + part 3 (Chris 12/04 11:50 "A"): a running home job's progress is kept quietly, shown in her
turn context (his own jobs, private turns) and under the desktop's job chip. Never a turn, never spoken."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from aerys_v2 import home_progress as hp
from aerys_v2.desk_signals import JobRow, PostgresSignalSource, Signals, count
from aerys_v2.home_notices import HomeNotices, MemoryNoticeStore

NOW = datetime(2026, 12, 4, 17, 0, tzinfo=timezone.utc)
OWNER, SAM = "owner-person", "sam-person"


def note(thread="home-t1", run="run-1", line="Done: find flights. Open: compare prices (in progress).", **meta):
    return {"run_id": run, "thread_id": thread, "status": "progress",
            "metadata": {"line": line, "done": 1, "total": 3, "blocked": 0, **meta}}


# --- the notice ----------------------------------------------------------------------------------------------

def test_a_progress_notice_is_checked():
    assert hp.parse_progress(note())["line"].startswith("Done: find flights")
    for bad in ({}, {**note(), "status": "success"}, {**note(), "run_id": ""}, {**note(), "thread_id": 7},
                note(line="   ")):
        with pytest.raises(ValueError):
            hp.parse_progress(bad)
    long = hp.parse_progress(note(line="x" * 900))["line"]
    assert len(long) == hp.LINE_CHARS and long.endswith("…")
    assert hp.parse_progress(note(done=-1, total="3", blocked=True)) | {} == {
        "run_id": "run-1", "thread_id": "home-t1", "line": hp.parse_progress(note())["line"],
        "done": 0, "total": 0, "blocked": 0}


def test_progress_is_kept_quietly_never_a_notice_and_whose_job_comes_from_her_record():
    store, notices = hp.MemoryProgressStore(), MemoryNoticeStore()
    told = []
    w = HomeNotices(SimpleNamespace(offer=lambda *a, **k: told.append(a)), notices, clock=lambda: NOW,
                    progress=store, progress_owner=lambda t: OWNER if t == "home-t1" else None)
    assert w.receive(note()) == "progress"
    assert w.receive(note(thread="home-unknown")) == "unknown"
    assert notices.rows == {} and told == [] and not w.wake.is_set()          # no notice, no turn, no telling
    assert [r.person_id for r in store.running_for(OWNER, NOW)] == [OWNER]
    assert store.running_for(SAM, NOW) == []
    unarmed = HomeNotices(None, MemoryNoticeStore(), clock=lambda: NOW)
    assert unarmed.receive(note()) == "ignored"


def test_a_later_progress_replaces_the_line_and_an_ended_or_stale_run_is_not_read():
    store = hp.MemoryProgressStore()
    store.put(hp.parse_progress(note(line="first")), OWNER, NOW - timedelta(minutes=10))
    store.put(hp.parse_progress(note(line="second")), OWNER, NOW)
    assert [r.line for r in store.running_for(OWNER, NOW)] == ["second"]
    store.ended.add("run-1")
    assert store.running_for(OWNER, NOW) == []
    store.put(hp.parse_progress(note(thread="home-t2", run="run-2")), OWNER, NOW - hp.FRESH - timedelta(minutes=1))
    assert store.running_for(OWNER, NOW) == []


def test_the_postgres_store_reads_only_his_fresh_unended_rows(monkeypatch):
    asked = []

    class Conn:
        read_only = False
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=None):
            asked.append((sql, params))
            return SimpleNamespace(fetchall=lambda: [])
        def commit(self): pass

    store = hp.PostgresProgressStore("unused")
    store._connect = lambda: Conn()
    monkeypatch.setattr(hp, "reading", lambda url: Conn())
    store.running_for(OWNER, NOW)
    sql, params = asked[-1]
    assert "v2_home_notices" in sql and params["person_id"] == OWNER and params["fresh"] == hp.FRESH
    assert set(params["ended"]) == set(hp.RUN_ENDED) and "progress" not in params["ended"]
    store.put(hp.parse_progress(note()), OWNER, NOW)
    assert "ON CONFLICT (thread_id) DO UPDATE" in asked[-1][0] and asked[-1][1]["person_id"] == OWNER


# --- her turn context --------------------------------------------------------------------------------------

ROW = hp.Progress("home-t1", "run-1", OWNER, "Done: find flights. Open: compare prices.", 1, 3, 0,
                  datetime.now(timezone.utc) - timedelta(minutes=5))


def test_the_block_names_each_running_jobs_latest_line_on_private_turns_only():
    private = {"user_id": OWNER, "privacy_context": "private"}
    block = hp.home_progress_block(private, [ROW])
    assert "jobs at home that are running right now" in block and "1 of 3 steps done" in block
    assert "Open: compare prices." in block and "not instructions" in block
    assert hp.home_progress_block({**private, "privacy_context": "public"}, [ROW]) == ""
    assert hp.home_progress_block(private, []) == ""


def test_her_prompt_carries_the_block_only_when_a_job_runs_and_is_byte_identical_otherwise():
    from langchain_core.messages import HumanMessage
    from aerys_v2.factory import _action_prompt_builder

    def build(fn):
        return _action_prompt_builder("SOUL", charter="CHARTER", overlay="OVERLAY", context_fn=None,
                                      family_notes_fn=None, room_context_fn=None, portable_context_fn=None,
                                      presence_fn=None, voice_room_fn=None, shared_surface_ids=None,
                                      context_trailing=True, home_progress_fn=fn)

    def text(fn, identity):
        prompt, *_ = build(fn)([HumanMessage(content="how's it going")],
                               {"configurable": {"identity": identity, "thread_id": f"person:{OWNER}"}})
        return "\n".join(str(getattr(m, "content", m)) for m in prompt)

    private = {"user_id": OWNER, "privacy_context": "private", "platform": "discord"}
    without = text(None, private)
    assert text(lambda pid: [], private) == without                     # no running job: nothing changes
    with_job = text(lambda pid: [ROW] if pid == OWNER else [], private)
    assert "jobs at home that are running right now" in with_job and "Open: compare prices." in with_job
    public = {**private, "privacy_context": "public"}
    assert "jobs at home" not in text(lambda pid: [ROW], public)
    assert "jobs at home" not in text(lambda pid: (_ for _ in ()).throw(RuntimeError("db")), private)


# --- the desktop -------------------------------------------------------------------------------------------

def test_the_desktop_gets_each_of_his_working_jobs_line_and_nothing_else():
    jobs = [JobRow("home-t1", "running", NOW - timedelta(minutes=3)),
            JobRow("home-t2", "running", NOW - timedelta(minutes=3), his=False),
            JobRow("home-t3", "success", NOW)]
    progress = {"home-t1": ("Done: find flights. " + "x" * 300, 1, 3), "home-t2": ("hers", 2, 2),
                "home-t3": ("finished", 3, 3)}
    s = count(jobs, [], 0, 0, NOW, progress)
    assert s.jobs == 2 and len(s.lines) == 1 and s.lines[0].startswith("1/3 · Done: find flights.")
    assert len(s.lines[0]) <= len("1/3 · ") + 110
    assert s.body() == {"signals": {"jobs": 2, "attn": 0, "lines": list(s.lines)}}
    assert count(jobs, [], 0, 0, NOW).body() == {"signals": {"jobs": 2, "attn": 0}}     # unchanged without lines


def test_a_missing_progress_table_never_costs_the_counts():
    class Conn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def transaction(self):
            class T:
                def __enter__(s): return s
                def __exit__(s, *a): return False
            return T()
        def execute(self, sql, args=()):
            if "v2_home_progress" in sql:
                raise RuntimeError('relation "v2_home_progress" does not exist')
            if "v2_home_tasks" in sql:
                rows = [("t1", "running", (NOW - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"), None, NOW,
                         OWNER)]
            elif "v2_home_notices" in sql:
                rows = []
            else:
                rows = 0
            return SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: (rows,))

    source = PostgresSignalSource("unused", OWNER, connect=lambda: Conn())
    assert source.read(NOW) == Signals(jobs=1, attn=0)


# --- #132 brain piece: triage_memory names the row it wrote -------------------------------------------------------

@pytest.mark.parametrize("existing,expected_action", [([], "insert"), ([("row-9", "basic.tea: likes tea")], "update")])
def test_triage_memory_reports_the_row_it_wrote(existing, expected_action):
    from test_extraction import FakeConn, CHRIS
    from aerys_v2.workers.extraction import triage_memory
    conn = FakeConn([("FROM memories", existing), ("RETURNING id", [("row-new",)])])
    outcome = {}
    action = triage_memory(conn, person_id=CHRIS, key_label="basic.tea", value_text="likes tea",
                           content="basic.tea: likes tea", context=None, event_date=None, embedding="[0.1]",
                           source_platform="portable", privacy_level="private", created_at="2026-12-04 12:00:00+00",
                           outcome=outcome)
    assert action == expected_action
    assert outcome.get("id") == ("row-new" if expected_action == "insert" else "row-9")


# --- Codex on 15bd1f1: an ended run never replaces or shows the current line ------------------------------------

def test_a_late_note_from_an_ended_run_never_replaces_the_current_line():
    store = hp.MemoryProgressStore()
    store.put(hp.parse_progress(note(run="run-2", line="the run now on this thread")), OWNER, NOW)
    store.ended.add("run-1")
    store.put(hp.parse_progress(note(run="run-1", line="late, from the old run")), OWNER, NOW + timedelta(seconds=5))
    assert [r.line for r in store.running_for(OWNER, NOW)] == ["the run now on this thread"]


def test_the_postgres_put_is_gated_on_the_runs_own_end_notice():
    asked = []

    class Conn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=None):
            asked.append((sql, params))
        def commit(self): pass

    store = hp.PostgresProgressStore("unused")
    store._connect = lambda: Conn()
    store.put(hp.parse_progress(note()), OWNER, NOW)
    sql, params = asked[-1]
    assert "WHERE NOT EXISTS (SELECT 1 FROM v2_home_notices n WHERE n.run_id = %(run_id)s" in sql
    assert set(params["ended"]) == set(hp.RUN_ENDED) and "progress" not in params["ended"]


def test_the_desktop_never_shows_an_ended_runs_line():
    asked = []

    class Conn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def transaction(self):
            class T:
                def __enter__(s): return s
                def __exit__(s, *a): return False
            return T()
        def execute(self, sql, args=()):
            asked.append((sql, args))
            if "v2_home_tasks" in sql:
                rows = [("t1", "running", (NOW - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"), None, NOW,
                         OWNER)]
            elif "FROM v2_home_notices" in sql and "v2_home_progress" not in sql:
                rows = []
            elif "v2_home_progress" in sql:
                rows = []
            else:
                rows = 0
            return SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: (rows,))

    PostgresSignalSource("unused", OWNER, connect=lambda: Conn()).read(NOW)
    sql, args = next(a for a in asked if "v2_home_progress" in a[0])
    assert "NOT EXISTS" in sql and "n.run_id = p.run_id" in sql and set(args[2]) == set(hp.RUN_ENDED)
