-- 036: #276 part 2, option A (Chris 12/04 11:50 "A"): a running home job's latest progress, kept quietly. Additive,
-- IF NOT EXISTS.
--
-- v2_home_progress: one row per job thread on her home body, overwritten by each 'progress' notice (a plan item done,
-- or one blocked). line = the home body's own progress_line (scrubbed there, capped at 480 characters), done/total =
-- plan items, blocked = how many are blocked. person_id = whose job, from her own record (never from the notice).
-- Nothing reads a row once its run has ended (a later notice for the same run_id says so) or after 3 hours.
CREATE TABLE IF NOT EXISTS v2_home_progress (
    thread_id  TEXT PRIMARY KEY,
    run_id     TEXT NOT NULL,
    person_id  TEXT NOT NULL,
    line       TEXT NOT NULL,
    done       INTEGER NOT NULL DEFAULT 0,
    total      INTEGER NOT NULL DEFAULT 0,
    blocked    INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS v2_home_progress_person ON v2_home_progress (person_id, updated_at DESC);
