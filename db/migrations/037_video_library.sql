-- 037: her video library (#305 step 2; owner 12/06 23:01-23:03: "a vault similar to obsidian, or just her postgres would
-- be a cool way to store videos in a way she can recall them later" ... "this works yes"). Additive, IF NOT EXISTS.
--
-- v2_video_library: one row per (person, video) she has watched: clip_id = the forge's clip id (the same video whatever
-- its link's signature), person_id = who sent it (the turn's caller; the library is kept per person, like her memory,
-- so two people who send the same clip each get their own entry), timeline = her latest whole-clip timeline (what was
-- seen, said and heard, as text), summary = her own words about it (her reply after the watch), memory_kept_at = when
-- the memory pointing at this entry was written (owner 12/07 09:42: recall must be ambient, like her other memory). The full clip lives on the forge for 30
-- days after her last look; this row and its stills stay.
-- v2_video_stills: the key stills she kept (Grab), as JPEG bytes in this database (on the NAS, in the nightly backup),
-- each with the time it came from and her caption, tied to that person's entry.
CREATE TABLE IF NOT EXISTS v2_video_library (
    person_id   TEXT NOT NULL,
    clip_id     TEXT NOT NULL,
    source      TEXT NOT NULL,
    link        TEXT NOT NULL,
    duration    REAL NOT NULL,
    timeline    TEXT NOT NULL DEFAULT '',
    summary     TEXT NOT NULL DEFAULT '',
    first_seen  TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen   TIMESTAMPTZ NOT NULL DEFAULT now(),
    memory_kept_at TIMESTAMPTZ,
    PRIMARY KEY (person_id, clip_id)
);
CREATE INDEX IF NOT EXISTS v2_video_library_recent ON v2_video_library (person_id, last_seen DESC);
-- An install that ran an earlier draft of this migration gets the column too (Codex vmem r1 #6).
ALTER TABLE v2_video_library ADD COLUMN IF NOT EXISTS memory_kept_at TIMESTAMPTZ;

CREATE TABLE IF NOT EXISTS v2_video_stills (
    id          BIGSERIAL PRIMARY KEY,
    person_id   TEXT NOT NULL,
    clip_id     TEXT NOT NULL,
    at_s        REAL NOT NULL,
    caption     TEXT NOT NULL DEFAULT '',
    jpeg        BYTEA NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (person_id, clip_id) REFERENCES v2_video_library (person_id, clip_id)
);
CREATE INDEX IF NOT EXISTS v2_video_stills_entry ON v2_video_stills (person_id, clip_id, at_s);
