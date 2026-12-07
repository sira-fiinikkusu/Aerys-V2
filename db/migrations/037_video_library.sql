-- 037: her video library (#305 step 2; owner 12/06 23:01-23:03: "a vault similar to obsidian, or just her postgres would
-- be a cool way to store videos in a way she can recall them later" ... "this works yes"). Additive, IF NOT EXISTS.
--
-- v2_video_library: one row per video she has watched (id = the forge's clip id, the same video whatever its link's
-- signature). person_id = who sent it (the turn's caller), timeline = her latest whole-clip timeline (what was seen,
-- said and heard, as text), summary = her own words when she keeps one. The full clip lives on the forge for 30 days
-- after her last look; this row and its stills stay.
-- v2_video_stills: the key stills she kept (Grab), as JPEG bytes in this database (on the NAS, in the nightly backup),
-- each with the time it came from and her caption.
CREATE TABLE IF NOT EXISTS v2_video_library (
    id          TEXT PRIMARY KEY,
    person_id   TEXT NOT NULL,
    source      TEXT NOT NULL,
    link        TEXT NOT NULL,
    duration    REAL NOT NULL,
    timeline    TEXT NOT NULL DEFAULT '',
    summary     TEXT NOT NULL DEFAULT '',
    first_seen  TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS v2_video_library_person ON v2_video_library (person_id, last_seen DESC);

CREATE TABLE IF NOT EXISTS v2_video_stills (
    id          BIGSERIAL PRIMARY KEY,
    video_id    TEXT NOT NULL REFERENCES v2_video_library (id),
    at_s        REAL NOT NULL,
    caption     TEXT NOT NULL DEFAULT '',
    jpeg        BYTEA NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS v2_video_stills_video ON v2_video_stills (video_id, at_s);
