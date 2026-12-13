-- 039: WorldWeave → ToneCraft, step 0 shadow (#302/#306/#291; owner's six calls 12/13 10:39). Additive, IF NOT EXISTS.
--
-- One row per sitting: the snapshot of real signals (each with its source), the paragraph she wrote from it, what she
-- looked at in his notes (kind and what she asked for; never the notes' text), and the line she would have brought
-- him (recorded, not sent, while this is shadow). Nothing reads this table on a turn.
CREATE TABLE IF NOT EXISTS v2_world (
    id          BIGSERIAL PRIMARY KEY,
    person_id   UUID NOT NULL,
    sitting     TEXT NOT NULL CHECK (sitting IN ('morning', 'midday', 'evening')),
    taken_at    TIMESTAMPTZ NOT NULL,
    snapshot    JSONB NOT NULL,
    paragraph   TEXT NOT NULL,
    would_tell  TEXT NOT NULL DEFAULT '',
    reads       JSONB NOT NULL DEFAULT '[]'::jsonb,
    model       TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS v2_world_person_taken ON v2_world (person_id, taken_at DESC);
