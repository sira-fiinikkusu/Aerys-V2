-- 044: she looks around by herself (#356). Additive, IF NOT EXISTS. PROD `aerys_v2` DATABASE.
--
-- One row per glance: what the house looked like, what (if anything) she would say or said, and what became of it.
-- In shadow nothing leaves this table: Chris reads the rows and says which ones he'd have liked to hear.
CREATE TABLE IF NOT EXISTS v2_glances (
    id          BIGSERIAL PRIMARY KEY,
    person_id   UUID NOT NULL,
    taken_at    TIMESTAMPTZ NOT NULL,
    picture     TEXT NOT NULL,
    words       TEXT NOT NULL DEFAULT '',
    outcome     TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS v2_glances_person_taken ON v2_glances (person_id, taken_at DESC);
