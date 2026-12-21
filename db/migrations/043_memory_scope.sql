-- 043: the household shelf (#344, Chris 12/21 12:19). RUNS AGAINST THE PROD `aerys` DATABASE (the `memories`
-- table), NOT aerys_v2 like the rest of this folder. Apply by hand, once, before HOUSEHOLD_SHELF is turned on
-- anywhere (brain, extractor, door): with the setting on, every reader and writer names this column.
--
-- memories.scope: who a fact belongs to.
--   person     the author's own (every row today, and the default for every new row)
--   household  a fact about the shared home or its pets that both adults would naturally know. The row stays on its
--              author (person_id keeps who said it); the shelf only lets a verified household member read it, on a
--              private turn or in a household-only room (services/household.household_shelf).
-- Nothing is copied, moved or deleted. Rows become household only through the code's privacy checks (the extractor,
-- the remember tool) or the approved-list backfill (scripts/household_backfill.py).
--
-- Additive and idempotent: safe to run twice. ADD COLUMN with a constant default is metadata-only on PG 11+ (no
-- table rewrite). The CHECK is named inline in the ADD COLUMN, so a second run skips both together. The index is a
-- plain CREATE INDEX (not CONCURRENTLY: that cannot run inside a transaction, and a failed concurrent build leaves an
-- invalid index that IF NOT EXISTS would then skip); the partial index covers only household rows, a few dozen.
ALTER TABLE memories ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL DEFAULT 'person'
    CONSTRAINT memories_scope_chk CHECK (scope IN ('person', 'household'));
CREATE INDEX IF NOT EXISTS idx_memories_household ON memories (person_id)
    WHERE deleted_at IS NULL AND scope = 'household';
