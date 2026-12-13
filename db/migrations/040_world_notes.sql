-- 040: her time with his notes as its own event (#306; owner 12/13 14:21 "i recommend separating the events").
-- Additive. v2_world takes a fourth kind of row, 'notes', and keeps everything she said at each step of a sitting
-- (so a "not today" and its reason can be read). The notes' own text is never stored: only what she asked for.
ALTER TABLE v2_world ADD COLUMN IF NOT EXISTS steps JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE v2_world DROP CONSTRAINT IF EXISTS v2_world_sitting_check;
ALTER TABLE v2_world ADD CONSTRAINT v2_world_sitting_check CHECK (sitting IN ('morning', 'midday', 'evening', 'notes'));
