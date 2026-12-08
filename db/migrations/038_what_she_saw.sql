-- 038: what she saw, for her nightly reflection (#291; owner 12/08 13:15 "this is okay"). Additive, IF NOT EXISTS.
--
-- v2_turns.seen: per turn, each tool's answer trimmed short and the ids of the memories she was shown (ids, never
-- copies: a memory forgotten later stays forgotten). v2_reachouts.basis: the facts an unasked message was built from
-- (the welcome home's stops with the named places near them, the brief's calendar and forecast). Both are kept 14 days
-- and then cleared by her sleep job (sleep.forget_seen); her reflection runs the next night, so 14 days is room to spare.
ALTER TABLE v2_turns ADD COLUMN IF NOT EXISTS seen JSONB;
ALTER TABLE v2_reachouts ADD COLUMN IF NOT EXISTS basis TEXT;
