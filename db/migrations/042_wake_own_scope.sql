-- 042: a wake-up's recall scope follows how it was set (#324 item 14, round 2, 2026-12-14). Since 12/14 a wake-up
-- can search his memory and past conversations. It reads his OWN scope (private facts and conversations included)
-- only when it was set plainly by him in a private place: his typed text or his voice as a strong named match, on a
-- private turn that is not a shared room, a shared screen or Kael's line, with nobody else's voice, room or relay in
-- it (wakeups.set_privately). A wake-up set by one of her own runs takes that run's scope, never more.
--   own_scope  written at add; afterwards it moves only with the note (a note rewritten in his own private turn
--              reads his own, a note rewritten anywhere else reads the public view). Every wake-up set before this
--              column existed reads false: the public view, as before 12/14; one he sets again in his DM reads his own.
-- Additive and idempotent: safe to run twice; existing rows take the default.
ALTER TABLE v2_wakeups ADD COLUMN IF NOT EXISTS own_scope BOOLEAN NOT NULL DEFAULT false;
