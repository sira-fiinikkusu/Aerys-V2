-- 035: G3, an email goes only as the draft he was shown (#257, Chris 12/03 19:49 "go with your picks"; Nod review
-- item 7). Additive, IF NOT EXISTS.
--
-- v2_email_drafts: each draft she showed him (draft_email), one row per draft, by thread. digest = the mail exactly
-- as send_email would send it (recipients, the collapsed subject, the trimmed body); the words themselves are not
-- kept here. human_id = the id of his message that was newest when she drafted it, so a send needs a NEWER message
-- from him (his yes). state: shown -> sending (claimed, atomically, by one process) -> sent | failed; a definite
-- refusal by the mail tool puts it back to shown. A draft never goes twice.
CREATE TABLE IF NOT EXISTS v2_email_drafts (
    id         BIGSERIAL PRIMARY KEY,
    thread_id  TEXT NOT NULL,
    digest     TEXT NOT NULL,
    human_id   TEXT NOT NULL DEFAULT '',
    state      TEXT NOT NULL DEFAULT 'shown' CHECK (state IN ('shown', 'sending', 'sent', 'failed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    state_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS v2_email_drafts_thread ON v2_email_drafts (thread_id, id DESC);
