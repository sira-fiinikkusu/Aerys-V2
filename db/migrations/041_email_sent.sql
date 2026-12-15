-- 041: who she has already emailed with his yes (fence item 18, Chris 12/14: "same here" to "let her email people
-- she has already written to with your yes"). Additive, IF NOT EXISTS.
--
-- v2_email_sent: one row per recipient of each email that really went from her own address ('Sent:' from the mail
-- tool). how says what let it go:
--   his_yes          the draft he was shown, after his plain yes (G3, email_drafts.py)
--   his_tap          his Approve button showing the exact mail (D28, outside_guard.action_executor)
--   known_recipient  every recipient already had a his_yes or his_tap row, so it went without asking again
--   confirmed_flag   only her own confirmed=true (the draft gate switched off): a record, never "known"
-- An address counts as already written to only with a his_yes or his_tap row. address is lowercased and trimmed,
-- nothing else (no display names, no plus-address or dot folding). No subject or body is kept here: her Gmail Sent
-- folder holds the mail itself.
CREATE TABLE IF NOT EXISTS v2_email_sent (
    id        BIGSERIAL PRIMARY KEY,
    sent_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    address   TEXT NOT NULL CHECK (address = lower(btrim(address)) AND length(address) > 0),
    how       TEXT NOT NULL CHECK (how IN ('his_yes', 'his_tap', 'known_recipient', 'confirmed_flag')),
    thread_id TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS v2_email_sent_known ON v2_email_sent (address) WHERE how IN ('his_yes', 'his_tap');
CREATE INDEX IF NOT EXISTS v2_email_sent_recent ON v2_email_sent (sent_at DESC);
