-- 041: who she has already emailed with his yes (fence item 18, Chris 12/14: "same here" to "let her email people
-- she has already written to with your yes"). Additive, IF NOT EXISTS.
--
-- v2_email_sent: one row per recipient of each email that really went from her own address ('Sent:' from the mail
-- tool). how says what let it go:
--   his_yes               the draft he was shown, after his plain yes in a turn that is his own (email_sent.py)
--   his_tap               his Approve button showing the exact mail (D28, outside_guard.action_executor)
--   known_recipient       every recipient already had a his_yes or his_tap row, so it went without asking again
--   confirmed_flag        only her own confirmed=true (the draft gate switched off): a record, never "known"
--   yes_not_his_own_turn  a yes to the shown draft on another line (Kael's line, the panel, the lens): never "known"
-- An address counts as already written to only with a his_yes or his_tap row. The code lowercases and trims the
-- address and nothing else (no display names, no plus-address or dot folding). No subject or body is kept here: her
-- Gmail Sent folder holds the mail itself.
CREATE TABLE IF NOT EXISTS v2_email_sent (
    id        BIGSERIAL PRIMARY KEY,
    sent_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    address   TEXT NOT NULL CHECK (length(btrim(address)) > 0),
    how       TEXT NOT NULL CHECK (how IN ('his_yes', 'his_tap', 'known_recipient', 'confirmed_flag',
                                           'yes_not_his_own_turn')),
    thread_id TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS v2_email_sent_known ON v2_email_sent (address) WHERE how IN ('his_yes', 'his_tap');

-- v2_email_send_once: a known-recipient send reserves its exact mail before it goes (the v2_message_sends pattern,
-- migration 029). mail_hash = sha256 of the recipient set, the collapsed subject and the trimmed body; no words or
-- addresses are kept here. pending blocks the same mail until it is finished (it may have gone); ok or failed (a
-- break mid-send: it may have gone) block it for ten minutes; cleared (a definite refusal: nothing went) blocks nothing.
CREATE TABLE IF NOT EXISTS v2_email_send_once (
    id           BIGSERIAL PRIMARY KEY,
    attempted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    mail_hash    TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'ok', 'failed', 'cleared'))
);
CREATE INDEX IF NOT EXISTS v2_email_send_once_recent ON v2_email_send_once (mail_hash, attempted_at DESC);
