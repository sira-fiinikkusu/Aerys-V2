"""G3: an email goes only as the draft he was shown, after his yes (#257, Chris 12/03 19:49; Nod review item 7).

Before this, on a turn where she had read nothing from outside, the only thing between her and a sent email was
the model's own confirmed=true. Now the outside guard (outside_guard.py) asks, on such a turn, before send_email
runs:
  1. the mail matches the NEWEST draft she showed in this thread (draft_email, recorded here as a digest);
  2. that draft was shown before his latest message (a newer message from him exists);
  3. his latest message is a plain yes (YES below: short, nothing else in it; anything longer is a question back);
  4. the draft is claimed atomically (shown -> sending), so two processes or two calls never send it twice.
After the send: 'Sent:' marks it sent; a definite 'NOT SENT' by the mail tool puts it back to shown (nothing went);
anything else marks it failed (it may have gone; a new draft is needed). An email after outside text is unchanged:
his Approve button showing the exact mail decides (D28), and the approval replay never passes through here.
The draft's words are never stored here: only the digest.
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import timedelta

log = logging.getLogger(__name__)

#: A draft older than this is not the one he just said yes to.
FRESH = timedelta(hours=24)
#: His whole latest message, lowercased and trimmed of punctuation, must be one of these shapes.
YES = re.compile(
    r"^(?:(?:ok(?:ay)?|yes|yeah|yep|yup|sure|alright|all right|perfect|great|looks good|sounds good|good)[\s,!.]*)*"
    r"(?:yes|yeah|yep|yup|sure|ok(?:ay)?|send(?: it| that| the email| the mail| it now)?|go(?: ahead)?(?: and send it)?|"
    r"do it|please send(?: it)?|send it please|ship it|go for it|that's good,? send it|that works,? send it)?"
    r"(?:[\s,!.]*(?:please|thanks|thank you|now))*$")


def digest(to: str, subject: str, body: str) -> str:
    """The mail exactly as send_email sends it: recipients (lowercased, in order), collapsed subject, trimmed body."""
    addrs = ",".join(a.strip().lower() for a in str(to or "").split(",") if a.strip())
    subj = " ".join(str(subject or "").split())
    text = str(body or "").strip()
    return hashlib.sha256("\x1f".join((addrs, subj, text)).encode()).hexdigest()


def plain_yes(text: str) -> bool:
    t = " ".join(str(text or "").lower().replace("’", "'").split()).strip(" .!,")
    return bool(t) and len(t) <= 60 and bool(YES.fullmatch(t))


class EmailDrafts:
    """The v2_email_drafts table (migration 035). connect is psycopg.connect-shaped; every call is its own short
    transaction."""

    def __init__(self, database_url: str, connect=None):
        self.url = database_url
        if connect is None:
            import psycopg
            connect = psycopg.connect
        self.connect = connect

    def record(self, thread_id: str, mail_digest: str, human_id: str) -> None:
        with self.connect(self.url, connect_timeout=5) as c:
            c.execute("INSERT INTO v2_email_drafts (thread_id, digest, human_id) VALUES (%s, %s, %s)",
                      (str(thread_id), mail_digest, str(human_id or "")))

    def newest(self, thread_id: str):
        """(id, digest, human_id, state, fresh) of the newest draft in the thread, or None."""
        with self.connect(self.url, connect_timeout=5) as c:
            row = c.execute("SELECT id, digest, human_id, state, created_at > now() - %s FROM v2_email_drafts "
                            "WHERE thread_id = %s ORDER BY id DESC LIMIT 1", (FRESH, str(thread_id))).fetchone()
        return tuple(row) if row else None

    def claim(self, draft_id: int) -> bool:
        with self.connect(self.url, connect_timeout=5) as c:
            row = c.execute("UPDATE v2_email_drafts SET state = 'sending', state_at = now() "
                            "WHERE id = %s AND state = 'shown' RETURNING id", (draft_id,)).fetchone()
        return row is not None

    def finish(self, draft_id: int, state: str) -> None:
        assert state in ("sent", "failed", "shown")
        with self.connect(self.url, connect_timeout=5) as c:
            c.execute("UPDATE v2_email_drafts SET state = %s, state_at = now() WHERE id = %s AND state = 'sending'",
                      (state, draft_id))


NOT_SHOWN = ("NOT SENT: this isn't the draft he was shown. Show him the exact draft (draft_email) and send it only "
             "after he says yes to it.")
NO_YES = ("NOT SENT: his latest message isn't a plain yes to the draft. Ask him whether to send it, and send only "
          "after he says yes.")
TOO_OLD = "NOT SENT: that draft is more than a day old. Show it to him again (draft_email) before sending."
ALREADY = "NOT SENT: that draft is already sent or being sent; it never goes twice."
DOWN = "NOT SENT: I couldn't check the draft he was shown, so nothing was sent."
CONFIRMED_DRAFT = "confirmed_draft_G3"
