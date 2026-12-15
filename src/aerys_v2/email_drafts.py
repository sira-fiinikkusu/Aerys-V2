"""G3: an email goes only as the draft he was shown, after his yes (#257, Chris 12/03 19:49; Nod review item 7).

Before this, on a turn where she had read nothing from outside, the only thing between her and a sent email was
the model's own confirmed=true. Now the outside guard (outside_guard.py) asks, on such a turn, before send_email
runs:
  1. the mail matches the NEWEST draft she showed in this thread (draft_email, recorded here as a digest);
  2. that draft was shown before his latest message (a newer message from him exists);
  3. his latest message is a plain yes (plain_yes: a yes or a send word, with at most a few courtesy words);
  4. the draft is claimed atomically, under a per-thread lock that recording also takes, and only while it is
     still the newest (shown -> sending), so two processes or two calls never send it, or an older draft, twice.
After the send: 'Sent:' marks it sent; a DEFINITE refusal before or by the server (PRE_SEND, below) puts it back to
shown (nothing went); anything else, a transport break included, marks it failed (it may have gone; a new draft
is needed). A claim left 'sending' by a crash is marked failed after STALE, never retried (it may have gone).
G3 is wired per process (install, by the factory), independent of the approval gate: when it is switched on but
its table can't be reached, a clean-turn send is refused. After outside text his Approve button showing the exact
mail decides (D28); the approval replay never passes through here. The draft's words are never stored: a digest.
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import timedelta

log = logging.getLogger(__name__)

#: A draft older than this is not the one he just said yes to.
FRESH = timedelta(hours=24)
#: A claim older than this that never finished (a crash) is failed: it may have gone, so never retried.
STALE = timedelta(minutes=10)

#: Words that say "send it" on their own.
_CORE = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "alright", "all right", "send", "send it", "send that",
         "send the email", "send the mail", "send it now", "go ahead", "go ahead and send it", "go for it", "do it",
         "ship it", "please send", "please send it", "send it please", "yes send it", "yes send", "yes please",
         "yes go ahead", "ok send it", "okay send it", "sure send it", "yeah send it", "yep send it",
         "yes do it", "yeah go ahead", "yep go ahead", "sure go ahead", "ok go ahead"}
#: Words that may come before (praise) or after (courtesy), never alone.
_BEFORE = ("looks good", "sounds good", "that works", "that's good", "thats good", "perfect", "great", "good", "nice")
_AFTER = ("please", "thanks", "thank you", "now", "thx", "ty")


def digest(to: str, subject: str, body: str) -> str:
    """The mail as send_email sends it: the set of recipients (lowercased, trimmed, sorted, without duplicates: the
    same people in another order is the same mail, fence 18 review 2), collapsed subject, trimmed body. Also the
    send-once key (email_sent.mail_key)."""
    addrs = ",".join(sorted({a.strip().lower() for a in str(to or "").split(",") if a.strip()}))
    subj = " ".join(str(subject or "").split())
    text = str(body or "").strip()
    return hashlib.sha256("\x1f".join((addrs, subj, text)).encode()).hexdigest()


def plain_yes(text: str) -> bool:
    """His whole message says send it: a core yes or send phrase, optionally after praise and before courtesy
    words, each a whole word. Courtesy or praise alone ("thanks", "looks good") is not a yes."""
    t = " ".join(re.sub(r"[!.,;:]+", " ", str(text or "").lower().replace("’", "'")).split())
    if not t or len(t) > 60:
        return False
    changed = True
    while changed:
        changed = False
        for w in _AFTER:
            if t.endswith(" " + w):
                t, changed = t[: -len(w) - 1].strip(), True
        for w in _BEFORE:
            if t.startswith(w + " "):
                t, changed = t[len(w) + 1:].strip(), True
    return t in _CORE


#: The mail tool's words for a send that certainly did not happen (checked before it, or refused by the server).
PRE_SEND = ("NOT SENT: send_email requires confirmed=true", "NOT SENT: the body is empty", "NOT SENT: that email address",
            "NOT SENT: I couldn't check the recipient", "NOT SENT: couldn't assemble", "NOT SENT: the mail server is unreachable",
            "NOT SENT: the mail server refused")


def definitely_not_sent(text: str) -> bool:
    """Only the listed certain refusals reopen a draft; anything else (a break mid-send included) fails it."""
    return any(str(text or "").startswith(p) for p in PRE_SEND)


class EmailDrafts:
    """The v2_email_drafts table (migration 035). connect is psycopg.connect-shaped; each call is one short
    transaction. record and claim take the same per-thread transaction lock, so a draft recorded while a send is
    being checked is either seen by it or comes after it."""

    def __init__(self, database_url: str, connect=None):
        self.url = database_url
        if connect is None:
            import psycopg
            connect = psycopg.connect
        self.connect = connect

    @staticmethod
    def _lock(c, thread_id):
        c.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("v2_email_drafts:" + str(thread_id),))

    def record(self, thread_id: str, mail_digest: str, human_id: str) -> None:
        with self.connect(self.url, connect_timeout=5) as c:
            self._lock(c, thread_id)
            c.execute("INSERT INTO v2_email_drafts (thread_id, digest, human_id) VALUES (%s, %s, %s)",
                      (str(thread_id), mail_digest, str(human_id or "")))

    def newest(self, thread_id: str):
        """(id, digest, human_id, state, fresh, recent) of the newest draft in the thread, or None. A stale claim (a
        crash between claim and finish) is marked failed first. recent: its state changed within STALE (fence 18: a
        draft sent that recently is never sent again; an older sent one may be, to a known recipient)."""
        with self.connect(self.url, connect_timeout=5) as c:
            c.execute("UPDATE v2_email_drafts SET state = 'failed', state_at = now() "
                      "WHERE thread_id = %s AND state = 'sending' AND state_at < now() - %s", (str(thread_id), STALE))
            row = c.execute("SELECT id, digest, human_id, state, created_at > now() - %s, state_at > now() - %s "
                            "FROM v2_email_drafts WHERE thread_id = %s ORDER BY id DESC LIMIT 1",
                            (FRESH, STALE, str(thread_id))).fetchone()
        return tuple(row) if row else None

    def claim(self, draft_id: int, thread_id: str) -> bool:
        """shown -> sending, only while it is still the newest draft in its thread (under the thread's lock)."""
        with self.connect(self.url, connect_timeout=5) as c:
            self._lock(c, thread_id)
            row = c.execute("UPDATE v2_email_drafts SET state = 'sending', state_at = now() "
                            "WHERE id = %s AND state = 'shown' AND thread_id = %s AND id = "
                            "(SELECT max(id) FROM v2_email_drafts WHERE thread_id = %s) RETURNING id",
                            (draft_id, str(thread_id), str(thread_id))).fetchone()
        return row is not None

    def finish(self, draft_id: int, state: str) -> None:
        assert state in ("sent", "failed", "shown")
        with self.connect(self.url, connect_timeout=5) as c:
            c.execute("UPDATE v2_email_drafts SET state = %s, state_at = now() WHERE id = %s AND state = 'sending'",
                      (state, draft_id))


# His turn, as ask() sees it before the graph runs: (that turn's own id, his original words). Set by the service for
# every turn, cleared ("none of his words") on her own wake-ups and home-job returns. G3 reads ONLY this: the graph's
# messages can't say which one is his current turn (the current request reaches the action graph unstamped, the
# brain appends its own corrections as HumanMessages, and a stamped history message is an OLDER turn). Codex, 4257b35.
import contextvars as _cv
CURRENT_TURN: _cv.ContextVar = _cv.ContextVar("aerys_g3_current_turn", default=None)

# Per process (the factory installs it). required: G3 is switched on, so a missing store refuses a clean send.
_store = None
_required = False


def install(store, *, required: bool) -> None:
    global _store, _required
    _store, _required = store, bool(required)


def current():
    return _store, _required


NOT_SHOWN = ("NOT SENT: this isn't the draft he was shown. Show him the exact draft (draft_email) and send it only "
             "after he says yes to it.")
NO_YES = ("NOT SENT: his latest message isn't a plain yes to the draft. Ask him whether to send it, and send only "
          "after he says yes.")
TOO_OLD = "NOT SENT: that draft is more than a day old. Show it to him again (draft_email) before sending."
ALREADY = "NOT SENT: that draft is already sent, being sent, or may have gone; it never goes twice. Ask him."
DOWN = "NOT SENT: I couldn't check the draft he was shown, so nothing was sent."
CONFIRMED_DRAFT = "confirmed_draft_G3"
