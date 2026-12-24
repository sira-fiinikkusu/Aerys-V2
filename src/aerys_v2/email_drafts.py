"""G3: an email goes only as the draft he was shown, after his yes (#257, Chris 12/03 19:49; Nod review item 7).

Before this, on a turn where she had read nothing from outside, the only thing between her and a sent email was
the model's own confirmed=true. Now the outside guard (outside_guard.py) asks, on such a turn, before send_email
runs:
  1. the mail matches the NEWEST draft she showed in this thread (draft_email, recorded here as a digest);
  2. that draft was shown before his latest message (a newer message from him exists);
  3. his latest message is a yes to it (says_yes: plain_yes's own words at once, else Jev's judgement; a yes with a
     change in it is never one);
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
_CORE = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "alright", "all right", "absolutely", "definitely", "of course",
         "send", "send it", "send that", "send this", "just send it", "send that one", "send that email", "send the draft",
         "send it off", "go ahead and send that", "go ahead and send the email",
         "send the email", "send the mail", "send it now", "go ahead", "go ahead and send it", "go for it", "do it",
         "ship it", "please send", "please send it", "send it please", "yes send it", "yes send", "yes please",
         "yes go ahead", "ok send it", "okay send it", "sure send it", "yeah send it", "yep send it",
         "yes do it", "yeah go ahead", "yep go ahead", "sure go ahead", "ok go ahead"}
#: Words that may stand around those (praise, courtesy, her name), never alone.
_AROUND = ("looks good", "looks great", "that looks good", "that looks great", "it looks good", "sounds good", "that works",
           "that's good", "thats good", "that's great", "that's perfect", "perfect", "great", "good", "nice", "love it",
           "please", "thanks", "thank you", "now", "thx", "ty", "aerys")
#: A thumbs-up and its kind, with a skin tone or not, says no more than the words beside it.
_CHEER = re.compile("[\U0001F44D\U0001F44C\u2705\U0001F642\U0001F60A\U0001F389\u2764\U0001F64F\U0001F3FB-\U0001F3FF\uFE0F]")


def digest(to: str, subject: str, body: str) -> str:
    """The mail as send_email sends it: the set of recipients (lowercased, trimmed, sorted, without duplicates: the
    same people in another order is the same mail, fence 18 review 2), collapsed subject, trimmed body. Also the
    send-once key (email_sent.mail_key)."""
    addrs = ",".join(sorted({a.strip().lower() for a in str(to or "").split(",") if a.strip()}))
    subj = " ".join(str(subject or "").split())
    text = str(body or "").strip()
    return hashlib.sha256("\x1f".join((addrs, subj, text)).encode()).hexdigest()


def plain_yes(text: str) -> bool:
    """His whole message says send it: nothing but yes and send phrases (_CORE, at least one) and the words that may
    stand around them (12/24: in any order, so "Yes, that looks good. Send it." is one). Courtesy or praise alone
    ("thanks", "looks good") is not a yes, and any other word makes it not a plain one."""
    t = " ".join(re.sub(r"[!.,;:]+", " ", _CHEER.sub(" ", str(text or "").lower().replace("’", "'"))).split())
    return len(t) <= 100 and _PLAIN.fullmatch(t) is not None


def _any(words) -> str:
    return "(?:" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + ")"


_PLAIN = re.compile(rf"(?:{_any(_CORE | set(_AROUND))} )*{_any(_CORE)}(?: {_any(_CORE | set(_AROUND))})*")

#: Words that touch the mail, its time or its terms: never asked about, always a no (the draft he saw is what goes).
_CHANGE = re.compile(r"\?|\d|\b(?:but|except|instead|change|edit|fix|make|add|remove|drop|cut|cc|bcc|only|unless|until|if|when"
                     r"|once|after|before|later|tomorrow|tonight|wait|hold|not|don'?t|no|nope|nah|never|first|also|too|and"
                     r"|to(?! (?:go|send)\b)|with|without)\b", re.I)
#: Jev's judgement for a yes in other words (12/24), through the bounded call that asks "was that for me?"
#: (addressed_check.AddressedCheck). Only a near-certain yes counts; no answer in time is no yes, as before.
YES_QUESTION_ID = "yes_send_it"
YES_QUESTIONS = {
    YES_QUESTION_ID: {
        "type": "noul",
        "instructions": ("The assistant showed him the exact draft of an email. `she_said` is the end of her last message "
                         "to him and `heard` is his answer to it. Does he say yes, send that email exactly as it is?"),
        "criteria": {
            "true": "He tells the assistant to send it, or plainly agrees to sending it, and asks for no change at all "
                    "(for example 'yep, that one is ready to go', 'fire away', 'you can mail that').",
            "false": "Anything else: he wants any change to it, names a condition or another time, asks something, only "
                     "praises it, says yes to another question she asked in `she_said`, talks about something else, or "
                     "it isn't clear (for example 'yes, make it Friday', 'I like it', 'who is that for').",
        },
    }
}
YES_ABOVE = 0.8        # 12/24, 17 lines on the real judge with her real last line: every yes 0.81 to 0.96, all else 0.50 or less
_NOT_AT_HAND = "(her last message to him is not at hand)"
_judge = None


def install_judge(judge) -> None:
    global _judge
    _judge = judge


def judge_for(settings):
    from aerys_v2.addressed_check import AddressedCheck, check_for

    check = check_for(settings)                 # None without its key: the plain words alone, as before
    return AddressedCheck(check.client, questions=YES_QUESTIONS, question_id=YES_QUESTION_ID) if check else None


def her_last_words(messages, said: str) -> str:
    """The last line of what she said to him before the message SAID ("" when it isn't there): what his yes answers. Only
    that line: the draft above it stays here."""
    from aerys_v2.channels.own_words import own_words

    def words(m) -> str:
        c = getattr(m, "content", "")
        return c if isinstance(c, str) else "\n".join(
            str(b.get("text") or "") for b in c or () if isinstance(b, dict) and b.get("type") == "text")

    said, at = str(said or "").strip(), None
    for i, m in enumerate(messages or ()):
        if getattr(m, "type", "") == "human" and said and said in own_words(words(m)):
            at = i
    for m in reversed(list(messages or ())[:at or 0]):
        if getattr(m, "type", "") == "ai" and words(m).strip():
            return words(m).strip().splitlines()[-1].strip()[-200:]
    return ""


def says_yes(text: str, she_said: str = "") -> bool:
    """Is his message a yes to the draft he was shown? The plain words at once; anything that could be a change is a
    no; the rest is Jev's call, with the end of what she last said to him (12/24: "yep, have at it" may answer something
    she asked after the draft)."""
    if plain_yes(text):
        return True
    said = str(text or "").strip().replace("’", "'")
    if _judge is None or not said or len(said) > 200 or _CHANGE.search(said):     # a long message says more than yes
        return False
    try:
        chance = _judge(said, she_said or _NOT_AT_HAND, "")
    except Exception:
        log.warning("G3: the yes check failed; not a yes", exc_info=True)
        return False
    return chance is not None and chance >= YES_ABOVE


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

    def _c(self):
        return self.connect(self.url, connect_timeout=5, options="-c statement_timeout=5000")

    @staticmethod
    def _lock(c, thread_id):
        c.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("v2_email_drafts:" + str(thread_id),))

    def record(self, thread_id: str, mail_digest: str, human_id: str) -> None:
        with self._c() as c:
            self._lock(c, thread_id)
            c.execute("INSERT INTO v2_email_drafts (thread_id, digest, human_id) VALUES (%s, %s, %s)",
                      (str(thread_id), mail_digest, str(human_id or "")))

    def newest(self, thread_id: str):
        """(id, digest, human_id, state, fresh, recent) of the newest draft in the thread, or None. A stale claim (a
        crash between claim and finish) is marked failed first. recent: its state changed within STALE (fence 18: a
        draft sent that recently is never sent again; an older sent one may be, to a known recipient)."""
        with self._c() as c:
            c.execute("UPDATE v2_email_drafts SET state = 'failed', state_at = now() "
                      "WHERE thread_id = %s AND state = 'sending' AND state_at < now() - %s", (str(thread_id), STALE))
            row = c.execute("SELECT id, digest, human_id, state, created_at > now() - %s, state_at > now() - %s "
                            "FROM v2_email_drafts WHERE thread_id = %s ORDER BY id DESC LIMIT 1",
                            (FRESH, STALE, str(thread_id))).fetchone()
        return tuple(row) if row else None

    def claim(self, draft_id: int, thread_id: str) -> bool:
        """shown -> sending, only while it is still the newest draft in its thread (under the thread's lock)."""
        with self._c() as c:
            self._lock(c, thread_id)
            row = c.execute("UPDATE v2_email_drafts SET state = 'sending', state_at = now() "
                            "WHERE id = %s AND state = 'shown' AND thread_id = %s AND id = "
                            "(SELECT max(id) FROM v2_email_drafts WHERE thread_id = %s) RETURNING id",
                            (draft_id, str(thread_id), str(thread_id))).fetchone()
        return row is not None

    def finish(self, draft_id: int, state: str) -> None:
        assert state in ("sent", "failed", "shown")
        with self._c() as c:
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
