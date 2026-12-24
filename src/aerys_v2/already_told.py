"""Did she already tell him this herself? (#341)

12/20: Kael's answer on a ticket came back while the room was mid-conversation, so the reach-out desk held it. The
answer was in her thread, so two minutes later she told him in her own words; four minutes after that the held relay went
out as well. The desk asks here just before a HELD ticket answer goes: her replies to him since it was queued are read,
and Jev judges each against the relay.

The decision, in code, from the reply that told him most:
  ALL   it gave him the news, any step for him, every figure and day, and nothing else was reported  -> not sent again
  PART  it gave him the news, but something is left over (a second matter, a figure or day, a link, a long write-up,
        she was stopped after it began, or the judge can't tell)          -> the whole answer, quietly in writing
  STEP  it gave him the news, but not (surely) what he has to do          -> in writing, with a notification
  ""    he hasn't had the news from her, no judge, or an error            -> sent as always, aloud if he's near
So nothing he's owed is lost, and nothing she already said is said to him a second time."""

from __future__ import annotations

import logging
import re
from typing import Callable

log = logging.getLogger(__name__)

MODEL = "jev-1.14.0"
TIMEOUT_S = 3.0
YES, NO = 0.7, 0.3
#: The sources asked about: an answer he is owed, whose words are also in her own thread.
SOURCES = frozenset({"ticket"})
#: Her latest replies to him that are read (one request).
REPLIES_MAX = 8
#: A longer answer is never ALL told: her passing mention of it can't stand in for the full write-up.
MESSAGE_MAX = 600
ALL, PART, STEP = "all", "part", "step"

#: What she said to HIM since `since`: his own turns on the surfaces where her reply reaches him at once (never a voice
#: that was his by default, a test body, his stick, which syncs late, or the machines' channels), started after the
#: relay was queued, whose words really went out (a turn that ran past its limit keeps its words but isn't sent: error).
REPLIES_SQL = (
    # By voice her first line is often only "Let me check"; the answer he then HEARD is in raw_reply (12/24: a ticket
    # answer she had given that way was told to him again as new).
    "SELECT input_text, CASE WHEN channel = 'voice' AND COALESCE(raw_reply, '') NOT IN ('', emitted_reply) "
    "AND (classifier_intent = 'action' OR COALESCE(degraded, '[]'::jsonb) @> '[\"voice_handoff\"]'::jsonb) "
    "AND COALESCE(degraded, '[]'::jsonb)::text NOT LIKE '%%followup_unsaid_%%' "
    "THEN emitted_reply || ' ' || raw_reply ELSE emitted_reply END, channel, channel_id, started_at FROM v2_turns WHERE person_id = %s::uuid "
    "AND started_at > %s AND channel IN ('voice', 'discord_dm', 'telegram_dm', 'desk') AND error IS NULL "
    "AND NOT (COALESCE(channel_id::text, '') LIKE ANY(%s::text[])) "
    "AND NOT (COALESCE(degraded, '[]'::jsonb) ?| ARRAY['voice_owner_assumed', 'voice_unplaced']) "
    "AND COALESCE(emitted_reply, '') <> '' ORDER BY id DESC LIMIT %s"
)
#: What a passing mention can't carry: a link or a file path is his only if she sent it.
_LINK_RE = re.compile(r"https?://\S+|(?<!\w)[~/][\w.-]+/[\w./-]+")

#: Figures and days are the part of an answer he'd come back for ("$84, arrives Thursday"). Checked in code: any the
#: reply doesn't have, as written, is left over. A ticket's own label (T-42) isn't news.
_LABEL_RE = re.compile(r"\bT-\d+\b")
_SPECIFIC_RE = re.compile(r"\d+(?:[.,:]\d+)*|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(?:tomorrow|tonight)\b", re.I)


def specifics(text: str) -> set[str]:
    return {m.lower() for m in _SPECIFIC_RE.findall(_LABEL_RE.sub(" ", text or ""))}


def cut_off(channel, channel_id, started_at) -> bool:
    """She was stopped on that speaker after this turn began (he talked over her, or hushed her, then or
    later: the last hush is all that's known): he may not have heard it whole."""
    from aerys_v2.speaker_redirect import hushed_at

    return channel == "voice" and hushed_at(str(channel_id or "")) > started_at.timestamp()


def questions(n: int) -> dict:
    out = {"needs_him": {
        "type": "noul",
        "instructions": "Does `message` tell him something he has to do, avoid or choose?",
        "criteria": {
            "true": "There is a step for him: replace a part, pick an option, answer a question, stop using something.",
            "false": "It reports what was done or found, and he can leave it at that.",
        },
    }}
    for i in range(n):
        reply = f"`replies.reply_{i}.she_said`"
        out[f"told_{i}"] = {
            "type": "noul",
            "instructions": f"Does {reply} tell him the news in `message`?",
            "criteria": {
                "true": "It gives him the outcome itself, in any words: what was done, found or decided.",
                "false": "It is about something else, or it only says that the request was passed on, is still open, "
                         "or that an answer came, without saying what the answer is.",
            },
        }
        out[f"step_{i}"] = {
            "type": "noul",
            "instructions": f"Does {reply} tell him what `message` says he has to do, avoid or choose?",
            "criteria": {
                "true": "The step for him is in the reply, in any words.",
                "false": "The reply gives the news but not the step, or it is about something else.",
            },
        }
        out[f"more_{i}"] = {
            "type": "noul",
            "instructions": f"Does `message` also report on a second matter that {reply} never brings up?",
            "criteria": {
                "true": "There is another finding, problem or finished job in the message, and the reply is silent on it.",
                "false": "The message is about one matter; what the reply leaves out is detail about that same matter.",
            },
        }
    return out


def state(message: str, replies: list[tuple[str, str]]) -> dict:
    return {"message": message,
            "replies": {f"reply_{i}": {"he_said": said or "", "she_said": reply} for i, (said, reply) in enumerate(replies)}}


def told(answers, whole: list[bool], heard: list[bool]) -> str:
    """The rule above over Jev's answers. whole[i]: reply i has every link, figure and day of it;
    heard[i]: she wasn't stopped in it.
    A score that is missing or not a probability never counts as a yes."""
    def score(key):
        try:
            v = answers[key].noul
        except Exception:  # noqa: BLE001
            return None
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0 else None

    def yes(v):
        return v is not None and v >= YES

    def no(v):
        return v is not None and v <= NO

    best = ""
    for i, could in enumerate(whole):
        if not yes(score(f"told_{i}")):
            continue
        stepped = no(score("needs_him")) or (heard[i] and yes(score(f"step_{i}")))
        if could and heard[i] and stepped and no(score(f"more_{i}")):
            return ALL
        if stepped:
            best = PART
        elif not best:
            best = STEP
    return best


def already_told_for(settings, *, client=None, read=None) -> Callable[[object], str] | None:
    """fn(row) -> ALL, PART, STEP or "": how much of it her own replies since it was queued already gave him. None = no judge."""
    key = getattr(settings, "typesafe_api_key", None)
    if client is None:
        if not key or not getattr(settings, "database_url", None):
            return None
        from typesafe_sdk import RetryPolicy, TypeSafeClient

        client = TypeSafeClient(api_key=key.get_secret_value(), model=MODEL, timeout=TIMEOUT_S,
                                retry=RetryPolicy(max_retries=0))
    if read is None:
        def read(since):
            import psycopg

            from aerys_v2.test_bodies import patterns_for

            with psycopg.connect(settings.database_url, connect_timeout=5, options="-c statement_timeout=5000") as conn:
                conn.read_only = True
                return conn.execute(REPLIES_SQL, (settings.owner_person_id, since, patterns_for(settings),
                                                  REPLIES_MAX)).fetchall()

    def already_told(row) -> str:
        if row.source not in SOURCES or row.created_at is None:
            return ""
        rows = read(row.created_at)
        if not rows:
            return ""
        message = row.detail or row.headline      # with a detail, the headline is only its spoken pointer
        links, figures = _LINK_RE.findall(message), specifics(message)
        replies = [(said, reply) for said, reply, *_ in rows]
        whole = [len(message) <= MESSAGE_MAX and all(link in reply for link in links)
                 and figures <= specifics(reply) for _, reply in replies]
        heard = [not cut_off(channel, channel_id, started) for *_, channel, channel_id, started in rows]
        answers = client.system_one(state=state(message, replies), questions=questions(len(replies)), model=MODEL).answers
        return told(answers, whole, heard)

    return already_told
