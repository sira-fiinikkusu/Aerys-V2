"""Did she already tell him this herself? (#341)

12/20: Kael's answer on a ticket came back while the room was mid-conversation, so the reach-out desk held it. The
answer was in her thread, so two minutes later she told him in her own words; four minutes after that the held relay went
out as well. The desk asks here just before a HELD ticket answer goes: her replies to him since it was queued are read,
and Jev judges each against the relay.

The decision, in code:
  one reply gave him the news, and the relay has no step for him, or that reply gave the step too  -> don't send it again
  anything else: no replies, no judge, an error, an answer in between                              -> send it
Hearing it twice is milder than never hearing it."""

from __future__ import annotations

import logging
from typing import Callable

log = logging.getLogger(__name__)

MODEL = "jev-1.14.0"
TIMEOUT_S = 3.0
YES, NO = 0.7, 0.3
#: The sources asked about: an answer he is owed, whose words are also in her own thread.
SOURCES = frozenset({"ticket"})
#: Her latest replies to him that are read (one request).
REPLIES_MAX = 8
#: A longer answer always goes: her passing mention of it can't stand in for the full write-up.
MESSAGE_MAX = 600

#: What she said to HIM since `since`: his own turns only (never a voice that was his by default, a test body, or
#: Kael's and the machines' channels), started after the relay was queued, with words that went out.
REPLIES_SQL = (
    "SELECT input_text, emitted_reply FROM v2_turns WHERE person_id = %s::uuid "
    "AND COALESCE(started_at, created_at - make_interval(secs => COALESCE(latency_ms, 0) / 1000.0)) > %s "
    "AND channel NOT IN ('kael', 'sentinel', 'http') "
    "AND NOT (COALESCE(channel_id::text, '') LIKE ANY(%s::text[])) "
    "AND NOT (COALESCE(degraded, '[]'::jsonb) ?| ARRAY['voice_owner_assumed', 'voice_unplaced']) "
    "AND COALESCE(emitted_reply, '') <> '' ORDER BY id DESC LIMIT %s"
)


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
    return out


def state(message: str, replies: list[tuple[str, str]]) -> dict:
    return {"message": message,
            "replies": {f"reply_{i}": {"he_said": said or "", "she_said": reply} for i, (said, reply) in enumerate(replies)}}


def told(answers, n: int) -> bool:
    """The rule above over Jev's answers. A score that is missing or not a probability never counts as a yes."""
    def score(key):
        try:
            v = answers[key].noul
        except Exception:  # noqa: BLE001
            return None
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0 else None

    needs_him = score("needs_him")
    for i in range(n):
        gave, step = score(f"told_{i}"), score(f"step_{i}")
        if gave is None or gave < YES or needs_him is None:
            continue
        if needs_him <= NO or (step is not None and step >= YES):
            return True
    return False


def already_told_for(settings, *, client=None, read=None) -> Callable[[object], bool] | None:
    """fn(row) -> True only when a reply of hers since the row was queued already gave him its news. None = no judge."""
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

            with psycopg.connect(settings.database_url, connect_timeout=5) as conn:
                conn.read_only = True
                return conn.execute(REPLIES_SQL, (settings.owner_person_id, since, patterns_for(settings),
                                                  REPLIES_MAX)).fetchall()

    def already_told(row) -> bool:
        if row.source not in SOURCES or row.created_at is None:
            return False
        message = row.detail or row.headline      # with a detail, the headline is only its spoken pointer
        if len(message) > MESSAGE_MAX:
            return False
        replies = [(said, reply) for said, reply in read(row.created_at)]
        if not replies:
            return False
        answers = client.system_one(state=state(message, replies), questions=questions(len(replies)), model=MODEL).answers
        return told(answers, len(replies))

    return already_told
