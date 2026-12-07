"""Her video library (#305 step 2; owner 12/06 23:01-23:03, "this works yes"): every video she watches gets an entry
(who sent it, when, her timeline of what was seen, said and heard), and the key stills she keeps (Grab) stay with it,
so on recall she can see them again. Rows live in aerys_v2 (migration 037), on the NAS with the nightly backup. The
full clip stays on the forge only 30 days after her last look; the entry and its stills stay.

Plain functions over a connection factory (psycopg in life, a fake in tests). Nothing here decides what she may see:
the tools that call it run behind her usual gates.
"""
from __future__ import annotations

import logging
from typing import Callable

log = logging.getLogger(__name__)

#: Stills one recall hands back with an entry (pictures add up in a request; the model's own limit is 100).
RECALL_STILLS = 6


def connector(database_url: str) -> Callable:
    def connect():
        import psycopg

        return psycopg.connect(database_url, connect_timeout=5, options="-c statement_timeout=5000")
    return connect


def record_watch(connect, *, video_id: str, person_id: str, source: str, link: str, duration: float, timeline: str) -> None:
    """The entry for a video she just looked over: made on first sight, its timeline and last-seen refreshed after."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """INSERT INTO v2_video_library (id, person_id, source, link, duration, timeline)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (id) DO UPDATE SET timeline = EXCLUDED.timeline, link = EXCLUDED.link, last_seen = now()""",
            (video_id, person_id, source, link, float(duration), timeline))


def keep_still(connect, *, video_id: str, person_id: str, at_s: float, caption: str, jpeg: bytes) -> int | None:
    """A still she kept; returns its number, or None when this person has no entry for that video (she watched it
    for someone else, or not yet): a still joins only the entry of the person she is talking with, so it never shows
    up in another person's recall."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO v2_video_stills (video_id, at_s, caption, jpeg)
                       SELECT id, %s, %s, %s FROM v2_video_library WHERE id = %s AND person_id = %s
                       RETURNING id""",
                    (float(at_s), caption, jpeg, video_id, person_id))
        row = cur.fetchone()
        return int(row[0]) if row else None


def recall(connect, *, person_id: str, words: str, limit: int = 3) -> list[dict]:
    """Entries of this person's videos whose timeline, summary or link match all of WORDS (newest first), each with
    up to RECALL_STILLS of its kept stills ({at_s, caption, jpeg})."""
    terms = [w for w in str(words or "").lower().split() if w][:8]
    # her words are matched literally: % and _ in them are not wildcards
    esc = lambda t: t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    where = " AND ".join(["lower(timeline || ' ' || summary || ' ' || link) LIKE %s ESCAPE '\\'"] * len(terms)) or "TRUE"
    with connect() as conn, conn.cursor() as cur:
        cur.execute(f"""SELECT id, source, duration, timeline, summary, first_seen, last_seen FROM v2_video_library
                        WHERE person_id = %s AND {where} ORDER BY last_seen DESC LIMIT %s""",
                    (person_id, *[f"%{esc(t)}%" for t in terms], int(limit)))
        rows = cur.fetchall()
        out = []
        for vid, source, duration, timeline, summary, first, last in rows:
            cur.execute("SELECT at_s, caption, jpeg FROM v2_video_stills WHERE video_id = %s ORDER BY at_s LIMIT %s",
                        (vid, RECALL_STILLS))
            stills = [{"at_s": float(a), "caption": c, "jpeg": bytes(j)} for a, c, j in cur.fetchall()]
            out.append({"id": vid, "source": source, "duration": float(duration), "timeline": timeline,
                        "summary": summary, "first_seen": first, "last_seen": last, "stills": stills})
        return out
