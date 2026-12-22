"""Her video library (#305 step 2; owner 12/06 23:01-23:03, "this works yes"): every video she watches gets an entry
(who sent it, when, her timeline of what was seen, said and heard), and the key stills she keeps (Grab) stay with it,
so on recall she can see them again. Rows live in aerys_v2 (migration 037), on the NAS with the nightly backup. The
full clip stays on the forge only 30 days after her last look; the entry and its stills stay.

Kept per person, like her memory: an entry is (person, clip), so two people who send the same clip each have their own,
and a still joins only the entry of the person she is talking with.

Plain functions over a connection factory (psycopg in life, a fake in tests). Nothing here decides what she may see:
the tools that call it run behind her usual gates.
"""
from __future__ import annotations

import logging
from typing import Callable

log = logging.getLogger(__name__)

#: Entries one recall page shows, and stills shown with an entry per page. A page size, not a limit: every entry and
#: every still stays reachable by asking for the next page (the model takes at most 100 pictures in one request).
ENTRIES_PER_PAGE = 3
STILLS_PER_PAGE = 6


def connector(database_url: str) -> Callable:
    def connect():
        import psycopg

        return psycopg.connect(database_url, connect_timeout=5, options="-c statement_timeout=5000")
    return connect


def record_watch(connect, *, clip_id: str, person_id: str, source: str, link: str, duration: float, timeline: str) -> None:
    """This person's entry for a video she just looked over whole: made on first sight, its timeline, link and
    last-seen refreshed after. Another person's entry for the same clip is never touched."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """INSERT INTO v2_video_library (person_id, clip_id, source, link, duration, timeline)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (person_id, clip_id) DO UPDATE
               SET timeline = EXCLUDED.timeline, link = EXCLUDED.link, last_seen = now()""",
            (person_id, clip_id, source, link, float(duration), timeline))


def keep_still(connect, *, clip_id: str, person_id: str, at_s: float, caption: str, jpeg: bytes) -> int | None:
    """A still she kept; returns its number, or None when this person has no entry for that video yet."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO v2_video_stills (person_id, clip_id, at_s, caption, jpeg)
                       SELECT person_id, clip_id, %s, %s, %s FROM v2_video_library
                       WHERE person_id = %s AND clip_id = %s
                       RETURNING id""",
                    (float(at_s), caption, jpeg, person_id, clip_id))
        row = cur.fetchone()
        return int(row[0]) if row else None


def _like(term: str) -> str:
    """Her words match literally: % and _ in them are not wildcards."""
    return "%" + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def recall(connect, *, person_id: str, words: str, page: int = 1, stills_page: int = 1) -> dict:
    """This person's entries whose timeline, summary or link hold ALL of WORDS (every word she gave), newest first,
    one page at a time. Each entry comes with one page of its stills ({at_s, caption, jpeg}) and how many it has.
    Returns {"total": entries matching, "page", "pages", "entries": [...]}; nothing is left unreachable."""
    for name, value in (("page", page), ("stills_page", stills_page)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a whole number from 1 (got {value!r})")
    terms = [w for w in str(words or "").lower().split() if w]
    where = " AND ".join(["lower(timeline || ' ' || summary || ' ' || link) LIKE %s ESCAPE '\\'"] * len(terms)) or "TRUE"
    likes = [_like(t) for t in terms]
    with connect() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM v2_video_library WHERE person_id = %s AND {where}", (person_id, *likes))
        total = int(cur.fetchone()[0])
        cur.execute(f"""SELECT clip_id, source, duration, timeline, summary, first_seen, last_seen FROM v2_video_library
                        WHERE person_id = %s AND {where} ORDER BY last_seen DESC, clip_id LIMIT %s OFFSET %s""",
                    (person_id, *likes, ENTRIES_PER_PAGE, (page - 1) * ENTRIES_PER_PAGE))
        rows = cur.fetchall()
        entries = []
        for cid, source, duration, timeline, summary, first, last in rows:
            cur.execute("SELECT count(*) FROM v2_video_stills WHERE person_id = %s AND clip_id = %s", (person_id, cid))
            n_stills = int(cur.fetchone()[0])
            cur.execute("""SELECT at_s, caption, jpeg FROM v2_video_stills WHERE person_id = %s AND clip_id = %s
                           ORDER BY at_s, id LIMIT %s OFFSET %s""",
                        (person_id, cid, STILLS_PER_PAGE, (stills_page - 1) * STILLS_PER_PAGE))
            stills = [{"at_s": float(a), "caption": c, "jpeg": bytes(j)} for a, c, j in cur.fetchall()]
            entries.append({"clip_id": cid, "source": source, "duration": float(duration), "timeline": timeline,
                            "summary": summary, "first_seen": first, "last_seen": last,
                            "stills": stills, "stills_total": n_stills})
    pages = max(1, -(-total // ENTRIES_PER_PAGE))
    return {"total": total, "page": page, "pages": pages, "entries": entries}


def entry_for_link(connect, *, person_id: str, link: str) -> dict | None:
    """This person's entry for the video at LINK (the newest, if a link was ever reused), or None."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT clip_id, duration, first_seen, summary, memory_kept_at FROM v2_video_library
                       WHERE person_id = %s AND link = %s ORDER BY last_seen DESC LIMIT 1""", (person_id, link))
        row = cur.fetchone()
    if not row:
        return None
    cid, duration, first, summary, kept = row
    return {"clip_id": cid, "duration": float(duration), "first_seen": first, "summary": summary, "memory_kept_at": kept}


def describe(connect, *, person_id: str, clip_id: str, summary: str) -> None:
    """Her own words about the video (her whole reply after watching it), so recall searches what she saw, not
    only what was said in it. The latest look's words replace the earlier ones."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("UPDATE v2_video_library SET summary = %s WHERE person_id = %s AND clip_id = %s",
                    (summary, person_id, clip_id))


def mark_memory_kept(connect, *, person_id: str, clip_id: str) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("UPDATE v2_video_library SET memory_kept_at = now() WHERE person_id = %s AND clip_id = %s",
                    (person_id, clip_id))


def entry_for(connect, *, person_id: str, clip_id: str) -> dict | None:
    """This person's entry for exactly this clip, or None."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT duration, first_seen, summary, memory_kept_at FROM v2_video_library
                       WHERE person_id = %s AND clip_id = %s""", (person_id, clip_id))
        row = cur.fetchone()
    if not row:
        return None
    duration, first, summary, kept = row
    return {"clip_id": clip_id, "duration": float(duration), "first_seen": first, "summary": summary,
            "memory_kept_at": kept}
