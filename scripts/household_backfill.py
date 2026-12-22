#!/usr/bin/env python3
"""#344 backfill: put an APPROVED list of memories on the household shelf (memories.scope = 'household').

NOT RUN by any deploy. Run by hand, once, after migration 043 is applied to the `aerys` database and Chris has
marked the dry-run list (board #344). Nothing is copied, moved or deleted: each listed row keeps its author, its
words and its embedding; only its scope changes, 'person' -> 'household'.

    # see what would change (read-only connection; nothing is written)
    python scripts/household_backfill.py --ids approved.txt --dry-run
    # do it: one transaction, the changed ids saved to --out and one audit_log row
    python scripts/household_backfill.py --ids approved.txt --out backfilled-<date>.txt

The approved file: one memory id (uuid) per line; blank lines and '#' comments are ignored. Anything else in it
refuses the whole run. The database url is read from MEMORIES_DATABASE_URL (the brain's own setting) and never
printed.

Fail closed, all or nothing:
- a line that isn't a memory id, or a listed row whose author is not on the household roster (owner_person_id plus
  household_person_ids), refuses the run before anything is written;
- the UPDATE names only the listed ids, live and still 'person'; a row already deleted or already household is
  reported and left alone;
- if the database ever reports changing an id that is not in the file, the transaction is rolled back;
- a listed row whose words the shelf's read check would hide is skipped (and listed by id);
- an --out file that already exists is refused (it may be an earlier run's rollback list).
Output and logs carry ids and counts only, never a memory's words.

Rollback: UPDATE memories SET scope = 'person' WHERE id = ANY(<the ids in the --out file>).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Iterable

SELECT_SQL = """\
SELECT id::text, person_id::text, scope, deleted_at IS NOT NULL, key_label, content
FROM memories WHERE id = ANY(%(ids)s::uuid[])
"""
UPDATE_SQL = """\
UPDATE memories SET scope = 'household', updated_at = now()
WHERE id = ANY(%(ids)s::uuid[]) AND deleted_at IS NULL AND scope = 'person'
RETURNING id::text
"""
AUDIT_SQL = """\
INSERT INTO audit_log (who, action, details) VALUES ('user', %(action)s, %(details)s::jsonb)
"""
AUDIT_ACTION = "memory.household_backfill"


class Refused(RuntimeError):
    """The run is refused before anything is written (the message holds ids only)."""


def _canon(value: str) -> str:
    return str(uuid.UUID(value.strip()))


def read_approved(lines: Iterable[str]) -> list[str]:
    """The approved ids, in order, once each. Refuses the whole file on any line that is not an id."""
    out: list[str] = []
    bad: list[int] = []
    for n, raw in enumerate(lines, 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            mid = _canon(line)
        except ValueError:
            bad.append(n)
            continue
        if mid not in out:
            out.append(mid)
    if bad:
        raise Refused(f"the approved file has {len(bad)} line(s) that are not memory ids (lines {bad[:10]}); "
                      "nothing was done")
    if not out:
        raise Refused("the approved file lists no ids; nothing was done")
    return out


def roster_from_env(env: dict | None = None) -> set[str]:
    env = os.environ if env is None else env
    roster: set[str] = set()
    for raw in [env.get("OWNER_PERSON_ID", ""), *str(env.get("HOUSEHOLD_PERSON_IDS", "")).split(",")]:
        try:
            roster.add(_canon(raw))
        except (ValueError, AttributeError):
            continue
    return roster


def plan(conn: Any, approved: list[str], roster: set[str]) -> dict:
    """Read the listed rows and sort them: to change, already household, gone, missing. Refuses a non-roster author."""
    from aerys_v2.services.household import HOUSEHOLD_SCOPE, read_allowed

    rows = conn.execute(SELECT_SQL, {"ids": approved}).fetchall()
    found = {str(r[0]): r for r in rows}
    stray = sorted(set(found) - set(approved))
    if stray:
        raise Refused(f"the database returned {len(stray)} id(s) that are not in the approved file; nothing was done")
    outside = sorted(i for i, r in found.items() if _canon(str(r[1])) not in roster)
    if outside:
        raise Refused(f"{len(outside)} listed row(s) belong to someone not on the household roster: {outside}; "
                      "nothing was done")
    live = [i for i in approved if i in found and not found[i][3] and found[i][2] == "person"]
    # A row the shelf's own read check would hide (its words carry a private marker) is never put on the shelf: it is
    # skipped and listed by id, so the list can be looked at again.
    hidden = [i for i in live if not read_allowed({"scope": HOUSEHOLD_SCOPE, "key_label": found[i][4],
                                                   "content": found[i][5]})]
    change = [i for i in live if i not in hidden]
    return {
        "change": change,
        "already": [i for i in approved if i in found and not found[i][3] and found[i][2] == "household"],
        "deleted": [i for i in approved if i in found and found[i][3]],
        "missing": [i for i in approved if i not in found],
        "skipped_hidden_at_read": hidden,
    }


def apply(conn: Any, approved: list[str], roster: set[str]) -> dict:
    """One transaction: the plan, the UPDATE of exactly the listed live 'person' rows, an audit row. The caller
    commits; on Refused the caller rolls back."""
    result = plan(conn, approved, roster)
    if not result["change"]:
        result["changed"] = []
        return result
    changed = [str(r[0]) for r in conn.execute(UPDATE_SQL, {"ids": result["change"]}).fetchall()]
    unlisted = sorted(set(changed) - set(approved))
    if unlisted:
        raise Refused(f"the database changed {len(unlisted)} id(s) not in the approved file; rolled back")
    conn.execute(AUDIT_SQL, {"action": AUDIT_ACTION,
                             "details": json.dumps({"ids": changed, "count": len(changed)})})
    result["changed"] = changed
    return result


def _report(result: dict, *, dry_run: bool) -> str:
    lines = [("DRY RUN: nothing was written." if dry_run else "Done.")]
    if result.get("skipped_hidden_at_read"):
        lines.append(f"SKIPPED {len(result['skipped_hidden_at_read'])} row(s): their words carry a private marker, so "
                     "the shelf would hide them; they stay personal (ids under skipped_hidden_at_read).")
    for key in ("change", "changed", "already", "deleted", "missing", "skipped_hidden_at_read"):
        if key in result:
            lines.append(f"{key}: {len(result[key])}")
            lines.extend(f"  {i}" for i in result[key])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Put an approved list of memories on the household shelf (#344).")
    parser.add_argument("--ids", required=True, type=Path, help="the approved id file (one memory id per line)")
    parser.add_argument("--dry-run", action="store_true", help="read only: say what would change")
    parser.add_argument("--out", type=Path, help="where to save the changed ids (required unless --dry-run)")
    args = parser.parse_args(argv)
    if not args.dry_run and args.out is None:
        parser.error("--out is required for a real run (the ids are the rollback list)")
    if not args.dry_run and args.out.exists():
        parser.error(f"--out {args.out} already exists: refusing to overwrite a rollback list; pick a new name")
    url = os.environ.get("MEMORIES_DATABASE_URL")
    if not url:
        print("MEMORIES_DATABASE_URL is not set", file=sys.stderr)
        return 2
    roster = roster_from_env()
    if not roster:
        print("no household roster: set OWNER_PERSON_ID (and HOUSEHOLD_PERSON_IDS)", file=sys.stderr)
        return 2
    import psycopg

    try:
        approved = read_approved(args.ids.read_text().splitlines())
        with psycopg.connect(url, connect_timeout=5) as conn:
            if args.dry_run:
                conn.read_only = True
                result = plan(conn, approved, roster)
            else:
                try:
                    result = apply(conn, approved, roster)
                except Exception:
                    conn.rollback()
                    raise
                conn.commit()
                # after the commit (the audit_log row holds the same ids if this write fails)
                args.out.write_text("".join(f"{i}\n" for i in result["changed"]))
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    except psycopg.Error as exc:
        print(f"database error ({type(exc).__name__}); nothing was changed", file=sys.stderr)
        return 1
    print(_report(result, dry_run=args.dry_run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
