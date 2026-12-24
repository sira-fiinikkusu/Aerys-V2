"""Discord slash-command handlers — the memory/profile chains of n8n 03-02, ported pure.

n8n mapping (03-02 Discord Slash Commands, OGqzkWSpgK9XN8ZM):

  /aerys-status  -> "Get Linked Status" + "Format Status"        -> status()
  /aerys-profile -> "Update Profile Name"                        -> set_profile_name()
  /aerys-recall  -> "Recall Query" + "Format Recall"             -> recall()
  /aerys-forget  -> "Forget Search" -> Override API 'retract'    -> forget()
  /aerys-correct -> "Correct Search" -> Override API 'correct'   -> correct()
  /aerys-tell    -> Override API 'add'                           -> tell()
  /aerys-pin     -> DROPPED. The old lock lived on core_claim.locked; V2's
                    `memories` table has no locked column, so there is nothing
                    to pin. Deliberate — not an oversight.

SEMANTIC PORT, not a SQL port: the old chains acted on V1's `core_claim` table
(status/sensitivity/confidence/locked) through the Override API webhook. V2's
live store is the `memories` table, so each command's INTENT is re-expressed
against it directly:

  - "retract" -> soft-delete (SET deleted_at = now()), the only delete V2 does.
  - "correct" -> the atomic CTE soft-delete + insert from CLAUDE.md ("atomic row
    replacement"), same shape as extraction's TRIAGE_REPLACE_SQL. The new row
    KEEPS the old created_at — created_at means "when this fact first landed"
    (the h.created_at lesson), and a correction does not reset history.
  - "add" -> plain insert with key_label 'user.stated' (the old flow appended a
    Date.now() suffix purely to dodge core_claim's uniqueness; the `memories`
    live-uniqueness index is per (person_id, key_label) and /aerys-tell facts
    are free-form, so V2 keeps the label clean).
  - locked checks -> gone with the column.

Every write also writes audit_log ('user' actor) — the Override API did that
server-side in V1; here it's inline, same transaction scope as the write.

DATABASE: every handler expects the PROD `aerys` connection (tables: memories,
persons, platform_identities, audit_log) — NOT the brain's own aerys_v2 DB
(v2_* tables). The caller injects it; nothing here connects.

PURITY / FAILURE POSTURE: pure functions, conn + embedder injected, no I/O at
import time. DB exceptions RAISE (the Discord binding layer catches and turns
them into an apology — that's its job, not ours). The ONE handled failure is a
raising embedder in correct()/tell(): the embed runs BEFORE any write, so a
dead embedding API means zero rows touched and an honest "couldn't store that
right now" reply — never a memory without a vector.

ILIKE parity note: forget/correct search with '%' + fact + '%' exactly like the
n8n nodes — user-supplied % / _ wildcards pass through unescaped, same as V1.
An EMPTY fact is rejected here though (V1's '%%' matched an arbitrary row —
that's a footgun on a destructive command, not a feature).
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Sequence

from aerys_v2.services.location_guard import (LOCATION_REFUSAL, has_place, location_memory_blocked,
                                              place_observation_blocked)
from aerys_v2.services.secret_guard import (UNCHECKED_KIND, memory_secret_kind, refusal_text,
                                            secret_kind)
from aerys_v2.services.memory import embedding_to_pgvector

Embedder = Callable[[str], Sequence[float]]

# --- SQL ----------------------------------------------------------------------

# n8n "Recall Query", re-aimed at memories: live rows only, newest activity
# first. COALESCE because rows inserted before updated_at existed may be NULL.
# No LIMIT (12/24): recall() shows the first ten and says of how many.
RECALL_SQL = """\
SELECT content, privacy_level
FROM memories
WHERE person_id = %(person_id)s::uuid AND deleted_at IS NULL
ORDER BY COALESCE(updated_at, created_at) DESC
"""
RECALL_SHOWN = 10

# n8n "Forget Search" / "Correct Search": every live row whose content matches, oldest first.
# Selects everything correct() must carry onto the replacement row.
FIND_MEMORY_SQL = """\
SELECT id, content, key_label, context, privacy_level, created_at
FROM memories
WHERE person_id = %(person_id)s::uuid AND deleted_at IS NULL
  AND content ILIKE %(pattern)s
ORDER BY created_at, id
"""

# The Override API's 'retract', V2-style: soft delete, never a hard DELETE.
# The AND person_id belt is defense-in-depth: the id always comes from a
# person-scoped find above, but the person boundary should be structural,
# not call-site-dependent (review finding, 2026-07-11).
FORGET_SQL = """\
UPDATE memories SET deleted_at = now()
WHERE id = %(id)s AND person_id = %(person_id)s::uuid
"""

# The Override API's 'correct', V2-style: the atomic CTE replacement (CLAUDE.md
# pattern, same shape as extraction's TRIAGE_REPLACE_SQL). One statement = one
# transaction — no window where the old row is gone and the new one isn't in.
# created_at is the OLD row's (when the fact first landed); updated_at=now()
# marks the correction. event_date is deliberately not carried: the corrected
# value may no longer describe the same dated event, and guessing is worse
# than blank. FROM soft_del makes the old row go FIRST (12/24, tried on Postgres: with plain VALUES the insert runs before the
# update, which a unique (person, label) index would refuse).
CORRECT_REPLACE_SQL = """\
WITH soft_del AS (
  UPDATE memories SET deleted_at = now()
  WHERE id = %(old_id)s AND person_id = %(person_id)s::uuid
  RETURNING id
)
INSERT INTO memories
  (person_id, content, key_label, context, embedding,
   source_platform, privacy_level, created_at, updated_at)
SELECT %(person_id)s::uuid, %(content)s, %(key_label)s, %(context)s,
       %(embedding)s::vector, 'discord', %(privacy_level)s,
       %(created_at)s, now()
FROM soft_del
"""

# The Override API's 'add', V2-style. created_at = now(): the user is stating
# the fact right now, so "when this fact first landed" IS now. key_label is a
# param: prod's live-uniqueness index is (person_id, key_label) WHERE
# deleted_at IS NULL, so a bare 'user.stated' works exactly once per person
# then UniqueViolations forever (review finding, 2026-07-11) — each tell gets
# a unique 'user.stated.<suffix>' label, same dodge V1's Date.now() suffix did
# on core_claim, just admitted in the docstring instead of buried.
TELL_INSERT_SQL = """\
INSERT INTO memories
  (person_id, content, key_label, embedding,
   source_platform, privacy_level, created_at, updated_at)
VALUES
  (%(person_id)s::uuid, %(content)s, %(key_label)s, %(embedding)s::vector,
   'discord', %(privacy_level)s, now(), now())
"""

# n8n "Get Linked Status", verbatim intent (positional $1 -> named param).
STATUS_SQL = """\
SELECT pi.platform, pi.platform_user_id, pi.username, p.display_name
FROM platform_identities pi
JOIN persons p ON p.id = pi.person_id
WHERE pi.person_id = %(person_id)s::uuid
"""

# n8n "Update Profile Name", verbatim intent.
SET_NAME_SQL = """\
UPDATE persons SET display_name = %(name)s WHERE id = %(person_id)s::uuid
"""

AUDIT_SQL = """\
INSERT INTO audit_log (who, action, details) VALUES ('user', %(action)s, %(details)s::jsonb)
"""


# --- helpers ------------------------------------------------------------------


def _audit(conn: Any, action: str, details: dict) -> None:
    conn.execute(AUDIT_SQL, {"action": action, "details": json.dumps(details)})


def _find_memories(conn: Any, person_id: str, fact: str) -> list[tuple]:
    """Every live memory whose content ILIKE-matches `fact`, oldest first.

    The raw row tuples: (id, content, key_label, context, privacy_level, created_at).
    """
    return conn.execute(
        FIND_MEMORY_SQL,
        {"person_id": person_id, "pattern": "%" + fact + "%"},
    ).fetchall()


def _not_found(fact: str) -> str:
    # Honest reply NAMING the search — the V1 "I couldn't find a memory matching
    # that." left the user guessing what "that" was.
    return f'I couldn\'t find a memory matching "{fact}".'


_EMBED_DOWN = (
    "I couldn't store that right now — my embedding service isn't answering. "
    "Nothing was changed; try again in a moment."
)


# --- handlers -----------------------------------------------------------------


def recall(conn: Any, person_id: str, *, everything: bool = False) -> str:
    """/aerys-recall — n8n "Recall Query" + "Format Recall".

    Live memories, most recently touched first: the first ten and how many there are, or
    all of them (12/24: ten looked like everything she knew). Private rows get a
    lock emoji (the V1 lock marker, repurposed: V2's 'locked' concept is gone,
    privacy is what's worth flagging in the list now).
    """
    rows = conn.execute(RECALL_SQL, {"person_id": person_id}).fetchall()
    if not rows:
        return "I don't have any stored memories about you yet."
    lines = []
    shown = rows if everything else rows[:RECALL_SHOWN]
    for content, privacy_level in shown:
        lock = " \U0001f512" if privacy_level == "private" else ""
        lines.append(f"• {content}{lock}")
    head = ("**What I remember about you:**" if len(shown) == len(rows) else
            f"**What I remember about you** (the {len(shown)} I touched last, of {len(rows)}; set `everything` to see all):")
    return head + "\n" + "\n".join(lines)


# --- #344 the household shelf (HOUSEHOLD_SHELF only; with the setting off none of these run) -----------------------
#: The caller's own matches, with their scope.
FIND_SCOPED_SQL = """\
SELECT id, content, scope, person_id::text
FROM memories
WHERE person_id = %(person_id)s::uuid AND deleted_at IS NULL
  AND content ILIKE %(pattern)s
ORDER BY created_at, id
"""
#: Chris only: another household member's household rows (ruling 5: only he may make her forget one).
FIND_HOUSEHOLD_SQL = """\
SELECT id, key_label, scope, person_id::text
FROM memories
WHERE scope = 'household' AND person_id = ANY(%(roster)s::uuid[]) AND person_id <> %(person_id)s::uuid
  AND deleted_at IS NULL AND content ILIKE %(pattern)s
ORDER BY created_at, id
"""
FORGET_HOUSEHOLD_SQL = """\
UPDATE memories SET deleted_at = now()
WHERE id = %(id)s AND person_id = %(author)s::uuid AND scope = 'household' AND deleted_at IS NULL
"""
SCOPE_OF_SQL = "SELECT scope FROM memories WHERE id = %(id)s"
SCOPE_HOUSEHOLD_SQL = "UPDATE memories SET scope = 'household' WHERE id = %(id)s"
#: What a member who is not Chris hears when she asks to change a household row (only he may change or forget one).
CORRECT_REFUSAL = ("That one is on the household shelf, the facts the whole household shares, so only Chris can "
                   "change it. I've left it as it is.")


def _shelf_on(household: Any) -> bool:
    return household is not None and bool(getattr(household, "enabled", False))


def _matches(conn: Any, person_id: str, fact: str, household: Any) -> list[dict]:
    """Every live memory the words match, oldest first: the person's own, and for Chris another member's household facts
    too (their key only, never their words)."""
    pattern = "%" + fact + "%"
    if not _shelf_on(household):
        return [{"id": r[0], "content": r[1], "author": person_id, "scope": None, "theirs": False}
                for r in _find_memories(conn, person_id, fact)]
    from aerys_v2.services.household import norm_id

    out = [{"id": r[0], "content": r[1], "author": person_id, "scope": r[2], "theirs": False}
           for r in conn.execute(FIND_SCOPED_SQL, {"person_id": person_id, "pattern": pattern}).fetchall()]
    if household.owner_id and norm_id(person_id) == household.owner_id:
        others = [p for p in household.roster if p != household.owner_id]
        mine = {r["id"] for r in out}
        found = conn.execute(FIND_HOUSEHOLD_SQL, {"person_id": person_id, "roster": others,
                                                  "pattern": pattern}).fetchall() if others else []
        out += [{"id": r[0], "key_label": str(r[1] or "a household fact"), "author": r[3], "scope": r[2], "theirs": True}
                for r in found if r[0] not in mine]
    return out


def _handle(memory_id: Any, length: int = 6) -> str:
    return str(memory_id).replace("-", "")[:length]


def _pick(rows: list[dict], which: str | None) -> tuple[list[dict], str]:
    """(the ones meant, "" or what to say instead). One match is meant without asking; several are shown, with nothing
    changed, until he says which (12/24: one of them went, picked by the database, and the rest weren't mentioned).
    Each is named by the start of its id, so what he picks stays the same one when the list has changed since."""
    wanted = [w for w in (which or "").lower().replace("`", " ").replace(",", " ").split() if w]
    if wanted == ["all"] or (not wanted and len(rows) == 1):
        return rows, ""
    chosen, unknown = [], []
    for w in wanted:
        hit = [r for r in rows if len(w) >= min(4, len(_handle(r["id"], 32))) and _handle(r["id"], 32).startswith(w)]
        chosen += [r for r in hit if r not in chosen] if len(hit) == 1 else []
        unknown += [] if len(hit) == 1 else [w]
    if chosen and not unknown:
        return chosen, ""
    lines = [f"• `{_handle(r['id'])}` " + (f"a household fact someone else told me, filed under **{r['key_label']}**"
                                           if r["theirs"] else str(r["content"])) for r in rows]
    lead = (f"Nothing here goes by {', '.join(unknown)}. Nothing was changed." if unknown else
            f"{len(rows)} memories match that, so nothing was changed yet.")
    return [], (f"{lead} Run the command again with `which` set to the one you mean (or several, or `all`):\n"
                + "\n".join(lines))


def forget(conn: Any, person_id: str, fact: str, *, which: str | None = None, household: Any = None) -> str:
    """/aerys-forget — n8n "Forget Search" -> Override API 'retract'.

    Soft-deletes the match and audits it; with several matches, the ones picked (see _pick). The V1 locked-row
    refusal is gone with the locked column.

    household (#344, HOUSEHOLD_SHELF only): a household row is forgotten only on Chris's own turn (his Discord
    account, resolved to him); anyone else gets a polite no and the row stays. He may also forget another member's
    household row. Absent: only the person's own rows.
    """
    if not fact or not fact.strip():
        return "Tell me what to forget — I need something to search for."
    rows = _matches(conn, person_id, fact, household)
    if not rows:
        return _not_found(fact)
    rows, ask = _pick(rows, which)
    if ask:
        return ask
    from aerys_v2.services.household import FORGET_REFUSAL, may_forget

    said, refused = [], False
    for r in rows:
        if r["theirs"]:
            # Someone else's words: neither the reply nor the audit row repeats them (or their context), only the
            # row's key.
            conn.execute(FORGET_HOUSEHOLD_SQL, {"id": r["id"], "author": r["author"]})
            _audit(conn, "memory.forget", {"person_id": r["author"], "memory_id": str(r["id"]), "key_label": r["key_label"],
                                           "scope": r["scope"], "forgotten_by": person_id})
            said.append(f"the household fact filed under **{r['key_label']}**")
            continue
        if _shelf_on(household) and not may_forget(r["scope"], person_id, household):
            refused = True
            continue
        conn.execute(FORGET_SQL, {"id": r["id"], "person_id": person_id})
        _audit(conn, "memory.forget", {"person_id": person_id, "memory_id": str(r["id"]), "content": r["content"],
                                       **({"scope": r["scope"] or "person"} if _shelf_on(household) else {})})
        said.append(f"**{r['content']}**")
    if not said:
        return FORGET_REFUSAL
    done = (f"Done — I've forgotten: {said[0]}" if len(said) == 1 and said[0].startswith("**") else
            f"Done — I've forgotten {said[0]}." if len(said) == 1 else
            f"Done — I've forgotten {len(said)}:\n" + "\n".join(f"• {x}" for x in said))
    return done + (f"\n{FORGET_REFUSAL}" if refused else "")


def correct(
    conn: Any, person_id: str, fact: str, value: str, embedder: Embedder, *, owner: bool = False,
    which: str | None = None, household: Any = None,
) -> str:
    """/aerys-correct — n8n "Correct Search" -> Override API 'correct'.

    Finds like forget(), embeds the NEW value first (a raising embedder means
    zero writes), then atomically replaces the row via the soft-delete CTE.
    The replacement keeps key_label/context/privacy_level/created_at from the
    old row — identity and history survive, only the content changes. Several matches: the ones picked
    (see _pick); more than one picked become the one new value, the rest soft-deleted as forget() does.

    owner (12/04, Chris: "if i ask her to keep a code she should be allowed to keep it"): the invoker is
    owner_person_id, typing his own words; only Jev's said-code question is skipped, the shapes still refuse.
    """
    # 12/14 (item 23): a place may be kept when he is the one typing (owner: his own Discord account). Anyone
    # else's turn keeps the old block, plus the street-address check every other writer runs (it was missing here).
    if (location_memory_blocked(value, his_own=owner) or location_memory_blocked(fact, his_own=owner)
            or place_observation_blocked((value,), his_own=owner)):
        return LOCATION_REFUSAL
    # Keys and card numbers never become memories, from this door either (#257, Chris 12/03 19:49).
    # Checked before the search, the embedder and the audit: the audit keeps the words too.
    kind = memory_secret_kind(value, fact, owner_asked=owner)
    if kind:
        return refusal_text(kind)
    if not fact or not fact.strip():
        return "Tell me which memory to correct — I need something to search for."
    found = {r[0]: r for r in _find_memories(conn, person_id, fact)}
    if not found:
        return _not_found(fact)
    picked, ask = _pick([{"id": r[0], "content": r[1], "theirs": False} for r in found.values()], which)
    if ask:
        return ask
    old_id, old_content, key_label, context, privacy_level, created_at = found[picked[0]["id"]]
    rest = [found[p["id"]] for p in picked[1:]]
    if any(r[4] == "private" for r in rest):
        privacy_level = "private"          # one memory out of several is as private as the most private of them
    old_scope, off_shelf = None, False
    if _shelf_on(household):
        # #344: only Chris may change a household row; anyone else's correction of one is refused, nothing written.
        from aerys_v2.services.household import HOUSEHOLD_SCOPE, norm_id

        scopes = []
        for p in picked:
            scoped = conn.execute(SCOPE_OF_SQL, {"id": p["id"]}).fetchone()
            scopes.append(scoped[0] if scoped else None)
        old_scope = scopes[0] if len(set(scopes)) == 1 else None      # on the shelf only when all of them were
        off_shelf = HOUSEHOLD_SCOPE in scopes and old_scope is None
        if HOUSEHOLD_SCOPE in scopes and not (household.owner_id and norm_id(person_id) == household.owner_id):
            return CORRECT_REFUSAL
    if (any(location_memory_blocked(v, his_own=owner) for v in (old_content, key_label, context))
            or place_observation_blocked((key_label, context), his_own=owner)):   # copied into the new row
        return LOCATION_REFUSAL
    if has_place((value, key_label, context)):
        privacy_level = "private"     # 12/14: a memory holding a place never lands public, whatever the old row was
    # A secret already in the OLD row (Codex review of 295f313): its label or context would be copied
    # into the replacement, so refuse; its content is what this correction removes, so go on, but
    # neither the reply nor the audit repeats it.
    # Inherited words are not his ask (Codex on cd7d32d, finding 3): the old row's label/context are copied into
    # the replacement and its content is repeated, so they keep the full check, owner or not.
    kind = memory_secret_kind(key_label, context)
    if kind:
        return refusal_text(kind)
    old_kind = memory_secret_kind(old_content)
    if old_kind == UNCHECKED_KIND:
        old_kind = "possible password or code (the check is down, so I don't repeat it)"   # fail closed, 12/04
    shown_old = f"[withheld: a {old_kind}]" if old_kind else old_content
    try:
        embedding = embedding_to_pgvector(embedder(value))
    except Exception:
        return _EMBED_DOWN
    replace_params = {
        "old_id": old_id,
        "person_id": person_id,
        "content": value,
        "key_label": key_label,
        "context": context,
        "embedding": embedding,
        "privacy_level": privacy_level,
        "created_at": created_at,
    }
    if _shelf_on(household):
        # #344: Chris's correction of a household row keeps it on the shelf when the new words pass the household
        # checks (a value that reads as personal lands as his own). Anyone else's correction lands 'person' (the
        # default): a household row of theirs was refused above. The replacement is one statement, as below.
        from aerys_v2.services.household import HOUSEHOLD_SCOPE, norm_id, restatement_allowed

        new_row = conn.execute(CORRECT_REPLACE_SQL.rstrip() + "\nRETURNING id", replace_params).fetchone()
        if (old_scope == HOUSEHOLD_SCOPE and new_row is not None and household.owner_id
                and norm_id(person_id) == household.owner_id and restatement_allowed(value, context)):
            conn.execute(SCOPE_HOUSEHOLD_SQL, {"id": new_row[0]})
    else:
        conn.execute(CORRECT_REPLACE_SQL, replace_params)
    _audit(
        conn,
        "memory.correct",
        {
            "person_id": person_id,
            "memory_id": str(old_id),
            "old_content": shown_old,
            "new_content": value,
        },
    )
    if rest:
        for r in rest:
            conn.execute(FORGET_SQL, {"id": r[0], "person_id": person_id})
            _audit(conn, "memory.correct", {"person_id": person_id, "memory_id": str(r[0]), "new_content": value,
                                            "folded_into": str(old_id)})
        return (f"Updated — those {len(rest) + 1} memories are now one: **{value}**."
                + (" It's yours alone now: not all of them were on the household shelf." if off_shelf else ""))
    if old_kind:
        return f"Updated — that memory (it held a {old_kind}, which I don't repeat) is now **{value}**."
    return f"Updated — **{old_content}** is now **{value}**."


def tell(
    conn: Any, person_id: str, fact: str, embedder: Embedder, privacy_level: str, *, owner: bool = False
) -> str:
    """/aerys-tell — the Override API 'add', V2-style.

    Inserts a fresh 'user.stated.<suffix>' memory (unique suffix per insert —
    the live-uniqueness index means a repeated bare label would refuse the
    second tell forever). privacy_level is the CALLER's call — the room decides
    ('private' from a DM, 'public' from a guild channel), the same
    room-not-person rule as resolver._privacy_for. Embeds before writing:
    a raising embedder means no row and an honest reply.
    """
    # 12/14 (item 23): a place may be kept when he is the one typing; anyone else's turn keeps the old block plus
    # the street-address check every other writer runs. A place he keeps lands private, whatever the room.
    if location_memory_blocked(fact, his_own=owner) or place_observation_blocked((fact,), his_own=owner):
        return LOCATION_REFUSAL
    if has_place((fact,)):
        privacy_level = "private"
    # #257: the same guard remember() has, before the embedder sees it; the owner may keep a code (12/04, see correct)
    kind = memory_secret_kind(fact, owner_asked=owner)
    if kind:
        return refusal_text(kind)
    if not fact or not fact.strip():
        return "Tell me the thing to remember — I got an empty fact."
    try:
        embedding = embedding_to_pgvector(embedder(fact))
    except Exception:
        return _EMBED_DOWN
    key_label = f"user.stated.{uuid.uuid4().hex[:8]}"
    conn.execute(
        TELL_INSERT_SQL,
        {
            "person_id": person_id,
            "content": fact,
            "key_label": key_label,
            "embedding": embedding,
            "privacy_level": privacy_level,
        },
    )
    _audit(
        conn,
        "memory.tell",
        {"person_id": person_id, "key_label": key_label, "content": fact,
         "privacy_level": privacy_level},
    )
    return f"Got it — I'll remember: **{fact}**"


def status(conn: Any, person_id: str) -> str:
    """/aerys-status — n8n "Get Linked Status" + "Format Status".

    Display name + every linked platform account. The n8n row filter
    (`.filter(r => r.platform)`) existed only to drop the UNION ALL zero-row
    sentinel — Python just checks for an empty result.
    """
    rows = conn.execute(STATUS_SQL, {"person_id": person_id}).fetchall()
    display_name = rows[0][3] if rows and rows[0][3] else "Unknown"
    linked = ", ".join(
        f"{platform} ({username or platform_user_id})"
        for platform, platform_user_id, username, _ in rows
    )
    return f"**Identity:** {display_name}\n**Linked platforms:** {linked or 'none'}"


def set_profile_name(conn: Any, person_id: str, name: str) -> str:
    """/aerys-profile name — n8n "Update Profile Name", plus the confirm reply
    the workflow buried in an HTTP node body."""
    if not name or not name.strip():
        return "Give me an actual name to call you — I got an empty one."
    name = name.strip()
    conn.execute(SET_NAME_SQL, {"name": name, "person_id": person_id})
    _audit(conn, "profile.set_name", {"person_id": person_id, "display_name": name})
    return f"Done — I'll call you **{name}** from now on."
