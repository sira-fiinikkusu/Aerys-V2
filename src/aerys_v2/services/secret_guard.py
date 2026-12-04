"""Secrets and card numbers never become memories.

A memory is recalled into later prompts, synced to her other bodies and backed up,
so a key or a card number that lands in one is copied everywhere she goes. Until
2026-11-24 nothing stopped that: a key pasted into chat could be mined by the
extractor or kept on purpose with the remember tool; only locations were fenced
(location_guard). This is the same kind of fence for secrets, used by the remember
tool, parse_observations and triage_memory alike.

What it refuses, each by its shape, never by guessing:
  - card numbers: 13-19 digits in a card's shape, a major network's prefix, and the
    Luhn check. Mirrors the Portable body's home wall (aerys_portable/hands/home_wall.py,
    card_number and friends), INCLUDING its deliberately narrow network list (Visa,
    Mastercard, Amex, Discover): order numbers, tracking numbers and timestamps pass.
  - JWTs, PEM private keys, and `scheme://user:pass@` links.
  - obvious API-key formats (sk-, ghp_/github_pat_, xox?-, AKIA/ASIA, AIza, sk_live_),
    and a long value with letters and digits right after a token/secret/password/API-key
    label, read whole (punctuation and all). A bare "key" counts only as an assignment
    ("key: ...") and never for a dashed word identifier ("part-number-2026-revision-2").

A short human password ("the wifi password is bluefish") has no shape to tell it from an
ordinary word, so the patterns miss it. Chris ruled 12/03 19:49 (#257) that she should not keep
those either: memory_secret_kind (below) adds Jev's "is this a password or code?" for writers.
Log the kind, never the value.
"""
from __future__ import annotations

import re
import unicodedata

SECRET_REFUSAL = ("Nothing was kept: I don't keep secrets or card numbers in my memory "
                  "(passwords, keys, tokens, card numbers), so none of it was saved.")
#: Chris 12/04 10:50 ("shouldnt we fail close here?"): when the installed said-code check can't answer (an outage,
#: a timeout, a key problem), nothing is kept. Writers that talk to someone refuse with CHECK_DOWN_REFUSAL; the
#: extractor holds the conversation for its next run (triage_memory returns 'held'); the Kael line drops it.
UNCHECKED_KIND = "unchecked (the password-or-code check is unavailable)"
CHECK_DOWN_REFUSAL = ("Nothing was kept: I couldn't check this for a password or code just now. "
                      "Ask me again in a minute.")


def refusal_text(kind: str | None) -> str:
    """What a writer that talks to someone says for a refused KIND."""
    return CHECK_DOWN_REFUSAL if kind == UNCHECKED_KIND else SECRET_REFUSAL


# --- card numbers (mirrors home_wall.py) -----------------------------------------------

def _norm(text: str) -> str:
    """NFKC, invisible format characters dropped (a zero-width space between digits),
    casefolded, and runs of whitespace made one space: a number wrapped onto two lines
    or double-spaced is still one run of digit groups (home_wall reads form fields,
    which never wrap; chat does)."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf").casefold()
    return " ".join(text.split())


def _digits(text: str) -> str:
    """Every decimal digit in TEXT, in order, as ASCII."""
    return "".join(str(unicodedata.decimal(c)) for c in text if c.isdecimal())


def luhn(number: str) -> bool:
    total, odd = 0, False
    for ch in reversed(number):
        d = int(ch)
        if odd:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        odd = not odd
    return total % 10 == 0


def card_network(number: str) -> str | None:
    """The network a 13-19 digit NUMBER's prefix belongs to, or None: Visa 4; Mastercard
    51-55 and 2221-2720; Amex 34/37; Discover 6011, 65, 644-649. Narrow on purpose."""
    if not (13 <= len(number) <= 19 and number.isdigit()):
        return None
    if number[0] == "4":
        return "visa"
    if 51 <= int(number[:2]) <= 55 or 2221 <= int(number[:4]) <= 2720:
        return "mastercard"
    if number[:2] in ("34", "37"):
        return "amex"
    if number.startswith(("6011", "65")) or 644 <= int(number[:3]) <= 649:
        return "discover"
    return None


_RUN = re.compile(r"\d+(?:[ \-]\d+)*")


def _card_spans(groups: list[str]) -> set[str]:
    """The card-shaped candidates in a run of digit groups: a group of 13-19 alone, or two
    or more groups led by a group of four (4-4-4-4, Amex 4-6-5), middle groups of 4-6, the
    last of 1-6. Never a sliding window: a ZIP then a phone is not a card."""
    out = {g for g in groups if 13 <= len(g) <= 19}
    for i, lead in enumerate(groups):
        if len(lead) != 4:
            continue
        for j in range(i + 1, len(groups)):
            if not 1 <= len(groups[j]) <= 6:
                break
            out.add("".join(groups[i:j + 1]))
            if len(groups[j]) < 4:
                break                       # a short group can only end a card
    return out


def card_number_in(text: str) -> bool:
    """A number in a card's shape, from a card network's prefix, that passes Luhn."""
    for run in _RUN.finditer(_norm(text)):
        groups = [_digits(g) for g in re.split(r"[ \-]", run.group(0)) if g]
        if any(card_network(c) and luhn(c) for c in _card_spans(groups)):
            return True
    return False


# --- keys, tokens, credentials -----------------------------------------------------------

_PRIVATE_KEY = re.compile(r"-{3,}\s*BEGIN [A-Z0-9 ]*PRIVATE KEY", re.I)
_JWT = re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]*")
_URL_CREDENTIALS = re.compile(r"\b[a-z][a-z0-9+.\-]{1,20}://[^\s/:@]*:[^\s/@]+@[^\s/@]", re.I)
#: Each needs a non-alphanumeric character before it, so "risk-averse" or "Ask-..." never
#: trip sk-. The two whose prefix is also an ordinary word start ("sk-", "xoxo-") must
#: also look random (letters AND digits); the rest are distinctive by prefix and length.
_API_KEYS = [(re.compile(p), needs_random) for p, needs_random in (
    (r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_\-]{20,}", True),                      # OpenAI, Anthropic, OpenRouter
    (r"(?<![A-Za-z0-9_-])xox[a-z]-[A-Za-z0-9-]{10,}", True),                  # Slack
    (r"(?<![A-Za-z0-9_])(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}", False),    # Stripe secret / restricted
    (r"(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{30,}", False),                  # GitHub
    (r"(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{30,}", False),
    (r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])", False),     # AWS access key id
    (r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_\-]{35}", False),                     # Google API key
)]
#: The value after a label, read WHOLE (Codex review round 1: a password with "!" in it
#: was cut at the "!" and then too short to count): a quoted run, or a bare run up to
#: whitespace. Never across whitespace, even quoted. A quote mark or backtick opens a
#: quoted run only at the value's START and only if it closes at the value's end
#: (round 2: one inside a bare value used to end it early); otherwise it is part of it.
#: "Ends the value" means only sentence punctuation may follow before whitespace or the
#: end (round 3: '"Xk9"!mP2...' used to stop at the quote and leave the rest unread).
_VALUE_END = r"""(?=[.,;:!?)\]}>]*(?:\s|$))"""
_VALUE = (r"""(?:(?:"([^"\s]{1,200})"|'([^'\s]{1,200})'|`([^`\s]{1,200})`)""" + _VALUE_END
          + r"|(\S{1,200}))")
#: Labels whose value IS a credential: "my token is ...", "password: ...", "API_KEY=...".
_LABEL = (r"(?:api[ _-]?key|access[ _-]?key|secret[ _-]?key|private[ _-]?key|client[ _-]?secret"
          r"|secret|token|bearer|password|passwd|passphrase|pwd)")
_LABELLED = re.compile(r"(?<![a-z])" + _LABEL + r"(?![a-z])[\"']?\s*(?:[:=]|\bis\b|\bwas\b)?\s*" + _VALUE,
                       re.I)
#: A bare "key" is everyday English ("the key is to keep the RPM down"), so it counts only
#: as an assignment ("key: ...", "SERVICE_KEY=..."), and only for a random-looking value.
_BARE_KEY = re.compile(r"(?<![a-z])key(?![a-z])[\"']?\s*[:=]\s*" + _VALUE, re.I)
#: Sentence punctuation after a bare value is the sentence's, not the value's.
_TRAILING = ".,;:)]}>"


def _whole_value(match: re.Match) -> str:
    quoted = match.group(1) or match.group(2) or match.group(3)
    return quoted if quoted else match.group(4).rstrip(_TRAILING)


def _structured(value: str) -> bool:
    """Words and numbers joined by - _ . / ("part-number-2026-revision-v2"): an
    identifier someone typed, not a random one. Judged by runs: a piece that switches
    between letters and digits twice or more ("a1B2", "123e4567") reads as random; "v2"
    or "2026" does not (Codex review round 1)."""
    pieces = [p for p in re.split(r"[-_./]+", value) if p]
    return bool(pieces) and all(len(re.findall(r"[^\W\d_]+|\d+", p)) < 3 and p.isalnum() for p in pieces)


def _random_looking(token: str) -> bool:
    """A long value with both letters and digits: what a key looks like, and what a
    word or a plain number does not."""
    token = token.rstrip("=")
    return len(token) >= 20 and any(c.isdigit() for c in token) and any(c.isalpha() for c in token)


def secret_kind(text: object) -> str | None:
    """The kind of secret TEXT carries ('card number', 'private key', 'access token',
    'credentials in a link', 'API key', 'labelled secret'), or None. Safe to log."""
    if not isinstance(text, str) or not text:
        return None
    if card_number_in(text):
        return "card number"
    if _PRIVATE_KEY.search(text):
        return "private key"
    if _JWT.search(text):
        return "access token"
    if _URL_CREDENTIALS.search(text):
        return "credentials in a link"
    if any(not needs_random or _random_looking(m.group(0))
           for pattern, needs_random in _API_KEYS for m in pattern.finditer(text)):
        return "API key"
    if any(_random_looking(_whole_value(m)) for m in _LABELLED.finditer(text)):
        return "labelled secret"
    if any(_random_looking(v) and not _structured(v) for v in map(_whole_value, _BARE_KEY.finditer(text))):
        return "labelled secret"
    return None


def secret_shaped(text: object) -> bool:
    return secret_kind(text) is not None


#: Chris 12/04 10:47 ("she should be allowed to store long passwords"): a labelled secret whose every random-looking
#: value is labelled a PASSWORD is his to keep when he asks. Keys, tokens, secrets, bearer values and a bare
#: "key:" are not passwords and still refuse; so does anything an earlier shape caught (cards, private keys, JWTs,
#: credentials in a link, API keys by prefix), since secret_kind reports those first.
_PASSWORD_LABEL = re.compile(r"(?:password|passwd|passphrase|pwd)\Z", re.I)


def password_only(text: object) -> bool:
    if secret_kind(text) != "labelled secret":
        return False
    if any(_random_looking(v) and not _structured(v) for v in map(_whole_value, _BARE_KEY.finditer(text))):
        return False
    hits = [m for m in _LABELLED.finditer(text) if _random_looking(_whole_value(m))]
    return bool(hits) and all(_PASSWORD_LABEL.match(re.match(_LABEL, m.group(0), re.I).group(0)) for m in hits)


def owner_may_lift(kind: str | None, *texts: object) -> bool:
    """Is KIND one the owner's own ask can lift? Jev's said-code question (12/04 10:22), or a long password
    (12/04 10:47) when every shape-caught text is a password and nothing else."""
    if kind == SAID_KIND:
        return True
    return kind == "labelled secret" and all(secret_kind(t) is None or password_only(t) for t in texts)


# --- #257 (Chris 12/03 19:49): a password or code said in passing ------------------------------------
# "the code is tulip" has no shape, so the patterns above can't see it. Jev (TypeSafe, System One) is asked
# one typed question about the words a memory would keep; its probability is the input and keeping is
# decided here (the TypeSafe rule), at SAID_YES. Measured 12/03 on 36 generic cases (18 held out, values
# never seen in the criteria): all right at 0.7; lowest yes 0.78, highest no 0.42. Off until a process
# calls set_said_check (cli.py does, when typesafe_api_key is set and memory_secret_jev is on).
# Jev unavailable = None = UNCHECKED_KIND: nothing is kept (Chris 12/04 10:50, "shouldnt we fail close here?").
# A process with the check switched OFF (not installed) keeps the patterns-alone behaviour.
SAID_YES = 0.7
SAID_MODEL = "jev-1.14.0"
SAID_KIND = "password or code"
SAID_QUESTION = {
    "type": "noul",
    "instructions": "Does `fact` contain the actual value of a password, passcode, PIN, door/gate/garage/alarm code, "
                    "lock combination, Wi-Fi password, or another secret that unlocks or signs in to something?",
    "criteria": {
        "true": "The secret value itself is written in it, even as an ordinary word (\"the code is tulip\", "
                "\"gate code 4417\", \"wifi password: bluebird\").",
        "false": "It only mentions that such a secret exists, changed, or where it is kept, without the value "
                 "(\"the garage code changed\", \"the password is on the fridge\"); or it is not about a secret "
                 "at all (a favourite word, a phone number he gave to share, a plain number like an age or a price)."},
}
_said_check = None


def set_said_check(check) -> None:
    """Install (or, with None, remove) the process's said-secret check: (text) -> probability or None."""
    global _said_check
    _said_check = check


def jev_said_check(api_key: str, *, model: str = SAID_MODEL, timeout_s: float = 2.0, client=None):
    """One Jev request per text. Any failure is None (never a yes, never a no)."""
    import logging
    log = logging.getLogger(__name__)
    _quiet_sdk_bodies()
    if client is None:
        from typesafe_sdk import RetryPolicy, TypeSafeClient
        client = TypeSafeClient(api_key=api_key, model=model, timeout=timeout_s, retry=RetryPolicy(max_retries=0))

    def check(text: str):
        try:
            v = client.system_one(state={"fact": text}, questions={"q": SAID_QUESTION}, model=model).answers["q"].noul
        except Exception:  # noqa: BLE001
            log.warning("said-secret check unavailable")
            return None
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0 else None

    return check


SAID_WINDOW = 1800      # characters per Jev question; windows overlap so a code is never cut in two
SAID_OVERLAP = 200


class _NoBodies:
    """Drops the TypeSafe SDK's wire log lines (its debug log prints the whole request body, which here is the
    words a memory would keep; Codex review of 9348a76). Header redaction alone does not cover the body."""
    def filter(self, record):
        return "body=" not in str(getattr(record, "msg", ""))


def _quiet_sdk_bodies() -> None:
    import logging
    try:
        from typesafe_sdk._core.logging import LOGGER_NAME
    except Exception:  # noqa: BLE001
        LOGGER_NAME = "typesafe_sdk"
    sdk = logging.getLogger(LOGGER_NAME)
    if not any(isinstance(f, _NoBodies) for f in sdk.filters):
        sdk.addFilter(_NoBodies())


def _windows(text: str) -> list[str]:
    if len(text) <= SAID_WINDOW:
        return [text]
    step = SAID_WINDOW - SAID_OVERLAP
    return [text[i:i + SAID_WINDOW] for i in range(0, len(text) - SAID_OVERLAP, step)]


def memory_secret_kind(*texts: object, owner_asked: bool = False) -> str | None:
    """What a memory WRITER asks before keeping words: the shape check first, then (if installed) Jev, once,
    on the distinct non-empty texts joined. Safe to log: a kind, never the words.

    owner_asked (Chris 12/04 10:22: "if i ask her to keep a code she should be allowed to keep it"): the OWNER
    asked, in his own words, for exactly these words to be kept. Jev's said-code question is skipped, and a long
    password is kept (password_only; 12/04 10:47); the other shapes (card numbers, keys, tokens, credentials in a
    link, other labelled secrets) still refuse. The caller decides owner_asked from code-owned facts
    (owner_person_id, his own turn's words), never from the model."""
    parts = []
    for t in texts:
        kind = secret_kind(t)
        if kind and not (owner_asked is True and password_only(t)):
            return kind
        if isinstance(t, str) and t.strip() and t.strip() not in parts:
            parts.append(t.strip())
    if owner_asked is True or _said_check is None or not parts:
        return None
    # EVERY word that will be kept is asked about (Codex: a 2,000-character cut let a code at the end through).
    down = False
    for window in _windows(" | ".join(parts)):
        p = _said_check(window)
        if p is None:
            down = True             # fail closed (Chris 12/04 10:50), but a yes in another window still names it
        elif p >= SAID_YES:
            return SAID_KIND
    return UNCHECKED_KIND if down else None


def install_said_check(settings) -> bool:
    """Called once at process start (cli.main, workers main): on when memory_secret_jev is on and a TypeSafe key
    is set. Returns whether it is on (for the start-up log)."""
    key = getattr(settings, "typesafe_api_key", None)
    if not getattr(settings, "memory_secret_jev", False) or key is None or not key.get_secret_value():
        set_said_check(None)
        set_keep_ask_check(None)
        return False
    set_said_check(jev_said_check(key.get_secret_value()))
    set_keep_ask_check(jev_keep_ask_check(key.get_secret_value()))
    return True


# --- Chris 12/04 10:22: "if i ask her to keep a code she should be allowed to keep it" ------------------------
# The said-code question above refuses "the code is tulip". When it does, and the speaker is the owner, Jev is
# asked a second typed question: is HE asking to keep exactly this? Codex (review of cd7d32d): a word match only
# proves the words are his, not that he asked; "the side door code is tulip" alone, or "Alex said remember ...",
# is not his ask. Measured 12/04 on 33 cases (pronouns, relays, refusals, changed and added facts, unrelated
# clauses): every clear ask 0.88+, every clear no 0.07 or below; one ambiguous "should I save it somewhere?" 0.77.
# Hence KEEP_ASK_YES 0.8. Unavailable = None = not his ask (the code is refused, as before this exemption).
KEEP_ASK_YES = 0.8      # no length cut on his turn (Codex on b52ed4a: that was a limit he never set); a failed call is a no
KEEP_ASK_QUESTION = {
    "type": "noul",
    "instructions": "Is `speaker`, who wrote `message`, himself asking the assistant to remember, keep, save or note "
                    "`fact`, with `fact` saying only what he asked to keep (nothing added, nothing changed)? Writing "
                    "his \"my\" or \"I\" as his name (`speaker`) is the same fact, not a change.",
    "criteria": {
        "true": "He asks, in his own voice, for exactly that to be kept (\"remember the side door code is tulip\" with "
                "fact \"the side door code is tulip\"), even when the message also says other, unrelated things.",
        "false": "He only states it and never asks to keep it; he reports that someone ELSE asked for it to be "
                 "remembered; he asks NOT to keep it; or `fact` adds to or changes what he said."},
}
_keep_ask_check = None


def set_keep_ask_check(check) -> None:
    """Install (or, with None, remove) the process's keep-ask check: (speaker, message, fact) -> probability or None."""
    global _keep_ask_check
    _keep_ask_check = check


def jev_keep_ask_check(api_key: str, *, model: str = SAID_MODEL, timeout_s: float = 3.0, client=None):
    """One Jev request per ask. Any failure is None (never a yes)."""
    import logging
    log = logging.getLogger(__name__)
    _quiet_sdk_bodies()
    if client is None:
        from typesafe_sdk import RetryPolicy, TypeSafeClient
        client = TypeSafeClient(api_key=api_key, model=model, timeout=timeout_s, retry=RetryPolicy(max_retries=0))

    def check(speaker: str, message: str, fact: str):
        try:
            v = client.system_one(state={"speaker": speaker, "message": message, "fact": fact},
                                  questions={"q": KEEP_ASK_QUESTION}, model=model).answers["q"].noul
        except Exception:  # noqa: BLE001
            log.warning("keep-ask check unavailable")
            return None
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0 else None

    return check


def owner_asked_to_keep_this(speaker: object, message: object, fact: object) -> bool:
    """True only on Jev's clear yes. The CALLER has already established that the speaker is the owner (code-owned
    identity) and that MESSAGE is his own words from this turn (CURRENT_TURN_TEXT), never model output."""
    if _keep_ask_check is None or not all(isinstance(t, str) and t.strip() for t in (message, fact)):
        return False
    p = _keep_ask_check(str(speaker or "the owner"), message.strip(), fact.strip())
    return p is not None and p >= KEEP_ASK_YES
