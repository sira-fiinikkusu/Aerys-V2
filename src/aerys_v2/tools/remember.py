"""remember — she keeps a fact on purpose, through the memory service, never SQL.

Origin (2026-09-06, the portable-body design conversation): the owner can add a
memory explicitly (/aerys-tell) and the extractor mines turns after the fact,
but SHE had no way to decide "this matters, keep it" mid-conversation, and no
way to know whether "got it" was true. This tool is that ability. The write
goes through the same writer the extractor uses (workers.extraction.triage_memory:
provenance, dedup, supersession, embedding) — the owner's rule from the same
morning: memory writes hit a service, never a table.

Trust is NOT self-declared. A fact that quotes what the owner just said is
owner-trust; anything else she keeps is her own inference (assistant-trust).
The check is mechanical — token overlap between the fact and the current turn's
text — so the model cannot promote its own inference to the owner's word.

Two back ends, one tool: on the house the writer is triage_memory over the
prod memories DB; on the portable body the writer appends a memory event to the
local store and the sync carries it home through the door's judge. The model
sees the same tool name and the same replies either way.

Failure posture: ToolNode contract — every path returns an honest string, never
raises; "Kept:" is said ONLY when the writer confirmed the write.
"""
from __future__ import annotations

import contextvars
import hashlib
import queue
import threading
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from aerys_v2.services.location_guard import LOCATION_TURN, location_memory_blocked, LOCATION_REFUSAL
from aerys_v2.services.secret_guard import (CHECK_DOWN_REFUSAL, memory_secret_kind,
                                            owner_asked_to_keep_this, owner_may_lift, refusal_text)
from aerys_v2.state import VOICE_OWNER_ASSUMED_KEY, identity_from_config, is_desk_surface
from aerys_v2.workers.extraction import KEY_LABEL_PATTERN, question_shaped

log = logging.getLogger(__name__)

# The current turn's user text, set by service.ask() before any graph runs.
# LangGraph copies the context into its tool threads, so the tool can compare
# the fact against what the owner actually said this turn.
CURRENT_TURN_TEXT: contextvars.ContextVar[str] = contextvars.ContextVar("aerys_current_turn_text", default="")

#: Characters, and NOT arbitrary — it is bounded by the smaller of the two
#: embedders that have to read the same memory. The house embeds with
#: openai/text-embedding-3-small (8k tokens, effectively unbounded here); her
#: PORTABLE body embeds on-device with all-MiniLM-L6-v2, whose max sequence is
#: 256 tokens and which SILENTLY TRUNCATES past it. 500 characters is roughly
#: 125 tokens, comfortably inside that. Raising this much past ~1000 would put
#: the same mid-thought cut back, one layer down and invisible, inside the
#: vector rather than the text — which is worse, because nothing would show it.
#: If it ever needs to rise, raise the portable embedder first.
FACT_LIMIT = 900   # was 500. 12/14 (#324 answer 6: raise it): about 225 tokens, still inside the portable embedder's 256
KEY_LABEL_TIMEOUT_S = 2.0
#: D105 r9 (Codex): there is no overlap ratio any more. A fact is his words only when EVERY content word in it is
#: in what he said (filler, pronouns, contraction endings and his own name excepted): a 20% allowance was where a
#: meaning-changing word (a homoglyph "n\u043et", "dont", "non-smoking", a split "n ot") could hide.
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
_TOKEN_RE = re.compile(r"\w+")  # Unicode-aware: a Japanese or Arabic quote is still the owner's word
_STOP = frozenset("the a an and or of to in on at for is are was were be that this it my his her their our".split())
#: Codex D105 r1/r5: word overlap ignores "not" ("I do not like coffee" -> "I like coffee" read as his words).
#: Until the judged check (#261), the negations (each with the word it negates) must match exactly.
#: A side agent's catch (11/25): "Don't forget my appointment is Dec 19" or "No, remember that I..." ask her to keep
#: something; that negation is the request, not the fact. Codex D105 r3: only a REQUEST at the start of a sentence
#: of HIS turn is removed ("I never forget birthdays" keeps its negation), never anything in the fact. Codex r4: a
#: leading "No," is NOT removed ("I like coffee? No." is a correction); "No, remember that I..." stays hers.
_REMEMBER_ASK_RE = re.compile(
    r"(?:^|(?<=[.!?]))\s*(?:(?:hey|ok|okay)\s+aerys[,!]?\s*)?(?:(?:and|also|oh|please)[,]?\s+)*"
    r"(?:(?:don['\u2019]?t|do\s+not|never)\s+(?:you\s+)?(?:ever\s+)?(?:let\s+(?:me|you|us)\s+)?forget\b[\s,.:;!\u2014\u2013-]*)",
    re.I | re.M)


_NEG_WORDS = frozenset("not no cannot never nothing none nobody nowhere neither nor without".split())
_NEG_SAME = frozenset("not no cannot".split())       # don't / doesn't / do not / cannot / no ... all read as "not"
#: Codex r6/r7: a word, plus an apostrophe only when it's a real contraction ending (don't, it's, we're), so quote
#: marks split words instead of joining them ("not\u2018like\u2019" is "not", "like").
_WORDS_RE = re.compile(r"\w+(?:'(?:t|s|re|ve|ll|d|m)\b)?")
#: Codex r8: every apostrophe-like mark reads as one apostrophe first (don\u2018t, don\u2019t, don`t), then only a real
#: contraction ending joins the word ("not\u2018like\u2019" still splits into "not", "like").
_APOSTROPHES_RE = re.compile("[\u2018\u2019`\u00b4\u02bc\u2032]")


def _negations(text: str) -> set[tuple[str, str]]:
    """Codex D105 r5: each negation WITH the word it negates ("not like", "never forget"), so an unrelated "No," or
    "I don't know" elsewhere can't vouch for a negation in the fact, and a negation in the fact needs the same one
    in what he said."""
    words = _WORDS_RE.findall(_plain(text))
    out = set()
    for i, w in enumerate(words):
        if w in _NEG_WORDS or w.endswith("n't"):
            head = "not" if (w in _NEG_SAME or w.endswith("n't")) else w
            nxt = next((x for x in words[i + 1:] if x not in _STOP), "")
            out.add((head, nxt))
    return out

KEPT_PREFIX = "Kept:"
ALREADY_PREFIX = "Already kept:"
NOT_KEPT = "I couldn't save that — the memory store didn't confirm the write. Nothing was kept."
NOT_LINKED = "I can only keep memories for a linked person; nothing was kept."
#: D2 (Chris 2026-11-08): a voice that wasn't clearly his can't write his memory.
NOT_SURE_WHO = ("Nothing was kept: I couldn't tell for sure that was Chris's voice. "
                "If it was you, Chris, say it again close to the speaker or text it to me.")
EMPTY = "Tell me the thing to keep — I got an empty fact."
#: An over-long "fact" is almost never one long fact — it is several that were
#: never separated. That is exactly what arrived on 2026-09-13: four distinct
#: things about home control, isolation, gap reporting and the dreaming pass, in
#: one call, cut at 500 characters mid-word and stored as if whole. Refusing says
#: so and costs nothing, because she still has the text in front of her and can
#: call again per fact — which stores better and recalls better, since each one
#: gets its own key and its own embedding.
TOO_LONG = (
    f"Nothing was kept: that is longer than {FACT_LIMIT} characters, which usually "
    "means it is several facts at once. Keep them one at a time, each in its own "
    "sentence, and call me again for each."
)

# writer(record) -> 'insert' | 'update' | 'replace' | 'duplicate' | 'skipped'.
# record keys: person_id, fact, key_label, privacy_level, trust, source_platform, channel
Writer = Callable[[dict], str]


#: Contractions spelled out, with or without the apostrophe (Chris types "dont", "cant", "doesnt"), so
#: "don't" / "dont" / "do not" all read the same in both texts.
_CONTRACTIONS = [
    (re.compile(r"(?i)\bcan'?t\b"), "can not"), (re.compile(r"(?i)\bwon'?t\b"), "will not"),
    (re.compile(r"(?i)\bshan'?t\b"), "shall not"), (re.compile(r"(?i)\bain'?t\b"), "am not"),
    (re.compile(r"(?i)\b(do|does|did|is|are|was|were|has|have|had|should|would|could|must|need|might)n'?t\b"), r"\1 not"),
    (re.compile(r"(?i)n't\b"), " not"),
    # Codex r10: the other contractions are spelled out too, so no leftover piece needs an exemption.
    (re.compile(r"(?i)'s\b"), ""), (re.compile(r"(?i)'m\b"), " am"), (re.compile(r"(?i)'re\b"), " are"),
    (re.compile(r"(?i)'ve\b"), " have"), (re.compile(r"(?i)'ll\b"), " will"), (re.compile(r"(?i)'d\b"), " would"),
]


def _plain(text: str) -> str:
    """Codex r6-r9, the whole typography class at once: compatibility forms folded (full-width letters and
    apostrophes), invisible format characters dropped, every apostrophe-like mark read as one apostrophe, and
    contractions spelled out. Whatever still looks odd (a homoglyph, an accented letter, a split word) simply
    doesn't match his words, and an unmatched word means the fact isn't his."""
    return _spell(_normal(text).casefold())


def _normal(text: str) -> str:
    import unicodedata
    text = _APOSTROPHES_RE.sub("'", text or "")      # before NFKC: it turns \u00b4 into a space + accent
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) not in ("Cf", "Mn"))
    return _APOSTROPHES_RE.sub("'", text)


def _spell(text: str) -> str:
    """Contractions spelled out (case kept: "Don't" -> "Do not")."""
    for pattern, spelled in _CONTRACTIONS:
        text = pattern.sub(spelled, text)
    return text


#: Codex r10: the only words a fact may carry that he didn't say are his own name (passed in) and first-person
#: pronouns (she keeps "Chris ..." for his "I ..."). Filler, letters and stopwords all count: "vitamin A" never
#: vouches for "vitamin D", nor "I work" for "I work in IT".
#: Codex r12: no pronoun is exempt ("The cabin is yours" must never vouch for "The cabin is mine").
_LIVE_QUOTE_RATIO = 0.8   # the rule live until D105 (885e3e5), kept as a gate: see _live_rule
#: Numbers whole, with their sign, decimal point, fraction or time ("-20", "1.5", "1/5", "8:30" all differ); then
#: words; then any symbol that isn't ordinary sentence punctuation as a token of its own ("<", ">", "\u00ac", "$").
_WORD_TOKEN_RE = re.compile(
    r"[-\u2212+\u00b1]?(?:\d+(?:[.,/:]\d+)*|[.,]\d+)%?"          # numbers whole: -20, 1.5, 1/5, 8:30, .5
    r"|\w+"
    r"|[^\w\s.,!?;:'\"()\[\]{}\u2026\u2013\u2014*`]")            # any other mark is a token ("<", "\u00ac", "+", "-")
_ACRONYM_RE = re.compile(r"[A-Z]{1,3}")
#: Codex r11: "I" after these words is a Roman numeral ("type I", "stage I"), never the pronoun.
_ROMAN_AFTER = frozenset("type stage phase grade class level part chapter war act volume vol tier step round "
                         "schedule category".split())


def _words(text: str) -> set[str]:
    """Every token of the text: numbers whole, words casefolded except short all-caps acronyms (IT, A, D, TV),
    meaningful symbols on their own."""
    return set(_tokens_in_order(text))


def _tokens_in_order(text: str) -> list[str]:
    plain = _spell(_normal(text))
    # Codex r11: a spaced minus stays on its number ("- 20" is "-20"); a hyphen inside a word just splits it
    # ("non-smoking" -> "non", "smoking"); any other minus or plus is a token of its own ("O-", "O+").
    plain = re.sub(r"(?<![\w.])([-\u2212])\s+(?=[.,]?\d)", r"\1", plain)
    plain = re.sub(r"(?<=\w)[-\u2010](?=\w)", " ", plain)
    out: list[str] = []
    prev = ""
    for m in _WORD_TOKEN_RE.finditer(plain):
        tok = m.group()
        # A capital "A" that starts a sentence is the article, not an acronym ("A friend of mine...").
        sentence_start = not plain[:m.start()].strip() or plain[:m.start()].rstrip()[-1:] in ".!?"
        if tok == "I" and prev in _ROMAN_AFTER:
            out.append("^I")
        elif tok != "I" and _ACRONYM_RE.fullmatch(tok) and not (len(tok) == 1 and sentence_start):
            out.append("^" + tok)
        else:
            out.append(tok.casefold())
        prev = tok.casefold()
    return out


def _marks(text: str) -> set[str]:
    """Codex r11: the meaning-bearing marks (comparison, polarity, sign, currency...) — like negations, they must
    be the same on both sides: a fact may not add one, and may not drop one ("\u00aclike" -> "like", ">5" -> "5")."""
    import unicodedata
    return {t for t in _words(text) if len(t) == 1 and not t.isalnum()
            and (unicodedata.category(t)[0] == "S" or t in "+-\u2212\u00b1<>=~^|&%#@/\\")}


def _odd_characters(text: str) -> bool:
    """Codex r9: characters the word check can't see (enclosed letters like \U0001F15D, emoji, private-use,
    unassigned, control) could carry a word; a fact holding one is never counted as his words."""
    import unicodedata
    return any(unicodedata.category(c) in ("So", "Sk", "Co", "Cn", "Cs") or
               (unicodedata.category(c) == "Cc" and c not in "\n\t\r") for c in _plain(text))


def _live_rule(fact: str, turn_text: str) -> str:
    """The quote check exactly as it was live before D105 (885e3e5): 80% of the fact's longer words in the turn.
    Codex r12: kept as a GATE, so the new rules can only ever say "their words" where the old one already did —
    never a new false attribution, by construction. Whatever slips past both is a gap live already had (#261)."""
    def toks(text: str) -> set[str]:
        return {w for w in _TOKEN_RE.findall((text or "").casefold()) if (len(w) >= 3 or not w.isascii()) and w not in _STOP}
    fact_tokens = toks(fact)
    if not fact_tokens or not turn_text:
        return "assistant"
    return "owner" if len(fact_tokens & toks(turn_text)) / len(fact_tokens) >= _LIVE_QUOTE_RATIO else "assistant"


def trust_for(fact: str, turn_text: str, names=()) -> str:
    """owner only when the fact says what he said this turn: the same negations (each with the word it negates)
    and every content word of the fact found in his words (his name and pronouns excepted); else assistant. His
    sentence-leading "Don't forget ..." request is not part of what he stated. Ambiguity is always assistant."""
    if not (fact or "").strip() or not (turn_text or "").strip():
        return "assistant"
    if _odd_characters(fact):
        return "assistant"
    stated = _REMEMBER_ASK_RE.sub(" ", _spell(_normal(turn_text)))
    if _negations(fact) != _negations(stated) or _marks(fact) != _marks(stated):
        return "assistant"
    content = _words(fact)
    if not content:
        return "assistant"
    own_names = {w.casefold() for n in names or () for w in _TOKEN_RE.findall(_normal(str(n or "")))}
    if content - _words(stated) - own_names:
        return "assistant"
    return _live_rule(fact, turn_text)


def key_label_for(fact: str) -> str:
    """The original stable, local fallback key when canonical labeling fails."""
    normalized = " ".join(_TOKEN_RE.findall(fact.casefold()))
    return "remember." + hashlib.sha1(normalized.encode()).hexdigest()[:10]


def _bounded_label(labeler, fact):
    # A daemon worker bounds even a custom labeler that ignores its own timeout.
    # It can finish labeling later, but only this calling thread can write memory.
    result = queue.SimpleQueue()
    def run():
        try:
            result.put(labeler(fact))
        except Exception:
            result.put(None)
    threading.Thread(target=contextvars.copy_context().run, args=(run,), daemon=True).start()
    label = result.get(timeout=KEY_LABEL_TIMEOUT_S)
    if not isinstance(label, str) or not re.fullmatch(KEY_LABEL_PATTERN, label):
        raise ValueError("invalid memory key label")
    return label


#: One at a time, in the order the facts were kept, so a corrected fact's label never lands before the old one's.
_LABELS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory-label")


def _label_later(labeler, relabel, record, places) -> None:
    """The fact is kept already, under its hash key; when the labeler answers, its row moves to that label by the ordinary
    rules (12/24: the label had two seconds, and one that came late left the fact under a key no correction could ever
    replace). No answer: it stays where it is, kept. places: what the turn had read of where he is, so a label that
    comes later is checked as one that came in time."""
    LOCATION_TURN.set(places)                # this thread's own context, one label at a time
    try:
        label = labeler(record["fact"])
        if not isinstance(label, str) or not re.fullmatch(KEY_LABEL_PATTERN, label):
            raise ValueError("invalid memory key label")
        if memory_secret_kind(label):
            log.warning("remember: the generated label carried a secret; the fact stays under its hash key")
            return
        log.info("remember: the label came; the move to it: %s", relabel(record, label))
    except Exception as exc:  # noqa: BLE001 -- the fact itself is kept
        log.warning("remember: no label for a kept fact (%s); it stays under its hash key", type(exc).__name__)


#: D105: set ONLY by outside_guard.action_executor, from the card that was tapped (never by a turn): the
#: code-owned names of what she read before asking to keep this (a web page, an email...). Recorded on the fact
#: so recall can say where it came from; it never changes whose words it is.
KEPT_AFTER_READING = "kept_after_reading"
#: #324: the same names when no card was raised (Chris 12/14: after her own reads she keeps a fact herself). Set ONLY by
#: outside_guard, around the one remember call it let through after those reads (never by a turn, never from her
#: arguments). Recorded on the fact exactly as a card's are; it never changes whose words it is.
READ_THIS_TURN: contextvars.ContextVar[tuple] = contextvars.ContextVar("aerys_read_before_keeping", default=())
_SOURCE_NAME = re.compile(r"[a-z_]{1,40}")


class read_this_turn:
    """outside_guard's: READ_THIS_TURN holds READS for the call inside the with block, and is put back after."""

    def __init__(self, reads):
        self.reads, self.token = tuple(str(n) for n in reads), None

    def __enter__(self):
        self.token = READ_THIS_TURN.set(self.reads)

    def __exit__(self, *exc):
        READ_THIS_TURN.reset(self.token)
        return False


def nobody_spoke(identity) -> bool:
    """#324 item 14: a run nobody is in (her own wake-up, a brief, a job's return) holds no words of his, whatever a
    context variable says, so nothing kept there can be his words or his ask."""
    return bool((identity or {}).get("unattended")) if isinstance(identity, dict) else False


def refusal_for(text: str, *, owner_ask=None, his_own: bool = False) -> str | None:
    """The refusals remember gives before it knows who is asking (the card checks these first, so a fact that
    can't be kept never reaches his button, and a secret never reaches a card). owner_ask (12/04): a no-argument
    check, called only when Jev's said-code question is what refuses (owner_keep_ask); never the shapes.
    his_own (12/14, item 23): the card's turn is his own (is_his_own_turn), so a place may be kept; the default
    is the old location block."""
    if location_memory_blocked(text, his_own=his_own):
        return LOCATION_REFUSAL
    kind = _secret_refusal(text, owner_ask)[0]
    if kind:
        return refusal_text(kind)
    if not text:
        return EMPTY
    if len(text) > FACT_LIMIT:
        return TOO_LONG
    if question_shaped(text):
        return QUESTION_REFUSAL
    return None


def _secret_refusal(text: str, owner_ask=None) -> tuple[str | None, bool]:
    """(kind or None, owner_asked). The owner's ask is consulted only when a refusal it can lift is the one refusing
    (Jev's said-code question, or a long password: secret_guard.owner_may_lift), so no extra call for ordinary
    facts and none for cards, keys or tokens."""
    kind = memory_secret_kind(text)
    if owner_may_lift(kind, text) and owner_ask is not None and owner_ask():
        return None, True
    return kind, False


QUESTION_REFUSAL = "Nothing was kept: questions are not facts. State the fact to remember."


def _mixed_script(text: str) -> bool:
    """A word mixing alphabets (Latin "n" + Cyrillic "\u043e" in "n\u043et"): the homoglyph trick. Never upgraded.
    Codex 11/26: also read with invisible format characters and combining marks removed, so a zero-width space or
    an accent between the letters can't split the word into single-alphabet pieces; and after NFKC, so circled or
    full-width letters fold to the letters they stand for ("\u24dd\u043e\u24e3" is Latin n, Cyrillic o, Latin t)."""
    import unicodedata
    text = text or ""

    def joined(t: str) -> str:
        return "".join(c for c in t if unicodedata.category(c) not in ("Cf", "Mn", "Mc", "Me"))
    views = (text, joined(text), joined(unicodedata.normalize("NFKC", text)))
    for tok in (t for view in views for t in _TOKEN_RE.findall(view)):
        if len({unicodedata.name(c, "?").split()[0] for c in tok if c.isalpha()}) > 1:
            return True
    return False


def _foreign_characters(fact: str, turn_text: str, speaker="") -> bool:
    """Codex r3 (11/26): the upgrade's allowlist. Every character of the fact must be printable ASCII or appear in
    their own message. A look-alike letter from another alphabet, a mathematical, circled or letterlike sign, a
    combining letter or an odd separator that they never typed can't reach an upgrade, in any arrangement (the
    denylist guards below stay as a second layer). A fact that fails stays in her words.
    Codex r4-r6: the fact is read as written (only punctuation folded; Unicode normalization turns the Kelvin sign
    into K). A non-ASCII character they didn't type verbatim still counts when it is the same letter written
    another way: it decomposes into two or more parts, every one of which is in their message's decomposed form
    (caf\u00e9 vs cafe + accent, a partly decomposed Vietnamese vowel). A one-part decomposition (Kelvin -> K,
    Ohm -> Omega) never counts. No name exemption: a name's letters could spell a disguised word, so a non-ASCII
    name has to be in their own message too. `speaker` is accepted for the caller's shape and not used."""
    import unicodedata
    fact, said = _typography(fact), _typography(turn_text)
    verbatim = set(said) | set(unicodedata.normalize("NFC", said))
    parts = set(said) | set(unicodedata.normalize("NFD", said))

    def typed(c: str) -> bool:
        if c.isascii():
            return c.isprintable() or c in "\n\t"
        if c in verbatim or c in parts:          # typed, or a part of something typed (a decomposed accent)
            return True
        d = unicodedata.normalize("NFD", c)
        return len(d) > 1 and all(x in parts for x in d)
    return not all(typed(c) for c in fact)


_TYPOGRAPHY = str.maketrans({"\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
                             "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
                             "\u2015": "-", "\u2026": "...", "\u00a0": " ", "\u202f": " ", "\r": ""})


def _typography(text: str) -> str:
    """Ordinary typography folded for the allowlist: apostrophe-likes as ', curly quotes as \", dashes as -, the
    ellipsis as ..., non-breaking spaces as spaces, no carriage returns. Punctuation only: never a letter."""
    return _APOSTROPHES_RE.sub("'", text or "").translate(_TYPOGRAPHY)


def _symbol_letters(text: str) -> bool:
    """Codex 11/26: symbol-class characters BEFORE normalization (circled \u24dd folds to n under NFKC, so
    _odd_characters, which reads the folded text, can't see it). A fact holding one is never upgraded."""
    import unicodedata
    return any(unicodedata.category(c) in ("So", "Sk", "Co", "Cn", "Cs") for c in text or "")


def _judged(trust: str, their_words, fact: str, turn_text: str, speaker) -> str:
    """#261 / D107 (the owner, 11/25 22:21: "Let's turn that on too, we can give Jev a lot of agency here"): Jev's
    judgement on top of the word check. A clear veto turns "their words" back into hers; a clear "theirs" (a
    restatement that adds and changes nothing) makes a paraphrase their words. Unsure, unavailable or failed: the word
    check stands. A fact holding odd characters is never upgraded (the homoglyph guard stays in front of Jev)."""
    if their_words is None or not (turn_text or "").strip():
        return trust
    try:
        # Gemini review: the guards sit inside the try too, so nothing here can ever block the write.
        if trust != "owner" and (_foreign_characters(fact, turn_text, speaker) or _odd_characters(fact)
                                  or _symbol_letters(fact) or _mixed_script(fact)):
            return trust
        judged = their_words(fact, turn_text, str(speaker or ""))
        if judged is None:
            return trust
        # Codex 11/26: read the verdict inside the boundary too (a malformed result never blocks the write).
        veto, theirs = judged.veto is True, judged.theirs is True
    except Exception:  # noqa: BLE001 -- the check never blocks a write
        log.warning("remember: their-words check failed; word check stands", exc_info=True)
        return trust
    if trust == "owner" and veto:
        log.info("remember: their-words check vetoed owner trust (meaning changed with the same words)")
        return "assistant"
    if trust != "owner" and theirs:
        log.info("remember: their-words check confirmed a paraphrase as their words")
        return "owner"
    return trust


def owner_asked_to_keep(text: str, identity: dict, owner_person_id: str | None) -> bool:
    """Chris 12/04 10:22: "if i ask her to keep a code she should be allowed to keep it". True only when the
    caller IS the owner (owner_person_id, not a voice that was only assumed to be him) and his own words this turn
    ask to keep exactly this (owner_keep_ask). Then the write skips Jev's said-code question; the shapes (cards,
    keys, tokens...) still refuse."""
    if identity.get(VOICE_OWNER_ASSUMED_KEY) or nobody_spoke(identity):
        return False                      # nobody asked on a run he isn't in (#324 item 14)
    return owner_keep_ask(text, identity, owner_person_id, CURRENT_TURN_TEXT.get())


def owner_keep_ask(text: str, identity: dict, owner_person_id, turn: str) -> bool:
    """The identity is the owner's and TURN (code-captured: what he actually said) asks to keep exactly TEXT
    (secret_guard.owner_asked_to_keep_this, Jev's typed question; Codex on cd7d32d: a word match proves the words
    are his, not that he asked). The voice question is the caller's: the remember tool refuses an assumed voice;
    the card asks "was this you?" and his tap settles it. Ask only when the said-code check would refuse."""
    if not owner_person_id or str(identity.get("user_id") or "") != str(owner_person_id):
        return False
    return owner_asked_to_keep_this(identity.get("display_name") or "the owner", turn, text)


def is_his_own_turn(identity: dict, owner_person_id: str | None, *, thread: str = "",
                    said: str | None = None) -> bool:
    """12/14 (item 23): Chris himself, verified and present, for keeping a place. Not defined afresh: the door's own
    verdict (hands_gate.asker) must say his typing (OWNER_TEXT: his Discord or Telegram account, his desk), a voice
    matched to him by name (OWNER_VOICE: an untagged, unsure or assumed voice is VOICE_UNSURE), or his /ask line ON
    HIS FACE (OWNER_ASK from his glasses or desk only: a plain /ask, the panel, a scheduled ASK_ONCE turn and Kael's
    line all arrive as the same OWNER_ASK identity, and nothing in it tells them apart). Never: an unattended run or
    a wake-up (platform "wake"), a job's return, a kael: thread (any case), or a turn whose words (said, when the
    caller knows them) hold none of his."""
    from aerys_v2.hands_gate import OTHER, OWNER_ASK, OWNER_TEXT, OWNER_VOICE, asker
    from aerys_v2.rooms import on_his_face

    if not owner_person_id or not isinstance(identity, dict):
        return False
    from aerys_v2.hands_gate import MEMBER, MEMBER_VOICE, TEXT_PLATFORMS

    if (identity.get("unattended") or str(identity.get("platform") or "").strip().lower() == "wake"
            or identity.get("home_job_return")):
        return False
    if str(thread or "").strip().lower().startswith("kael:") or (said is not None and not str(said).strip()):
        return False
    person = str(identity.get("user_id") or "")
    if person != str(owner_person_id):
        # 12/24: his word (item 23) was about the rule itself, "remove it ... she is family", and it was still standing
        # for the rest of the household. 12/28 (Chris, "loosen"): and for a friend, who has a person id of their own:
        # their own typing, or a voice matched to them by name, tells her places too, kept private under that id. A
        # guest without an id is nobody she can keep anything for.
        if not _UUID_RE.match(person):
            return False
        who = asker(identity, thread, owner_person_id, members={person: ""})
        return who in (MEMBER, MEMBER_VOICE) or (
            who == OTHER and str(identity.get("platform") or "").strip().lower() in TEXT_PLATFORMS)
    who = asker(identity, thread, owner_person_id)
    return who in (OWNER_TEXT, OWNER_VOICE) or (who == OWNER_ASK and on_his_face(identity))


#: #344 (Chris 12/21 12:19, HOUSEHOLD_SHELF only): what the flag-on tool adds to its description. With the setting off
#: the tool, its arguments and its description are exactly as before.
HOUSEHOLD_HELP = """

        Household: pass household=true when the fact is about the shared home
        or its pets (the cats' names, the thermostat schedule, a plan the whole
        household shares) and everyone living there should be able to hear it
        from you too. A pet's own meds or weight too. Never for a person's
        health, money, work, feelings or anything one
        person told you for themselves. It only goes on the household shelf on a
        household member's own turn, when you're sure who is talking; otherwise
        it is kept as theirs alone, and the reply says so."""
HOUSEHOLD_NOT_OPEN = "(kept as theirs only: the household shelf isn't open on this turn)"
HOUSEHOLD_REFUSED = "(kept as theirs only: it reads as personal, so it stays off the household shelf)"
HOUSEHOLD_KEPT = "(on the household shelf: everyone in the household may hear it from you)"


def build_remember_tool(writer: Writer, *, key_labeler: Callable[[str], str] | None = None, their_words=None,
                        owner_person_id: str | None = None, household_shelf: bool = False,
                        privacy_judge: Callable[[str], str] | None = None,
                        relabel: Callable[[dict, str], str] | None = None, own_turn: Callable[[], bool] | None = None):
    """relabel(record, label), when the back end can move a row (the house's writer.relabel): the fact is kept at once and
    its label follows in the background (_label_later). Without it (a portable body) the label comes first, briefly waited for.
    own_turn (12/28): a portable body's own answer to "is somebody talking to me now?" (its owner's, by its pairing), for
    keeping a place; it knows no account or voice. None (the house): is_his_own_turn decides.
    their_words (#261, optional): the Jev-judged check on top of the word check (_judged): a veto when the same
    words changed meaning, and (D107) an upgrade when a paraphrase clearly restates what they said.
    owner_person_id (12/04): the owner may have a code kept when he asks in his own words (owner_asked_to_keep).
    household_shelf (#344): arm the household argument (off: the tool exactly as before).
    privacy_judge (#344, privacy review of cb0c636): the content-privacy judge (factory.content_privacy_fn_for, the
    keyword pass plus the model). A fact goes on the household shelf only on its 'public' verdict; no judge, a
    'private' verdict or a judge that fails keeps it the author's own."""
    @tool
    def remember(fact: str, config: RunnableConfig = None) -> str:
        """KEEP a fact for the future, on purpose, in your long-term memory.

        CALL THIS TOOL IMMEDIATELY when the user asks you to remember, keep, note,
        or not forget something — "remember that…", "keep in mind…", "make a note
        that…", "for next time…", "don't forget…" — and when you yourself decide a
        fact is worth keeping. Pass the fact in plain words; when the user stated
        it, pass it as they said it (that is what makes it THEIR word on record):
        complete an "it" or "my" from the line before, but keep their phrasing,
        and don't rewrite it into a report about them.
        Say it was kept ONLY if this tool replied "Kept:"; if it did not, say so
        plainly. Recalling what you
        already know needs no tool.

        Errands are not facts: an item added to the shopping list, a timer, a
        reminder set, a light switched off is done the moment it's done, so
        don't keep it. Keep the lasting taste behind it instead, if one was
        said ("always buys oat creamer").

        Places: a place someone tells you in their own turn may be kept
        (write where they were as where they were, with the date). It is kept
        private, as theirs.

        ONE fact per call, and keep it under 900 characters. If there are several
        things to keep, call this once for each — they are stored and found
        separately, so a paragraph holding four facts is four calls, not one. A
        longer one is refused rather than trimmed; nothing is ever half-kept.
        """
        return keep(fact, config, None)

    def keep(fact: str, config: RunnableConfig, household_wish: bool | None) -> str:
        text = (fact or "").strip()
        caller = identity_from_config(config) if config else {}
        # 12/14 (Chris, item 23: "remove it, this wasnt my call, she is family"): in his own turn (is_his_own_turn)
        # a place may be kept, private; anyone else's turn keeps the old block.
        try:
            his_own = own_turn() is True if own_turn is not None else is_his_own_turn(
                caller, owner_person_id, thread=str(((config or {}).get("configurable") or {}).get("thread_id") or ""),
                said=CURRENT_TURN_TEXT.get())
        except Exception:                     # a tool never raises; then only a place is refused, as before 12/14
            log.warning("remember: couldn't tell whose turn this is", exc_info=True)
            his_own = False
        if location_memory_blocked(text, his_own=his_own):
            return LOCATION_REFUSAL
        # Before the length check (TOO_LONG asks her to split it, and a key in pieces
        # loses the shape that marks it) and before the key labeler (a model call).
        kind, owner_asked = _secret_refusal(text, lambda: owner_asked_to_keep(text, caller, owner_person_id))
        if kind:
            log.warning("remember refused: secret-shaped fact (%s)", kind)
            return refusal_text(kind)
        if not text:
            return EMPTY
        if len(text) > FACT_LIMIT:
            # Refuse; never keep half. The old behaviour sliced at FACT_LIMIT and
            # stored the fragment as though it were the whole fact — no word
            # boundary, no marker, and the EMBEDDING built from the surviving half,
            # so the part that was lost was also lost to search. Chris found one of
            # these on 2026-09-13, cut mid-word at "poisoned by ba". A refusal is
            # visible and recoverable; a silent half is neither.
            log.warning("remember refused: fact of %d chars exceeds the %d limit",
                        len(text), FACT_LIMIT)
            return TOO_LONG
        identity = identity_from_config(config) if config else {}
        if identity.get(VOICE_OWNER_ASSUMED_KEY):
            return NOT_SURE_WHO
        person_id = str(identity.get("user_id") or "")
        if not _UUID_RE.match(person_id):
            return NOT_LINKED
        if question_shaped(text):
            log.warning("remember skipped: question-shaped observation")
            return QUESTION_REFUSAL
        try:
            if key_labeler is None:
                raise ValueError("memory key labeler is not configured")
            # For the household shelf the label is judged too, so it is waited for, as before.
            label = key_label_for(text) if relabel is not None and not household_wish else _bounded_label(key_labeler, text)
        except Exception:
            log.warning("remember: key labeling failed; using stable hash key")
            label = key_label_for(text)
        if owner_asked and memory_secret_kind(label):
            # His ask covers his words, not the labeler's: a label carrying a code (his or another) is replaced by
            # the stable hash key, which carries no words, so his ask is still kept (Codex on b52ed4a).
            log.warning("remember: generated key label carried a secret; using stable hash key")
            label = key_label_for(text)
        # On a run nobody is in (her own wake-up) no words of his are in the turn: what she keeps is hers.
        said = "" if nobody_spoke(identity) else CURRENT_TURN_TEXT.get()
        record = {
            "person_id": person_id,
            "fact": text,
            "key_label": label,
            # A sealed room is private by membership: its facts land private, as the extractor's seal_rows does.
            # #343: a fact kept in a shared place in the house is still house voice, never public-by-origin.
            "privacy_level": "private" if (identity.get("privacy_context") == "private"
                                           or identity.get("sealed_room")
                                           or identity.get("house_place") == "shared") else "public",
            "trust": _judged(trust_for(text, said, names=(identity.get("display_name"),)),
                             their_words, text, said, identity.get("display_name")),
            "read": sorted({str(n) for n in [*(((config or {}).get("configurable") or {}).get(KEPT_AFTER_READING)
                                              or ()), *READ_THIS_TURN.get()] if _SOURCE_NAME.fullmatch(str(n))}),
            # a fact kept from his desk window is marked as from the desk (it has no platform), not "unknown"
            "source_platform": str(identity.get("platform") or ("desk" if is_desk_surface(identity) else "unknown")),
            "channel": identity.get("channel_id"),
        }
        # Jev's keep-ask yes above (his own words asking to keep exactly this); not tied to the word-match trust,
        # which an unrelated negation in his turn can lower (Codex on cd7d32d, finding 2).
        record["owner_asked"] = owner_asked is True
        # 12/14: set by code from the verified identity, read by the writer and triage_memory (his place may land).
        record["his_own"] = his_own is True
        # 12/28: private for the room alone, so a fact the group already knows stays there (triage_memory's room_only).
        if record["privacy_level"] == "private" and not identity.get("sealed_room") and not household_wish:
            record["room_only"] = True
        note = ""
        if household_wish is not None:
            # #344: the shelf only from a turn that opened it (a verified member, private or household-only, sure who
            # is talking), and only for a fact the household checks pass; otherwise it is kept as theirs alone.
            from aerys_v2.services.household import (HOUSEHOLD_SCOPE, PERSON_SCOPE, household_allowed, judged_words,
                                                           shelf_key)
            from aerys_v2.services.household import household_shelf as shelf_for

            open_ = bool(shelf_for(identity, str(((config or {}).get("configurable") or {}).get("thread_id")
                                                       or "")))
            # its own label when that one may go there (a row she already has keeps being the same row), else pet.* or home.*
            shelved = next((k for k in (label, shelf_key(label, text)) if household_wish and open_
                            and household_allowed(k, text)), None)
            checks = shelved is not None
            verdict, judged = "private", False
            if checks and privacy_judge is not None:
                judged = True
                try:
                    verdict = str(privacy_judge(judged_words(shelved, text)) or "").strip().lower()
                except Exception:
                    log.warning("remember: the privacy judge failed; kept as theirs only")
                    verdict = "private"
            on_shelf = checks and verdict == "public"
            if on_shelf:
                record["key_label"] = shelved
            record["scope"] = HOUSEHOLD_SCOPE if on_shelf else PERSON_SCOPE
            record["scope_explicit"] = bool(on_shelf)
            # the judge's own private call (a restatement it calls private leaves the shelf); unjudged = no verdict
            record["scope_private"] = judged and verdict != "public"
            if household_wish:
                note = (HOUSEHOLD_KEPT if on_shelf else HOUSEHOLD_NOT_OPEN if not open_ else HOUSEHOLD_REFUSED)
        try:
            action = writer(record)
        except Exception:
            log.warning("remember: writer failed for person %s", person_id, exc_info=True)
            return NOT_KEPT
        if action == LOCATION_REFUSAL:
            return LOCATION_REFUSAL
        if action == "duplicate":
            return f"{ALREADY_PREFIX} {text}"
        if action == "held":
            return CHECK_DOWN_REFUSAL         # the password-or-code check was down at the write (fail closed)
        if action == "skipped":
            return "Nothing was kept: the fact did not pass memory checks. State a specific fact."
        if action in ("insert", "update", "replace"):
            if relabel is not None and key_labeler is not None and label == key_label_for(text):
                _LABELS.submit(_label_later, key_labeler, relabel, record, LOCATION_TURN.get())
            return f"{KEPT_PREFIX} {text} {note}" if note else f"{KEPT_PREFIX} {text}"
        log.warning("remember: writer returned an unknown action %r", action)
        return NOT_KEPT

    if not household_shelf:
        return remember

    def remember_household(fact: str, household: bool = False, config: RunnableConfig = None) -> str:
        return keep(fact, config, household is True)

    remember_household.__name__ = "remember"
    remember_household.__doc__ = remember.func.__doc__.rstrip() + HOUSEHOLD_HELP
    return tool(remember_household)
