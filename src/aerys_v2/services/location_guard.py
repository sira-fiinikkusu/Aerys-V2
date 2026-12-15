"""Shared location fence for durable memory and turn disclosure.

Chris, 12/14 (item 23 of the limits list): "remove it, this wasnt my call, she is family". His own places may
become her memories now. What stays fenced: another person's whereabouts (a household member's, a guest's: theirs,
not his to give away), any place in a turn that is not his own, and who may ASK where he is (rooms/whereabouts,
untouched here). Every caller says whose turn it is (`his_own`); the default is the old block.
"""
import contextvars
import re
import time
from collections.abc import Iterable

# A fresh mutable marker per ask; copied execution contexts share this object,
# including graph/tool workers. Place strings live only in this request-local marker.
# Every caller of mark_location_turn sits behind an owner gate, so the places it holds are HIS.
LOCATION_TURN: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar(
    "aerys_location_turn", default=None)
LOCATION_REFUSAL = ("Nothing was kept: I keep a place only when it is Chris's own, in his own turn. "
                    "Anyone else's whereabouts, street address or coordinates are theirs, not mine to keep.")


# Only timestamps survive a request; no place data is stored in this process map.
RECENT_LOCATION_TURNS: dict[str, float] = {}
LOCATION_LOCK_SECONDS = 24 * 60 * 60


def mark_location_turn(values: Iterable[str] = (), *, person_id: str | None = None) -> None:
    marker = LOCATION_TURN.get()
    if marker is not None:
        marker.add("location")
        for value in values:
            if isinstance(value, str) and value.strip():
                value = value.strip()
                marker.add("place:" + value)
                if address_shaped(value):
                    marker.add("street:" + re.sub(r"^\d+\s+", "", value))   # never excused by a date
    # Call sites pass the identity only after their owner authorization gate.
    if person_id:
        RECENT_LOCATION_TURNS[person_id] = time.monotonic()


def recent_location_turn(person_id: str) -> bool:
    at = RECENT_LOCATION_TURNS.get(person_id)
    return at is not None and time.monotonic() - at < LOCATION_LOCK_SECONDS


_NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_PAIR = re.compile(rf"(?<![\w.])({_NUMBER})(?:\s*,\s*|\s+)({_NUMBER})(?![\w.])")
_LABEL = re.compile(r"\b(?:lat(?:itude)?|lon(?:gitude)?|lng)\b[\s\"']*[:=]?\s*[+-]?\d", re.I)
_JSON_KEY = re.compile(r'["\'](?:latitude|longitude)["\']\s*:', re.I)
#: A bare pair counts as coordinates when both numbers carry 2+ decimals and one carries
#: 3+ (the nearby tool always prints 3; a phone gives 4-7), or when the second is a
#: western longitude (<= -60 with 2+ decimals). Version lists, prices, scores and
#: temperatures ("3.11, 3.12", "98.75, 87.50", "-5.25, 12.50") stay memories (reviews
#: 11/02). Labelled pairs ("lat", "coordinates:") are caught at any precision.
_WHEREABOUTS = re.compile(
    r"\bChris\b[^.!?\n]{0,80}(?:\bis\s+currently\s+(?:in|at)\b|"
    r"\bis\s+in\s+[^.!?\n]+\bright\s+now\b|\bright\s+now\s+in\b|"
    r"\bcurrently\s+staying\s+at\b|\bis\s+near\b)", re.I)
# A place must end before punctuation, end-of-text, or a location qualifier.
_PLACE = r"[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*)*(?=\s*(?:$|[,.]|\b(?i:for|on|until|this|today|tonight|with|right)\b))"
_NAMELESS = re.compile(r"\b(?i:currently|right\s+now)\s+(?i:located\s+|staying\s+)?(?i:in|at)\s+(?i:the\s+)?" + _PLACE)
_STAYING = re.compile(r"\b(?i:staying\s+at)\s+(?i:the\s+)?" + _PLACE)
_CURRENT = re.compile(r"\bcurrent\s+(?:city|location|address|hotel)\b|\bphone says he is away from home, in\b", re.I)
_COORDS = re.compile(rf"\b(?:coordinates|coords)\s*:\s*({_NUMBER})(?:\s*,\s*|\s+)({_NUMBER})", re.I)
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_END_DATE = re.compile(rf"\b(?:{_MONTH}\s+\d{{1,2}}\s*[-–]\s*\d{{1,2}},?\s+\d{{4}}|until\s+{_MONTH}\s+\d{{1,2}},?\s+\d{{4}})\b", re.I)


#: A street suffix as an address writes it (capitalized). The short forms that are also everyday words
#: or titles ("Dr Smith", "St Pete", "on the way") count only where an address ends them: at the end or
#: before punctuation (Kael 11/15: "2 appointments with Dr Smith" must stay a memory).
def _cased(words: str) -> str:
    """Each suffix as an address writes it: Capitalized, or ALL CAPS (some geocoders), never lowercase."""
    return "|".join(f"{w}|{w.upper()}" for w in words.split())


_STREET_WORD = (r"(?:" + _cased("Street Avenue Ave Road Rd Boulevard Blvd Drive Lane Ln Court Place Highway Hwy "
                                "Parkway Pkwy Circle Terrace Trail Trl") + r")\b")
#: ...unless a Capitalized name follows (St Pete, Dr. Smith); a unit after the street still counts, and so
#: does a new sentence ("1 Example St. He enjoyed it": Codex 11/15), told by its usual first words.
_STARTERS = ("He|She|It|They|We|I|You|The|A|An|This|That|These|Those|Then|There|Here|His|Her|Their|Our|My|"
             "And|But|So|After|Before|Later|Today|Tonight|Yesterday|Tomorrow|Also|Afterward|Afterwards")
_STREET_SHORT = (r"(?:" + _cased("St Dr Pl Ct Ter Cir Way") + r")\b"
                 r"(?!\.?\s+(?!(?:Apt|Apartment|Suite|Ste|Unit|APT|SUITE|STE|UNIT|" + _STARTERS + r")\b)[A-Z])")
_ADDRESS = re.compile(r"\b\d+\s+(?:[\w'’-]+\s+){1,4}(?:" + _STREET_WORD + "|" + _STREET_SHORT + ")")


def address_shaped(text: str | None) -> bool:
    """Recognize a numbered US street address, without blocking place names."""
    return isinstance(text, str) and bool(_ADDRESS.search(text))


def location_memory_blocked(text: str | None, *, his_own: bool = False) -> bool:
    """May this text NOT become a memory because of a place in it?

    his_own=False (any turn that isn't verified as Chris's own, the default): shape checks always apply, and so
    does place provenance from this turn's marker; a dated trip exempts only the provenance.
    his_own=True (Chris's own turn, verified by the caller): his places are his to keep, so it is blocked only
    when the text names someone else as the one located (someone_elses_place)."""
    if not _place_in(text):
        return False
    return someone_elses_place(text) if his_own else True


#: Whose place is it? The code can't read who a sentence is about; this is the reading chosen (12/14): in Chris's own
#: turn a place is his unless the text visibly puts someone else there: a third person who isn't him, a relation of
#: his, or a Name as the subject ("Sam is staying at...", "Sam's house is on..."). What it can't see: a name in
#: another role ("dinner with Sam at 12 Oak Street" is kept: his place, Sam with him).
_OTHER_PRONOUN = re.compile(r"\b(?:she|her|hers|herself|they|them|their|theirs|themselves)\b", re.I)
_RELATION = re.compile(
    r"\b(?:wife|husband|spouse|partner|girlfriend|boyfriend|fianc[e\u00e9]e?|mom|mother|mum|dad|father|parents?|"
    r"sons?|daughters?|kids?|child|children|baby|brothers?|sisters?|siblings?|cousins?|aunts?|uncles?|nephews?|"
    r"nieces?|grand(?:ma|pa|mother|father|parents?|sons?|daughters?|kids?|children)|in-laws?|friends?|guests?|"
    r"visitors?|neighbou?rs?|roommates?|housemates?|co-?workers?|colleagues?|boss)\b", re.I)
_NAMED_SUBJECT = re.compile(
    r"\b([A-Z][\w-]*)(?:['\u2019]s\b|\s+(?:(?:now|still|just|also|currently|usually|\w+ly)\s+)?"
    r"(?:is|was|are|were|will|would|has|had|lives|lived|stays|stayed|staying|works|worked|went|goes|visited|"
    r"visits|arrived|arrives|moved|moves|got|gets|left|leaves|flew|drove|checked|landed|lands|headed|heads)\b)")
#: Capitalized words that are never someone else: him, her (Aerys), and the usual sentence starters and dates.
_NOT_SOMEONE = frozenset(
    ("Chris Aerys I We You He It This That These Those There Here The A An And But So Then Now Today Tonight "
     "Yesterday Tomorrow Also After Before Later Afterward Afterwards Currently Right Home What Where When Who Which "
     "My His Our Your Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June "
     "July August September October November December").split())


def someone_elses_place(text: str | None, *, pronouns: bool = True) -> bool:
    """True when the text visibly puts someone other than Chris at the place (see the reading above). pronouns=False
    skips she/her/they/their: in an extracted fact's context or quote they are usually Aerys ("asked her for
    directions") or the prompt's own way of writing the speaker, not another person."""
    if not isinstance(text, str):
        return False
    if (pronouns and _OTHER_PRONOUN.search(text)) or _RELATION.search(text):
        return True
    return any(m.group(1) not in _NOT_SOMEONE for m in _NAMED_SUBJECT.finditer(text))


def place_observation_blocked(values: Iterable, *, his_own: bool = False, key_label: str | None = None,
                              fact: str | None = None) -> bool:
    """The memory writers' place check (the extractor's parse and triage_memory): a location or street-address
    shape in any field refuses the memory, unless it is Chris's own turn (his_own, set by code from the verified
    identity) and the place is his. Still refused in his turn: someone else's place, a relationship.* fact (about
    another person by the key rule) and her own words (aerys.*: what she answered, where lookup results live).
    fact: the fact itself (value_text). The pronoun reading runs on it alone; relation words and a Name as the
    subject are read in every field (a context naming Sam at the address still refuses)."""
    texts = [v for v in values if isinstance(v, str)]
    if not any(location_shaped(v) or address_shaped(v) for v in texts):
        return False
    if not his_own:
        return True
    key = (key_label or "").strip().lower()
    if key.startswith(("aerys.", "relationship.")):
        return True
    if someone_elses_place(fact):
        return True
    return any(someone_elses_place(v, pronouns=False) for v in texts)


def _place_in(text: str | None) -> bool:
    """The old rule, unchanged: a location shape, or a place this turn read from his phone."""
    if location_shaped(text):
        return True
    if not isinstance(text, str):
        return False
    marker = LOCATION_TURN.get()
    if not marker or "location" not in marker:
        return False
    def said(value: str) -> bool:
        return bool(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text, re.I))

    dated = bool(_END_DATE.search(text))
    return any(said(v[6:]) for v in tuple(marker) if v.startswith("place:")
               and (not dated or any(c.isdigit() for c in v[6:]))) \
        or any(said(v[7:]) for v in tuple(marker) if v.startswith("street:"))


def location_shaped(text: str | None) -> bool:
    """Recognize location payloads before embedding or writing decoded fields.

    Dated trips alone are allowed; a date elsewhere never exempts coordinates or
    an explicit current-location statement. This is a shape guard, not an NLU claim.
    """
    if not isinstance(text, str):
        return False
    if _JSON_KEY.search(text) or _LABEL.search(text) or _WHEREABOUTS.search(text) or _NAMELESS.search(text) or _STAYING.search(text) or _CURRENT.search(text) or _COORDS.search(text):
        return True
    for match in _PAIR.finditer(text):
        a, b = match.groups()
        places = [len(n.split('.')[1]) if '.' in n else 0 for n in (a, b)]
        if abs(float(a)) <= 90 and abs(float(b)) <= 180 and (
                (min(places) >= 2 and max(places) >= 3) or (float(b) <= -60 and places[1] >= 2)):
            return True
    return False
