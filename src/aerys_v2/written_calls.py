"""A tool call typed out as text is never her words.

12/21 20:15: she started a home job for real, was then asked to say her answer again in words only (no tools bound), and
wrote `<invoke name="start_async_task">…` as the answer. It went to Chris's Discord as her message. Nothing ran from it:
text is never executed. This takes such a call out wherever her reply is read (service._reply_text) or spoken as she
writes it (voice_stream.py), and out of the history she is shown (factory._untag_own_replies), so one slip doesn't
become an example to copy.

Only a real call shape goes: an `invoke` tag with a name and a call's body, whole or cut off at the end. The bare word,
a tag she talks about and a code block she shows him stay."""
from __future__ import annotations

import re

#: What stands in her history where a reply was nothing but a typed-out call (the row in v2_turns keeps the original).
NO_WORDS = "[no words in this reply]"
#: On the row of a turn whose reply held one: it was taken out, and the pattern stays countable.
WRITTEN_CALL_MARKER = "written_call_dropped"

_NS = r"(?:\w+:)?"
_FC = rf"<{_NS}function_calls\s*>"
_END = rf"</{_NS}invoke\s*>"
_CUT = r"</?\w[^<>]*\Z"                                     # a tag the end of the text cut off
#: One pass from left to right, code first: a tag she quotes neither goes nor hides a real call after it. A call is an
#: opening tag with a call's body (parameters, or JSON), its closing tag, or nothing after it at all; a tag she only
#: names in a sentence has none of those.
_SCAN_RE = re.compile(
    r"(?P<code>```.*?(?:```|\Z)|`[^`\n]+`)"
    rf"|(?:{_FC}\s*)?<{_NS}invoke\s+name\s*=\s*[\"'][^<>]*>\s*(?:"
    rf"(?:<{_NS}parameter\b[^<>]*>.*?(?:</{_NS}parameter\s*>|(?={_END})|\Z)\s*)+(?:{_END}|{_CUT})?"
    rf"|[\[{{].*?(?:{_END}|\Z)"
    rf"|{_END}|{_CUT})(?:\s*</{_NS}function_calls\s*>)?"
    # cut off inside its opening: only where a line starts with it, so a sentence may end on the tag's name
    rf"|^[ \t]*(?:{_FC}\s*)?<{_NS}invoke(?:\s+name\b[^<>]*>?|\s*)\s*\Z"
    rf"|^[ \t]*{_FC}\s*\Z", re.I | re.S | re.M)
#: Where a call may be starting in words still being written (voice_stream.py holds from here until the pass ends).
OPENING_RE = re.compile(rf"<{_NS}(?:invoke|function_calls)\b", re.I)


def strip_written_calls(text: str) -> str:
    """TEXT without any tool call written out in it; TEXT itself when there is none."""
    if not text or not OPENING_RE.search(text):
        return text
    out = _SCAN_RE.sub(lambda m: m.group("code") or "", text)
    return text if out == text else re.sub(r"\n{3,}", "\n\n", out).strip()


def has_written_call(text: str) -> bool:
    return strip_written_calls(text) != text
