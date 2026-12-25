"""Long replies cut into messages a platform takes: the Output Router's Message Splitter as a pure function.

n8n mapping: the Message Splitter Code node of workflow `02-04-output-router` (V67KVguBAJG1sOij). The transports own
the sending: parts go out in order, each awaited. The router's other nodes (Telegram HTML, the voice text, the Discord
body, the channel switch) were ported here too and never used; they went on 12/24.

Discord sends MUST retry (3 tries, 2000ms apart): DNS to discord.com fails now and then on this network. The numbers
live here so the transport can't "forget" them.

Chunking faithfully reproduces JS `String.lastIndexOf(needle, fromIndex)` semantics,
including its off-by-the-delimiter quirks — see split_message() for the gory details.
"""

# Discord's hard limit for one message (telegram_gateway keeps Telegram's).
DISCORD_LIMIT = 2000

# The retry policy the transport that POSTs to discord.com must honor (n8n: retryOnFail:true,
# maxTries:3, waitBetweenTries:2000 on the Send Discord Message node).
DISCORD_SEND_MAX_TRIES = 3
DISCORD_SEND_RETRY_WAIT_MS = 2000


def _js_last_index_of(haystack: str, needle: str, from_index: int) -> int:
    """JS `haystack.lastIndexOf(needle, fromIndex)` — the exact semantics.

    JS returns the largest index i <= fromIndex where needle STARTS — the match may
    extend PAST fromIndex. Python's rfind(sub, start, end) instead requires the match
    to END within [start, end). The translation: a match starting at i <= fromIndex
    is exactly a match ending within [0, fromIndex + len(needle)). Getting this wrong
    changes which delimiter wins near the limit (test: delimiter at exactly `limit`).
    Returns -1 when not found, like both languages.
    """
    return haystack.rfind(needle, 0, from_index + len(needle))


def split_message(text: str, limit: int) -> list[str]:
    """The `Message Splitter` Code node's splitMessage() — faithful port.

    Splits at natural boundaries, best-first: paragraph break > single newline >
    sentence end > hard cut at exactly `limit`. The acceptance windows differ by
    tier: newline splits must land at >= 50% of the limit, a sentence split is
    accepted down to 30%, otherwise hard cut. There is NO word-boundary fallback —
    a 2000+ char run with no \\n\\n / \\n / ". " in the window gets cut mid-word,
    same as production.

    Faithfully-preserved JS quirks (each pinned by a golden test):

    * text within the limit returns [text] UNTRIMMED — only split chunks get strip().
    * lastIndexOf semantics: a delimiter STARTING exactly at `limit` is eligible
      (see _js_last_index_of).
    * The split index sits at the START of the delimiter, so `\\n\\n` / `\\n` land at
      the head of `remaining` and vanish under strip(). The ". " quirk (the period travelling to the next
      chunk) was FIXED on purpose 11/25 with a test change: the split now lands after the period.
    * A remaining that strips to "" is dropped (JS `if (remaining)` truthiness).
    """
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        # Tier 1: paragraph break at or before the limit.
        split_at = _js_last_index_of(remaining, "\n\n", limit)
        # Tier 2: single newline — only if the paragraph break was in the first half.
        if split_at < limit * 0.5:
            split_at = _js_last_index_of(remaining, "\n", limit)
        # Tier 3: sentence end — only if the newline was ALSO in the first half. 11/25 (Chris: "she needs to
        # work on her formatting"): the split goes AFTER the period, so a sentence keeps its full stop and the
        # next part no longer starts with ". ". Searched from limit-1 so the period never pushes a part past it.
        if split_at < limit * 0.5:
            dot = _js_last_index_of(remaining, ". ", limit - 1)
            split_at = dot + 1 if dot >= 0 else -1
        # Tier 4: hard cut. Note the looser 30% window — a sentence split between
        # 30% and 50% of the limit IS accepted (the 50% checks above only gated the
        # newline tiers).
        if split_at < 0 or split_at < limit * 0.3:
            split_at = limit
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks
