"""Golden tests for the Message Splitter port (channels/splitter.py) — no I/O, no network.

These pin the LIVE behavior of workflow 02-04 (V67KVguBAJG1sOij), the JS lastIndexOf boundary semantics included.
If one of these goldens starts failing, either the port drifted or someone changed
production behavior on purpose — both deserve a diff review, not a quick fix.
"""

from aerys_v2.channels.splitter import (
    DISCORD_LIMIT,
    DISCORD_SEND_MAX_TRIES,
    DISCORD_SEND_RETRY_WAIT_MS,
    split_message,
)


# --- split_message: faithful JS chunker ---------------------------------------------


def test_split_within_limit_returns_untrimmed():
    # Only SPLIT chunks are trimmed; a text within the limit passes through as-is.
    assert split_message("  hi  ", 10) == ["  hi  "]


def test_split_prefers_paragraph_break():
    text = "one two three\n\nfour five six seven eight"
    assert split_message(text, 20) == [
        "one two three",  # split at the \n\n (index 13, past the 50% window)
        "four five six seven",  # no delimiter in window → hard cut at 20, trimmed
        "eight",
    ]


def test_split_falls_back_to_newline():
    text = "line one here\nline two goes on and on"
    assert split_message(text, 20) == [
        "line one here",  # \n at 13 ≥ 50% of limit → accepted
        "line two goes on and",  # hard cut at 20
        "on",
    ]


def test_split_sentence_keeps_its_period():
    # 11/25 (Chris: "she needs to work on her formatting"): THE ". " QUIRK, fixed on purpose. A ticket answer
    # reached him as "...the first week (12/2)" then a message starting ". It reaches you". The split now lands
    # after the period: the sentence keeps its full stop and the next part starts with its first word.
    text = "Alpha beta gam. Delta epsilon zeta eta."
    assert split_message(text, 20) == [
        "Alpha beta gam.",
        "Delta epsilon zeta e",  # no delimiter in the window: hard cut at 20 (unchanged)
        "ta.",
    ]
    for part in split_message("One two three. " * 300, 2000):
        assert len(part) <= 2000 and not part.startswith(".") and part.endswith(".")


def test_split_sentence_accepted_in_30_to_50_percent_window():
    # The newline tiers demand ≥ 50% of the limit; the sentence tier only ≥ 30%.
    # ". " at index 7 (35% of 20) is rejected nowhere and wins.
    text = "Aa bb c. " + "d" * 13
    assert split_message(text, 20) == ["Aa bb c.", "d" * 13]


def test_split_js_lastindexof_boundary_semantics():
    # JS lastIndexOf(needle, fromIndex) accepts a match STARTING at fromIndex even
    # though it extends past. The \n\n starts exactly at index 10 (= limit): JS
    # finds it → clean paragraph split. A naive Python rfind(..., 0, limit) port
    # would miss it and split at the \n at index 6 instead.
    text = "abcdef\nghi\n\nzzzzzz"
    assert split_message(text, 10) == ["abcdef\nghi", "zzzzzz"]


def test_split_early_delimiters_rejected_then_hard_cut():
    # \n\n at index 2 and \n at 3 are both < 50% of the limit; no ". " → hard cut.
    # Internal newlines inside the cut chunk survive (strip only touches the ends).
    text = "ab\n\n" + "c" * 30
    assert split_message(text, 20) == ["ab\n\n" + "c" * 16, "c" * 14]


def test_split_hard_cut_mid_word_no_space_fallback():
    # There is NO word-boundary fallback — an unbroken run gets cut mid-"word".
    assert split_message("x" * 25, 10) == ["x" * 10, "x" * 10, "x" * 5]


def test_split_empty_trailing_remainder_dropped():
    # remaining strips to "" → JS `if (remaining)` falsiness drops it.
    assert split_message("aaaa aaaa\n\n   ", 10) == ["aaaa aaaa"]


def test_discord_retry_policy_constants():
    # DNS to discord.com transiently fails on this network
    # stack — the transport MUST retry 3x / 2000ms. Pinned so nobody "simplifies" it.
    assert DISCORD_SEND_MAX_TRIES == 3
    assert DISCORD_SEND_RETRY_WAIT_MS == 2000
    assert DISCORD_LIMIT == 2000
