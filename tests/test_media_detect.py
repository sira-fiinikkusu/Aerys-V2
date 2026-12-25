"""Golden tests for channels/media_detect.py: offline and pure."""

import pytest

from aerys_v2.channels.media_detect import filename_from_url, find_youtube_id


@pytest.mark.parametrize("text,video", [
    ("watch https://www.youtube.com/watch?v=abc123XYZ_-", "abc123XYZ_-"),
    ("earlier: https://youtu.be/dQw4w9WgXcQ ok", "dQw4w9WgXcQ"),
    ("https://youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("no link here", None),
    ("", None),
])
def test_youtube_id_in_free_text(text, video):
    assert find_youtube_id(text) == video


def test_youtube_id_must_be_exactly_11_chars():
    # 10-char tail → no match (boundary of the {11} quantifier).
    assert find_youtube_id("https://youtu.be/short10ch") is None
    # 12+ chars → the first 11 are captured, same as the JS regex.
    assert find_youtube_id("https://youtu.be/dQw4w9WgXcQ9") == "dQw4w9WgXcQ"


def test_filename_drops_the_signature_and_only_from_the_name():
    signed = "https://cdn.discordapp.com/attachments/123/457/report.pdf?ex=66aa11bb&is=66aa00aa&hm=cafef00d"
    assert filename_from_url(signed, "document") == "report.pdf"


def test_filename_from_url_trailing_slash_defaults():
    assert filename_from_url("https://example.com/dir/", "document") == "document"
