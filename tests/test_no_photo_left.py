"""What he sends her is not left lying around (12/31, found by the look's reviewer): the plan backend's CLI wrote every session
down, photos and all; the turn record copied the start of a tool's picture as if it were words."""
import pytest

from aerys_v2.oauth_model import _WarmClient
from aerys_v2.turns import _words_of


@pytest.mark.parametrize("tools", [[], [{"name": "look", "description": "d", "parameters": {"type": "object", "properties": {}}}]])
def test_no_session_is_written_down(tools):
    from types import SimpleNamespace

    options = _WarmClient._options(SimpleNamespace(model="m", tool_schemas=tools), "/tmp/x")
    assert options.extra_args == {"no-session-persistence": None}


@pytest.mark.parametrize("content, words", [
    ("plain", "plain"), (None, ""), ({"a": 1}, "{'a': 1}"),
    ([{"type": "text", "text": "Kept still #7"}, {"type": "image", "source": {"data": "AAAABBBB"}}], "Kept still #7\n[image]"),
    (["a", {"type": "text", "text": "b"}], "a\nb")])
def test_a_picture_is_named_in_the_record_never_copied(content, words):
    assert _words_of(content) == words
