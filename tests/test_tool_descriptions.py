"""Fence audit item 24 (12/16): her tool descriptions go out without docstring indentation and column padding,
and without losing a word."""
from aerys_v2.factory import tidy_description


def test_indentation_and_column_padding_go_and_every_word_stays():
    raw = '''Put cards on his desktop.
        items: the pieces, top to bottom, at most 8:
          {"t": "line", "text": "..."}                       a sentence or two
          {"t": "list", "items": ["...", "..."]}              up to 7


        Never say one is up unless it says so.
        '''
    tidy = tidy_description(raw)
    assert tidy.split() == raw.split(), "every word, in order"
    assert "   " not in tidy and "\n\n\n" not in tidy
    assert tidy.splitlines()[1] == "items: the pieces, top to bottom, at most 8:"
    assert tidy.splitlines()[2].startswith('  {"t": "line"'), "a nested line keeps a small indent"
    assert len(tidy) < len(raw) - 60


def test_every_live_tool_keeps_its_words():
    from aerys_v2.config import Settings
    from aerys_v2.factory import action_tools_for

    armed = Settings(_env_file=None, anthropic_api_key="sk-test", owner_person_id="00000000-0000-0000-0000-000000000001",
                     database_url="postgresql://u:p@localhost:1/aerys_v2", ha_token="ha", tavily_api_key="tv",
                     embeddings_api_key="e", wakeups=True, followups=True)
    from aerys_v2.factory import _action_tools_armed

    raw = {t.name: t.description for t in _action_tools_armed(armed)}
    tools = action_tools_for(armed)
    assert len(tools) > 10
    for t in tools:
        assert "   " not in t.description, t.name
        assert t.description == tidy_description(t.description), "idempotent"
        if t.name in raw:
            assert t.description.split() == raw[t.name].split(), f"{t.name} lost or moved a word"


def test_short_and_empty_text_is_safe():
    assert tidy_description("") == ""
    assert tidy_description("One line.") == "One line."
