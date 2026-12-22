"""11/26: asked "what am i listening to right now?" she checked only the office speaker. Her music
instructions now say to read the phone's media session sensor too (her general Home Assistant read;
no special tool, and the D47 rail on his phone readings is unchanged).

12/14 trim: those instructions moved from the MUSIC_OVERLAY paragraph (gone: it restated the tool's own
description) into the music tool's description, its now_playing line. The same failure is pinned there."""

import httpx
from pydantic import SecretStr

from aerys_v2.config import Settings
from aerys_v2.factory import action_overlay_for
from aerys_v2.tools.music import build_music_tool


def _description() -> str:
    tool = build_music_tool(
        base_url="http://ha.test", token="t", config_entry_id="entry-1",
        players={"dev-office": "media_player.office_satellite"},
        client=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404))),
    )
    return " ".join(tool.description.split())


def test_the_music_instructions_point_at_the_phones_media_session():
    text = _description()
    assert "media session sensor" in text
    assert "search_entities 'media session'" in text and "home_control get_state" in text
    assert "If nothing is playing anywhere, say that." in text


def test_no_private_entity_id_is_written_into_the_public_prompt():
    text = _description()
    assert "sm_f" not in text and "sensor." not in text


def test_the_older_rules_are_still_there():
    # the one-way speaker (a question it can't answer) and the honesty line, in the description she reads
    text = _description()
    assert "NEVER ask which speaker" in text
    assert "Never claim a change unless the tool reply confirms it." in text


def test_the_overlay_no_longer_restates_the_music_tool():
    s = Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test"), ha_token=SecretStr("ha"),
                 ha_music_config_entry="entry-1")
    over = action_overlay_for(s)
    # 12/15: one sentence came back after the replay (his "on my phone" asks opened with a device search)
    from aerys_v2.factory import PHONE_MUSIC_LINE
    assert over.count("music") == PHONE_MUSIC_LINE.count("music") and PHONE_MUSIC_LINE in over
    bare = Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test"), ha_token=SecretStr("ha"))
    assert "music" not in action_overlay_for(bare)                  # not armed: never named
