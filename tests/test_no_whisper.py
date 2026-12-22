"""She is not to whisper by accident (the owner, 11/30: "she whispers at so many random times i think its the
[softly] tag"). The tag is no longer taught, and one that still turns up is dropped on every way to a speaker."""

from aerys_v2.factory import VOICE_BANTER_OVERLAY
from aerys_v2.service import _for_surface
from aerys_v2.spoken import no_whisper, spoken

VOICE = {"configurable": {"identity": {"platform": "voice"}, "thread_id": "voice:kitchen"}}
TEXT = {"configurable": {"identity": {"platform": "discord"}, "thread_id": "person:abc"}}


def test_only_the_whisper_tags_go_and_her_words_stay():
    assert no_whisper("[softly] Let me check.") == "Let me check."
    assert no_whisper("[warmly] Sure. [quietly] It's late.") == "[warmly] Sure. It's late."
    assert no_whisper("[Whispers] hi [whispering] there [soft] now") == "hi there now"
    for kept in ("[warmly] Hello.", "[playfully] [thoughtfully] Hm.", "[gently] Easy now.", "Plain words.",
                 "softly spoken words, not a tag", "[July] is a word, [softly-ish] too", ""):
        assert no_whisper(kept) == kept


def test_a_spoken_reply_leaves_for_the_speaker_without_it():
    out = _for_surface("[softly] The kitchen light is off.", VOICE)
    assert out == "The kitchen light is off."
    assert _for_surface("[warmly] The kitchen light is off.", VOICE) == "[warmly] The kitchen light is off."
    # a screen still loses every tag, as before
    assert _for_surface("[softly] The kitchen light is off. [warmly]", TEXT) == "The kitchen light is off."


def test_the_spoken_follow_up_loses_it_too_and_plain_text_is_returned_as_it_was():
    assert spoken("[softly] Done.\n\n- one\n- two") == "Done. one. two."
    same = "[warmly] Nothing to change here."
    assert spoken(same) is same or spoken(same) == same


def test_her_voice_instructions_no_longer_offer_it_and_say_why():
    assert "[softly]," not in VOICE_BANTER_OVERLAY and "[warmly], [playfully], [thoughtfully]" in VOICE_BANTER_OVERLAY.replace('" "', "")
    # 12/14 trim: the banter overlay no longer names [softly] or [quietly] at all. Nothing offers them, and
    # no_whisper strips them from every voice reply (the tests above), so the "say why" sentence went.
    assert "[softly]" not in VOICE_BANTER_OVERLAY and "[quietly]" not in VOICE_BANTER_OVERLAY


def test_the_chat_graph_s_voice_style_matches():
    import inspect
    import aerys_v2.factory as factory
    src = inspect.getsource(factory)
    assert "[softly], [playfully]" not in src           # neither voice passage lists it any more
    # the chat graph's voice styling (the degraded boot's only one) still says why; the action graph's banter
    # overlay leans on no_whisper instead (12/14 trim)
    assert src.count("Never [softly] or [quietly]") >= 1 and src.count("as a whisper") >= 1
