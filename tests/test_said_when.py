"""Ticket T-6 (2026-11-11): a line from Monday said "tomorrow", and on Wednesday she read it as tomorrow from
Wednesday. What she's shown of earlier days now carries when it was said."""
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage

from aerys_v2.services.content_privacy import CONTENT_PRIVACY_KEY, gate_for_room
from aerys_v2.services.said_when import SAID_AT_KEY, UNRECORDED, said_label, with_said_dates

MONDAY = "2026-11-09T19:39:00+00:00"            # Mon 11/09 2:39 PM Eastern
WEDNESDAY = datetime(2026, 11, 11, 19, 22, tzinfo=timezone.utc)
THIS_MORNING = "2026-11-11T14:05:00+00:00"      # Wed 9:05 AM Eastern


def human(text, said=None, mid=None, **kw):
    kwargs = {CONTENT_PRIVACY_KEY: "private", **kw}
    if said:
        kwargs[SAID_AT_KEY] = said
    return HumanMessage(content=text, id=mid, additional_kwargs=kwargs)


def test_the_fairview_line_is_read_against_monday():
    history = [human("i have a doctor's appointment in fairview tomorrow", MONDAY, "h1"),
               AIMessage(content="Tomorrow in the area looks cloudy, 69 to 83.", id="a1"),
               human("I scheduled the tattoo appointment", "2026-11-11T19:22:00+00:00", "h2")]
    shown = with_said_dates(history, WEDNESDAY)
    assert shown[0].content == "[said Mon Nov 9, 2:39 PM] i have a doctor's appointment in fairview tomorrow"
    assert shown[0].id == "h1" and shown[0].additional_kwargs == history[0].additional_kwargs
    assert shown[1] is history[1]                     # her own reply: never labelled (she'd copy it)
    assert shown[2] is history[2]                     # the current turn: never labelled
    assert history[0].content.startswith("i have")    # the record itself is untouched


def test_earlier_today_stays_as_it_is():
    history = [human("call me tonight", THIS_MORNING), human("now")]
    assert with_said_dates(history, WEDNESDAY)[0] is history[0]


def test_a_line_from_before_stamping_says_its_date_wasnt_recorded_only_when_it_matters():
    history = [human("the plumber comes tomorrow"), human("I like the blue one"), human("now")]
    shown = with_said_dates(history, WEDNESDAY)
    assert shown[0].content == f"{UNRECORDED} the plumber comes tomorrow"
    assert shown[1] is history[1]


def test_odd_content_and_bad_stamps_are_left_alone():
    blocks = HumanMessage(content=[{"type": "text", "text": "tomorrow"}],
                          additional_kwargs={SAID_AT_KEY: MONDAY})
    bad = human("see you tomorrow", "not-a-time")
    shown = with_said_dates([blocks, bad, human("now")], WEDNESDAY)
    assert shown[0] is blocks
    assert shown[1].content == f"{UNRECORDED} see you tomorrow"


def test_the_label_is_eastern_and_portable():
    assert said_label(datetime(2026, 11, 10, 4, 50, tzinfo=timezone.utc)) == "[said Mon Nov 9, 11:50 PM]"
    assert said_label(datetime(2026, 11, 10, 17, 5, tzinfo=timezone.utc)) == "[said Tue Nov 10, 12:05 PM]"


def test_every_room_path_shows_the_dates():
    history = [human("dentist tomorrow", MONDAY), human("now")]
    private = gate_for_room(history, {"privacy_context": "private"})
    public = gate_for_room([human("dentist tomorrow", MONDAY, **{CONTENT_PRIVACY_KEY: "public"}), human("now")],
                           {"privacy_context": "public"})
    assert private[0].content.startswith("[said ")
    assert public[0].content.startswith("[said ")


def test_each_new_line_is_stamped_when_it_is_said():
    from aerys_v2.service import _human_turn

    m = _human_turn("hello", "private", "m1")
    assert datetime.fromisoformat(m.additional_kwargs[SAID_AT_KEY]).tzinfo is not None


def test_her_time_line_explains_the_labels():
    from aerys_v2.factory import _where_when_line

    line = _where_when_line("person:x", {})
    assert "[said ...]" in line and "against that day" in line and "no recorded date" in line


def hers(text, source, said=THIS_MORNING, **kw):
    return AIMessage(content=text, additional_kwargs={CONTENT_PRIVACY_KEY: "private", "unprompted": True, SAID_AT_KEY: said,
                                                      "reach_source": source, **kw})


def test_a_follow_up_to_an_outside_alert_sees_the_source_and_time_of_the_report():
    line = "There's someone outside."
    history = [hers(line, "outside"), human("how do you know?")]
    shown = with_said_dates(history, WEDNESDAY)[0].content
    assert "9:05 AM; you wrote it from" in shown and "the outside camera" in shown
    assert shown.endswith("]\n" + line)


def test_a_line_she_started_says_what_it_was_built_from():
    # 12/26 12:28: "Did you make a garden centre run over in Fairview?" was built from where his phone had stopped. He said yes, and she
    # took Fairview back: nothing in front of her showed where it came from any more.
    history = [hers("Did you make a garden centre run over in Fairview?", "welcome"), human("yep, the garden centre")]
    shown = with_said_dates(history, WEDNESDAY)
    assert shown[0].content.startswith("[you told them this on your own, Wed Nov 11, 9:05 AM; you wrote it from where his phone stopped")
    assert shown[0].content.endswith("]\nDid you make a garden centre run over in Fairview?")
    assert history[0].content.startswith("Did you"), "the record itself is untouched"


def test_a_line_with_no_known_source_claims_none():
    relay = hers("Someone says hi", "relay")
    assert with_said_dates([relay, human("now")], WEDNESDAY)[0] is relay
    earlier = with_said_dates([hers("Someone says hi", "relay", MONDAY), human("now")], WEDNESDAY)[0].content
    assert earlier == "[you told them this on your own, Mon Nov 9, 2:39 PM]\nSomeone says hi"
    unstamped = AIMessage(content="Rain at five", additional_kwargs={"reach_source": "storm_watch"})
    assert with_said_dates([unstamped, human("now")], WEDNESDAY)[0].content.startswith("[you told them this on your own; you wrote it from the weather")


def test_a_room_with_others_never_sees_where_he_was():
    seen = gate_for_room([hers("garden centre in Fairview?", "welcome"), human("hi", **{CONTENT_PRIVACY_KEY: "public"})],
                         {"privacy_context": "public"})
    assert "phone" not in " ".join(str(m.content) for m in seen)


def test_her_time_line_says_a_line_of_hers_with_a_source_stands():
    from aerys_v2.factory import _where_when_line

    assert "no reason to doubt the line or take it back" in _where_when_line("person:x", {})


def test_a_delivery_notice_is_never_called_hers():
    note = hers("[A delivery notice the house sent him in your place.]\nA job is done.", "home-job", delivery_notice=True)
    assert with_said_dates([note, human("now")], WEDNESDAY)[0] is note


def test_a_label_she_copies_is_never_said_or_shown_again():
    from aerys_v2.services.said_when import without_her_label
    from aerys_v2.service import _reply_text

    copied = "[you told them this on your own, Sat Dec 26, 12:27 PM; you wrote it from the weather]\nRain at five."
    assert _reply_text(AIMessage(content=copied)) == "Rain at five." == without_her_label(copied)
    assert with_said_dates([AIMessage(content=copied), human("now")], WEDNESDAY)[0].content == "Rain at five."
    assert without_her_label("[warmly] " + copied) == "[warmly] Rain at five." and without_her_label(copied.split("Rain")[0] * 2 + "Hi") == "Hi"
    assert without_her_label("He wrote [you told them this] once.") == "He wrote [you told them this] once."


def test_her_chat_prompt_keeps_the_label_on_the_line_it_belongs_to():
    # The chat path cleans her history after labelling it: the label must survive that.
    from aerys_v2.factory import _untag_own_replies

    shown = _untag_own_replies(with_said_dates([hers("Rain at five", "storm_watch"), human("now")], WEDNESDAY))
    assert shown[0].content.startswith("[you told them this on your own")
