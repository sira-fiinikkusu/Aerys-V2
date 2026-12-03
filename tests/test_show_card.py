"""Her own pop-up cards on his desktop (tools/show_card.py)."""
from types import SimpleNamespace

import httpx

from aerys_v2.tools.show_card import SHOWN, UNREACHABLE, WAITING, build_show_card_tool, office_reader_for, wake_copy

URL = "http://desk:8377/state"


class Desk:
    def __init__(self, code=200, body=None, fail=False):
        self.code, self.body, self.fail, self.posts = code, body if body is not None else {"shown": True}, fail, []

    def __call__(self, url, body):
        if self.fail:
            raise httpx.ConnectError("no route")
        self.posts.append((url, body))
        return httpx.Response(self.code, json=self.body)


WEATHER = dict(title="This afternoon", label="weather", size="medium", importance="normal",
               items=[{"t": "big", "value": "72°", "label": "rain after 4"},
                      {"t": "hours", "points": [{"h": "3p", "v": "74°", "p": 0.5}]},
                      {"t": "picture", "url": "https://example.org/radar.gif", "caption": "radar"},
                      {"t": "button", "label": "Show radar"}])


def card(desk, **kw):
    return build_show_card_tool(mirror_url=URL, post=desk, **kw)


# --- what goes to his desktop, and what she is told ----------------------------------------------------------

def test_a_card_goes_to_his_desktop_as_she_composed_it_and_she_is_told_it_is_up():
    desk = Desk()
    out = card(desk).invoke(dict(WEATHER, key="weather-now"))
    assert out == f'{SHOWN} (1 card): "This afternoon".'
    url, body = desk.posts[0]
    assert url == URL and set(body) == {"card"}
    c = body["card"]
    assert c["id"] == "weather-now" and c["size"] == "medium" and c["importance"] == "normal"
    assert c["from"] == "weather" and c["title"] == "This afternoon" and c["items"] == WEATHER["items"]


def test_without_a_key_each_card_gets_its_own_id():
    desk = Desk()
    t = card(desk)
    t.invoke({"title": "One"}); t.invoke({"title": "Two"})
    ids = [b["card"]["id"] for _, b in desk.posts]
    assert len(set(ids)) == 2 and all(i.startswith("aerys-") for i in ids)


def test_unknown_size_and_importance_fall_back_and_pieces_are_capped_at_eight():
    desk = Desk()
    card(desk).invoke({"title": "x", "size": "huge", "importance": "urgent", "items": [{"t": "line", "text": str(i)} for i in range(12)]})
    c = desk.posts[0][1]["card"]
    assert c["size"] == "small" and c["importance"] == "normal" and len(c["items"]) == 8


def test_a_card_with_nothing_on_it_is_never_sent():
    desk = Desk()
    out = card(desk).invoke({})
    assert out.startswith("Not done:") and desk.posts == []


def test_a_card_her_desktop_would_not_show_is_reported_with_why_never_as_up():
    desk = Desk(409, {"shown": False, "why": "his desk is locked"})
    out = card(desk).invoke(WEATHER)
    assert out == "Not done: his desk is locked, so nothing is on his screen."
    assert SHOWN not in out


def test_an_unreadable_card_is_reported():
    out = card(Desk(400, {})).invoke(WEATHER)
    assert out.startswith("Not done:") and "couldn't read" in out


def test_a_desktop_that_does_not_answer_is_a_failure_not_a_claim():
    from aerys_v2.turns import classify_tool_result

    out = card(Desk(fail=True)).invoke(WEATHER)
    assert out == UNREACHABLE and classify_tool_result(out, None) == "unreachable"


def test_a_200_without_shown_or_a_desktop_error_is_not_up_and_not_called_unreachable():
    from aerys_v2.tools.show_card import NOT_SHOWN

    assert card(Desk(200, {})).invoke(WEATHER) == NOT_SHOWN
    assert card(Desk(200, {"shown": False})).invoke(WEATHER) == NOT_SHOWN
    assert card(Desk(500, {})).invoke(WEATHER) == NOT_SHOWN


def test_only_he_may_put_a_card_on_his_desktop():
    from aerys_v2.owner_only import OWNER_ONLY

    assert "show_card" in OWNER_ONLY


def test_the_judge_line_survives_odd_shapes_and_fits_a_did_line():
    from aerys_v2.honesty_judge import MAX_DID, WORDS

    odd = {"title": "x", "items": [{"t": "list", "items": {"a": 1}}, {"t": "hours", "points": 5}, {"t": "check", "items": None},
                                   "nope", {"t": "line", "text": "y" * 900}]}
    line = WORDS["show_card"](odd)
    assert line.startswith("put a card on his screen: x") and len(line) <= MAX_DID
    assert WORDS["show_card"]("not a dict").startswith("put a card on his screen")


def test_the_tool_tells_her_pictures_are_hers_to_use_without_disclaimers_and_how_a_tap_returns():
    d = card(Desk()).description
    assert "no need to" in d and "verified" in d
    assert 'Tapped "Plan dinner" on' in d and "Never say one is up unless it says so" in d


# --- her own wake-ups: only while he is in the office (his ruling) -------------------------------------------

def test_on_a_wake_up_the_card_goes_only_while_he_is_in_the_office():
    desk = Desk()
    assert card(desk, office_only=lambda: None).invoke(WEATHER).startswith(SHOWN)
    out = card(desk, office_only=lambda: "he isn't in the office").invoke(WEATHER)
    assert out == "Not done: he isn't in the office, so nothing is on his screen." and len(desk.posts) == 1


def test_on_a_wake_up_a_house_that_cannot_say_where_he_is_sends_nothing():
    desk = Desk()

    def boom():
        raise httpx.ConnectError("ha down")

    out = card(desk, office_only=boom).invoke(WEATHER)
    assert out.startswith("Not done:") and desk.posts == []


def settings(**kw):
    base = dict(panel_mirror_url=URL, ha_token=SimpleNamespace(get_secret_value=lambda: "t"), ha_base_url="http://ha:8123",
                presence_settled_entity="sensor.settled", desk_away_room="office")
    return SimpleNamespace(**{**base, **kw})


def test_the_office_check_reads_his_settled_room(monkeypatch):
    import aerys_v2.desk_away as da

    room = ["office"]
    monkeypatch.setattr(da, "room_reader_for", lambda s: (lambda: (room[0], None)))
    check = office_reader_for(settings())
    assert check() is None
    room[0] = "kitchen"
    assert check() == "he isn't in the office"
    room[0] = "unknown"
    assert check() == "I couldn't tell whether he's in the office"


def test_the_wake_graph_gets_the_office_only_copy_or_none(monkeypatch):
    import aerys_v2.desk_away as da

    monkeypatch.setattr(da, "room_reader_for", lambda s: (lambda: ("kitchen", None)))
    other = SimpleNamespace(name="dinners")
    tools = [other, build_show_card_tool(mirror_url=URL)]
    out = wake_copy(tools, settings())
    assert out[0] is other and out[1].name == "show_card" and out[1] is not tools[1]
    assert out[1].invoke(WEATHER) == "Not done: he isn't in the office, so nothing is on his screen."
    assert [t.name for t in wake_copy(tools, settings(presence_settled_entity=""))] == ["dinners"]
    assert wake_copy([other], settings()) == [other]


# --- how her turn reads the call -----------------------------------------------------------------------------

def test_a_card_is_a_device_act_confirmed_only_by_its_own_words():
    from aerys_v2.service import _one_loop_call_kinds, _one_loop_done_kinds

    assert _one_loop_call_kinds("show_card", {}) == frozenset({"device"})
    assert _one_loop_done_kinds("show_card", {}, f"{SHOWN}: This afternoon.") == frozenset({"device"})
    assert not _one_loop_done_kinds("show_card", {}, "Not done: his desk is locked, so nothing is on his screen.")
    assert not _one_loop_done_kinds("show_card", {}, UNREACHABLE)


def test_the_honesty_judge_sees_what_the_card_said():
    from aerys_v2.honesty_judge import WORDS

    line = WORDS["show_card"](WEATHER)
    assert line.startswith("put a card on his screen: This afternoon")
    for said in ("72°", "rain after 4", "3p 74°", "[button: Show radar]", "[picture: radar]"):
        assert said in line


def test_with_nobody_in_the_office_the_card_waits_and_she_is_told_he_has_not_seen_it():
    from aerys_v2.service import _one_loop_done_kinds

    out = card(Desk(200, {"shown": True, "here": False})).invoke(WEATHER)
    assert out.startswith(f'{WAITING} (1 card): "This afternoon".') and "hasn't seen them" in out and SHOWN not in out
    assert _one_loop_done_kinds("show_card", {}, out) == frozenset({"device"})
    assert card(Desk(200, {"shown": True, "here": True})).invoke(WEATHER) == f'{SHOWN} (1 card): "This afternoon".'


def test_her_evening_heads_up_may_put_up_her_own_card_and_keeps_its_words():
    from aerys_v2.brief import EVENING_PROMPT

    assert "show_card" in EVENING_PROMPT and "what you say stays the same" in EVENING_PROMPT
    assert EVENING_PROMPT.rstrip().endswith("Reply with ONLY what to say.")


# --- her whole screen: places, lifetimes, spreads, live pages (owner 12/02 21:19-21:24) -----------------------

def test_a_spread_goes_up_as_one_group_each_card_where_she_put_it():
    desk = Desk()
    out = card(desk).invoke({"spread": [
        {"title": "Right now", "size": "medium", "place": "left", "items": [{"t": "big", "value": "74°", "label": "clear"}]},
        {"title": "Live radar", "size": "large", "place": "right", "items": [{"t": "web", "url": "windy:radar"}]},
        {"title": "Hour by hour", "size": "wide", "place": "center", "stay": 120, "items": [{"t": "hours", "points": [{"h": "3p", "v": "85°", "p": 0.4}]}]}]})
    assert out == f'{SHOWN} (3 cards): "Right now"; "Live radar"; "Hour by hour".'
    sent = [b["card"] for _, b in desk.posts]
    assert [c["place"] for c in sent] == ["left", "right", "center"] and [c["size"] for c in sent] == ["medium", "large", "wide"]
    assert len({c["group"] for c in sent}) == 1 and sent[0]["group"].startswith("aerys-")
    assert sent[2]["stay"] == 120 and sent[1]["items"][0] == {"t": "web", "url": "windy:radar"}


def test_one_card_has_no_group_and_unknown_place_or_stay_fall_back():
    desk = Desk()
    card(desk).invoke({"title": "x", "place": "ceiling", "stay": "forever"})
    c = desk.posts[0][1]["card"]
    assert "group" not in c and c["place"] == "auto" and c["stay"] is None


def test_lifetimes_she_can_choose():
    desk = Desk()
    t = card(desk)
    for stay in (30, "45", "until_closed", "until_done"):
        t.invoke({"title": "x", "stay": stay})
    assert [b["card"]["stay"] for _, b in desk.posts] == [30, 45, "until_closed", "until_done"]


def test_a_spread_that_partly_goes_up_says_which_did_and_which_didnt():
    from aerys_v2.service import _one_loop_done_kinds

    class Half(Desk):
        def __call__(self, url, body):
            self.posts.append((url, body))
            if len(self.posts) == 2:
                return httpx.Response(400, json={})
            return httpx.Response(200, json={"shown": True, "here": True})

    out = card(Half()).invoke({"spread": [{"title": "A"}, {"title": "B", "items": [{"t": "line", "text": "x"}]}, {"title": "C"}]})
    assert out.startswith(f'{SHOWN} (2 cards): "A"; "C".') and 'Not shown (1): "B"' in out
    assert _one_loop_done_kinds("show_card", {}, out) == frozenset({"device"})


def test_a_locked_desk_stops_a_spread_at_the_first_card():
    desk = Desk(409, {"shown": False, "why": "his desk is locked"})
    out = card(desk).invoke({"spread": [{"title": "A"}, {"title": "B"}]})
    assert out == "Not done: his desk is locked, so nothing is on his screen." and len(desk.posts) == 1


def test_a_bad_card_in_a_spread_sends_nothing():
    desk = Desk()
    out = card(desk).invoke({"spread": [{"title": "A"}, {}]})
    assert out.startswith("Not done:") and desk.posts == []


def test_the_tool_tells_her_the_screen_is_hers_and_about_live_pages():
    d = card(Desk()).description
    for said in ("canvas", "no limit", "spread", "windy:radar", "until_done", "until_closed", "wide", "large"):
        assert said in d


def test_the_judge_sees_every_card_of_a_spread():
    from aerys_v2.honesty_judge import WORDS

    line = WORDS["show_card"]({"spread": [{"title": "Right now", "items": [{"t": "big", "value": "74°", "label": "clear"}]},
                                          {"title": "Live radar", "items": [{"t": "web", "url": "windy:radar"}]}]})
    assert line.startswith('put 2 cards on his screen: "Right now"; "Live radar"') and "74°" in line and "windy:radar" in line


def test_she_can_put_up_her_own_page_and_live_house_values():
    from aerys_v2.honesty_judge import WORDS

    d = card(Desk()).description
    for said in ('"html"', "--teal", '"value"', '"chart"', "keeps itself", "strongest form", "never clipped"):
        assert said in d
    desk = Desk()
    page = "<div id=x>hi</div><script>document.getElementById('x').textContent='ok'</script>"
    out = card(desk).invoke({"spread": [{"title": "Your day", "size": "wide", "items": [{"t": "web", "html": page}]},
                                        {"title": "Inside", "items": [{"t": "value", "entity": "sensor.house_average_temp"},
                                                                      {"t": "chart", "entity": "sensor.house_average_temp", "hours": 24}]}]})
    assert out.startswith(SHOWN) and desk.posts[0][1]["card"]["items"][0]["html"] == page
    line = WORDS["show_card"]({"spread": [{"title": "Your day", "items": [{"t": "web", "html": page}]},
                                          {"title": "Inside", "items": [{"t": "value", "entity": "sensor.x"}, {"t": "chart", "entity": "sensor.x"}]}]})
    assert "a page she wrote" in line and "live value of sensor.x" in line and "chart of sensor.x" in line


def test_a_piece_his_desktop_doesnt_know_is_refused_so_she_can_redo_it():
    desk = Desk()
    out = card(desk).invoke({"spread": [{"title": "Tomorrow", "items": [{"time": "9:00", "text": "Standup"}]}, {"title": "Inside"}]})
    assert out.startswith("Not done:") and "piece 1" in out and '"t"' in out and "web" in out and desk.posts == []


def test_titles_with_commas_stay_separate_cards():
    # 12/02 22:05: "Tomorrow, Thu Dec 3, Partly cloudy, 69 to 85°" read as ONE card to her honesty check
    out = card(Desk(200, {"shown": True, "here": False})).invoke({"spread": [{"title": "Tomorrow, Thu Dec 3"}, {"title": "Partly cloudy, 69 to 85°"}]})
    assert out.startswith(f'{WAITING} (2 cards): "Tomorrow, Thu Dec 3"; "Partly cloudy, 69 to 85°".')


def test_a_long_first_card_never_hides_the_others_from_the_judge():
    from aerys_v2.honesty_judge import MAX_DID, WORDS

    meetings = [f"{h}:00 AM A long work meeting title number {h}" for h in range(1, 9)]
    line = WORDS["show_card"]({"spread": [{"title": "Tomorrow, Thu Dec 3", "items": [{"t": "list", "items": meetings}]},
                                          {"title": "Partly cloudy, 69 to 85°", "items": [{"t": "line", "text": "Low 69"}]}]})
    assert len(line) <= MAX_DID and '"Tomorrow, Thu Dec 3"; "Partly cloudy, 69 to 85°"' in line


def test_a_day_as_a_timeline_and_a_worked_weather_example():
    from aerys_v2.honesty_judge import WORDS

    d = card(Desk()).description
    assert '"timeline"' in d and "windy:radar" in d and '"show me the weather"' in d
    desk = Desk()
    tl = {"t": "timeline", "events": [{"start": "9:00", "end": "9:30", "title": "Standup"}, {"start": "4:30 PM", "title": "Dentist", "gold": True}]}
    assert card(desk).invoke({"title": "Tomorrow", "size": "wide", "items": [tl]}).startswith(SHOWN)
    assert desk.posts[0][1]["card"]["items"][0] == tl
    assert "timeline: 9:00 Standup, 4:30 PM Dentist" in WORDS["show_card"]({"title": "Tomorrow", "items": [tl]})


def test_her_brief_may_lay_out_cards_and_lookups_show_the_page():
    from aerys_v2.brief import BRIEF_PROMPT

    assert "show_card" in BRIEF_PROMPT and "what you say stays the same" in BRIEF_PROMPT
    d = card(Desk()).description
    assert "show him the page itself" in d and "stay 20" in d



# --- a picture from her home machine (Chris 12/02 23:45: "if she completes a browser task I'd like to see it") ----

JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 64


class Home:
    def __init__(self, code=200, content=JPEG, fail=False):
        self.code, self.content, self.fail, self.asked = code, content, fail, []

    def __call__(self, url, headers):
        if self.fail:
            raise httpx.ConnectError("no route")
        self.asked.append((url, headers))
        return httpx.Response(self.code, content=self.content)


def home_reader(home):
    from aerys_v2.tools.show_card import home_file_reader
    return home_file_reader(home_url="http://home:8090/", home_token="t" * 30, get=home)


def test_a_home_picture_goes_to_his_desktop_as_its_bytes_and_never_as_a_path():
    import base64
    desk, home = Desk(), Home()
    out = card(desk, home_file=home_reader(home)).invoke(
        {"title": "Wordle, done", "size": "large",
         "items": [{"t": "picture", "file": "/home/hands/work/.tmp/browse/end.jpg", "caption": "solved in 4"}]})
    assert out == f'{SHOWN} (1 card): "Wordle, done".'
    url, headers = home.asked[0]
    assert url == "http://home:8090/files/.tmp/browse/end.jpg" and headers["Authorization"] == "Bearer " + "t" * 30
    piece = desk.posts[0][1]["card"]["items"][0]
    assert piece == {"t": "picture", "data": base64.b64encode(JPEG).decode(), "caption": "solved in 4"}


def test_a_home_picture_that_cant_come_is_not_done_and_nothing_goes_up():
    cases = [(Home(code=404), "no file at"), (Home(code=413), "too big"), (Home(content=b"<html>"), "isn't a picture"),
             (Home(fail=True), "couldn't reach my home machine"), (Home(code=401), "refused"),
             (Home(content=JPEG + b"\0" * (6 * 1024 * 1024)), "too big")]
    for home, why in cases:
        desk = Desk()
        out = card(desk, home_file=home_reader(home)).invoke(
            {"title": "Done", "items": [{"t": "picture", "file": "end.jpg"}]})
        assert out.startswith("Not done: ") and why in out and "nothing went up" in out, out
        assert desk.posts == []


def test_a_home_picture_path_out_of_her_workspace_is_refused_before_asking():
    desk, home = Desk(), Home()
    out = card(desk, home_file=home_reader(home)).invoke({"title": "x", "items": [{"t": "picture", "file": "../../etc/passwd"}]})
    assert out.startswith("Not done: ") and "leaves your home workspace" in out
    assert home.asked == [] and desk.posts == []


def test_without_a_home_machine_a_home_picture_says_so():
    desk = Desk()
    out = card(desk).invoke({"title": "x", "items": [{"t": "picture", "file": "end.jpg"}]})
    assert out.startswith("Not done: ") and "home machine" in out and desk.posts == []


def test_the_wake_copy_carries_the_home_reader_too():
    s = SimpleNamespace(panel_mirror_url=URL, ha_token=None, presence_settled_entity="", home_url="", home_api_token=None)
    from aerys_v2.tools.show_card import home_file_reader_for
    assert home_file_reader_for(s) is None
    from pydantic import SecretStr
    s2 = SimpleNamespace(home_url="http://home:8090", home_api_token=SecretStr("t" * 30))
    assert callable(home_file_reader_for(s2))


def test_page_size_and_finished_browser_tasks_are_taught():
    d = card(Desk()).description
    assert '"page"' in d and "used the browser finishes" in " ".join(d.split())
    desk = Desk()
    card(desk).invoke({"title": "A listing", "size": "page", "items": [{"t": "web", "url": "https://example.org/listing"}]})
    assert desk.posts[0][1]["card"]["size"] == "page"


def test_the_judge_reads_a_home_picture_by_caption_or_as_from_her_home_machine():
    from aerys_v2.honesty_judge import WORDS
    assert "[picture: solved in 4]" in WORDS["show_card"]({"title": "W", "items": [{"t": "picture", "file": "a.jpg", "caption": "solved in 4"}]})
    assert "[picture: from her home machine]" in WORDS["show_card"]({"title": "W", "items": [{"t": "picture", "file": "a.jpg"}]})


def test_a_file_wins_over_a_url_given_with_it():
    desk, home = Desk(), Home()
    out = card(desk, home_file=home_reader(home)).invoke(
        {"title": "x", "items": [{"t": "picture", "file": "end.jpg", "url": "https://example.org/a.png"}]})
    assert out.startswith(SHOWN) and len(home.asked) == 1
    piece = desk.posts[0][1]["card"]["items"][0]
    assert "url" not in piece and piece["data"]


def test_the_rebuilt_wake_copy_fetches_from_home_and_still_keeps_to_the_office(monkeypatch):
    import aerys_v2.tools.show_card as sc
    home = Home()
    monkeypatch.setattr(sc, "home_file_reader_for", lambda s: home_reader(home))
    where = {"room": None}
    monkeypatch.setattr(sc, "office_reader_for", lambda s: (lambda: where["room"]))
    posts = []
    monkeypatch.setattr(sc.httpx, "post", lambda url, json, timeout: posts.append((url, json, timeout)) or httpx.Response(200, json={"shown": True}))
    s = SimpleNamespace(panel_mirror_url=URL)
    tool = [t for t in wake_copy([build_show_card_tool(mirror_url=URL)], s) if t.name == "show_card"][0]
    out = tool.invoke({"title": "Done", "items": [{"t": "picture", "file": "end.jpg"}]})
    assert out.startswith(SHOWN) and len(home.asked) == 1 and posts[0][2] == 20.0
    where["room"] = "he isn't in the office"
    out = tool.invoke({"title": "Done", "items": [{"t": "picture", "file": "end.jpg"}]})
    assert out.startswith("Not done: he isn't in the office") and len(posts) == 1


def test_she_leans_toward_showing_but_is_never_made_to():
    # Chris 12/03 09:03: "its not a requirement, i would just err on the side of more. basically the 'i wanna show
    # you' kinda energy."
    from aerys_v2.brief import BRIEF_PROMPT, EVENING_PROMPT
    for p in (BRIEF_PROMPT, EVENING_PROMPT):
        flat = " ".join(p.split())
        assert "Lean toward showing him" in flat and "never required" in flat and "what you say stays the same" in flat
    d = " ".join(card(Desk()).description.split())
    assert "rather see more than less" in d and "never a duty" in d
