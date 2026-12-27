"""She looks around by herself (#356; looks_around.py)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from aerys_v2 import looks_around as la
from aerys_v2.followups import DATA_ONLY

NOW = datetime(2026, 12, 26, 19, 30, tzinfo=timezone.utc)          # 2:30 PM at home


def min_ago(n):
    return (NOW - timedelta(minutes=n)).isoformat()


def house(**over):
    rows = {"office": ["room", "office", "on", min_ago(30), "Office"], "kitchen": ["room", "kitchen", "off", min_ago(90), "Kitchen"],
            "phone": ["phone", "his phone", "Office", min_ago(40), "Room"], "home": ["home", "Chris", "home", min_ago(300), "Home"],
            "temp": ["house", "office temperature", "72.4", min_ago(1), "T"], "door": ["house", "front door open", "off", min_ago(200), "Front Door"]}
    rows.update(over)
    return [r for r in rows.values() if r]


class Store:
    def __init__(self):
        self.rows = {}

    def get_state(self, key):
        return self.rows.get(key)

    def set_state(self, key, value, now):
        self.rows[key] = value


class Life:
    """Her glances with everything around them played."""

    def __init__(self, *, words="QUIET", live=False, rows=None):
        self.now, self.rows, self.words, self.seeds, self.wrote, self.sent = NOW, rows or house(), words, [], [], []
        self.store, self.said = Store(), []
        self.desk = SimpleNamespace(reach_out=lambda e: (self.sent.append(e), "sent")[1])
        self.live, self.muted, self.broken = live, (), False
        self.make()

    def write(self, glance):
        if self.broken:
            raise OSError("the database is away")
        self.wrote.append(glance)
        return len(self.wrote)

    def make(self):
        self.eyes = la.LooksAround(read=lambda: la.parse(self.rows), say=self.say, carry=lambda now: "WHAT SHE KNOWS", told=lambda now: self.said,
                                   write=self.write, store=self.store, desk=self.desk, live=self.live, muted=lambda topic: topic in self.muted,
                                   clock=lambda: self.now, ticking=lambda: (self.now - NOW).total_seconds())

    def say(self, seed):
        self.seeds.append(seed)
        return self.words

    def later(self, minutes, **over):
        self.now = NOW + timedelta(minutes=minutes)
        self.rows = house(**over)
        return self.eyes.tick()


def test_the_first_glance_shows_her_the_house_with_how_long_and_quiet_is_written_and_goes_nowhere():
    life = Life()
    assert life.eyes.tick() == "quiet"
    seed = life.seeds[0]
    assert seed.startswith("WHAT SHE KNOWS") and "Saturday, 2:30 PM" in seed
    assert "- office: somebody seen, for 30 min" in seed and "- kitchen: nobody seen, for about 2 hours" in seed
    assert "- his phone: in the office, for 40 min" in seed and "- office temperature: 72.4, for 1 min" in seed and "- front door open: no, for about 3 hours" in seed
    assert "last glance" not in seed and "doesn't fit" not in seed
    assert life.wrote[0].words == "" and life.wrote[0].outcome == "quiet" and life.sent == []


def test_she_only_looks_up_again_when_the_steady_picture_changed_and_never_faster_than_her_pace():
    life = Life()
    life.eyes.tick()
    assert life.later(20, kitchen=["room", "kitchen", "on", min_ago(-5), "K"]) == "not yet"
    assert life.later(50) == "nothing new"                                     # a creeping temperature is no news either
    assert life.later(50, temp=["house", "office temperature", "74.9", min_ago(-49), "T"]) == "nothing new"
    assert life.later(55, kitchen=["room", "kitchen", "on", min_ago(-50), "K"]) == "nothing new"      # five minutes: a walk to the fridge
    assert life.later(61, kitchen=["room", "kitchen", "on", min_ago(-50), "K"]) == "quiet"
    assert len(life.seeds) == 2 and "The house at your last glance (Saturday, 2:30 PM):\n" in life.seeds[1]
    assert "- kitchen: nobody seen, for about 2 hours" in life.seeds[1] and "- kitchen: somebody seen, for 11 min" in life.seeds[1]


def test_a_restart_does_not_make_her_look_again():
    life = Life()
    life.eyes.tick()
    life.make()
    assert life.later(50) == "nothing new" and len(life.seeds) == 1


def test_nobody_is_asked_while_he_is_away_or_the_house_is_dark():
    life = Life(rows=house(home=["home", "Chris", "not_home", min_ago(60), "H"]))
    assert life.eyes.tick() == "away"
    life.rows = house(home=None)
    assert life.eyes.tick() == "away"                                          # not known is not home
    life.rows = []
    assert life.eyes.tick() == "dark" and life.seeds == []


def phone_here(seen_elsewhere="on", quiet=25, phone=40, elsewhere=20):
    return house(office=["room", "office", "off", min_ago(quiet), "O"], kitchen=["room", "kitchen", seen_elsewhere, min_ago(elsewhere), "K"],
                 phone=["phone", "his phone", "Office", min_ago(phone), "R"])


def test_a_phone_in_one_room_and_somebody_in_another_is_said_as_what_is_seen():
    life = Life(rows=phone_here())
    life.eyes.tick()
    assert ("What doesn't fit:\n- His phone is in the office, nobody has been seen there for 25 min, and somebody is in the kitchen."
            in life.seeds[0])


def test_something_that_begins_not_to_fit_is_looked_at_then_and_only_once():
    life = Life()
    life.eyes.tick()
    odd = dict(office=["room", "office", "off", min_ago(-3), "O"], kitchen=["room", "kitchen", "on", min_ago(-3), "K"])
    assert life.later(9, **odd) == "not yet"                          # not steady yet
    assert life.later(14, **odd) == "quiet" and "doesn't fit" in life.seeds[-1]       # long before her next turn
    assert [life.later(m, **odd) for m in (15, 20, 40, 58)] == ["not yet"] * 4        # it goes on: she has seen it
    life.make()
    assert life.later(41, **odd) == "not yet" and len(life.seeds) == 2                # a restart is not a new one either


@pytest.mark.parametrize("rows", [phone_here(seen_elsewhere="off"), phone_here(quiet=5), phone_here(phone=5), phone_here(elsewhere=5)])
def test_it_is_not_called_odd_when_nobody_is_seen_anywhere_or_it_has_only_just_become_so(rows):
    # nobody anywhere is mostly somebody asleep under a sensor that loses still people (a week of his record)
    assert la.odd(NOW, la.parse(rows)) == []


def test_in_shadow_her_words_are_only_written_down():
    life = Life(words="Your phone's keeping the office company.")
    assert life.eyes.tick() == "shadow"
    assert life.wrote[0].words == "Your phone's keeping the office company." and life.sent == []


def test_live_her_words_go_to_the_desk_as_hers_unasked_and_as_text_only():
    life = Life(words="Your phone's keeping the office company.", live=True)
    assert life.eyes.tick() == "sent"
    (e,) = life.sent
    assert (e.source, e.topic, e.owed, e.urgency, e.headline) == ("glance", "around", False, "routine", life.words)
    assert e.dedupe_key == "glance:1" and e.expires_at is None
    assert e.text_only is True                      # his memories are in front of her: never said into a room (Codex, 12/26)


@pytest.mark.parametrize("words", ["QUIET", "quiet.", "*QUIET*", "QUIET - nothing much", "", "  "])
def test_quiet_is_quiet_however_she_writes_it(words):
    life = Life(words=words, live=True)
    assert life.eyes.tick() == "quiet" and life.sent == []


def test_quietly_is_a_word_of_hers_not_an_answer():
    life = Life(words="Quietly impressive, three hours at that desk.", live=True)
    assert life.eyes.tick() == "sent"


def test_without_her_plan_the_moment_is_not_used_up_and_she_is_not_asked_more_often():
    life = Life(words=None)
    assert life.eyes.tick() == "no plan" and life.wrote == [] and life.store.rows == {}
    assert {life.later(m) for m in range(1, 45)} == {"not yet"} and len(life.seeds) == 1
    life.words = "QUIET"
    assert life.later(46) == "quiet"


def test_a_record_that_could_not_be_written_is_asked_again_at_her_pace_and_nothing_is_marked_seen():
    life = Life(words="Hm.", live=True)
    life.broken = True
    with pytest.raises(OSError):
        life.eyes.tick()
    assert life.store.rows == {} and life.sent == []
    life.broken = False
    assert life.later(1) == "not yet" and life.later(46) == "sent" and len(life.seeds) == 2


def test_words_the_desk_could_not_take_are_handed_over_a_minute_later():
    life = Life(words="Hm.", live=True)
    real = life.desk.reach_out
    life.desk.reach_out = lambda e: (_ for _ in ()).throw(OSError("away"))
    assert life.eyes.tick() == "owed" and life.later(1) == "owed"
    life.desk.reach_out = real
    assert life.later(2) == "sent" and [e.headline for e in life.sent] == ["Hm."] and len(life.seeds) == 1
    assert life.later(3) == "not yet"


def test_when_he_muted_it_she_is_not_even_asked():
    life = Life()
    life.muted = ("around",)
    assert life.eyes.tick() == "muted" and life.seeds == []
    life.muted = ()
    assert life.later(1) == "quiet"


def test_he_can_mute_it_in_his_own_words_only_when_it_is_live():
    from aerys_v2.reach import MemoryReachStore, muted_topics, topic_muted
    from aerys_v2.tools.reach_prefs import build_reach_prefs_tool

    store = MemoryReachStore()
    off, on = build_reach_prefs_tool(store), build_reach_prefs_tool(store, around=True)
    assert "around (what you say" not in off.description and on.description.count("around (what you say") == 1
    assert "NOT DONE" in off.invoke({"action": "mute", "topic": "around"})
    muted = lambda: topic_muted("around", muted_topics(store.prefs(5), datetime.now(timezone.utc)))
    assert "won't bring up around" in on.invoke({"action": "mute", "topic": "around", "his_words": "stop commenting"}) and muted()
    on.invoke({"action": "unmute", "topic": "around"})
    assert not muted()


def test_a_clock_that_jumps_neither_stalls_her_nor_makes_her_asked_more():
    life = Life()
    life.eyes.tick()
    other = house(kitchen=["room", "kitchen", "on", (NOW - timedelta(days=2)).isoformat(), "K"])
    life.rows, life.now = other, NOW - timedelta(days=1)                       # the clock was set back
    life.eyes.ticking = lambda: 46 * 60
    assert life.eyes.tick() == "quiet"
    life.rows, life.now = house(kitchen=["room", "kitchen", "off", min_ago(60), "K"]), NOW + timedelta(days=3)     # and forward
    assert life.eyes.tick() == "not yet"


def test_what_she_already_said_today_is_in_front_of_her():
    life = Life()
    life.said = [("sent", "Rain in ten\nminutes."), ("shadow", "Still up?"), ("queued", "Package tomorrow.")]
    life.eyes.tick()
    seed = life.seeds[0]
    sent, queued, shadow = (seed.index(x) for x in ("already said to him unasked today", "still on its way to him", "he hasn't heard it"))
    assert sent < seed.index("- Rain in ten minutes.") < queued < seed.index("- Package tomorrow.") < shadow < seed.index("- Still up?")


def test_what_has_only_just_changed_says_what_it_was():
    life = Life()
    life.eyes.tick()
    life.later(50, office=["room", "office", "off", min_ago(-49), "O"], kitchen=["room", "kitchen", "on", min_ago(-30), "K"])
    assert "- office: nobody seen, for 1 min (just changed; somebody seen before that)" in life.seeds[1]
    assert "- kitchen: somebody seen, for 20 min\n" in life.seeds[1]


def test_a_broken_sensor_is_absent_and_a_malformed_row_is_said(caplog):
    rows = house(door=["house", "front door open", "on", min_ago(5), "Front Door"], temp=["house", "x"], bad="nonsense")
    seen = la.parse(rows + [["house", "naive", "on", "2026-12-26T10:00:00", "N"], ["house", "dark", "unavailable", min_ago(1), "D"]], ("front door",))
    assert {r.what for r in seen} == {"office", "kitchen", "his phone", "Chris"} and "3 of the house's readings" in caplog.text
    assert la.parse([["house", "unknown to it", "unknown", "", ""]]) == []
    with pytest.raises(ValueError):
        la.parse(None)


def test_the_template_asks_once_and_a_name_cannot_break_out_of_it():
    text = la.template_for({'off"ice': "binary_sensor.a"}, "sensor.p", "sensor.h", {"door": "binary_sensor.d"})
    assert text.count("to_json") == 1 and 'states("binary_sensor.a")' in text and '"off\\"ice"' in text and '["phone", "his phone"' in text


def test_only_his_plan_answers_for_her_with_nothing_behind_it(monkeypatch, tmp_path):
    """The real wiring: the model it builds, not a stand-in for it."""
    from aerys_v2 import factory, oauth_model

    made, asked = [], []
    real = oauth_model.ClaudeOAuthChatModel

    class Seen(real):
        def __init__(self, **kw):
            super().__init__(**kw)
            made.append(self)

        def invoke(self, messages, *a, **kw):
            asked.append(messages)
            raise oauth_model.PlanRefused("limit", kind="limit")
    monkeypatch.setattr(oauth_model, "ClaudeOAuthChatModel", Seen)
    for paid in ("build_model", "build_metered_model", "local_model_for", "_maybe_failover"):
        monkeypatch.setattr(factory, paid, lambda *a, **k: pytest.fail("not on the plan"), raising=False)
    soul = tmp_path / "soul.md"
    soul.write_text("You are her.")
    say = la.words_for(SimpleNamespace(model="m", oauth_turn_timeout_s=60, soul_file_path=soul, plan_key_monthly_usd=50, anthropic_api_key="k"))
    assert say("seed") is None and made[0].plan_key is None
    assert asked[0][0].content == "You are her." + la.GLANCE_PROMPT and asked[0][1].content == DATA_ONLY + "seed"


def test_it_is_off_unless_he_switched_it_on_and_never_without_his_plan(caplog):
    whole = dict(ha_token=object(), database_url="postgresql://x", owner_person_id="o", model_backend="oauth")
    assert la.looks_around_for(SimpleNamespace(looks_around="shadow", **{**whole, "model_backend": "api"}), None) is None
    assert la.looks_around_for(SimpleNamespace(looks_around="", **whole), None) is None
    assert la.looks_around_for(SimpleNamespace(looks_around="loud", **whole), None) is None and "not armed" in caplog.text
    assert la.looks_around_for(SimpleNamespace(looks_around="live", **whole), None) is None       # live without a desk: said, not guessed
    from aerys_v2.config import Settings
    assert Settings.model_fields["looks_around"].default == ""


def test_her_prompt_gives_her_no_line_to_copy():
    text = la.GLANCE_PROMPT
    assert "for example" not in text.lower() and "e.g." not in text and '"' not in text
    assert "WHO is in a room" in text and "never that he is or isn't somewhere as a fact" in text


def test_the_state_it_keeps_is_what_it_reads_back():
    life = Life()
    life.eyes.tick()
    kept = json.loads(life.store.rows[la.STATE])
    assert kept["is"]["room:office"] == "on" and "house:office temperature" not in kept["is"] and kept["at"] == NOW.isoformat()
    life.store.rows[la.STATE] = "broken"
    life.make()
    assert life.eyes.tick() == "quiet"


def test_a_clock_set_back_never_holds_her_longer_than_her_pace():
    """Codex 12/26: both clocks had to agree, so a clock set back by 20 minutes made her wait 65."""
    life = Life()
    life.eyes.tick()
    steady = {"t": 46 * 60}
    life.eyes.ticking = lambda: steady["t"]
    life.now = NOW + timedelta(minutes=26)               # 46 minutes went by, the clock was set back by 20
    since = (life.now - timedelta(minutes=15)).isoformat()
    life.rows = house(kitchen=["room", "kitchen", "on", since, "K"], office=["room", "office", "off", since, "O"])
    assert life.eyes.tick() == "quiet" and len(life.seeds) == 2
    steady["t"] = 50 * 60
    life.now = NOW + timedelta(minutes=120)              # and one set forward doesn't make her ask early
    since = (life.now - timedelta(minutes=15)).isoformat()
    life.rows = house(kitchen=["room", "kitchen", "off", since, "K"], office=["room", "office", "on", since, "O"])
    assert life.eyes.tick() == "not yet"


def test_a_time_without_its_zone_is_counted_as_unread(caplog):
    row = ["room", "office", "on", "2026-12-26T19:00:00", "binary_sensor.office"]
    assert la.parse([row]) == [] and "1 of the house's readings couldn't be read" in caplog.text
