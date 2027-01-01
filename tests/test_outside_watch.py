"""She speaks up about motion outside (owner 12/31). What these prove: a new motion is said once, in her words; paused, a visit
already told, the household's own comings and goings, an old motion and an empty picture say nothing; a failed look never invents
anything; no words of hers = silence; and it goes out aloud or not at all: never a text, a queue, or a "you missed" copy."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from aerys_v2 import outside_watch as ow
from aerys_v2.reach import Deliverer, MemoryReachStore, Prefs, ReachDesk, ReachEvent, Where, decide

NOW = datetime(2026, 12, 31, 23, 50, tzinfo=timezone.utc)      # 18:50 at home


class House:
    def __init__(self, look=None, words=lambda facts: "Someone's coming up the driveway."):
        self.now, self.states, self.said, self.facts, self.could = NOW, {"q": {"attributes": {}}}, [], [], True
        self.w = ow.OutsideWatch(motion="m", quiet="q", people=("person.a", "door"), could=lambda: self.could, state=self.states.get, clock=lambda: self.now, look=look,
                                 speak=lambda line, key, until: self.said.append((line, key, until)) or "sent", words=lambda f: self.facts.append(f) or words(f))

    def motion(self, ago=2.0):
        self.states["m"] = {"attributes": {"timestamp": (self.now - timedelta(seconds=ago)).timestamp()}}
        return self.w.tick()

    def later(self, **kw):
        self.now += timedelta(**kw)


def test_a_new_motion_is_said_once():
    h = House(look=lambda: "person\nsomeone with a box walking up the driveway")
    assert h.motion() == "sent" and h.w.tick() == ""
    assert h.facts == ["Outside there is: person. someone with a box walking up the driveway"] and len(h.said) == 1


def test_a_visit_is_one_event_and_a_later_one_is_new():
    h = House()
    h.motion(); h.later(minutes=4)
    assert h.motion() == "said a moment ago"
    h.later(minutes=7)
    assert h.motion() == "sent" and len(h.said) == 2 and h.said[0][1] != h.said[1][1]


def test_paused_and_our_own_coming_home():
    h = House(); h.states["q"] = {"attributes": {"timestamp": (NOW + timedelta(hours=1)).timestamp()}}
    assert h.motion() == "paused"
    h.states["q"] = {"attributes": {"timestamp": (NOW - timedelta(hours=1)).timestamp()}}
    h.states["person.a"] = {"last_changed": (NOW - timedelta(minutes=3)).isoformat()}
    h.later(seconds=30)
    assert h.motion() == "somebody of the household"
    h.later(minutes=11)
    assert h.motion() == "sent"


def test_a_door_that_opened_just_before_is_one_of_them_going_out():
    h = House(); h.states["door"] = {"last_changed": (NOW - timedelta(seconds=40)).isoformat()}
    assert h.motion() == "somebody of the household"


def test_a_pause_that_cannot_be_asked_counts_as_one():
    h = House(); h.states["q"] = None
    assert "couldn't ask" in h.motion() and h.said == []


def test_asked_again_just_before_it_is_said():
    h = House(words=lambda f: h.states.update({"person.a": {"last_changed": h.now.isoformat()}}) or "Someone's outside.")
    assert h.motion() == "somebody of the household" and h.said == []


def test_no_look_and_no_words_when_it_could_not_be_said():
    looked = []
    h = House(look=lambda: looked.append(1) or "person\nx"); h.could = False
    assert h.motion() == "not now" and looked == [] and h.facts == []


def test_it_stands_for_two_minutes_from_the_motion_itself():
    h = House(); h.motion(ago=30)
    assert h.said[0][2] == NOW - timedelta(seconds=30) + ow.STANDS_FOR


@pytest.mark.parametrize("line", ["Who is that outside?", "x" * 300])
def test_no_question_and_no_speech(line):
    assert House(words=lambda f: line).motion() == "no words"


def test_reading_the_look():
    assert ow.seen("Nothing - parked cars") == ("nothing", "parked cars") and ow.seen("Person: walking up") == ("person", "walking up")
    assert ow.seen("vehicle\na van with plate ABC 1234") == ("vehicle", "") and ow.seen('person\nholding a sign "say hello"') == ("person", "")
    assert ow.seen("") is None and ow.seen("maybe a person") is None


def test_old_motion_after_a_restart_is_no_news():
    assert House().motion(ago=3600) == "old"


@pytest.mark.parametrize("answer,came", [("nothing\nparked cars", "nothing to see"), ("Vehicle.\na car pulling in", "sent"), ("I think it may be Bob", "sent")])
def test_what_the_look_says(answer, came):
    h = House(look=lambda: answer)
    assert h.motion() == came
    if came == "sent":
        assert "Bob" not in h.facts[0]                   # an answer out of form is not passed on


def test_a_failed_look_leaves_only_motion():
    def broken():
        raise httpx.ConnectTimeout("x")
    h = House(look=broken)
    assert h.motion() == "sent" and "isn't known" in h.facts[0]


def test_without_her_words_there_is_silence():
    def none(_):
        raise RuntimeError("plan")
    h = House(words=none)
    assert h.motion() == "no words" and h.said == []
    assert House(words=lambda f: "  ").motion() == "no words"


def _d(event, **kw):
    base = dict(prefs=Prefs(budget=3), sent_today=0, duplicate=False, quiet=False, meeting_until=None, morning_hour=9)
    return decide(event, NOW, **{**base, **kw})


def test_aloud_or_not_at_all():
    e = ReachEvent(source="outside", topic="outside", headline="x", urgency="timely")
    assert (_d(e).action, _d(e).voice) == ("send", "ok") and _d(e, sent_today=9).action == "send"
    for kw in (dict(quiet=True), dict(quiet=True, awake=True), dict(meeting_until=NOW + timedelta(hours=1)), dict(meeting_until=NOW + timedelta(hours=1), hold="nap"), dict(company=True)):
        assert _d(e, **kw).action == "drop", kw
    assert _d(e, prefs=Prefs(budget=3, muted=["outside"])).action == "drop"


@pytest.mark.parametrize("where,speaks,spoken,status", [(Where("room", "dev", "office"), True, 1, "sent"), (Where("room", "dev", "office"), False, 1, "dropped"), (Where("discord"), True, 0, "dropped"), (Where("device", "phone", "app"), True, 0, "dropped")])
def test_the_desk_says_it_or_lets_it_go(where, speaks, spoken, status):
    texts, said = [], []

    def speak(words, device):
        said.append(words)
        if not speaks:
            raise RuntimeError("dead speaker")
    store = MemoryReachStore()
    d = Deliverer(locate=lambda: where, speak=speak, text=lambda *a: texts.append(a), busy=lambda dev: False)
    desk = ReachDesk(store, d, clock=lambda: NOW, replied_since=lambda t: False)
    desk.reach_out(ReachEvent(source="outside", topic="outside", headline="A car just pulled in.", urgency="timely", dedupe_key="o:1", expires_at=NOW + timedelta(minutes=2)))
    row = next(iter(store.rows.values()))
    assert row.status == status and len(said) == spoken and texts == []
    desk.clock = lambda: NOW + timedelta(minutes=6)
    desk.tick()
    assert texts == [] and store.sent_since(NOW - timedelta(hours=1)) == 0


def test_a_busy_speaker_or_a_restart_leaves_nothing_to_say_later():
    said, store = [], MemoryReachStore()
    d = Deliverer(locate=lambda: Where("room", "dev", "office"), speak=lambda w, dev: said.append(w), text=lambda *a: said.append(a), busy=lambda dev: True)
    desk = ReachDesk(store, d, clock=lambda: NOW, replied_since=lambda t: False)
    e = ReachEvent(source="outside", topic="outside", headline="A car just pulled in.", urgency="timely", dedupe_key="o:1", expires_at=NOW + timedelta(minutes=2))
    assert desk.could_say(e) and desk.reach_out(e) == "dropped"
    store.add(ReachEvent(source="outside", topic="outside", headline="left over", urgency="timely", dedupe_key="o:2"), NOW, status="queued", reason="", not_before=None)
    desk.tick()
    assert said == [] and {r.status for r in store.rows.values()} == {"dropped"}
    d.locate = lambda: Where("discord")
    assert not desk.could_say(e)


def test_the_picture_goes_to_the_eyes_and_nowhere_else():
    asked = []
    home = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"\xff\xd8\xff\xe0" + b"0" * 64)))
    eyes = httpx.Client(transport=httpx.MockTransport(lambda r: asked.append(r) or httpx.Response(200, json={"choices": [{"message": {"content": "person\nsomeone at the gate"}}]})))
    s = SimpleNamespace(outside_look=True, embeddings_api_key=SecretStr("k"), ha_token=SecretStr("t"), ha_base_url="http://h", embeddings_base_url="http://e")
    look = ow.look_for(s, ow.places_of("camera.a=driveway, camera.b = walkway,broken"), home=home, eyes=eyes)
    assert ow.seen(look()) == ("person", "someone at the gate")
    body = asked[0].content.decode()
    assert body.count("image_url") >= 2 and "driveway, walkway" in body and "Never say who it is" in body
    s.outside_look = False
    assert ow.look_for(s, {"camera.a": "x"}) is None


def test_off_without_the_setting():
    assert ow.start_outside_watch(SimpleNamespace(outside_motion_entity="", ha_token=SecretStr("t")), desk=object()) is None
