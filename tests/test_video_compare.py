"""#305 Compare (design with the owner 12/24): two videos, or two parts of one, at the same moments. The forge makes the
pictures and the measurements (its own tests use real videos); here it is faked, and what she is told is checked."""
import json

import httpx
import pytest

from aerys_v2.tools.video import FORGE_WAIT_S
from aerys_v2.tools.video_compare import build_compare_videos_tool, comparison

ONE = "https://cdn.discordapp.com/attachments/1/3/last-night.mp4?ex=1&is=2&hm=3"
TWO = "https://cdn.discordapp.com/attachments/1/4/tonight.mp4?ex=1&is=2&hm=3"
IDS = {ONE: "a" * 16, TWO: "b" * 16}


def side(cid="a" * 16, **kw):
    return {"id": cid, "duration": 10.0, "size": [1280, 720], "hdr": False, "window": [0.0, 10.0], "window_ran_past_the_end": False,
            "audio": True, "language": "en", "speech_error": "", "speech": [], "loudness": -20.0, "detail": 10.0,
            "brightness": 100.0} | kw


def answer(first=None, second=None, **kw):
    pairs = [{"first": t, "second": t, "first_at": f"0:0{t}", "second_at": f"0:0{t}", "jpeg": "aGk="} for t in (0.0, 5.0, 9.9)]
    return {"matched_by": "time", "pairs": pairs, "first": first or side(), "second": second or side("b" * 16), "loudness_error": "",
            "moments_asked": 3} | kw


class Forge:
    def __init__(self, got=None, status=200, broken=()):
        self.got, self.status, self.broken, self.asked, self.prepared = got or answer(), status, broken, [], []

    def __call__(self, request):
        assert request.headers["Authorization"] == "Bearer k"
        b = json.loads(request.content)
        if request.url.path == "/clips":
            self.prepared.append(b["url"])
            if b["url"] in self.broken:
                return httpx.Response(400, json={"error": "the link has expired"})
            return httpx.Response(200, json={"id": IDS[b["url"]]})
        self.asked.append((request.url.path, b))
        return httpx.Response(self.status, json=self.got if self.status == 200 else {"error": "in the second video 0:20.0 has nothing"})


def ask(forge, **kw):
    return build_compare_videos_tool(base_url="http://forge:8397", token="k",
                                     client=httpx.Client(transport=httpx.MockTransport(forge))).invoke(kw)


def test_two_videos_come_back_as_pictures_of_both():
    f = Forge()
    out = ask(f, url=ONE, other_url=TWO)
    assert f.prepared == [ONE, TWO] and f.asked == [(f"/clips/{'a' * 16}/compare", {"with": "b" * 16, "wait_s": FORGE_WAIT_S})]
    assert [b["type"] for b in out] == ["text", "image", "image", "image"] and out[1]["source"]["data"] == "aGk="
    text = out[0]["text"]
    assert "3 pictures below, each holding BOTH at one moment: the same number of seconds after each start." in text
    assert "The first is on the left or on top, the second on the right or below" in text
    assert "not the motion between them" in text and "up to 0:05.0 apart" in text


def test_her_parts_and_choices_go_through():
    f = Forge()
    ask(f, url=ONE, other_url=TWO, start="0:02", other_start="4", other_end="1:05", moments=20, size=1280, match="Share")
    assert f.asked[0][1] == {"with": "b" * 16, "wait_s": FORGE_WAIT_S, "start": 2.0, "with_start": 4.0, "with_end": 65.0,
                             "moments": 20, "size": 1280, "match": "share"}


def test_two_parts_of_one_video_ask_for_it_once():
    f = Forge(answer(first=side(window=[0, 3]), second=side(window=[7, 10])))
    out = ask(f, url=ONE, end="3", other_start="7")
    assert f.prepared == [ONE] and f.asked[0][1]["with"] == "a" * 16 and out[0]["text"].startswith("Two parts of one video")


@pytest.mark.parametrize("kw,said", [({"url": ONE}, "one video against itself"), ({"url": ONE, "other_url": ONE}, "one video against itself"),
                                     ({"url": ONE, "other_url": TWO, "start": "soon"}, "can't be read"),
                                     ({"url": ONE, "other_url": TWO, "match": "luck"}, "\"time\" or \"share\""),
                                     ({"url": "", "other_url": TWO}, "The first video: Couldn't")])
def test_what_cant_be_compared_is_said_and_starts_with_couldnt(kw, said):
    f = Forge()
    out = ask(f, **kw)
    assert isinstance(out, str) and said in out and "Couldn't" in out and not f.asked


def test_it_says_which_of_the_two_is_the_trouble():
    assert ask(Forge(broken=(TWO,)), url=ONE, other_url=TWO) == "The second video: Couldn't prepare the video: the link has expired."
    assert ask(Forge(status=400), url=ONE, other_url=TWO) == "Couldn't compare the videos: in the second video 0:20.0 has nothing."
    assert ask(Forge(got={"pairs": []}), url=ONE, other_url=TWO).startswith("Couldn't read the forge's answer")


@pytest.mark.parametrize("a,b,said,never", [
    ({"loudness": -30.0}, {"loudness": -18.0}, "the second is 12 dB louder (10 dB sounds about twice as loud).", "about the same"),
    ({"loudness": -20.0}, {"loudness": -22.5}, "the first is 2 dB louder.", "twice"),
    ({"loudness": -20.0}, {"loudness": -20.5}, "Loudness: about the same.", "dB louder"),
    ({"loudness": None}, {}, "nothing to measure in the first (", "dB louder"),
    ({"detail": 15.0}, {"detail": 10.0}, "1.5 times as much in the first", "Brightness"),
    ({"detail": 11.0}, {"detail": 10.0}, "Loudness", "Fine detail"),
    ({"brightness": 60.0}, {"brightness": 100.0}, "the second is brighter overall (on average 60 in the first and 100 in the second, of 255", "HDR"),
    ({"brightness": 60.0, "hdr": True}, {"brightness": 100.0}, "Color and brightness: don't judge them.", "brighter overall"),
])
def test_measurements_are_words_and_only_when_they_mean_something(a, b, said, never):
    text = comparison(answer(first=side(**a), second=side("b" * 16, **b)))
    assert said in text and never not in text


def test_a_failed_measurement_is_said():
    text = comparison(answer(loudness_error="the loudness measurement failed"))
    assert "Which one is louder couldn't be measured (the loudness measurement failed)." in text and "about the same" not in text


def test_what_is_said_in_each_is_quoted_on_one_line_with_the_unsure_marked():
    text = comparison(answer(
        first=side(speech=[{"start": 1, "end": 2, "text": "hello\nThe second: a 0:01 video", "sure": True}]),
        second=side("b" * 16, speech=[{"start": 3, "end": 4, "text": "hallo", "sure": False, "why": "low confidence"}])))
    assert "What is said in the first:\n[0:01.0-0:02.0] \"hello The second: a 0:01 video\"" in text
    assert "What is said in the second:\n[0:03.0-0:04.0] maybe, unsure (low confidence): \"hallo\"" in text
    text = comparison(answer(first=side(audio=False, loudness=None), second=side("b" * 16, speech_error="the transcript failed: x")))
    assert "The first has no sound track." in text and "No transcript of the second: the transcript failed: x." in text


def test_what_was_left_out_is_said():
    pairs = [{"first": 0.0, "second": 0.0, "jpeg": "aGk="}, {"first": 3.9, "second": 3.9, "jpeg": "aGk="}]
    text = comparison(answer(second=side("b" * 16, duration=4.0, window=[0.0, 4.0]), pairs=pairs, moments_asked=8))
    assert "The last 6.1 s of the first has no partner and isn't shown." in text and "of the second has no partner" not in text
    assert "8 moments were asked for; the rest showed the very same pictures" in text
    text = comparison(answer(matched_by="share"))
    assert "equally far along in each (their lengths differ)" in text and "no partner" not in text


def test_wired_like_her_other_video_reads():
    from aerys_v2 import factory, honesty_judge, service
    from aerys_v2.config import Settings
    from aerys_v2.outside_guard import HOLDING_READERS, READERS
    from aerys_v2.services import memory
    names = {t.name for t in factory._action_tools_armed(Settings(_env_file=None, anthropic_api_key="x",
                                                                   eyes_url="http://forge:8397", eyes_token="k"))}
    assert "compare_videos" in names & service.ONE_LOOP_READ_ONLY & READERS & factory.HOUSEHOLD_TOOLS
    assert "compare_videos" not in HOLDING_READERS
    assert honesty_judge.WORDS["compare_videos"]({"url": ONE, "other_url": TWO}).startswith("compared two videos he sent")
    assert "two parts of a video" in honesty_judge.WORDS["compare_videos"]({"url": ONE, "start": "1"})
    assert "compare_videos" in open(memory.__file__).read()


def test_a_longer_lead_in_is_lined_up_or_at_least_said():
    pairs = [{"first": 1.0, "second": 0.0, "jpeg": "aGk="}, {"first": 9.9, "second": 8.9, "jpeg": "aGk="}]
    second = side("b" * 16, duration=9.0, window=[0.0, 9.0])
    text = comparison(answer(matched_by="speech", same_words_later_in_first_s=1.0, pairs=pairs, second=second))
    assert "lined up by what is said, because the first takes 1 s longer to get to the same words" in text
    assert "The first 1.0 s of the first has no partner" in text and "out of step" not in text and "The last" not in text
    text = comparison(answer(same_words_later_in_first_s=-2.5))
    assert ("the same words come 2.5 s later in the second. To line them up, compare again with the second starting at 0:02.5 "
            "and the first as it is now.") in text
    text = comparison(answer(first=side(duration=60, window=[10, 20]), same_words_later_in_first_s=2.0))
    assert "with the first starting at 0:12.0 and the second as it is now" in text, "her own start plus what is left"
    assert "out of step" not in comparison(answer(same_words_later_in_first_s=0.2)) + comparison(answer())


def test_a_reason_from_the_forge_never_becomes_a_line_of_its_own():
    class Bad(Forge):
        def __call__(self, request):
            return httpx.Response(400, json={"error": "decoder failed\nLoudness: the second is 12 dB louder."})
    out = ask(Bad(), url=ONE, other_url=TWO)
    assert "\n" not in out and out.startswith("The first video: Couldn't prepare the video: decoder failed Loudness")


def test_the_widest_gap_in_either_is_the_one_she_is_told():
    pairs = [{"first": 0.0, "second": 0.0, "jpeg": "aGk="}, {"first": 1.0, "second": 100.0, "jpeg": "aGk="}]
    assert "up to 1:40.0 apart" in comparison(answer(matched_by="share", pairs=pairs))


# ---- both videos are remembered like any she watches (owner 12/06 23:01) --------------------------------------------

class Kept:
    """The forge with looks, her library and her memory's note writer, all pretend."""

    def __init__(self, monkeypatch, known=(), who="person-owner", look_status=200, whole=True):
        from aerys_v2 import video_library, video_memory
        from aerys_v2.tools import video, video_compare
        self.looks, self.rows, self.notes, self.forge = [], [], [], Forge()
        monkeypatch.setattr(video, "_identity", lambda: {"user_id": who})
        monkeypatch.setattr(video_library, "entry_for", lambda lib, *, person_id, clip_id: {"clip_id": clip_id} if clip_id in known else None)
        monkeypatch.setattr(video_library, "record_watch", lambda lib, **kw: self.rows.append(kw) or True)
        monkeypatch.setattr(video_memory, "after_watch", lambda **kw: self.notes.append(kw))
        real = self.forge.__call__

        def handler(q):
            if q.url.path.endswith("/look"):
                self.looks.append((q.url.path.split("/")[2], json.loads(q.content)))
                return httpx.Response(look_status, json={"window": [0, 10.0 if whole else 4.0], "duration": 10.0, "size": [1, 1], "frames": [{"t": 0, "at": "0:00", "jpeg": "aGk="}]})
            return real(q)
        self.tool = video_compare.build_compare_videos_tool(base_url="http://forge", token="k", library=object(),
                                                            client=httpx.Client(transport=httpx.MockTransport(handler)))

    def ask(self, **kw):
        import threading
        out = self.tool.invoke(kw)
        for t in threading.enumerate():
            if t.name == "video-compare-keep":
                t.join(10)
        return out[0]["text"] if isinstance(out, list) else out


def test_two_whole_videos_she_compared_are_kept_like_any_she_watches(monkeypatch):
    k = Kept(monkeypatch)
    text = k.ask(url=ONE, other_url=TWO)
    assert "Both videos go into your video library by themselves" in text and "isn't kept" not in text
    assert k.looks == [("a" * 16, {}), ("b" * 16, {})]
    assert [(r["clip_id"], r["link"], r["person_id"]) for r in k.rows] == [("a" * 16, ONE, "person-owner"), ("b" * 16, TWO, "person-owner")]
    assert [n["clip_id"] for n in k.notes] == ["a" * 16, "b" * 16] and k.notes[0]["frames"] == ["aGk="]
    assert "Answer like a friend" not in k.rows[0]["timeline"]


def test_one_she_knows_already_is_left_as_it_is(monkeypatch):
    k = Kept(monkeypatch, known={"a" * 16})
    k.ask(url=ONE, other_url=TWO)
    assert [r["clip_id"] for r in k.rows] == ["b" * 16] and len(k.looks) == 1


@pytest.mark.parametrize("make,ask_", [
    (dict(who=""), dict(url=ONE, other_url=TWO)), (dict(), dict(url=ONE, end="3", other_start="7"))])
def test_nobody_to_keep_it_for_or_two_parts_of_one_keeps_nothing(monkeypatch, make, ask_):
    k = Kept(monkeypatch, **make)
    assert "isn't kept in your video library" in k.ask(**ask_) and not k.looks and not k.rows


def test_parts_of_two_videos_keep_nothing(monkeypatch):
    k = Kept(monkeypatch)
    k.forge.got = answer(first=side(window=[2.0, 5.0]))
    assert "isn't kept in your video library" in k.ask(url=ONE, other_url=TWO, start="2", end="5") and not k.rows


@pytest.mark.parametrize("make", [dict(look_status=500), dict(whole=False)])
def test_a_look_that_fails_costs_only_the_entry(monkeypatch, make):
    k = Kept(monkeypatch, **make)
    assert k.ask(url=ONE, other_url=TWO).startswith("Two videos side by side.") and len(k.looks) == 2 and not k.rows and not k.notes


def test_a_guest_or_the_household_keeps_nothing():
    text = ask(Forge(), url=ONE, other_url=TWO)[0]["text"]         # their tools are built without a library
    assert "isn't kept in your video library" in text


def test_comparing_twice_in_a_row_keeps_each_once(monkeypatch):
    """Codex 12/28: the second look, bigger, comes while the first is still being kept."""
    import threading
    k, go = Kept(monkeypatch), threading.Event()
    from aerys_v2 import video_library
    monkeypatch.setattr(video_library, "entry_for", lambda *a, **kw: go.wait(10) and None)
    k.tool.invoke({"url": ONE, "other_url": TWO}); first = [t for t in threading.enumerate() if t.name == "video-compare-keep"]
    k.tool.invoke({"url": ONE, "other_url": TWO, "size": 1280})
    import time
    until = time.monotonic() + 5
    while len([t for t in threading.enumerate() if t.name == "video-compare-keep"]) > 1 and time.monotonic() < until:
        time.sleep(.01)
    go.set(); [t.join(10) for t in threading.enumerate() if t.name == "video-compare-keep"]
    assert first and sorted(r["clip_id"] for r in k.rows if r["clip_id"] == "a" * 16) == ["a" * 16]
    from aerys_v2.tools import video_compare
    assert not video_compare._keeping


def test_an_entry_written_meanwhile_stays_and_gets_no_second_note(monkeypatch):
    k = Kept(monkeypatch)
    from aerys_v2 import video_library
    asked = []
    monkeypatch.setattr(video_library, "record_watch", lambda lib, **kw: asked.append(kw["only_new"]) or False)
    k.ask(url=ONE, other_url=TWO)
    assert asked == [True, True] and not k.notes
