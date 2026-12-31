"""#305 Cut, step 1 (owner 12/24): she cuts a part out of a video and it lands in his Discord DM. The forge does the
cutting (its own tests make real videos); here it is faked, and Discord too, and what she is told is checked against
what really went."""
import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import SecretStr

from aerys_v2.tools import video as video_mod
from aerys_v2.tools.send_file import FileSends, SendInProgress, deliver_for
from aerys_v2.tools.video import FORGE_WAIT_S, build_send_video_clip_tool

OWNER = "person-owner"
VIDEO = "https://cdn.discordapp.com/attachments/1/3/clip.mp4?ex=1&is=2&hm=3"
CID = "0123456789abcdef"
MB = 1024 * 1024


class Forge:
    """A forge holding one 10 s video: a cut comes out at WHOLE bytes; over max_bytes, at the first of SMALLER that fits
    (none: too_big). STILL: the facts about a picture. REFUSE: its reason not to cut."""

    def __init__(self, whole=2 * MB, smaller=(), refuse=None, cut_short=False, still=None):
        self.whole, self.smaller, self.refuse, self.cut_short = whole, smaller, refuse, cut_short
        self.still = still or {}
        self.cuts, self.fetched, self.sizes = [], [], {}

    def __call__(self, request):
        assert request.headers["Authorization"] == "Bearer k"
        path = request.url.path
        if path == "/clips":
            return httpx.Response(200, json={"id": CID})
        if path.endswith("/cut"):
            b = json.loads(request.content)
            self.cuts.append(b)
            if self.refuse:
                return httpx.Response(400, json={"error": self.refuse})
            if "still" in b:
                self.sizes["still-1.jpg"] = 1000
                pair = {"beside_at": b["beside_still"], "beside_had_ended": False} if "beside" in b else {}
                return httpx.Response(200, json={"id": CID, "file": "still-1.jpg", "at": b["still"], "picture_had_ended": False,
                                                 "bytes": 1000, "duration": 10.0, **pair, **self.still})
            s, e, top = b.get("start", 0.0), b.get("end", 10.0), b["max_bytes"]
            facts = {"id": CID, "start": s, "end": min(e, 10.0), "duration": 10.0, "ran_outside_the_video": e > 10.0}
            size = next((n for n in (self.whole, *self.smaller) if n <= top), None)
            if size is None:
                return httpx.Response(200, json={**facts, "too_big": True})
            less = size != self.whole
            self.sizes[f"cut-{size}.mp4"] = size
            return httpx.Response(200, json={**facts, "file": f"cut-{size}.mp4", "length": facts["end"] - s, "bytes": size,
                                             "width": 640 if less else 1280, "height": 360 if less else 720, "smaller": less})
        self.fetched.append(path)
        return httpx.Response(200, content=b"v" * (self.sizes[path.rsplit("/", 1)[1]] - self.cut_short))


class Discord:
    """Answers each upload with the next of ANSWERS (a status, or an exception to raise); 200 once they run out."""

    def __init__(self, *answers, opening=()):
        self.answers, self.opening, self.uploads = list(answers), list(opening), []

    def __call__(self, url, **kw):
        if url.endswith("/users/@me/channels"):
            if self.opening:
                answer = self.opening.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return SimpleNamespace(status_code=answer, content=b"{}")
            return SimpleNamespace(status_code=200, content=b'{"id": "dm-1"}')
        (name, data, _), = kw["files"].values()
        self.uploads.append((name, len(data.read()), json.loads(kw["data"]["payload_json"])["content"]))
        answer = self.answers.pop(0) if self.answers else 200
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(status_code=answer, content=b"{}")


@pytest.fixture
def as_him(monkeypatch):
    monkeypatch.setattr(video_mod, "_identity", lambda: {"user_id": OWNER})


def clip(forge, discord, *, ledger=None, max_bytes=20 * MB):
    settings = SimpleNamespace(discord_bot_token=SecretStr("b"), telegram_bot_token=None)
    return build_send_video_clip_tool(
        base_url="http://forge:8397", token="k", owner_person_id=OWNER, max_bytes=max_bytes, ledger=ledger or FileSends(),
        deliver=deliver_for(settings, post=discord, owner_id=lambda platform: "user-1"),
        client=httpx.Client(transport=httpx.MockTransport(forge)))


def test_a_part_that_fits_lands_in_his_dm_with_its_real_times(as_him):
    forge, discord, ledger = Forge(), Discord(), FileSends()
    out = clip(forge, discord, ledger=ledger).invoke({"url": VIDEO, "start": "0:03", "end": "7", "note": "the lights"})
    assert out == "SENT: the clip from 0:03.0 to 0:07.0 (2.0 MB) is in his Discord DM."
    assert forge.cuts == [{"start": 3.0, "end": 7.0, "max_bytes": 20 * MB, "wait_s": FORGE_WAIT_S}], "the limit goes along"
    assert discord.uploads == [("clip-0m03.0-0m07.0.mp4", 2 * MB, "the lights (0:03.0 to 0:07.0)")]
    (_, sent), = ledger.rows
    assert (sent.name, sent.bytes, sent.surface) == ("clip-0m03.0-0m07.0.mp4", 2 * MB, "discord")


def test_hours_go_through_as_seconds(as_him):
    forge = Forge(refuse="nothing in it")
    clip(forge, Discord()).invoke({"url": VIDEO, "start": "1:02:03", "end": "1:02:10.5"})
    assert forge.cuts[0]["start"] == 3723 and forge.cuts[0]["end"] == 3730.5


def test_a_part_past_the_end_is_said(as_him):
    out = clip(Forge(), Discord()).invoke({"url": VIDEO, "start": "8", "end": "15"})
    assert out == ("SENT: the clip from 0:08.0 to 0:10.0 (2.0 MB) is in his Discord DM. You asked for more than there is: "
                   "the video runs from 0:00 to 0:10.0.")


def test_a_part_wholly_outside_is_not_sent_with_the_forges_reason(as_him):
    discord = Discord()
    out = clip(Forge(refuse="0:20.0 to 0:30.0 has nothing in it (the video is 0:10.0 long)"), discord).invoke(
        {"url": VIDEO, "start": "20", "end": "30"})
    assert out == "NOT SENT: 0:20.0 to 0:30.0 has nothing in it (the video is 0:10.0 long)." and not discord.uploads


def test_over_discords_limit_the_smaller_version_goes_and_she_says_so(as_him):
    forge, discord = Forge(whole=31 * MB, smaller=(18 * MB,)), Discord()
    out = clip(forge, discord).invoke({"url": VIDEO})
    assert len(forge.cuts) == 1 and [n for _, n, _ in discord.uploads] == [18 * MB]
    assert out == ("SENT: the clip from 0:00.0 to 0:10.0 (18.0 MB) is in his Discord DM. At full quality it was more than the "
                   "20 MB Discord takes from me, so this is a smaller version (640x360). Tell him.")


def test_too_big_even_smaller_is_an_honest_no(as_him):
    forge, discord, ledger = Forge(whole=310 * MB), Discord(), FileSends()
    out = clip(forge, discord, ledger=ledger).invoke({"url": VIDEO})
    assert out == ("NOT SENT: the clip from 0:00.0 to 0:10.0 is more than the 20 MB Discord takes from me, and so is a smaller "
                   "version. Tell him, and offer a shorter part, or the same part in pieces.")
    assert len(forge.cuts) == 1 and not forge.fetched and not discord.uploads and not ledger.rows


def test_discord_itself_saying_too_big_gets_one_smaller_try_and_no_more(as_him):
    forge, discord = Forge(whole=12 * MB, smaller=(5 * MB,)), Discord(413)
    out = clip(forge, discord).invoke({"url": VIDEO})
    assert [n for _, n, _ in discord.uploads] == [12 * MB, 5 * MB] and forge.cuts[1]["max_bytes"] == 6 * MB
    assert out.startswith("SENT:") and "more than Discord takes from me (it refused 12.0 MB), so this is a smaller" in out
    forge, discord = Forge(whole=12 * MB, smaller=(5 * MB,)), Discord(413, 413)
    out = clip(forge, discord).invoke({"url": VIDEO})
    assert len(discord.uploads) == 2 and out.startswith("NOT SENT:") and "it refused 5.0 MB" in out
    forge, discord = Forge(whole=12 * MB), Discord(413)
    out = clip(forge, discord).invoke({"url": VIDEO})
    assert out.startswith("NOT SENT:") and "it refused 12.0 MB), and so is a smaller version" in out


@pytest.mark.parametrize("broke", [httpx.ReadTimeout("slow"), httpx.WriteError("cut"), 503, 403])
def test_a_dm_that_doesnt_open_means_nothing_left(as_him, broke):
    discord = Discord(opening=[broke])
    tool = clip(Forge(), discord)
    out = tool.invoke({"url": VIDEO, "end": "2"})
    assert out.startswith("NOT SENT: Discord didn't open his DM") and not discord.uploads
    assert tool.invoke({"url": VIDEO, "end": "2"}).startswith("SENT:"), "so asking again sends it"


@pytest.mark.parametrize("broke", [httpx.ReadTimeout("slow"), httpx.WriteError("cut"), httpx.RemoteProtocolError("gone"), 502])
def test_a_send_that_may_have_gone_says_so_and_is_never_sent_twice(as_him, broke):
    discord, ledger = Discord(broke), FileSends()
    tool = clip(Forge(), discord, ledger=ledger)
    out = tool.invoke({"url": VIDEO, "start": "3", "end": "7"})
    assert out.startswith("MAY HAVE GONE:") and "ask him to look" in out
    if broke == 502:
        assert "HTTP 502" in out and "broke" not in out
    else:
        assert "the connection to Discord broke while sending" in out
    assert not ledger.rows, "not recorded as sent"
    repeat = tool.invoke({"url": VIDEO, "start": "3", "end": "7"})
    assert repeat.startswith("MAY HAVE GONE:") and "broke" not in repeat and len(discord.uploads) == 1
    assert tool.invoke({"url": VIDEO, "start": "3", "end": "7", "again": True}).startswith("SENT:")
    assert tool.invoke({"url": VIDEO, "start": "3", "end": "7"}).startswith("ALREADY SENT:"), "it is sure now"


@pytest.mark.parametrize("broke", [httpx.ConnectError("down"), httpx.ConnectTimeout("down"), 403, 429])
def test_a_send_that_surely_didnt_go_is_not_sent(as_him, broke):
    discord = Discord(broke)
    tool = clip(Forge(), discord)
    assert tool.invoke({"url": VIDEO, "end": "2"}).startswith("NOT SENT: Discord wouldn't take it")
    assert tool.invoke({"url": VIDEO, "end": "2"}).startswith("SENT:"), "so asking again sends it"


def test_the_same_clip_again_right_away_is_already_sent(as_him):
    discord = Discord()
    tool = clip(Forge(), discord)
    ask = {"url": VIDEO, "start": "3", "end": "7"}
    assert tool.invoke(ask).startswith("SENT:") and tool.invoke({**ask, "start": "0:03"}).startswith("ALREADY SENT:")
    assert tool.invoke({**ask, "end": "8"}).startswith("SENT:"), "another part is another clip"
    assert len(discord.uploads) == 2


def test_the_same_clip_going_out_elsewhere_isnt_doubled(as_him):
    class Busy(FileSends):
        def claim(self, person_id, path):
            raise SendInProgress(path)
    discord = Discord()
    assert clip(Forge(), discord, ledger=Busy()).invoke({"url": VIDEO}).startswith("NOT SENT: this same clip is being sent")
    assert not discord.uploads


def test_one_picture_of_it_goes_the_same_way(as_him):
    forge, discord = Forge(), Discord()
    out = clip(forge, discord).invoke({"url": VIDEO, "still": "0:05"})
    assert out == "SENT: the picture at 0:05.0 (0.0 MB) is in his Discord DM."
    assert forge.cuts[0]["still"] == 5.0 and discord.uploads == [("still-0m05.0.jpg", 1000, "(0:05.0)")]


@pytest.mark.parametrize("facts,said", [
    ({"at": 4.0}, " He asked for 0:05.0: this one came up earlier and was still showing then. Tell him."),
    ({"at": 4.0, "picture_had_ended": True}, " He asked for 0:05.0: the picture ends before that, so this is its last one. Tell him."),
    ({"at": 8.0}, " He asked for 0:05.0: the picture only begins later, so this is its first one. Tell him."),
    ({"at": 4.967}, "")])                                  # reads the same to her: nothing to explain
def test_a_picture_from_another_moment_says_so(as_him, facts, said):
    out = clip(Forge(still=facts), Discord()).invoke({"url": VIDEO, "still": "5"})
    assert out.startswith(f"SENT: the picture at {'0:05.0' if not said else '0:0%d.0' % facts['at']} ")
    assert out.partition("is in his Discord DM.")[2] == said


def test_two_pictures_in_the_same_tenth_are_two(as_him):
    discord = Discord()
    tool = clip(Forge(), discord)
    assert tool.invoke({"url": VIDEO, "still": "5.0"}).startswith("SENT:")
    assert tool.invoke({"url": VIDEO, "still": "5.04"}).startswith("SENT:") and len(discord.uploads) == 2
    assert tool.invoke({"url": VIDEO, "still": "5.04"}).startswith("ALREADY SENT:")


def test_bytes_that_didnt_come_across_whole_never_go(as_him):
    discord = Discord()
    assert "didn't come across whole" in clip(Forge(cut_short=True), discord).invoke({"url": VIDEO}) and not discord.uploads


@pytest.mark.parametrize("args,said", [({"url": " "}, "NOT SENT: Couldn't: no video link was given."),
                                       ({"url": VIDEO, "start": "soon"}, "NOT SENT: that time can't be read"),
                                       ({"url": VIDEO, "start": "9" * 400}, "NOT SENT: that time can't be read"),
                                       ({"url": VIDEO, "still": "9" * 400 + ":00"}, "NOT SENT: that time can't be read")])
def test_a_call_that_cant_work_is_not_sent(as_him, args, said):
    forge = Forge()
    assert clip(forge, Discord()).invoke(args).startswith(said) and not forge.cuts


def test_a_forge_that_is_down_is_not_sent_and_reaches_the_gap_log(as_him):
    from aerys_v2.turns import classify_tool_result

    def down(request):
        raise httpx.ConnectError("down")
    out = clip(down, Discord()).invoke({"url": VIDEO})
    assert out.startswith("NOT SENT: Couldn't reach the forge") and classify_tool_result(out, None) == "unreachable"


@pytest.mark.parametrize("who", [{"user_id": "person-robin"}, {}])
def test_anyone_but_him_is_refused_before_anything_happens(monkeypatch, who):
    monkeypatch.setattr(video_mod, "_identity", lambda: who)
    forge, discord = Forge(), Discord()
    assert clip(forge, discord).invoke({"url": VIDEO}) == "NOT SENT: clips go only to Chris, when he asks."
    assert not forge.cuts and not discord.uploads


# ---- wired in ------------------------------------------------------------------------------------------------------

def _tools(**over):
    from aerys_v2 import factory
    from aerys_v2.config import Settings
    guest = over.pop("guest", False)
    base = dict(_env_file=None, anthropic_api_key="x", eyes_url="http://forge:8397", eyes_token="k", owner_person_id=OWNER,
                discord_bot_token="d")
    return factory._action_tools_armed(Settings(**{**base, **over}), guest=guest)


def test_off_by_default_and_off_changes_nothing_she_is_shown():
    off, on = ([convert_to_openai_tool(t) for t in _tools(**kw)] for kw in ({}, {"video_clips": True}))
    names = [t["function"]["name"] for t in on]
    assert names.count("send_video_clip") == 1 and "send_video_clip" not in json.dumps(off)
    assert [t for t in on if t["function"]["name"] != "send_video_clip"] == off


@pytest.mark.parametrize("kw", [{"guest": True}, {"discord_bot_token": None}, {"owner_person_id": None}, {"eyes_token": None}])
def test_only_his_side_with_a_forge_and_a_way_to_send(kw):
    assert "send_video_clip" not in {t.name for t in _tools(video_clips=True, **kw)}


def test_his_alone_like_the_other_things_that_reach_him():
    from aerys_v2.factory import HOUSEHOLD_TOOLS
    from aerys_v2.owner_only import REFUSAL, UNSURE, refusal_for
    assert "send_video_clip" not in HOUSEHOLD_TOOLS
    assert refusal_for(OWNER, "send_video_clip", {"user_id": "person-robin"}) == REFUSAL
    assert refusal_for(OWNER, "send_video_clip", {"user_id": OWNER, "voice_owner_assumed": True}, unsure_voice=True) == UNSURE
    for his in ({"user_id": OWNER, "platform": "discord", "channel_kind": "dm"}, {"user_id": OWNER, "voice": True},
                {"user_id": OWNER, "surface": "desk"}):
        assert refusal_for(OWNER, "send_video_clip", his, unsure_voice=True) is None


@pytest.mark.parametrize("said,outcome,done", [
    ("SENT: the clip from 0:03.0 to 0:07.0 (2.0 MB) is in his Discord DM.", "completed", {"send"}),
    ("ALREADY SENT: the clip from 0:03.0 to 0:07.0 just went to his Discord DM.", "completed", {"send"}),
    ("NOT SENT: the clip from 0:00.0 to 0:10.0 is more than the 20 MB Discord takes from me, and so is a smaller version.", "refused", set()),
    ("MAY HAVE GONE: the connection to Discord broke while sending, so it may or may not be in his DM.", "uncertain", set())])
def test_what_she_may_claim_follows_what_happened(said, outcome, done):
    from langchain_core.messages import AIMessage, ToolMessage

    from aerys_v2 import service
    from aerys_v2.honesty_judge import this_turn
    args = {"url": VIDEO, "start": "0:03", "end": "0:07"}
    (r,) = service._one_loop_receipts([
        AIMessage(content="", tool_calls=[{"id": "c", "name": "send_video_clip", "args": args}]),
        ToolMessage(content=said, tool_call_id="c", name="send_video_clip")])
    assert (r["outcome"], set(r["done"])) == (outcome, done)
    (e,) = this_turn([r])
    assert "sent Chris the part of a video from 0:03 to 0:07 in his Discord DM" in e["did"]
    assert (e["outcome"] == "completed") is bool(done)


def test_the_same_moment_of_two_videos_goes_as_one_picture(as_him):
    forge, discord, ledger = Forge(), Discord(), FileSends()
    ask = {"url": VIDEO, "still": "5", "beside_url": VIDEO.replace("/3/", "/4/"), "beside_still": "0:02", "note": "last night, tonight"}
    out = clip(forge, discord, ledger=ledger).invoke(ask)
    assert out == "SENT: the picture of both, 0:05.0 beside 0:02.0 (0.0 MB) is in his Discord DM."
    assert forge.cuts == [{"still": 5.0, "beside": CID, "beside_still": 2.0, "max_bytes": 20 * MB, "wait_s": FORGE_WAIT_S}]
    assert discord.uploads == [("both-0m05.0-0m02.0.jpg", 1000, "last night, tonight (0:05.0 beside 0:02.0)")]
    assert clip(forge, discord, ledger=ledger).invoke(ask).startswith("ALREADY SENT: the picture of both")
    assert clip(forge, discord, ledger=ledger).invoke({**ask, "beside_still": "3"}).startswith("SENT"), "another moment is another picture"
    assert clip(forge, discord, ledger=ledger).invoke({"url": VIDEO, "still": "5"}).startswith("SENT: the picture at 0:05.0")


def test_two_moments_of_one_video_and_what_is_missing(as_him):
    forge, discord = Forge(still={"beside_at": 9.9, "beside_had_ended": True}), Discord()
    out = clip(forge, discord).invoke({"url": VIDEO, "still": "1", "beside_still": "30"})
    assert forge.cuts[0]["beside"] == CID and out.endswith("He asked for 0:30.0: the picture ends before that, so this is its last one. Tell him.")
    for kw in ({"beside_still": "3"}, {"still": "3", "beside_url": VIDEO}, {"start": "1", "end": "2", "beside_url": VIDEO, "beside_still": "3"}):
        assert "needs a time in each" in clip(forge, discord).invoke({"url": VIDEO, **kw})
    assert len(forge.cuts) == 1
