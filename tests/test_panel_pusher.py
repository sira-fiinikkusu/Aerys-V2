"""Panel face pusher — her desk avatar mirrors the brain's phases.

Offline proof of: mood extraction from emotion tags, phase->state mapping, the
consecutive-dedup rule, the speaking->idle auto-flip, working deferred behind a
playing ack, the fail-open contract (a dead panel costs nothing), and the ask()
seams firing at the right moments on the text chat, text action, and voice paths.
"""

import time

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import aerys_v2.panel as panel
from aerys_v2.factory import build_graph
from aerys_v2.panel import FacePusher, build_face_pusher, mood_of, speaking_estimate_s
from aerys_v2.router import RouteDecision
from aerys_v2.service import ask

CHRIS = {"user_id": "person-1", "display_name": "Chris"}


class RecordingClient:
    def __init__(self):
        self.states: list[str] = []

    def post(self, url, json=None, **kwargs):
        self.states.append(json["state"])


class ExplodingClient:
    def post(self, url, json=None, **kwargs):
        raise ConnectionError("panel is dark")


def pusher(client=None) -> tuple[FacePusher, RecordingClient]:
    client = client or RecordingClient()
    return FacePusher("http://panel:8300/state", client=client, async_send=False), client


def fake_model(*replies) -> GenericFakeChatModel:
    msgs = [r if isinstance(r, AIMessage) else AIMessage(content=r) for r in replies]
    return GenericFakeChatModel(messages=iter(msgs))


# ── mood extraction ─────────────────────────────────────────────────────────


def test_mood_of_reads_the_first_recognized_tag():
    assert mood_of("[warmly] Morning, Chris!") == "happy"
    assert mood_of("[softly] [teasingly] sure") == "neutral"  # first tag wins
    assert mood_of("[teasingly] oh really?") == "playful"
    assert mood_of("[sighs] fine.") == "grumpy"
    assert mood_of("[gasps] no way!") == "surprised"
    assert mood_of("[lovingly] you did great") == "affection"
    # 8/04 sprite drop: laughter and dry delivery earned their own faces.
    assert mood_of("[laughs] okay that was good") == "laughing"
    assert mood_of("[giggling] stop it") == "laughing"
    assert mood_of("[deadpan] amazing.") == "unimpressed"
    assert mood_of("[flatly] sure it is") == "unimpressed"
    # words that STAYED in their original moods
    assert mood_of("[warmly] Morning!") == "happy"
    assert mood_of("[annoyed] again?") == "grumpy"


def test_mood_of_defaults_neutral_and_hearts_read_affection():
    assert mood_of("The lights are off.") == "neutral"
    assert mood_of("") == "neutral"
    assert mood_of("goodnight ❤") == "affection"
    assert mood_of("[unrecognized tag] hello") == "neutral"


def test_speaking_estimate_bounds():
    assert speaking_estimate_s("hi") == 2.5  # floor: one-word acks hold a beat
    assert speaking_estimate_s("x" * 10_000) == 100.0  # ceiling: the longest caption, no more
    # the reply that showed the old 20 s ceiling was wrong: 437 characters played for 28 s
    assert 27.0 < speaking_estimate_s("x" * 420) < 29.0
    # tags are spoken silently — they must not inflate the estimate
    assert speaking_estimate_s("[warmly] hi") == speaking_estimate_s("hi")


# ── phase -> state mapping + dedup ──────────────────────────────────────────


def test_phases_map_to_panel_states():
    p, client = pusher()
    p("working")
    p("idle", "[warmly] all set!")
    p("idle", "plain text")
    assert client.states == ["thinking", "happy_idle", "neutral_idle"]


def test_moods_without_speaking_variants_fall_back():
    p, client = pusher()
    p("speaking", "[teasingly] make me")  # playful speaks as happy
    p("speaking", "[sighs] fine, done")   # grumpy speaks as deadpan neutral
    assert client.states[:2] == ["happy_speaking", "neutral_speaking"]


def test_consecutive_duplicate_states_are_not_resent():
    p, client = pusher()
    p("idle", "one")
    p("idle", "two")
    p("idle", "three")
    assert client.states == ["neutral_idle"]


# ── speaking auto-flip + deferred working ───────────────────────────────────


def test_speaking_flips_back_to_mood_idle(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 0.05)
    p, client = pusher()
    p("speaking", "[warmly] here's your forecast")
    assert client.states == ["happy_speaking"]
    time.sleep(0.2)
    assert client.states == ["happy_speaking", "happy_idle"]


def test_working_defers_until_the_ack_finishes(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 0.1)
    p, client = pusher()
    p("speaking", "On it — one sec.")
    p("working")
    # the ack is still 'playing': the working face must NOT preempt it
    assert client.states == ["neutral_speaking"]
    time.sleep(0.3)
    assert client.states == ["neutral_speaking", "thinking"]


def test_newer_push_cancels_the_pending_flip(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 0.1)
    p, client = pusher()
    p("speaking", "[warmly] sure thing")
    p("idle", "[sighs] done I guess")  # settles the face NOW
    time.sleep(0.3)  # the cancelled flip must never land happy_idle after this
    assert client.states == ["happy_speaking", "grumpy_idle"]


# ── fail-open contract ──────────────────────────────────────────────────────


def test_dead_panel_never_raises():
    p, _ = pusher(client=ExplodingClient())
    p("working")
    p("speaking", "hello")
    p("idle", "done")  # no exception = contract held


def test_build_face_pusher_arming():
    assert build_face_pusher(None) is None
    assert build_face_pusher("") is None
    assert callable(build_face_pusher("http://panel:8300/state"))


# ── ask() seams ─────────────────────────────────────────────────────────────


class FaceLog:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def __call__(self, phase: str, text: str = "") -> None:
        self.calls.append((phase, text))


class StubActionGraph:
    def __init__(self, final: str = "light is off now"):
        self.final = final

    def invoke(self, inp: dict, config: dict) -> dict:
        return {"messages": [AIMessage(content=self.final)]}


def test_text_chat_turn_pushes_mood_idle():
    graph = build_graph(fake_model("[warmly] hey you!"), soul="s")
    face = FaceLog()
    reply = ask(graph, "morning", identity=CHRIS, thread_id="t-chat", face_push=face)
    # The face keeps the tag (it picks the mood from it); the text surface loses it.
    assert reply == "hey you!"
    assert face.calls == [("idle", "[warmly] hey you!")]


def test_text_action_turn_pushes_working_then_idle():
    graph = build_graph(fake_model(), soul="s")
    face = FaceLog()
    reply = ask(
        graph, "turn off the light", identity=CHRIS, thread_id="t-act",
        router=lambda _t: RouteDecision(route="action", ack=""),
        action_graph=StubActionGraph(), face_push=face,
    )
    assert reply == "light is off now"
    assert face.calls == [("working", ""), ("idle", "light is off now")]


def test_voice_chat_turn_pushes_speaking():
    # voice-always-action: the banter reply comes from the action graph now
    graph = build_graph(fake_model("never spoken"), soul="s")
    face = FaceLog()
    reply = ask(
        graph, "what's the weather", identity={**CHRIS, "voice": True},
        thread_id="person:person-1",
        router=lambda _t: RouteDecision(route="chat", ack=""),
        action_graph=StubActionGraph("[warmly] it's sunny all day"), face_push=face,
    )
    assert reply == "[warmly] it's sunny all day"
    assert ("speaking", "[warmly] it's sunny all day") in face.calls


def test_voice_action_turn_speaks_ack_then_works():
    graph = build_graph(fake_model("(speculative, discarded)"), soul="s")
    face = FaceLog()
    ack = ask(
        graph, "kill the lights", identity={**CHRIS, "voice": True},
        thread_id="person:person-1",
        router=lambda _t: RouteDecision(route="action", ack="On it."),
        action_graph=StubActionGraph(), face_push=face,
    )
    assert ack == "On it."
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and len(face.calls) < 3:
        time.sleep(0.02)
    phases = [phase for phase, _ in face.calls]
    assert phases[:2] == ["speaking", "working"]
    # background action settled -> her face settles too (spoken or mood-idle)
    assert phases[-1] in ("speaking", "idle")


def test_sentinel_heartbeat_never_moves_her_face():
    # a health probe settling her on idle woke her face while she dozed (2026-10-26)
    graph = build_graph(fake_model("[warmly] all good"), soul="s")
    face = FaceLog()
    reply = ask(graph, "heartbeat", identity=CHRIS, thread_id="sentinel:heartbeat", face_push=face)
    assert reply == "all good"
    assert face.calls == []


def test_seam_survives_a_raising_face_push():
    def bomb(_phase: str, _text: str = "") -> None:
        raise RuntimeError("misbehaving fake")

    graph = build_graph(fake_model("still fine"), soul="s")
    reply = ask(graph, "hello", identity=CHRIS, thread_id="t-bomb", face_push=bomb)
    assert reply == "still fine"


# ── captions (the top strip's highest-priority slot) ────────────────────────


class BodyRecordingClient:
    def __init__(self):
        self.posts: list[tuple[str, dict]] = []

    def post(self, url, json=None, **kwargs):
        self.posts.append((url, json))


def test_caption_of_sanitizes_for_the_panel_font():
    from aerys_v2.panel import caption_of

    assert caption_of("[warmly] It's 88° out — “nice” \U0001f60a today") == (
        "It's 88 out - \"nice\" today"
    )
    # polish8: the cap is a sanity belt (1600) — the panel credits-scrolls
    # long captions now, so a 100-word reply passes through UNCUT...
    long = ("word " * 100).strip()
    assert caption_of(long) == long
    # ...and only a pathological ramble still gets the belt.
    ramble = "word " * 500
    capped = caption_of(ramble)
    assert len(capped) <= 1600 and capped.endswith("...")


def test_speaking_carries_caption_and_the_idle_flip_clears_it(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 0.05)
    client = BodyRecordingClient()
    p = FacePusher("http://panel:8300/state", client=client, async_send=False)
    p("speaking", "[warmly] Forecast looks clear all day")
    assert client.posts[0][1] == {
        "state": "happy_speaking", "text": "Forecast looks clear all day"
    }
    time.sleep(0.2)
    # the settle flip carries NO text key -> the panel clears the caption
    assert client.posts[1][1] == {"state": "happy_idle"}


def test_same_state_with_new_words_still_sends(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)
    client = BodyRecordingClient()
    p = FacePusher("http://panel:8300/state", client=client, async_send=False)
    p("speaking", "[softly] first thing")
    p("speaking", "[softly] second thing")
    assert [b["text"] for _, b in client.posts] == ["first thing", "second thing"]


# ── the timer strip (middle-priority slot) ──────────────────────────────────


def test_timer_strip_posts_line_and_cancel_clears():
    from aerys_v2.panel import TimerStrip

    client = BodyRecordingClient()
    s = TimerStrip("http://panel:8300/strip", client=client, async_send=False)
    s(300, "5 minutes", "pasta")
    url, body = client.posts[0]
    assert url == "http://panel:8300/strip"
    assert body["timer"].startswith("Timer 5 minutes 'pasta' - rings ")
    s(None)
    assert client.posts[1][1] == {"timer": ""}


def test_timer_strip_dead_panel_never_raises():
    from aerys_v2.panel import TimerStrip

    s = TimerStrip("http://panel:8300/strip", client=ExplodingClient(), async_send=False)
    s(60, "1 minute", "")  # no raise = contract held


def test_build_timer_strip_arming_and_url_derivation():
    from aerys_v2.panel import build_timer_strip

    assert build_timer_strip(None) is None
    assert build_timer_strip("") is None
    s = build_timer_strip("http://panel:8300/state", async_send=False)
    assert s._url == "http://panel:8300/strip"


# ── face remap (owner ask 2026-10-24: her photoreal faces in place of the sprites) ──


def test_parse_face_map_reads_pairs_and_skips_junk():
    assert panel.parse_face_map("") == {}
    assert panel.parse_face_map(" neutral_idle=wideidle , neutral_speaking=widetalk,") == {
        "neutral_idle": "wideidle", "neutral_speaking": "widetalk"}
    # A pair without "=" or with an empty side is skipped, never a crash.
    assert panel.parse_face_map("bogus,=x,y=,thinking=wideidle") == {"thinking": "wideidle"}


def test_face_map_renames_only_the_states_it_lists(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda text: 0.01)
    client = RecordingClient()
    p = FacePusher("http://panel:8300/state", client=client, async_send=False,
                   face_map={"neutral_speaking": "widetalk", "neutral_idle": "wideidle"})
    p("speaking", "hello there")
    time.sleep(0.1)                       # the settle flip lands on the mapped idle
    p("speaking", "[gasps] no way!")      # surprised isn't in the map: unchanged
    assert client.states[:3] == ["widetalk", "wideidle", "surprised"]


def test_build_face_pusher_carries_the_face_map():
    client = RecordingClient()
    p = build_face_pusher("http://panel:8300/state", client=client, async_send=False,
                          face_map={"neutral_idle": "wideidle"})
    p("idle", "")
    assert client.states == ["wideidle"]


def test_no_face_map_sends_states_unchanged():
    p, client = pusher()
    p("idle", "")
    assert client.states == ["neutral_idle"]


# ── 10/28 HeyGen faces: playful talk, heart hands, concerned talk ───────────
# New states only go out when PANEL_FACE_MAP names a clip for them; otherwise
# they fall back to the face they replaced, so the deploy and the .env edit
# can land in either order without her face going dark.

NEW_FACES = {"playful_speaking": "m_talk_playful", "heart_hands": "m_heart",
             "concerned_speaking": "m_talk_concerned", "heart_emote": "m_gentle",
             "neutral_idle": "m_idle", "happy_speaking": "m_talk_happy"}


def mapped_pusher(face_map):
    client = RecordingClient()
    return FacePusher("http://panel:8300/state", client=client, async_send=False,
                      face_map=face_map), client


def test_playful_speaks_with_its_own_face_when_mapped():
    p, client = mapped_pusher(NEW_FACES)
    p("speaking", "[teasingly] make me")
    assert client.states == ["m_talk_playful"]


def test_new_faces_fall_back_when_the_map_lacks_them():
    p, client = mapped_pusher({"neutral_idle": "m_idle"})
    p("speaking", "[teasingly] make me")
    p("speaking", "[lovingly] always ❤️")
    p("speaking", "[reassuringly] hey, it's okay")
    assert client.states == ["happy_speaking", "heart_emote", "neutral_speaking"]


def test_heart_hands_play_out_before_the_gentle_hold(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 0.01)
    monkeypatch.setattr(panel, "HEART_HANDS_S", 0.25)
    p, client = mapped_pusher(NEW_FACES)
    p("speaking", "love you too ❤️")
    time.sleep(0.1)          # the short reply is over, but the hands aren't
    assert client.states == ["m_heart"]
    time.sleep(0.35)
    assert client.states == ["m_heart", "m_gentle"]


def test_concern_tags_read_as_concern():
    for tag in ("reassuringly", "sympathetically", "comfortingly", "concerned", "worriedly"):
        assert mood_of(f"[{tag}] hey, I'm here") == "concern"


def test_concern_speaks_concerned_and_settles_neutral(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 0.05)
    p, client = mapped_pusher(NEW_FACES)
    p("speaking", "[reassuringly] we'll figure it out together")
    time.sleep(0.2)
    assert client.states == ["m_talk_concerned", "m_idle"]


# 10/28 Chris: "the clap can be used for both surprise and her replies". A celebrating
# reply claps once (held for the clip, like the heart), then settles to her happy idle.

def test_celebrate_tags_read_as_celebrate():
    for tag in ("excitedly", "excited", "proudly", "triumphantly", "cheering", "celebrating"):
        assert mood_of(f"[{tag}] it worked!") == "celebrate"


def test_celebrate_claps_then_settles_happy(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 0.01)
    monkeypatch.setattr(panel, "CLAP_S", 0.25)
    p, client = mapped_pusher({**NEW_FACES, "clap": "m_clap", "happy_idle": "m_happy"})
    p("speaking", "[excitedly] it worked!")
    time.sleep(0.1)          # a one-liner, but the clap plays out
    assert client.states == ["m_clap"]
    time.sleep(0.35)
    assert client.states == ["m_clap", "m_happy"]


def test_clap_falls_back_to_happy_talk_when_unmapped():
    p, client = mapped_pusher({"neutral_idle": "m_idle"})
    p("speaking", "[proudly] done!")
    assert client.states == ["happy_speaking"]


# ── the desk mirror: a second listener for the same pushes ───────────────────


class SplitClient:
    """Records every post; raises for the URLs it is told are dark."""

    def __init__(self, dark=()):
        self.posts: list[tuple[str, dict]] = []
        self._dark = set(dark)

    def post(self, url, json=None, **kwargs):
        if url in self._dark:
            raise ConnectionError(f"{url} is dark")
        self.posts.append((url, json))


PANEL, DESK = "http://panel:8300/state", "http://desk:8377/state"


def test_mirror_gets_her_own_state_names_and_the_same_words(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)
    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK,
                   face_map={"happy_speaking": "widetalk"})
    p("speaking", "[warmly] Forecast looks clear all day")
    assert client.posts == [
        (PANEL, {"state": "widetalk", "text": "Forecast looks clear all day"}),
        (DESK, {"state": "happy_speaking", "text": "Forecast looks clear all day"}),
    ]


def test_mirror_hears_the_settle_flip_with_no_words(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 0.05)
    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK)
    p("speaking", "[warmly] hello")
    time.sleep(0.2)
    assert [(u, b) for u, b in client.posts if u == DESK] == [
        (DESK, {"state": "happy_speaking", "text": "hello"}),
        (DESK, {"state": "happy_idle"}),
    ]


def test_a_dark_mirror_costs_the_panel_nothing():
    client = SplitClient(dark={DESK})
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK)
    p("working")
    assert client.posts == [(PANEL, {"state": panel.WORKING_STATE})]


def test_a_dark_panel_still_reaches_the_mirror():
    client = SplitClient(dark={PANEL})
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK)
    p("working")
    assert client.posts == [(DESK, {"state": panel.WORKING_STATE})]


def test_no_mirror_means_exactly_one_post():
    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False)
    p("working")
    assert client.posts == [(PANEL, {"state": panel.WORKING_STATE})]


def test_build_face_pusher_carries_the_mirror():
    client = SplitClient()
    p = build_face_pusher(PANEL, client=client, async_send=False, mirror_url=DESK)
    p("working")
    assert [u for u, _ in client.posts] == [PANEL, DESK]


def test_factory_arms_the_mirror_from_settings(monkeypatch):
    from types import SimpleNamespace

    from aerys_v2 import factory

    seen = {}

    def fake_build(url, **kwargs):
        seen["url"], seen["kwargs"] = url, kwargs
        return lambda *_a, **_k: None

    monkeypatch.setattr(panel, "build_face_pusher", fake_build)
    # the corner status rides the same arming; keep this test from installing a real sink
    monkeypatch.setattr("aerys_v2.panel_corner.set_activity_sink", lambda _sink: None)
    settings = SimpleNamespace(panel_state_url=PANEL, panel_face_map="", panel_mirror_url=DESK,
                               panel_mirror_audio=False, ha_token=None, ha_base_url="http://ha")
    assert factory.face_pusher_for(settings) is not None
    assert seen["url"] == PANEL and seen["kwargs"]["mirror_url"] == DESK


def test_a_push_held_up_behind_a_slow_panel_never_overwrites_a_newer_one_on_the_mirror():
    """The panel answers the first push late. By then a newer push has reached the mirror.
    The late one must be dropped there, or the mirror ends on stale words."""
    import threading

    release, first_at_panel = threading.Event(), threading.Event()

    class SlowFirstPanel:
        def __init__(self):
            self.mirror: list[dict] = []
            self._panel_calls = 0

        def post(self, url, json=None, **kwargs):
            if url == PANEL:
                self._panel_calls += 1
                if self._panel_calls == 1:
                    first_at_panel.set()
                    release.wait(5)
            else:
                self.mirror.append(json)

    client = SlowFirstPanel()
    p = FacePusher(PANEL, client=client, async_send=True, mirror_url=DESK)
    p._send("happy_speaking", "On it")          # stalls at the panel
    assert first_at_panel.wait(5)
    p._send("happy_idle", "")                   # newer; goes straight through
    deadline = time.time() + 5
    while not client.mirror and time.time() < deadline:
        time.sleep(0.01)
    assert client.mirror == [{"state": "happy_idle"}]
    release.set()                               # the old one finally leaves the panel
    time.sleep(0.3)
    assert client.mirror == [{"state": "happy_idle"}]


def test_mirror_posts_arrive_in_order_on_the_threaded_path():
    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=True, mirror_url=DESK)
    p("working")
    deadline = time.time() + 5
    while len(client.posts) < 2 and time.time() < deadline:
        time.sleep(0.01)
    assert sorted(u for u, _ in client.posts) == sorted([PANEL, DESK])


def test_an_empty_mirror_setting_means_no_mirror():
    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url="")
    p("working")
    assert client.posts == [(PANEL, {"state": panel.WORKING_STATE})]


def test_the_settle_flip_reaches_the_mirror_unrenamed(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 0.05)
    monkeypatch.setattr(panel, "_minimum_hold_s", lambda _s: 0.0)
    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK,
                   face_map={"happy_speaking": "widetalk", "happy_idle": "wideidle"})
    p("speaking", "[warmly] hello")
    time.sleep(0.25)
    assert client.posts[-2:] == [(PANEL, {"state": "wideidle"}), (DESK, {"state": "happy_idle"})]


def test_a_mirror_without_a_panel_sends_nothing_and_says_so(caplog):
    from types import SimpleNamespace

    from aerys_v2 import factory

    assert build_face_pusher(None, mirror_url=DESK) is None
    settings = SimpleNamespace(panel_state_url=None, panel_face_map="", panel_mirror_url=DESK)
    with caplog.at_level("WARNING"):
        assert factory.face_pusher_for(settings) is None
    assert "PANEL_MIRROR_URL" in caplog.text


def test_the_setting_reads_from_the_environment(monkeypatch):
    from aerys_v2.config import Settings

    assert "panel_mirror_url" in Settings.model_fields
    assert Settings.model_fields["panel_mirror_url"].default is None


# ── her real voice: the mirror is told where the sound is ────────────────────


def test_the_mirror_gets_the_voice_address_only_when_she_speaks_and_the_panel_never_does(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)
    asked = []

    def link():
        asked.append(1)
        return "http://ha/api/tts_proxy/abc.flac"

    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK, voice_link=link)
    p("working")
    assert asked == [] and client.posts[-1] == (DESK, {"state": panel.WORKING_STATE})
    p("speaking", "[warmly] hello")
    # her words go first, exactly as before; the address follows as a message of its own
    assert client.posts[-3:] == [
        (PANEL, {"state": "happy_speaking", "text": "hello"}),
        (DESK, {"state": "happy_speaking", "text": "hello"}),
        (DESK, {"state": "happy_speaking", "audio": "http://ha/api/tts_proxy/abc.flac"}),
    ]
    assert asked == [1]


def test_no_voice_address_means_the_mirror_message_is_unchanged(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)
    for link in (None, lambda: None, lambda: ""):
        client = SplitClient()
        p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK, voice_link=link)
        p("speaking", "[warmly] hello")
        assert client.posts[-1] == (DESK, {"state": "happy_speaking", "text": "hello"})


def test_a_voice_lookup_that_blows_up_still_delivers_the_words(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)

    def boom():
        raise RuntimeError("house is not answering")

    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK, voice_link=boom)
    p("speaking", "[warmly] hello")
    # nothing raised, and her words still reach the mirror, just without an address
    assert client.posts == [(PANEL, {"state": "happy_speaking", "text": "hello"}),
                            (DESK, {"state": "happy_speaking", "text": "hello"})]


def test_factory_arms_the_voice_address_only_when_asked_and_able(monkeypatch):
    from types import SimpleNamespace

    from pydantic import SecretStr

    from aerys_v2 import factory

    seen = {}
    monkeypatch.setattr(panel, "build_face_pusher", lambda url, **kw: seen.update(kw) or (lambda *_a, **_k: None))
    monkeypatch.setattr("aerys_v2.panel_corner.set_activity_sink", lambda _sink: None)
    base = dict(panel_state_url=PANEL, panel_face_map="", ha_base_url="http://ha")
    factory.face_pusher_for(SimpleNamespace(**base, panel_mirror_url=DESK, panel_mirror_audio=True, ha_token=SecretStr("t")))
    assert callable(seen["voice_link"])
    for kw in (dict(panel_mirror_url=DESK, panel_mirror_audio=False, ha_token=SecretStr("t")),
               dict(panel_mirror_url=DESK, panel_mirror_audio=True, ha_token=None),
               dict(panel_mirror_url=None, panel_mirror_audio=True, ha_token=SecretStr("t"))):
        seen.clear()
        factory.face_pusher_for(SimpleNamespace(**base, **kw))
        assert seen["voice_link"] is None


def test_a_slow_house_never_costs_her_words_and_a_stale_address_is_not_sent(monkeypatch):
    """The lookup answers late. By then she has settled. Her words were already delivered, and the
    address for a reply that is over is dropped."""
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)
    client = SplitClient()
    holder = {}

    def slow_link():
        # while the house is being asked, a newer push (the settle) reaches the mirror
        holder["p"]._send("happy_idle", "")
        return "http://ha/api/tts_proxy/abc.flac"

    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK, voice_link=slow_link)
    holder["p"] = p
    p._send("happy_speaking", "hello")
    desk = [b for u, b in client.posts if u == DESK]
    assert desk == [{"state": "happy_speaking", "text": "hello"}, {"state": "happy_idle"}]


def test_working_waits_for_a_short_acknowledgement_but_not_for_a_long_reply_he_cut_in_on(monkeypatch):
    # a short line: the working face waits for it, as before
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 0.2)
    monkeypatch.setattr(panel, "_minimum_hold_s", lambda _s: 0.0)
    p, client = pusher()
    p("speaking", "On it")
    p("working")
    assert client.states == ["neutral_speaking"]
    time.sleep(0.4)
    assert client.states == ["neutral_speaking", panel.WORKING_STATE]
    # a long reply: he cuts in and new work starts, the working face goes up at once
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)
    p2, client2 = pusher()
    p2("speaking", "a long answer " * 60)
    p2("working")
    assert client2.states == ["neutral_speaking", panel.WORKING_STATE]


def test_the_same_sound_is_never_handed_over_for_two_replies(monkeypatch):
    """A quick follow-up after an acknowledgement finds the acknowledgement's sound again. It is not sent twice."""
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)
    links = iter(["http://ha/api/tts_proxy/ack.flac", "http://ha/api/tts_proxy/ack.flac", "http://ha/api/tts_proxy/next.flac"])
    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK, voice_link=lambda: next(links))
    p("speaking", "[warmly] On it")
    p("speaking", "[warmly] Done, the lamp is off")
    p("speaking", "[warmly] Anything else")
    audio = [b["audio"] for u, b in client.posts if u == DESK and "audio" in b]
    assert audio == ["http://ha/api/tts_proxy/ack.flac", "http://ha/api/tts_proxy/next.flac"]
    assert [b["text"] for u, b in client.posts if u == DESK and "text" in b] == ["On it", "Done, the lamp is off", "Anything else"]



# --- what she heard him say, above her answer on his desktop (the owner, 12/26 23:33) ------------------------------------

HIM = "owner-1"


def _desk(identity, *phases, words="is the  garage door\nopen"):
    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK, owner_id=HIM)
    turn = p.hearing(identity, words)
    for phase, text in phases:
        turn(phase, text)
    p._cancel_timer()
    return client.posts


def test_his_spoken_words_ride_with_her_answer_to_the_desktop_only(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)
    posts = _desk({"user_id": HIM, "voice": True}, ("working", ""), ("speaking", "[warmly] It is closed."))
    assert [b for u, b in posts if u == DESK][-1] == {"state": "happy_speaking", "text": "It is closed.", "heard": "is the garage door open"}
    assert all("heard" not in b for u, b in posts if u == PANEL) and "heard" not in posts[1][1]


def test_nobody_elses_words_are_shown_and_none_that_are_his_by_default_alone(monkeypatch):
    from aerys_v2.state import SPEAKER_LEANS_OWNER, VOICE_OWNER_ASSUMED_KEY

    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)

    def shown(identity):
        return any("heard" in b for _, b in _desk(identity, ("speaking", "Sure.")))
    assert not shown({"user_id": "someone-else"}) and not shown({}) and not shown({"user_id": HIM, VOICE_OWNER_ASSUMED_KEY: True})
    # Somebody who speaks right after him is taken for him, and an unsure voice can lean his way: not shown either.
    assert not shown({"user_id": HIM, VOICE_OWNER_ASSUMED_KEY: True, "speaker": {SPEAKER_LEANS_OWNER: True}})
    assert not shown({"user_id": HIM, VOICE_OWNER_ASSUMED_KEY: True, "speaker": {"carried": True}})
    assert shown({"user_id": HIM, "speaker": {"id": "him", "confidence": .8, "demoted": False}})


def test_the_same_answer_to_other_words_is_sent_again(monkeypatch):
    monkeypatch.setattr(panel, "speaking_estimate_s", lambda _t: 60.0)
    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK, owner_id=HIM)
    for words in ("lamp on", "fan on", "fan on"):
        p.hearing({"user_id": HIM}, words)("speaking", "Done.")
    p._cancel_timer()
    assert [b.get("heard") for u, b in client.posts if u == DESK] == ["lamp on", "fan on"]


def test_without_an_owner_or_a_long_sentence():
    client = SplitClient()
    p = FacePusher(PANEL, client=client, async_send=False, mirror_url=DESK)
    p.hearing({"user_id": ""}, "hello")("speaking", "Hi.")
    p._cancel_timer()
    assert "heard" not in client.posts[-1][1]
    assert len(_desk({"user_id": HIM}, ("speaking", "Ok."), words="word " * 200)[-1][1]["heard"]) == panel.HEARD_CHARS
