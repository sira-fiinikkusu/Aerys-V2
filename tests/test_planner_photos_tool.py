"""put_on_planner (#292, named put_on_fridge until 12/08 18:42, owner 12/07 20:43): a photo sent to her goes up on the hallway planner's photo spot through
Home Assistant's own media upload. The fake below is Home Assistant's upload endpoint: it records exactly what landed,
so every test reads back the file, its name and the folder it was put in."""
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolRuntime

from aerys_v2 import images
from aerys_v2.images import TURN_IMAGES, TURN_SENT_PHOTO, inline_current_images, latest_sent, note_sent_photos, was_sent, with_turn_images
from aerys_v2.tools.planner_photos import NAME_MAX, build_planner_photo_tool, file_name

ALBUM = "media-source://media_source/local/hallway_photos"
NOW = datetime(2026, 12, 8, 14, 15, 3, tzinfo=ZoneInfo("America/New_York"))
LINK = ("https://cdn.discordapp.com/attachments/1000/2000/beach.jpg"
        "?ex=6756a1b2&is=67555032&hm=0f1e2d3c4b5a69788796a5b4c3d2e1f0&")             # Discord's real shape, trailing & kept


JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 4096 + b"a phone photo"     # recognised by its first bytes, sent as is
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 2048


class FakeHA:
    def __init__(self, status=200, down=False):
        self.status, self.down, self.uploads, self.auth = status, down, [], []

    def handler(self, request):
        if self.down:
            raise httpx.ConnectError("no route", request=request)
        assert request.method == "POST" and request.url.path == "/api/media_source/local_source/upload"
        self.auth.append(request.headers["authorization"])
        body = request.content
        ctype = request.headers["content-type"]
        boundary = ctype.split("boundary=")[1].encode()
        parts = {}
        for part in body.split(b"--" + boundary)[1:-1]:
            head, _, data = part.strip(b"\r\n").partition(b"\r\n\r\n")
            name = head.split(b'name="')[1].split(b'"')[0].decode()
            fname = head.split(b'filename="')[1].split(b'"')[0].decode() if b"filename=" in head else None
            parts[name] = (fname, data)
        self.uploads.append(parts)
        if self.status != 200:
            return httpx.Response(self.status, text="not allowed")
        return httpx.Response(200, json={"media_content_id": ALBUM + "/" + parts["file"][0]})


@pytest.fixture(autouse=True)
def _sent(monkeypatch):
    """Each test starts with nothing sent; LINK was sent on thread 't' (as service.ask records a person's turn)."""
    monkeypatch.setattr(images, "_SENT", {})
    monkeypatch.setattr(images, "_expiry_of", lambda link: 4102444800.0)     # 2100: not expired
    note_sent_photos("t", f"put this on the planner {LINK}")


def rt(*messages, thread="t"):
    """The conversation the tool runs in."""
    return ToolRuntime(state={"messages": list(messages)}, context=None, stream_writer=lambda *_: None, store=None,
                       config={"configurable": {"thread_id": thread}}, tool_call_id="c1")


SENT = rt(HumanMessage(content=f"put this on the planner {LINK}"))


def run(t, runtime=SENT, **args):
    """The tool as a turn runs it: ask() fixes the turn's photo as the turn enters (TURN_SENT_PHOTO)."""
    got = latest_sent(runtime.config["configurable"]["thread_id"])
    token = TURN_SENT_PHOTO.set(got and (*got, False))           # as an earlier message's photo
    try:
        return t.func(runtime=runtime, **args)
    finally:
        TURN_SENT_PHOTO.reset(token)


def tool(ha, fetch=lambda url: JPEG):
    return build_planner_photo_tool(base_url="http://ha.local:8123", token="house-token", album=ALBUM,
                             client=httpx.Client(transport=httpx.MockTransport(ha.handler)), fetch=fetch,
                             now_fn=lambda: NOW)


def test_a_discord_photo_goes_up_exactly_as_sent_and_named():
    ha, asked = FakeHA(), []
    t = tool(ha, fetch=lambda url: asked.append(url) or JPEG)
    out = run(t, name="beach day!!")
    digest = __import__("hashlib").sha256(JPEG).hexdigest()[:8]
    assert out.startswith("ON THE PLANNER: the newest photo sent to you here, at ")
    assert f"as '2026-12-08 141503 beach day {digest}.jpg'" in out
    assert asked == [LINK], "the link exactly as sent, signature kept"
    up = ha.uploads[0]
    assert up["media_content_id"] == (None, ALBUM.encode()) and ha.auth == ["Bearer house-token"]
    assert up["file"] == (f"2026-12-08 141503 beach day {digest}.jpg", JPEG), "the bytes as sent, nothing changed"


def test_a_telegram_photo_in_this_message_goes_up_without_a_link():
    ha = FakeHA()
    t = tool(ha, fetch=lambda url: pytest.fail("no fetch for a Telegram photo"))
    out = with_turn_images([("image/png", PNG)], run, t, runtime=rt(HumanMessage(content="[a photo] for the planner")))
    digest = __import__("hashlib").sha256(PNG).hexdigest()[:8]
    assert out.startswith(f"ON THE PLANNER: the photo in this message, as '2026-12-08 141503 {digest}.png'") and ha.uploads[0]["file"] == (f"2026-12-08 141503 {digest}.png", PNG)


@pytest.mark.parametrize("url", [
    "https://example.com/beach.jpg",                                     # a web image: not sent to her
    "http://cdn.discordapp.com/attachments/1/2/beach.jpg",               # not https
    "https://cdn.discordapp.com/attachments/1/2/clip.mp4?ex=1",          # a video
    "https://cdn.discordapp.com.evil.example/attachments/1/2/beach.jpg",
])
def test_only_a_photo_sent_on_discord_is_ever_picked(url):
    ha = FakeHA()
    t = tool(ha, fetch=lambda u: pytest.fail("must not fetch " + u))
    note_sent_photos("web", f"look {url}")
    out = run(t, runtime=rt(HumanMessage(content=f"put that on the planner {url}"), thread="web"))
    assert out.startswith("NOT DONE: no one has sent you a photo") and not ha.uploads


def test_nothing_to_put_up_is_said():
    ha = FakeHA()
    assert TURN_IMAGES.get() == ()
    out = run(tool(ha), runtime=rt(HumanMessage(content="put it on the planner"), thread="nobody"))
    assert out.startswith("NOT DONE: no one has sent you a photo") and not ha.uploads


def test_she_never_passes_a_link_the_tool_picks_the_photo():
    """12/08 19:35: her prompt shows a sent photo as a marker, never its link, so asking her for the link made her
    invent one. The tool takes no link at all."""
    t = tool(FakeHA())
    assert set(t.args) == {"name"}
    seen = inline_current_images([HumanMessage(content=f"put this on the planner {LINK}")], fetch=lambda u: ("image/jpeg", JPEG))
    assert LINK not in str(seen[-1].content), "what she sees carries no link to pass"


def test_a_photo_sent_in_an_earlier_message_goes_up_when_asked_after():
    """His 12/08 19:34-19:45: the photo, then "could you put that on the hallway planner?" with no photo, worked never."""
    ha, asked = FakeHA(), []
    note_sent_photos("p", f"{LINK}")
    out = run(tool(ha, fetch=lambda u: asked.append(u) or JPEG),
              runtime=rt(HumanMessage(content="[image attached]"), AIMessage(content="what a cat"),
                         HumanMessage(content="could you put that on the hallway planner?"), thread="p"))
    assert out.startswith("ON THE PLANNER: the newest photo sent to you here") and asked == [LINK]


def test_the_newest_photo_is_the_one_and_a_photo_sent_again_becomes_the_newest(monkeypatch):
    first, second, third = (LINK.replace("beach", w) for w in ("first", "second", "third"))
    clock = iter([100.0, 200.0, 300.0])
    monkeypatch.setattr(images.time, "time", lambda: next(clock, 400.0))
    note_sent_photos("n", f"two at once {first} {second}")
    assert latest_sent("n")[0] == second, "the last one in a message that carried several"
    note_sent_photos("n", f"and {third}")
    note_sent_photos("n", f"this one again {first}")
    assert latest_sent("n")[0] == first


def test_an_expired_photo_is_skipped_for_the_newest_one_still_good(monkeypatch):
    old, new = LINK.replace("beach", "old"), LINK.replace("beach", "new")
    monkeypatch.setattr(images, "_expiry_of", lambda link: 4102444800.0 if "old" in link else 1000.0)
    note_sent_photos("x", f"{old}")
    note_sent_photos("x", f"{new}")
    assert latest_sent("x")[0] == old, "the newer one expired; the older one is still good"


def test_a_telegram_photo_in_this_message_comes_before_an_earlier_discord_one():
    ha = FakeHA()
    t = tool(ha, fetch=lambda url: pytest.fail("the photo in this message is the one"))
    out = with_turn_images([("image/png", PNG)], run, t, runtime=rt(HumanMessage(content="[a photo] this one")))
    assert out.startswith("ON THE PLANNER: the photo in this message") and ha.uploads[0]["file"][1] == PNG


def test_a_photo_that_did_not_load_or_is_not_a_photo_is_said():
    ha = FakeHA()
    assert run(tool(ha, fetch=lambda u: None)).startswith("NOT DONE: the photo didn't load")
    assert run(tool(ha, fetch=lambda u: b"not a picture at all")).startswith("NOT DONE: that file isn't a photo")
    assert not ha.uploads


def test_home_assistant_refusing_or_unreachable_is_never_on_the_planner():
    refused = FakeHA(status=401)
    out = run(tool(refused))
    assert out.startswith("NOT DONE: Storing FAILED — Home Assistant didn't take it: Home Assistant refused it (HTTP 401: not allowed)") and len(refused.uploads) == 1
    down = FakeHA(down=True)
    assert run(tool(down)).startswith("NOT DONE: Storing FAILED — Home Assistant didn't take it: Home Assistant couldn't be reached")


def test_file_names_keep_only_plain_words_and_two_photos_never_share_one():
    assert file_name("../../etc/passwd", NOW, "jpg", "abcd1234") == ("2026-12-08 141503 etcpasswd abcd1234.jpg", False, True)
    assert file_name("  Sam's   birthday  ", NOW, "png", "abcd1234") == ("2026-12-08 141503 Sams birthday abcd1234.png", False, True)
    assert file_name("beach day", NOW, "png", "abcd1234") == ("2026-12-08 141503 beach day abcd1234.png", False, False)
    # Codex fridge r1 #1: the same second, the same words, two different photos: two names, neither replaces the other
    ha = FakeHA()
    t1, t2 = tool(ha, fetch=lambda u: JPEG), tool(ha, fetch=lambda u: JPEG + b"another photo")
    a, b = run(t1), run(t2)
    assert a.startswith("ON THE PLANNER") and b.startswith("ON THE PLANNER")
    assert ha.uploads[0]["file"][0] != ha.uploads[1]["file"][0]


def test_long_words_are_kept_whole_until_a_file_name_cannot_hold_them_and_then_it_says_so():
    # Codex fridge r1 #4: no cut of my own; only the file system's limit, and the answer says when it applied
    ok, short, _ = file_name("x" * 61, NOW, "jpg", "abcd1234")
    assert "x" * 61 in ok and not short
    words = " ".join(["birthday"] * 40)
    name, short, _ = file_name(words, NOW, "jpg", "abcd1234")
    assert short and len(name.encode()) <= NAME_MAX and name.endswith(" abcd1234.jpg") and "birthday birthday" in name
    ha = FakeHA()
    out = run(tool(ha), name=words)
    assert out.startswith("ON THE PLANNER") and "(the words were shortened to fit a file name)" in out


def test_a_link_nobody_sent_is_never_fetched():
    """Codex fridge r1 #2: only a link a person sent on THIS thread counts. One that is merely in the conversation's
    messages (her words, a tool's answer, a note stored as a message, a wake's seed) or sent on another thread is not."""
    ha = FakeHA()
    t = tool(ha, fetch=lambda u: pytest.fail("must not fetch " + u))
    other = LINK.replace("beach", "sunset")
    for runtime in (rt(AIMessage(content=f"here it is {other}"), ToolMessage(content=f"page {other}", tool_call_id="x"),
                       HumanMessage(content=f"[Kael's note] {other}"), thread="quiet"),
                    rt(thread="another")):
        out = run(t, runtime=runtime)
        assert out.startswith("NOT DONE: no one has sent you a photo") and not ha.uploads


def test_only_a_persons_turn_records_a_link_and_it_lasts_until_its_own_expiry(monkeypatch):
    import inspect
    from aerys_v2 import service
    assert "turn_photos(thread_id, text)" in inspect.getsource(service.ask)
    monkeypatch.setattr(images, "_expiry_of", lambda link: 1000.0)       # long expired
    note_sent_photos("old", f"x {LINK}")
    assert not was_sent("old", LINK)
    monkeypatch.undo()
    assert images._expiry_of(LINK) == float(int("6756a1b2", 16)), "Discord's own ex= expiry"


def test_a_link_that_is_not_a_url_is_said_never_raised():
    """Codex fridge r1 #3: a CDN-shaped link with a NUL in it."""
    ha = FakeHA()
    bad = LINK.replace("beach", "be\x00ach")
    note_sent_photos("nul", bad)
    from aerys_v2.tools.planner_photos import fetch_sent_photo
    assert fetch_sent_photo(bad) is None
    out = run(tool(ha, fetch=fetch_sent_photo), runtime=rt(thread="nul"))
    assert out.startswith("NOT DONE:") and not ha.uploads


def test_letters_in_any_script_are_kept_and_anything_left_out_is_said():
    """Codex fridge r2b #1: 'Café Montréal' kept whole; a label in another script kept; a cut counted in UTF-8 bytes,
    never half a character; anything left out is said."""
    assert file_name("Café Montréal", NOW, "jpg", "abcd1234") == ("2026-12-08 141503 Café Montréal abcd1234.jpg", False, False)
    assert file_name("海边的一天", NOW, "jpg", "abcd1234")[0] == "2026-12-08 141503 海边的一天 abcd1234.jpg"
    long_name, short, _ = file_name("海边" * 60, NOW, "jpg", "abcd1234")
    assert short and len(long_name.encode()) <= NAME_MAX and long_name.encode().decode("utf-8") == long_name
    ha = FakeHA()
    out = run(tool(ha), name="Café / Montréal!")
    assert "Café  Montréal" not in out and "Café Montréal" in out and "(some characters a file name can't hold were left out)" in out
    assert "left out" not in run(tool(FakeHA()), name="Café Montréal")


def test_through_ask_a_photo_sent_first_goes_up_when_asked_after():
    """The real door, not a hand-made record: ask() records the photo a person sent, and the action route hands the tool
    the same thread, so "put that on the planner" a message later finds it (his 12/08 19:34-19:36, in this shape)."""
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from aerys_v2.factory import build_graph
    from aerys_v2.router import RouteDecision
    from aerys_v2.service import ask

    ha, asked = FakeHA(), []
    t = tool(ha, fetch=lambda u: asked.append(u) or JPEG)

    class ToolRunningActionGraph:                    # runs the real tool with the config ask() hands the action route
        def __init__(self):
            self.said = []

        def invoke(self, inp, config):
            words = inp["messages"][-1].content
            if "planner" not in str(words):
                return {"messages": [AIMessage(content="what a lovely photo")]}
            out = t.func(runtime=ToolRuntime(state=inp, context=None, stream_writer=lambda *_: None, store=None,
                                             config=config, tool_call_id="c1"))
            self.said.append(out)
            return {"messages": [AIMessage(content=out)]}

    graph = build_graph(GenericFakeChatModel(messages=iter([AIMessage(content="never spoken")] * 4)), soul="s")
    action = ToolRunningActionGraph()
    route = lambda _text: RouteDecision(route="action", ack="")
    who = {"user_id": "person-1", "display_name": "Chris"}
    photo = LINK.replace("beach", "tree")
    import contextvars                               # ask() sets its turn's context vars: keep them out of other tests
    turn = contextvars.copy_context()
    turn.run(ask, graph, photo, identity=who, thread_id="person:p1", router=route, action_graph=action)
    turn.run(ask, graph, "could you put that on the hallway planner?", identity=who, thread_id="person:p1",
             router=route, action_graph=action)
    assert action.said and action.said[0].startswith("ON THE PLANNER: the newest photo sent to you here"), action.said
    assert asked == [photo] and len(ha.uploads) == 1


def test_a_message_waiting_behind_the_turn_never_swaps_in_its_photo(monkeypatch):
    """Codex r1/r2 of fce0ad8: turn A ("put this on the planner" + photo A) is running when message B (photo B) arrives
    and waits at the thread's lock. A puts up photo A, never B's; then B's own turn puts up B. B signals from the
    lock itself, so the race is certain, not a matter of timing."""
    import contextvars
    import threading
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from aerys_v2 import thread_lock as tl
    from aerys_v2.factory import build_graph
    from aerys_v2.router import RouteDecision
    from aerys_v2.service import ask

    ha, asked = FakeHA(), []
    t = tool(ha, fetch=lambda u: asked.append(u) or JPEG)
    a_running, b_at_lock = threading.Event(), threading.Event()
    real_lock = tl.thread_lock

    def watched_lock(thread_id, **kw):
        if a_running.is_set():
            b_at_lock.set()                          # B has arrived at the lock A holds
        return real_lock(thread_id, **kw)

    monkeypatch.setattr(tl, "thread_lock", watched_lock)

    class SlowActionGraph:
        def invoke(self, inp, config):
            if "first" in str(inp["messages"][-1].content) and not a_running.is_set():
                a_running.set()
                assert b_at_lock.wait(5), "B never reached the lock"
            out = t.func(runtime=ToolRuntime(state=inp, context=None, stream_writer=lambda *_: None, store=None,
                                             config=config, tool_call_id="c1"))
            return {"messages": [AIMessage(content=out)]}

    graph = build_graph(GenericFakeChatModel(messages=iter([AIMessage(content="never spoken")] * 4)), soul="s")
    action, route = SlowActionGraph(), (lambda _text: RouteDecision(route="action", ack=""))
    who = {"user_id": "person-1", "display_name": "Chris"}
    photo_a, photo_b = LINK.replace("beach", "photoa"), LINK.replace("beach", "photob")
    errors = []

    def turn(text):
        try:
            contextvars.copy_context().run(ask, graph, text, identity=who, thread_id="person:race", router=route,
                                           action_graph=action)
        except BaseException as exc:                 # a worker's failure fails the test
            errors.append(exc)

    first = threading.Thread(target=turn, args=(f"first: put this on the planner {photo_a}",))
    first.start()
    assert a_running.wait(5)
    second = threading.Thread(target=turn, args=(f"and this one on the planner {photo_b}",))
    second.start()
    first.join(10); second.join(10)
    assert not first.is_alive() and not second.is_alive() and not errors, errors
    # (the stub's reply carries no tool receipt, so her honesty retry may run each turn's tool twice: order is the point)
    assert asked and set(asked) == {photo_a, photo_b}, asked
    assert asked == sorted(asked, key=lambda u: u == photo_b), "A's turn put up only A, before B's turn began: %s" % asked


def test_recording_and_picking_are_one_step(monkeypatch):
    """Codex r2 of 4c06bb0: a turn that went on without the thread's lock (voice) records its photo; it must never land
    between another turn's record and its pick. The moment A first lets go of the photo record, B records in full;
    A's pick must still be A's photo (it is when record and pick are one step under one hold of the lock)."""
    import threading
    photo_a, photo_b = LINK.replace("beach", "pa"), LINK.replace("beach", "pb")
    inner, b_ran = threading.Lock(), []

    class LetBInOnFirstRelease:
        def __enter__(self):
            inner.acquire()

        def __exit__(self, *exc):
            inner.release()
            if not b_ran and threading.current_thread() is threading.main_thread():
                b_ran.append(1)
                b = threading.Thread(target=images.note_sent_photos, args=("both", f"b {photo_b}"))
                b.start(); b.join(5)
            return False

    monkeypatch.setattr(images, "_SENT_LOCK", LetBInOnFirstRelease())
    picked = images.note_and_pick("both", f"a {photo_a}")
    assert b_ran, "B ran"
    assert picked and picked[0] == photo_a, picked
    assert latest_sent("both")[0] == photo_b, "B is recorded once A's step is done"


def test_an_earlier_photo_goes_up_only_within_ten_minutes(monkeypatch):
    """Chris 12/08 20:30: "maybe a recency limit? like the last 5-10 minutes?" A forgotten attachment must not put an
    older photo on the hallway wall; one sent nine minutes ago still goes up."""
    from aerys_v2.tools import planner_photos
    clock = {"now": 1_000_000.0}
    monkeypatch.setattr(images.time, "time", lambda: clock["now"])
    monkeypatch.setattr(planner_photos.time, "time", lambda: clock["now"])
    note_sent_photos("w", f"{LINK}")
    ha = FakeHA()
    clock["now"] += 11 * 60
    out = run(tool(ha), runtime=rt(HumanMessage(content="put that on the planner"), thread="w"))
    assert out.startswith("NOT DONE: the newest photo sent to you here is from") and "more than ten minutes" in out
    assert not ha.uploads
    clock["now"] -= 2 * 60                          # nine minutes after it was sent
    assert run(tool(ha), runtime=rt(thread="w")).startswith("ON THE PLANNER") and len(ha.uploads) == 1
    # a photo in the message she is answering is never too old
    clock["now"] += 60 * 60
    assert with_turn_images([("image/png", PNG)], run, tool(ha), runtime=rt(thread="w")).startswith("ON THE PLANNER")


def test_a_discord_photo_in_this_message_never_ages_even_on_a_slow_turn(monkeypatch):
    """Codex r4 of c8f79fd: the photo that came with the message she is answering goes up however long the turn took."""
    from aerys_v2.tools import planner_photos
    clock = {"now": 2_000_000.0}
    monkeypatch.setattr(images.time, "time", lambda: clock["now"])
    monkeypatch.setattr(planner_photos.time, "time", lambda: clock["now"])
    picked = images.note_and_pick("slow", f"put this on the planner {LINK}")
    assert picked[2] is True
    assert images.note_and_pick("slow", "and now?")[2] is False, "a later message without it: an earlier photo"
    clock["now"] += 11 * 60
    ha = FakeHA()
    token = TURN_SENT_PHOTO.set(picked)
    try:
        out = tool(ha).func(runtime=rt(thread="slow"))
    finally:
        TURN_SENT_PHOTO.reset(token)
    assert out.startswith("ON THE PLANNER") and len(ha.uploads) == 1


# ── 12/24: four photos in one message, one on the wall, and she said they were up ────────────────


def run_all(t, text, thread="t", **args):
    """As service.ask runs a turn: both of the turn's photo records are set from the message itself."""
    from aerys_v2.images import TURN_SENT_PHOTOS, turn_photos
    newest, every = turn_photos(thread, text)
    tokens = TURN_SENT_PHOTO.set(newest), TURN_SENT_PHOTOS.set(every)
    try:
        return t.func(runtime=rt(thread=thread), **args)
    finally:
        TURN_SENT_PHOTO.reset(tokens[0]), TURN_SENT_PHOTOS.reset(tokens[1])


FOUR = [LINK.replace("beach", w) for w in ("one", "two", "three", "four")]


def test_every_photo_of_the_message_goes_up_and_the_answer_counts_them():
    ha, asked = FakeHA(), []
    t = tool(ha, fetch=lambda u: asked.append(u) or JPEG + u.encode())
    out = run_all(t, "put these on the planner " + " ".join(FOUR), name="beach day")
    assert sorted(asked) == sorted(FOUR) and len({u["file"][0] for u in ha.uploads}) == 4, "each its own file"
    names = [__import__("hashlib").sha256(JPEG + u.encode()).hexdigest()[:8] for u in FOUR]
    assert re.findall(r"beach day ([0-9a-f]{8})\.jpg", out) == names, "told in the order sent"
    assert out.startswith("ON THE PLANNER: 4 of the 4 photos sent to you here at ") and "NOT up" not in out


def test_asked_a_message_later_it_is_still_all_of_them_and_never_an_older_one(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(images.time, "time", lambda: clock[0])
    old = LINK.replace("beach", "older")
    note_sent_photos("later", old)
    clock[0] += 60
    note_sent_photos("later", " ".join(FOUR[:2]))
    clock[0] += 60
    asked = []
    t = tool(FakeHA(), fetch=lambda u: asked.append(u) or JPEG + u.encode())
    assert "2 of the 2" in run_all(t, "put those on the planner", thread="later") and asked == FOUR[:2]


def test_the_ones_that_did_not_go_up_are_named():
    t = tool(FakeHA(), fetch=lambda u: None if "two" in u else JPEG + u.encode())
    out = run_all(t, " ".join(FOUR[:3]))
    assert out.startswith("ON THE PLANNER: 2 of the 3") and "NOT up: photo 2: the photo didn't load" in out
    # the house refuses one, or never answers for one: what did go up still counts as done for the honesty check
    from aerys_v2 import service

    def full(request):
        return httpx.Response(500, text="full")

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)
    for wrong in (full, slow):
        ha = FakeHA()

        def second_goes_wrong(request, wrong=wrong, ha=ha):
            return wrong(request) if b"/two.jpg" in request.content else ha.handler(request)
        some = build_planner_photo_tool(base_url="http://ha.local:8123", token="t", album=ALBUM, now_fn=lambda: NOW,
                                        client=httpx.Client(transport=httpx.MockTransport(second_goes_wrong)),
                                        fetch=lambda u: JPEG + u.encode())
        part = run_all(some, " ".join(FOUR[:3]))
        assert part.startswith("ON THE PLANNER: 2 of the 3") and "NOT up: photo 2: " in part
        assert service._one_loop_done_kinds("put_on_planner", {}, part) == {"record"}, part
    none = run_all(tool(FakeHA(status=401)), " ".join(FOUR[:2]))
    assert none.startswith("NOT DONE: none of the 2 photos") and "FAILED — Home Assistant" in none and "photo 2: Home Assistant refused it" in none


def test_two_photos_at_a_time_never_more_over_one_kept_connection(monkeypatch):
    """Stitch Loop 12/29: one after another, each over a new connection to Discord. Two at once and no more: each is held in
    memory whole."""
    import threading
    import time

    from aerys_v2.tools import planner_photos

    lock, both, busy, most, made = threading.Lock(), threading.Barrier(2), set(), [], []
    ha = FakeHA()

    def discord(request):
        with lock:
            busy.add(str(request.url))
            most.append(len(busy))
        both.wait(timeout=5)                         # breaks unless a second one is on its way too
        return httpx.Response(200, content=JPEG + str(request.url).encode())

    def house(request):
        time.sleep(0.02)
        said = ha.handler(request)
        with lock:
            busy.difference_update([u for u in busy if u.encode() in request.content])
        return said

    real = httpx.Client
    monkeypatch.setattr(planner_photos.httpx, "Client", lambda **kw: made.append(kw) or real(
        transport=httpx.MockTransport(discord), **kw))
    t = build_planner_photo_tool(base_url="http://ha.local:8123", token="t", album=ALBUM, now_fn=lambda: NOW,
                                 client=real(transport=httpx.MockTransport(house)))
    assert run_all(t, " ".join(FOUR)).startswith("ON THE PLANNER: 4 of the 4") and len(ha.uploads) == 4
    assert max(most) == 2
    assert made == [{"timeout": planner_photos.FETCH_TIMEOUT_S, "follow_redirects": False}]


def test_several_telegram_photos_go_up_too():
    ha = FakeHA()
    out = with_turn_images([("image/png", PNG), ("image/jpeg", JPEG)], run, tool(ha), runtime=rt())
    assert out.startswith("ON THE PLANNER: 2 of the 2 photos in this message") and len(ha.uploads) == 2


def test_an_upload_that_got_no_answer_is_a_maybe():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)
    t = build_planner_photo_tool(base_url="http://ha.local:8123", token="t", album=ALBUM, fetch=lambda u: JPEG,
                                 client=httpx.Client(transport=httpx.MockTransport(slow)), now_fn=lambda: NOW)
    assert run(t).startswith("MAY HAVE GONE: the connection")
