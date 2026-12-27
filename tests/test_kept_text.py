"""Reading on in a long text opens nothing again (Stitch Loop, 12/26)."""
import json

import httpx
import pytest

from aerys_v2.tools.kept_text import KEEP_CHARS, KEEP_S, KEEP_TEXTS, KeptTexts


def test_a_few_texts_for_a_few_minutes():
    now = [0.0]
    kept = KeptTexts(clock=lambda: now[0])
    for i in range(KEEP_TEXTS + 1):
        kept.put(f"l{i}", f"n{i}", "x" * 10)
    assert kept.get("l0") is None and kept.get("l4") == ("n4", "x" * 10)
    now[0] = KEEP_S + 1
    assert kept.get("l4") is None
    kept.put("big", "n", "x" * (KEEP_CHARS + 1))
    assert kept.get("big") is None
    kept.put("a", "n", "x" * (KEEP_CHARS - 5))
    kept.put("b", "n", "y" * 10)
    assert kept.get("a") is None and kept.get("b") is not None          # together they were over the size


@pytest.fixture
def page():
    from aerys_v2.tools.web_read import build_read_web_page_tool

    asked = []

    def answer(request):
        asked.append(json.loads(request.content))
        text = f"version {len(asked)} " + "word " * 5000
        return httpx.Response(200, json={"success": True, "data": {"markdown": text, "metadata": {"title": "T", "sourceURL": "https://a.example/x"}}})
    return build_read_web_page_tool(api_key="k", client=httpx.Client(transport=httpx.MockTransport(answer))), asked


def test_a_long_page_is_asked_for_once_and_read_on_in_the_same_version(page):
    tool, asked = page
    first = tool.invoke({"url": "https://a.example/x", "fresh": True})
    second = tool.invoke({"url": "https://a.example/x", "start": 8000})
    assert len(asked) == 1 and "version 1" in first and "Reading on from character 8000" in second
    assert "version 2" in tool.invoke({"url": "https://a.example/x", "fresh": True}) and len(asked) == 2     # from the start: anew
    tool.invoke({"url": "https://a.example/other", "start": 8000})
    assert len(asked) == 3                                                                                  # never opened: asked for


def test_a_long_document_is_fetched_once(monkeypatch):
    from aerys_v2 import public_fetch
    from aerys_v2.tools import media

    asked = []

    def fetch(http, url, *, max_bytes):
        asked.append(url)
        return public_fetch.Fetched(200, ("line of text\n" * 3000).encode(), "text/plain")
    monkeypatch.setattr(public_fetch, "get_public", fetch)
    tool, link = media.build_read_document_tool(), "https://a.example/long.txt"
    first, second = tool.invoke({"url": link}), tool.invoke({"url": link, "start": 8000})
    assert len(asked) == 1 and "the document continues" in first and "(from character 8000 of 38999)" in second
    assert media.build_read_document_tool().invoke({"url": link, "start": 8000}) == second and len(asked) == 2     # another's tool keeps its own


def who(person, thread="t"):
    return {"configurable": {"identity": {"user_id": person}, "thread_id": thread}}


def test_nobody_goes_on_in_what_somebody_else_opened(page):
    """Outside review 12/27: one tool serves several people and rooms, and a signed link outlives its access there."""
    tool, asked = page
    tool.invoke({"url": "https://a.example/x"}, config=who("a"))
    for other in (who("b"), who("a", "another room"), {}):
        n = len(asked)
        tool.invoke({"url": "https://a.example/x", "start": 8000}, config=other)
        assert len(asked) == n + 1
    n = len(asked)
    assert "version 1" not in tool.invoke({"url": "https://a.example/x", "start": 8000}, config=who("a")) and len(asked) == n


def test_opened_again_the_old_text_is_gone_and_fresh_means_live():
    from aerys_v2.tools.web_read import build_read_web_page_tool

    pages = ["old " * 5000, "short", "new " * 5000, "newest " * 5000]
    asked = []

    def answer(request):
        asked.append(1)
        return httpx.Response(200, json={"success": True, "data": {"markdown": pages[len(asked) - 1], "metadata": {}}})
    tool = build_read_web_page_tool(api_key="k", client=httpx.Client(transport=httpx.MockTransport(answer)))
    link = {"url": "https://a.example/x"}
    tool.invoke(link)
    assert "short" in tool.invoke(link)                                          # it changed: the long version no longer counts
    assert "new new" in tool.invoke({**link, "start": 8000}) and len(asked) == 3
    assert "newest" in tool.invoke({**link, "start": 8000, "fresh": True}) and len(asked) == 4


def test_a_text_goes_by_itself_when_its_time_is_up():
    import time

    kept = KeptTexts(keep_s=-0.95)          # its timer comes a second after that
    kept.put("a", "n", "x")
    time.sleep(.3)
    assert not kept._texts, "nobody asked for it again, and it is gone all the same"


def test_however_often_something_is_kept_one_timer_waits():
    """Outside review 12/27: twenty reads left twenty threads asleep for ten minutes."""
    import threading

    before, kept = threading.active_count(), KeptTexts()
    for i in range(20):
        kept.put("a" if i % 2 else i, "n", "x")
    assert threading.active_count() == before + 1
    kept._timer.cancel()


def test_what_is_kept_later_goes_later_with_the_same_timer():
    import time

    now = [0.0]
    kept = KeptTexts(clock=lambda: now[0], keep_s=.1)
    kept.put("a", "n", "x")
    now[0] = .05
    kept.put("b", "n", "y")
    now[0] = .12
    kept.tidy()
    assert list(kept._texts) == ["b"] and kept._timer is not None
    now[0] = 9.0
    time.sleep(1.3)
    assert not kept._texts and kept._timer is None
