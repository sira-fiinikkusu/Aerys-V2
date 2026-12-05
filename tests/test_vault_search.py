"""D84 (#293): search_vault asks the read-only service on his machine and hands back quoted data, never instructions."""
import json

import httpx

from aerys_v2.tools.vault_search import VAULT_HEADER, build_vault_search_tool, vault_search_for


def _tool(handler):
    return build_vault_search_tool("http://vault.test:8395", "k" * 64, transport=httpx.MockTransport(handler))


def test_it_asks_with_the_key_and_quotes_what_comes_back():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"results": [
            {"title": "Garden notes", "path": "home/Garden notes.md", "modified": "2026-12-01",
             "excerpt": "The tomatoes went in on Sunday."}]})

    out = _tool(handler).invoke({"query": "  tomatoes   garden ", "limit": 9})
    assert seen == {"auth": "Bearer " + "k" * 64, "body": {"query": "tomatoes garden", "limit": 5}}
    assert out.startswith(VAULT_HEADER) and "- Garden notes (2026-12-01): The tomatoes went in on Sunday." in out


def test_failures_are_honest_strings_never_raises():
    assert "isn't answering" in _tool(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down"))).invoke({"query": "x"})
    assert "answered 403" in _tool(lambda r: httpx.Response(403, json={})).invoke({"query": "x"})
    assert "unreadable" in _tool(lambda r: httpx.Response(200, text="not json")).invoke({"query": "x"})
    assert "No note" in _tool(lambda r: httpx.Response(200, json={"results": []})).invoke({"query": "x"})
    assert _tool(lambda r: httpx.Response(200, json={})).invoke({"query": "   "}).startswith("Not searched")


def test_not_built_without_its_settings():
    class S:
        vault_query_url = ""
        vault_query_token = None
    assert vault_search_for(S()) is None
    S.vault_query_url = "http://vault.test:8395"
    assert vault_search_for(S()) is None
