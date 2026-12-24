"""#350 item 9: the memory lookup's outside call keeps its connection. (Starting that call before the message was routed was built
and taken out again: it sent words to the service that never went there before, overheard ones included.)"""
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from aerys_v2.services import context as cx


def _settings():
    return SimpleNamespace(embeddings_api_key=SecretStr("k"), embeddings_base_url="https://embed.test/v1/")


@pytest.mark.parametrize("gone", [httpx.RemoteProtocolError("server closed it"), httpx.ReadTimeout("not a word")])
def test_one_connection_is_kept_and_a_dead_one_costs_a_second_try_on_a_new_one(monkeypatch, gone):
    calls, made, fresh = [], [], []

    def answer():
        return httpx.Response(200, json={"data": [{"embedding": [0.5]}]}, request=httpx.Request("POST", "https://embed.test"))

    def host(request):
        calls.append(request)
        if len(calls) == 1:
            raise gone
        return answer()
    real = httpx.Client

    def client(**kw):
        made.append(kw)
        return real(transport=httpx.MockTransport(host))
    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setattr(httpx, "post", lambda url, **kw: fresh.append((url, kw)) or answer())
    embed, other = cx.embedder_from_settings(_settings()), cx.embedder_from_settings(_settings())
    assert embed("hi") == [0.5] and other("hi") == [0.5] and len(calls) == 2 and len(made) == 1 and len(fresh) == 1
    assert str(calls[1].url) == "https://embed.test/v1/embeddings" and calls[1].headers["authorization"] == "Bearer k"
    assert calls[0].extensions["timeout"]["read"] == cx.KEPT_ANSWER_S == 5.0        # silence ends the first try, not the turn
    url, kw = fresh[0]
    assert url == str(calls[1].url) and kw["timeout"] == 30.0 and kw["headers"]["Authorization"] == "Bearer k"
    assert kw["json"]["input"] == "hi" and made[0]["limits"].keepalive_expiry == 600.0
    assert cx.embedder_from_settings(SimpleNamespace(embeddings_api_key=None)) is None
