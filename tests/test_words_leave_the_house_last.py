"""12/24 (Stitch 21 and its review): the embedding service is outside the house. Words go there only once nothing refuses
them; and a fact that moves under its label is embedded BEFORE the database is asked whether it is still there, so a
"forget that" can't slip in between."""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import psycopg
import pytest

from aerys_v2 import factory
from aerys_v2.services import context
from aerys_v2.workers import extraction

RECORD = {"person_id": "11111111-1111-1111-1111-111111111111", "key_label": "home.porch", "fact": "The porch is blue.",
          "source_platform": "discord", "privacy_level": "public", "trust": "owner"}


@pytest.fixture
def house(monkeypatch):
    """The real writer with a database and an embedder that only write down the order they are asked in."""
    order, rows = [], {}

    class Conn:
        def __enter__(self):
            order.append("connect")
            return self

        def __exit__(self, *_):
            return False

        def execute(self, sql, params=None):
            order.append("still there?" if sql is factory.MOVING_ROW_SQL else "later?" if sql is factory.LATER_ROW_SQL else "retire")
            return SimpleNamespace(fetchone=lambda: rows.get(sql), fetchall=lambda: [])

        def commit(self):
            order.append("commit")

        def rollback(self):
            order.append("rollback")

    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: Conn())
    monkeypatch.setattr(context, "embedder_from_settings", lambda s: lambda words: order.append("embed") or [0.1, 0.2])
    monkeypatch.setattr(factory, "embedder_from_settings", lambda s: lambda words: order.append("embed") or [0.1, 0.2], raising=False)
    writer = factory.remember_writer_for(SimpleNamespace(memories_database_url="postgresql://x/aerys", embeddings_api_key="k"))
    return writer, order, rows


def triage(monkeypatch, order, answer, asks=True):
    def fake(conn, **kw):
        order.append("triage")
        if asks:
            assert (kw["embedding"]() if callable(kw["embedding"]) else kw["embedding"]).startswith("[")
        return answer
    monkeypatch.setattr(extraction, "triage_memory", fake)


def test_a_moving_fact_is_embedded_before_anybody_asks_whether_it_is_still_there(house, monkeypatch):
    writer, order, rows = house
    triage(monkeypatch, order, "insert")
    rows[factory.MOVING_ROW_SQL] = ("old", datetime.now(UTC))
    assert writer.relabel(RECORD, "home.colour") == "insert"
    assert order == ["embed", "connect", "still there?", "later?", "triage", "retire", "commit"]      # once, and first


def test_one_she_was_told_to_forget_meanwhile_stays_gone(house, monkeypatch):
    writer, order, _ = house
    triage(monkeypatch, order, "insert")
    assert writer.relabel(RECORD, "home.colour") == "gone" and "triage" not in order


@pytest.mark.parametrize("asks,answer", [(False, "skipped"), (True, "insert")])
def test_a_new_memory_is_embedded_only_when_the_checks_ask_for_it(house, monkeypatch, asks, answer):
    writer, order, _ = house
    triage(monkeypatch, order, answer, asks=asks)
    assert writer(dict(RECORD)) == answer and order.count("embed") == int(asks) and order[:2] == ["connect", "triage"]


@pytest.mark.parametrize("change", [{"key_label": "  "}, {"value_text": " "}, {"key_label": "video.watched.x"},
                                    {"value_text": "What colour is the porch?"}])
def test_every_refusal_comes_before_the_embedding(change):
    sent, conn = [], SimpleNamespace(execute=lambda *a, **k: pytest.fail("the database was asked"))
    fact = {"person_id": RECORD["person_id"], "key_label": "home.porch", "value_text": "blue", "content": "The porch is blue.",
            "context": None, "event_date": None, "source_platform": "discord", "privacy_level": "public",
            "created_at": "2026-12-24T12:00:00+00:00", **change}
    if fact["key_label"].startswith("video"):
        fact["key_label"] = extraction.VIDEO_KEY_PREFIX + "x"
    assert extraction.triage_memory(conn, embedding=lambda: sent.append(1) or "[0]", **fact) == "skipped" and not sent
