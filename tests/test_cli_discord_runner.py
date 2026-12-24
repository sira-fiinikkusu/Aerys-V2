"""Offline test for the ``--discord`` CLI runner — fakes only, no discord.py, no network.

The transport's PURE core (event dropping/normalization) is covered by
test_discord_transport.py. This proves the ONE wiring fact that regressed the
n8n->brain cutover: the --discord runner threads long-term memory context into
build_graph exactly as --serve does, so Discord text chats recall memory too
(before this fix only voice/--serve passed context_fn). Every heavy seam is
monkeypatched to a sentinel — pure wiring verification.
"""

import sys
from contextlib import nullcontext

import pytest

import aerys_v2.cli as cli
import aerys_v2.factory as factory
import aerys_v2.service as service
import aerys_v2.transports.discord_gateway as dg




class _LiveRoom:
    """Matches any LiveRoomReader that fell back to the turns reader we injected."""

    def __eq__(self, other):
        from aerys_v2.services.live_room import LiveRoomReader
        return isinstance(other, LiveRoomReader) and other._fallback == 'ROOMFN'

    def __repr__(self):
        return '<a LiveRoomReader wrapping ROOMFN>'


LIVE_ROOM = _LiveRoom()

@pytest.mark.parametrize("relay_on", [False, True])
def test_discord_runner_wires_context_fn(monkeypatch, relay_on):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "dev-bot-token")
    # Keep the run hermetic: no DB (cold resolver), no wrong-database boot trap.
    for stray in ("DATABASE_URL", "MEMORIES_DATABASE_URL", "TELEGRAM_BOT_TOKEN"):
        monkeypatch.delenv(stray, raising=False)
    monkeypatch.setattr(cli, "run_boot_assertions", lambda *a, **k: None)

    monkeypatch.setenv("MESSAGES_AS_HERSELF", str(relay_on).lower())
    import aerys_v2.kael_line as line
    import aerys_v2.tools.pass_to_chris as relay
    desk_calls, guest_calls, stack_calls = [], [], []
    monkeypatch.setattr(line, "reach_desk_for", lambda *a: pytest.fail("soak must not build a delivery desk"))
    monkeypatch.setattr(relay, "relay_queue_for", lambda s: (desk_calls.append(s.messages_as_herself)
                        or ("QUEUE" if s.messages_as_herself else None)))
    monkeypatch.setattr(factory, "guest_action_graph_for",
                        lambda s, soul, **kw: (guest_calls.append(kw) or "GUEST"))
    monkeypatch.setattr(cli, "_arm_live_reflex", lambda s, r, router, graph: (router, r))

    # Factory seams -> sentinels (no models, no checkpointer, no DB).
    monkeypatch.setattr(factory, "build_model", lambda s: "MODEL")
    monkeypatch.setattr(factory, "load_soul", lambda p: "SOUL")
    monkeypatch.setattr(factory, "checkpointer_for", lambda s: nullcontext("CP"))
    monkeypatch.setattr(factory, "tier_models_for", lambda s: None)
    monkeypatch.setattr(factory, "deep_gate_for", lambda s: "DEEPGATE")
    monkeypatch.setattr(factory, "turn_recorder_for", lambda s: "RECORDER")
    monkeypatch.setattr(factory, "action_allowlist_for", lambda s: "ALLOW")
    monkeypatch.setattr(factory, "action_stack_for", lambda s, soul, **kw: (stack_calls.append(kw) or ("ROUTER", "ACTION")))
    # The seam under test: build_graph must receive context_fn_for(settings), the
    # SAME long-term memory wiring --serve has.
    monkeypatch.setattr(factory, "context_fn_for", lambda s: "CTXFN")
    # Cross-surface continuity seams (track/memory-continuity) — wired like --serve.
    monkeypatch.setattr(factory, "room_context_fn_for", lambda s: "ROOMFN")
    monkeypatch.setattr(factory, "portable_context_fn_for", lambda s: "PORTFN")
    monkeypatch.setattr(factory, "content_privacy_fn_for", lambda s: "CPFN")

    monkeypatch.setenv("HISTORY_WINDOW_MESSAGES", "17")
    graph_calls = {}

    def fake_build_graph(model, *, soul, checkpointer, context_fn, tier_models, mood_fn="not passed",
                         room_context_fn, portable_context_fn, history_window_messages,
                         context_trailing, action_context, action_context_messages,
                         voice_action_context_messages, guest_overlay_fn):
        assert mood_fn is None, "#302 is wired, and off until he turns it on"
        graph_calls.update(
            model=model, soul=soul, checkpointer=checkpointer,
            guest_overlay_fn=guest_overlay_fn,
            context_fn=context_fn, tier_models=tier_models,
            room_context_fn=room_context_fn,
            portable_context_fn=portable_context_fn,
            history_window_messages=history_window_messages,
            context_trailing=context_trailing,
            action_context=action_context,  # #182: what her hands see of the thread
            action_context_messages=action_context_messages,
            voice_action_context_messages=voice_action_context_messages,
        )
        return "GRAPH"

    monkeypatch.setattr(factory, "build_graph", fake_build_graph)
    monkeypatch.setattr(service, "ask", lambda *a, **k: "ok")

    made = []

    class FakeDiscordClient:
        def __init__(self, *, ask_fn, resolve_fn, allowed_guild_id=None,
                     allowed_channel_ids=frozenset(), sealed_channel_ids=frozenset(),
                     sealed_dm_users=None, open_channel_ids=frozenset(), known_dm_ids=None, undelivered=None, answered=None):
            self.open_channel_ids = open_channel_ids
            self.ask_fn = ask_fn
            self.resolve_fn = resolve_fn
            self.run_token = None
            made.append(self)

        def run(self, token):  # discord.py's run() is sync
            self.run_token = token

    monkeypatch.setattr(dg, "AerysDiscordClient", FakeDiscordClient)

    monkeypatch.setattr(sys, "argv", ["aerys-v2", "--discord"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0

    assert desk_calls == [relay_on]
    assert guest_calls[0]["reach_desk"] == ("QUEUE" if relay_on else None)
    assert stack_calls[0]["reach_desk"] == guest_calls[0]["reach_desk"]    # 12/24: the household's side gets it too
    assert len(made) == 1
    assert made[0].run_token == "dev-bot-token"
    # The regression guard: context_fn is threaded from context_fn_for(settings)
    # into build_graph, so Discord text chats recall long-term memory — plus the
    # room-context seam (channel-recent multi-person block) wired the same way.
    assert graph_calls.pop("guest_overlay_fn")({}) == ""
    assert graph_calls == {
        "model": "MODEL",
        "soul": "SOUL",
        "checkpointer": "CP",
        "context_fn": "CTXFN",
        "tier_models": None,
        # The runner now wraps the turns reader in the live-channel one and
        # attaches it to the gateway; the fallback is still what it was given.
        "room_context_fn": LIVE_ROOM,
        "portable_context_fn": "PORTFN",
        "history_window_messages": 17,
        "context_trailing": False,
        # #182: her hands see the conversation by default (ACTION_CONTEXT=full, 40 / voice 12).
        "action_context": "full",
        "action_context_messages": 200,
        "voice_action_context_messages": 200,
    }
