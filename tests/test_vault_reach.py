"""D84 widened (owner 12/05): his vault on the main graph only in the surfaces he named, and only for him."""
from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from aerys_v2.owner_only import OWNER_ONLY, UNSURE, refusal_for
from aerys_v2.state import SPEAKER_LEANS_OWNER, VOICE_OWNER_ASSUMED_KEY
from aerys_v2.vault_reach import NOT_HERE, allowed, vault_channels_for, vault_reach_middleware

OWNER = "11111111-1111-1111-1111-111111111111"
OTHER = "22222222-2222-2222-2222-222222222222"
CH = frozenset({"discord_dm", "telegram_dm", "voice"})
ALL = CH | {"lens", "desk"}          # owner 12/05 18:43: "both of those should open too"


def _dm(user=OWNER):
    return {"user_id": user, "platform": "discord", "channel_kind": "dm"}


def test_the_switch_is_off_unless_he_names_surfaces():
    assert vault_channels_for(SimpleNamespace(vault_search_channels="")) == frozenset()
    assert vault_channels_for(SimpleNamespace(vault_search_channels=" discord_dm, Voice ,")) == {"discord_dm", "voice"}


def _voice(**extra):
    return {"user_id": OWNER, "voice": True, "speaker": {"id": "chris", "confidence": 0.8, "demoted": False}, **extra}


def test_open_only_on_the_named_surfaces_and_only_to_him():
    assert allowed(_dm(), f"person:{OWNER}", CH, OWNER)
    assert allowed(_voice(), f"person:{OWNER}", CH, OWNER)
    assert allowed({"user_id": OWNER, "platform": "telegram", "channel_kind": "dm"}, f"person:{OWNER}", CH, OWNER)
    assert not allowed({"user_id": OWNER, "platform": "discord", "channel_kind": "guild"}, f"person:{OWNER}", CH, OWNER)
    assert not allowed({"user_id": OWNER, "surface": "desk"}, "desk", CH, OWNER)               # not named
    assert not allowed({"user_id": OWNER}, "wake:12", CH, OWNER)                                # a wake-up
    assert not allowed(_dm(OTHER), f"person:{OTHER}", CH, OWNER)                                # someone else's DM
    assert not allowed({"user_id": "guest-voice", "voice": True, "speaker": {}}, "voice:x", CH, OWNER)
    assert not allowed({}, "", CH, OWNER)
    assert not allowed(_dm(), f"person:{OWNER}", frozenset(), OWNER)                            # off


def test_a_thread_name_a_caller_chose_opens_nothing():
    """Codex 12/05: an /ask caller naming a "discord:dm:..." thread got the vault."""
    assert not allowed({"user_id": OWNER}, "discord:dm:fake", CH, OWNER)
    assert not allowed({"user_id": OWNER}, "voice:beta", CH, OWNER)                             # no voice flag
    assert not allowed({"user_id": OWNER, "voice": True}, "voice:beta", CH, OWNER)              # no speaker verdict


def test_his_glasses_and_desk_are_their_own_surfaces_never_voice():
    """Codex 12/05: a lens turn carries the voice flag. They are 'lens' and 'desk', open only when named
    (owner 12/05 18:43: "both of those should open too")."""
    lens = {"user_id": OWNER, "voice": True, "surface": "lens"}
    desk = {"user_id": OWNER, "surface": "desk"}
    assert not allowed(lens, f"person:{OWNER}", CH, OWNER) and not allowed(desk, "desk", CH, OWNER)
    assert allowed(lens, f"person:{OWNER}", ALL, OWNER) and allowed(desk, "desk", ALL, OWNER)
    assert allowed(_voice(surface="lens"), f"person:{OWNER}", ALL, OWNER)       # spoken on the glasses: lens
    assert not allowed({"user_id": OTHER, "surface": "lens"}, f"person:{OTHER}", ALL, OWNER)
    assert not allowed({"user_id": OWNER, "surface": "panel"}, f"person:{OWNER}", ALL, OWNER)   # not named


def test_his_voice_only_shown_and_run_even_with_no_second_person():
    """Codex 12/05: an unsure clip was still shown the tool; 'my voice only' holds without a second person too."""
    unsure = _voice(**{VOICE_OWNER_ASSUMED_KEY: True})
    unsure["speaker"] = {"id": "unknown", "confidence": 0.3, "demoted": False}
    assert not allowed(unsure, f"person:{OWNER}", CH, OWNER)
    leans = dict(unsure, speaker={**unsure["speaker"], SPEAKER_LEANS_OWNER: True})
    assert allowed(leans, f"person:{OWNER}", CH, OWNER)
    fence = vault_reach_middleware(CH, OWNER)
    names = lambda r: [t.name for t in r.tools]
    offered = [SimpleNamespace(name="search_vault")]
    assert fence.wrap_model_call(_Req(unsure, f"person:{OWNER}", offered), names) == []
    ran = []
    out = fence.wrap_tool_call(_Req(unsure, f"person:{OWNER}", call={"name": "search_vault", "id": "v"}), ran.append)
    assert out.content == NOT_HERE and ran == []


class _Req:
    def __init__(self, identity, thread, tools=(), call=None):
        self.runtime = SimpleNamespace(config={"configurable": {"identity": identity, "thread_id": thread}})
        self.tools, self.tool_call = list(tools), call or {}

    def override(self, tools):
        r = _Req({}, "", tools, self.tool_call)
        r.runtime = self.runtime
        return r


def test_the_fence_hides_and_refuses_it_everywhere_else():
    fence = vault_reach_middleware(CH, OWNER)
    offered = [SimpleNamespace(name="search_vault"), SimpleNamespace(name="search_memory")]
    names = lambda r: [t.name for t in r.tools]
    assert fence.wrap_model_call(_Req(_dm(), f"person:{OWNER}", offered), names) == ["search_vault", "search_memory"]
    guild = {"user_id": OWNER, "platform": "discord", "channel_kind": "guild"}
    assert fence.wrap_model_call(_Req(guild, f"person:{OWNER}", offered), names) == ["search_memory"]
    ran = []
    out = fence.wrap_tool_call(_Req(guild, f"person:{OWNER}", call={"name": "search_vault", "id": "v"}), ran.append)
    assert out.content == NOT_HERE and ran == []
    fence.wrap_tool_call(_Req(guild, f"person:{OWNER}", call={"name": "search_memory", "id": "m"}), ran.append)
    fence.wrap_tool_call(_Req(_dm(), f"person:{OWNER}", call={"name": "search_vault", "id": "v"}), ran.append)
    assert len(ran) == 2


def test_his_voice_only_an_unsure_clip_must_lean_him():
    """His 12/05 'my voice only': search_vault follows his email's rule (owner_only)."""
    assert "search_vault" in OWNER_ONLY
    unsure = {"user_id": OWNER, "voice": True, VOICE_OWNER_ASSUMED_KEY: True, "speaker": {}}
    assert refusal_for(OWNER, "search_vault", unsure, unsure_voice=True) == UNSURE
    leans = {**unsure, "speaker": {SPEAKER_LEANS_OWNER: True}}
    assert refusal_for(OWNER, "search_vault", leans, unsure_voice=True) is None
    assert refusal_for(OWNER, "search_vault", {"user_id": OTHER}, unsure_voice=True) is not None
    assert refusal_for(OWNER, "search_vault", {"user_id": OWNER, "voice": True}, unsure_voice=True) is None


def test_the_main_graph_gets_it_only_with_the_switch_and_no_other_graph_does(monkeypatch):
    import aerys_v2.factory as factory
    import aerys_v2.hands_gate as hands
    from test_wakeups import gate_box, settings

    @tool("home_control")
    def home_control(operation: str, entity_id: str) -> str:
        """House."""
        return "done"

    box = gate_box()
    monkeypatch.setattr(hands, "hands_gate_for", lambda s: box.gate)
    monkeypatch.setattr(factory, "action_tools_for", lambda s, **kw: [home_control])
    monkeypatch.setattr(factory, "_action_engine", lambda s, tools: (
        GenericFakeChatModel(messages=iter([AIMessage(content="ok")])), factory.build_action_graph))
    url = "postgresql://u:p@localhost:1/aerys_v2"
    vault = dict(vault_query_url="http://vault.test:8395", vault_query_token="t" * 32)
    _, off = factory.action_stack_for(settings(database_url=url, **vault), "test")
    assert set(off.nodes["tools"].bound.tools_by_name) == {"home_control"}
    _, on = factory.action_stack_for(settings(database_url=url, wakeups=True, conversation_mode=True,
                                              vault_search_channels="discord_dm,voice", **vault), "test")
    # owner 12/06 21:45: reading a whole note rides with searching, everywhere search goes
    assert set(on.nodes["tools"].bound.tools_by_name) == {"home_control", "search_vault", "read_vault_note"}
    assert "search_vault" not in on.wake_graph.nodes["tools"].bound.tools_by_name
    assert "read_vault_note" not in on.wake_graph.nodes["tools"].bound.tools_by_name
    assert set(on.conversation_graph.nodes["tools"].bound.tools_by_name) == {"search_vault", "read_vault_note"}   # once each


def test_reading_a_whole_note_has_exactly_the_same_fence():
    """Owner 12/06 21:45: read_vault_note is his vault too: shown and run only where search_vault is, him only."""
    fence = vault_reach_middleware(CH, OWNER)
    offered = [SimpleNamespace(name="search_vault"), SimpleNamespace(name="read_vault_note"), SimpleNamespace(name="search_memory")]
    names = lambda r: [t.name for t in r.tools]
    assert fence.wrap_model_call(_Req(_dm(), f"person:{OWNER}", offered), names) == ["search_vault", "read_vault_note", "search_memory"]
    guild = {"user_id": OWNER, "platform": "discord", "channel_kind": "guild"}
    assert fence.wrap_model_call(_Req(guild, f"person:{OWNER}", offered), names) == ["search_memory"]
    ran = []
    out = fence.wrap_tool_call(_Req(guild, f"person:{OWNER}", call={"name": "read_vault_note", "id": "r"}), ran.append)
    assert out.content == NOT_HERE and out.name == "read_vault_note" and ran == []
    assert "read_vault_note" in OWNER_ONLY
