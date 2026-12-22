"""#343 off = byte-identical: the voice door, the turn row and both minds' prompts, captured from eec14ec.

The golden file (tests/fixtures/house_room_off_golden.json) was written by running this file on a fresh copy of
eec14ec, the live code before the house room existed. With VOICE_HOUSE_ROOM off (the default), every case here must
still produce exactly those bytes: who the door says spoke, which thread the line goes to, the turn row it records,
and the prompts both minds build around a real voice_room_block.

Regenerate only on purpose:  PYTHONPATH=src:tests python -m house_room_off_cases > tests/fixtures/house_room_off_golden.json
Placeholder ids, names and text only.
"""

from __future__ import annotations

import json
import re
import sys

from langchain_core.messages import AIMessage, HumanMessage

OWNER = "11111111-1111-1111-1111-111111111111"
SAM = "22222222-2222-2222-2222-222222222222"

HIM = {"id": "chris", "confidence": 0.8}
SAM_SURE = {"id": "sam", "confidence": 0.8}
SAM_FAINT = {"id": "sam", "confidence": 0.3}
UNSURE_HIS = {"id": "unknown", "confidence": 0.31, "scores": {"chris": 0.31, "sam": 0.1}}
UNSURE_SAMS = {"id": "unknown", "confidence": 0.35, "scores": {"chris": 0.09, "sam": 0.35}}
UNSURE_NOBODY = {"id": "unknown", "confidence": 0.3, "scores": {"chris": 0.3, "sam": 0.28}}
STRAY = {"id": "unknown", "confidence": 0.1}

#: (label, speaker body or None for untagged, device, seconds after the previous line, extra body fields)
SCENES = [
    ("his named line", HIM, "office", 0, {}),
    ("stray clip carried from him", STRAY, "office", 20, {}),
    ("untagged clip carried from him", None, "office", 10, {}),
    ("unsure clip leaning him", UNSURE_HIS, "office", 5, {}),
    ("unsure clip leaning the household member", UNSURE_SAMS, "kitchen", 5, {}),
    ("unsure clip leaning nobody", UNSURE_NOBODY, "kitchen", 120, {}),
    ("household member named", SAM_SURE, "kitchen", 5, {}),
    ("household member under the floor", SAM_FAINT, "kitchen", 5, {}),
    ("stranger in the kitchen", STRAY, "kitchen", 5, {}),
    ("untagged in the kitchen", None, "kitchen", 5, {}),
    ("his lens untagged", None, "office", 200, {"surface": "lens"}),
    ("his ambient line", HIM, "office", 5, {"ambient": True}),
    ("household member ambient", SAM_SURE, "kitchen", 5, {"ambient": True}),
    ("stranger ambient", STRAY, "kitchen", 5, {"ambient": True}),
]


class PassGate:
    """An ambient gate that lets every judged line in (the door's own speaker checks still run first)."""

    def last_reply(self, device_id):
        return False, ""

    def judge(self, device_id, heard, *, strict=False):
        from aerys_v2.ambient import Verdict

        return Verdict(True, "test", 0.9)

    def replied(self, device_id, reply):
        pass


def _settings(**kw):
    from aerys_v2.config import Settings

    return Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER,
                    voice_speaker_persons=f"chris={OWNER},sam={SAM}", voice_speaker_min_confidence=0.5,
                    voice_ambient_people="sam", **kw)


def _norm_thread(thread: str) -> str:
    return re.sub(r":\d+-[0-9a-f]{6}$", ":SESSION", str(thread))


def door_outputs(**settings_kw) -> list:
    """Each scene through the real /ask door: (label, identity, thread, the turn row's identity-derived fields)."""
    from fastapi.testclient import TestClient

    from aerys_v2.transports.http_api import build_app
    from aerys_v2.turns import build_turn_row

    now = {"t": 1000.0}
    seen: list = []

    def ask(text, identity, thread_id):
        seen.append((dict(identity), thread_id))
        return "ok"

    client = TestClient(build_app(ask, "sekrit", owner_person_id=OWNER, settings=_settings(**settings_kw),
                                  guest_clock=lambda: now["t"], ambient_gate=PassGate(),
                                  heard_cue_fn=lambda *_: None))
    out = []
    for label, speaker, device, after, extra in SCENES:
        now["t"] += after
        body = {"text": "hello there", "thread_id": "voice:beta", "voice": True, "display_name": "Chris (Voice)",
                "device_id": device, **extra}
        if speaker is not None:
            body["speaker"] = speaker
        before = len(seen)
        client.post("/ask", json=body, headers={"Authorization": "Bearer sekrit"})
        if len(seen) == before:
            out.append({"scene": label, "asked": False})
            continue
        identity, thread = seen[-1]
        row = build_turn_row(thread_id=thread, identity=identity, input_text="hello there", latency_ms=None)
        keep = ("thread_id", "channel", "channel_id", "display_name", "person_id", "platform_identity", "degraded")
        out.append({"scene": label, "asked": True, "identity": identity, "thread": _norm_thread(thread),
                    "row": {k: _norm_thread(row[k]) if k == "thread_id" else row[k] for k in keep}})
    return out


def _norm_nonce(content):
    """The trailing layout fences the background with a fresh per-turn nonce: the one byte run that must differ."""
    if isinstance(content, str):
        return re.sub(r"\b(bg|in)-[0-9a-f]{8}\b", r"\1-NONCE", content)
    if isinstance(content, list):
        return [{**part, "text": _norm_nonce(part["text"])} if isinstance(part, dict) and "text" in part else part
                for part in content]
    return content


class Recorder:
    def __init__(self):
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return AIMessage(content="reply")


def graph_outputs() -> dict:
    """Both minds' prompts for voice identities, with the REAL voice_room_block over a fake satellite read."""
    from unittest import mock

    from aerys_v2.factory import build_action_graph, build_graph, set_owner_id

    set_owner_id(OWNER)
    clock = mock.patch("aerys_v2.factory._where_when_line", lambda *_: "\nCLOCK_SENTINEL")   # the wall clock moves
    clock.start()
    try:
        identities = {
            "his_voice": {"privacy_context": "private", "voice": True, "user_id": OWNER,
                          "display_name": "Chris (Voice)", "device_id": "office",
                          "speaker": {"id": "chris", "confidence": 0.8, "demoted": False}},
            "his_by_default": {"privacy_context": "private", "voice": True, "user_id": OWNER,
                               "display_name": "Chris (Voice)", "device_id": "office", "voice_owner_assumed": True,
                               "speaker": {"id": "unknown", "confidence": 0.1, "demoted": False, "carried": True}},
            "guest_voice": {"privacy_context": "private", "voice": True, "user_id": "voice-guest",
                            "display_name": "Guest (Voice)", "device_id": "kitchen",
                            "speaker": {"id": "unknown", "confidence": 0.1, "demoted": True}},
        }
        out = {}
        for kind in ("action", "chat"):
            for trailing in (False, True):
                for name, identity in identities.items():
                    model = Recorder()
                    kwargs = dict(context_fn=lambda pid, q, priv="public": f"KNOWLEDGE[{pid}|{priv}]",
                                  voice_room_fn=lambda cid: f"Chris (Voice): earlier in {cid}\nAerys: Sure.",
                                  context_trailing=trailing)
                    if kind == "action":
                        graph = build_action_graph(model, "SOUL", [], overlay="OVERLAY", **kwargs)
                    else:
                        graph = build_graph(model, "SOUL", **kwargs)
                    config = {"configurable": {"thread_id": f"golden-{kind}-{name}-{trailing}", "identity": identity}}
                    prior = [HumanMessage(content="earlier", id="e1"), AIMessage(content="earlier reply", id="e2")]
                    graph.invoke({"messages": [*prior, HumanMessage(content="hello there", id="h1")]}, config)
                    key = f"{kind}:{'trailing' if trailing else 'head'}:{name}"
                    out[key] = [[{"type": m.type, "content": _norm_nonce(m.content)} for m in prompt]
                                for prompt in model.prompts]
        return out
    finally:
        clock.stop()
        set_owner_id(None)


def golden() -> dict:
    return {"door_guest": door_outputs(), "door_owner_mode": door_outputs(voice_unknown_speaker="owner"),
            "graphs": graph_outputs()}


if __name__ == "__main__":
    json.dump(golden(), sys.stdout, indent=1, sort_keys=True, ensure_ascii=False, default=str)
    sys.stdout.write("\n")
