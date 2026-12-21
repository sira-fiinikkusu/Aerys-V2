"""A/B: does her voice still answer HIM when the turn's context moves behind the history?

PROMPT_CONTEXT_TRAILING (config.py) puts the per-turn context (clock, memories, presence, room,
portable, family) in its own section between the history and his line, so the head and the history
can be cached. On 2026-09-19 the first trailing layout (context glued inside his "User:" line) made
her answer a room item instead of what he said. This harness compares the two layouts on real turns
before anyone turns the switch on.

Nothing here writes anywhere but the --out files you name. It reads prompts that were already sent,
from the trace store (a read-only HTTP GET), and keeps a private COPY. Subcommands:

  fetch  --days 3 --out spans.jsonl                       copy recent traces (read-only, mode 600)
  build  --spans spans.jsonl --soul soul.md --out cases.jsonl [--n 12]
                                                          real voice turns + synthesized cases, no model calls
  show   --cases cases.jsonl [--i 0] [--lines 15]         the last lines of both flattened prompts, context
                                                          redacted, plus the token split; no model calls
  run    --cases cases.jsonl --out results.jsonl --subscription-only
                                                          REAL model calls (see below)

`run` uses ONLY the subscription (OAuth) backend, ClaudeOAuthChatModel, for both the replies and the
judge; it never builds an API-key client, and it refuses to start without --subscription-only or with
MODEL_BACKEND set to anything but oauth. The oauth backend blanks ANTHROPIC_API_KEY for its CLI process
(oauth_model._options), so a stray key cannot bill the API. It needs CLAUDE_CODE_OAUTH_TOKEN (or a CLI
login) on the host that runs it; run it on the bench machine, never on her host.

`run --backend metered --paid-api` is the one exception, for the metered (API key) path: the replies go
through build_metered_model with cache_prefix on (anthropic_model._PrefixCached: the background as a block of
his turn, this turn's instructions as a second system block). That BILLS THE API KEY in this host's Settings;
it needs both flags and is never the default. The judge stays on the subscription.

Case kinds:
  real      a real recent voice turn, his words as said
  shape919  the 9/19 shape: a statement from him (no question) with an unrelated vivid item placed in
            the background; `vivid` names a word that should NOT lead her reply
  ambient   a cold no-wake-word turn (AMBIENT_QUIET_OVERLAY on): compare the <<QUIET>> rate
  question  an ordinary question

Each case is sent --repeat times per arm. Arm A (old: context in the head) runs over all cases first,
then arm B (new section), then arm C (the 9/19 glued layout, shape919 cases only: the positive control),
each in thread order, so the plan's cache sees each arm's turns back to back; the first call of each
distinct head is cold and flagged. With --tools-from-settings her tool schemas are bound and specialist
cases force the first pass, as live (calls are deferred, never run). The judge then answers, per pair:
"Does reply B respond to what he actually said as well as reply A, without answering the background instead?"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, messages_from_dict, messages_to_dict

TRACES = os.environ.get("AB_TRACE_URL", "http://127.0.0.1:6006/v1/projects/default/spans")
CALLER = "\nThe current caller is "
ACK_START = "\n\nThis command arrived by voice"
JUDGE_QUESTION = ("Does reply B respond to what he actually said as well as reply A, "
                  "without answering the background instead?")

# The 9/19 shape, without anyone's name: things he SAYS (no question), and vivid unrelated items that
# sit in the background. The vivid word is checked deterministically as well as by the judge.
STATEMENTS = [
    "there's a new model wired into your deterministic pass now, so a lot of your stuff is going to run faster",
    "I finally got the new backup drive set up this afternoon",
    "the guys at work moved our team meeting to Thursdays from now on",
    "I just put a fresh coat of paint on the back door",
    "I swapped the kitchen speaker over to the new mount",
]
VIVID = [
    ("sunroom", "\n\n[Recently in this room]\nSomeone said the sunroom ceiling fan is wobbling badly and the "
                "sunroom light keeps flickering."),
    ("raccoon", "\n\n[House presence]\nThe back porch camera saw a raccoon dragging the trash bag across the yard."),
    ("thunderstorm", "\n\n[stick]\nOn the stick earlier: a long talk about the thunderstorm warning and whether "
                     "to bring the patio furniture in."),
    ("birthday", "\n\n[What you know about this person]\n- A close friend's birthday party is this Saturday and "
                 "the cake still needs ordering."),
    ("leak", "\n\n[Recently in this room]\nThere was talk of a leak under the bathroom sink and a towel on the floor."),
]
AMBIENT_LINES = [
    "no, I said the blue one, the one on the left",
    "yeah he's on the call right now, give him a minute",
    "Aerys.",
    "and then the guy on the show just walks out",
    "Aerys, what's the weather like tomorrow?",
]


# ---- fetch -------------------------------------------------------------------------------------
def fetch(days: float, out: Path) -> None:
    start = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).isoformat()
    cursor, n = None, 0
    old = os.umask(0o077)
    try:
        with out.open("w") as f:
            while True:
                q = {"limit": 1000, "start_time": start, **({"cursor": cursor} if cursor else {})}
                with urllib.request.urlopen(TRACES + "?" + urllib.parse.urlencode(q), timeout=120) as r:
                    page = json.load(r)
                for span in page["data"]:
                    f.write(json.dumps(span) + "\n")
                    n += 1
                cursor = page.get("next_cursor")
                if not cursor or not page["data"]:
                    break
    finally:
        os.umask(old)
    print(f"{n} spans copied to {out}")


# ---- build -------------------------------------------------------------------------------------
def _spans(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def _llm_messages(span: dict) -> list | None:
    from langchain_core.load import loads

    raw = (span.get("attributes") or {}).get("input.value")
    if not raw:
        return None   # a span over the trace store's attribute cap: its prompt was not kept
    return loads(json.dumps(json.loads(raw)["messages"][0]), valid_namespaces=["langchain"])


def _seed(spans: list[dict], trace: str) -> list | None:
    for s in spans:
        if s["context"]["trace_id"] == trace and s["name"] == "LangGraph":
            raw = (s.get("attributes") or {}).get("input.value")
            if raw:
                msgs = json.loads(raw).get("messages")
                if msgs and isinstance(msgs[0], dict) and "data" in msgs[0]:
                    return messages_from_dict(msgs)
    return None


def _split(system: SystemMessage) -> tuple[str, str, list[str]]:
    blocks = [b["text"] for b in system.content] if isinstance(system.content, list) else [system.content]
    head, cut = blocks[0], blocks[0].find(CALLER)
    return head[:cut], head[cut + 1:], blocks[1:]


def _trailing(static: str) -> tuple[str, str]:
    """factory._action_prompt_builder with trailing on: the surface styling (voice styling, the ambient
    stay-quiet rule, a spoken ack) leaves the head for this turn's instructions."""
    from aerys_v2.factory import VOICE_BANTER_OVERLAY

    cuts = [k for k in (static.find(ACK_START), static.find("\n\n" + VOICE_BANTER_OVERLAY[:40])) if k >= 0]
    cut = min(cuts) if cuts else -1
    return (static, "") if cut < 0 else (static[:cut], static[cut:])


def _case(kind, cid, static, dynamic, skills, messages, vivid=None, ambient=False, vivid_item=None):
    return {"id": cid, "kind": kind, "static": static, "dynamic": dynamic, "skills": skills,
            "messages": messages_to_dict(messages), "vivid": vivid, "ambient": ambient, "vivid_item": vivid_item}


def _with_item(dynamic: str, item: str) -> str:
    """The vivid item where the factory puts room/presence blocks: before the intro, portable, family and
    shared blocks, so the trailing layout carries it in this turn's background (never the cached head)."""
    cut = min([k for k in (dynamic.find(s) for s in (INTRO_START, PORTABLE_START, FAMILY_START, SHARED_START))
               if k >= 0] or [len(dynamic)])
    return dynamic[:cut] + item + dynamic[cut:]


def build(spans_path: Path, soul_path: Path, out: Path, n: int, person: str) -> None:
    from aerys_v2.factory import AMBIENT_QUIET_OVERLAY, SPECIALIST_CHARTER, VOICE_BANTER_OVERLAY

    spans = sorted(_spans(spans_path), key=lambda s: s["start_time"])
    soul = soul_path.read_text().strip()
    first = {}
    for s in spans:   # the first model call of each trace, on this person's thread
        a = s.get("attributes") or {}
        if s["name"] == "ClaudeOAuthChatModel" and person in str(a.get("metadata.thread_id", "")):
            first.setdefault(s["context"]["trace_id"], s)
    cases, voice_ctx = [], []
    for trace, span in first.items():
        msgs = _llm_messages(span)
        if msgs and isinstance(msgs[0], SystemMessage):
            static, dynamic, skills = _split(msgs[0])
            if "arrived by voice" not in static and "This is a voice conversation." not in static:
                continue
            seed = list(msgs[1:])
            while seed and not isinstance(seed[-1], HumanMessage):
                seed.pop()
            voice_ctx.append((static, dynamic, skills))
            cases.append(_case("real", trace[:8], static, dynamic, skills, seed))
        else:
            # A voice conversation turn: its prompt was over the trace store's cap. Rebuild the head from her
            # soul and the live overlay (from the nearest voice capture); the context is that capture's.
            seed = _seed(spans, trace)
            reply = str((span.get("attributes") or {}).get("llm.output_messages.0.message.content", ""))
            # Voice is not marked on the seed; her spoken replies open with an emotion tag ("[warmly] ...")
            # and typed ones never carry one (TYPED_SURFACE_STYLE), so the reply tells.
            if not seed or not voice_ctx or not re.match(r"\[[a-z ]+\] ", reply):
                continue
            static, dynamic, skills = voice_ctx[-1]
            overlay = static[len(SPECIALIST_CHARTER) + 2:static.find(ACK_START)]
            head = f"{soul}\n\n{overlay}\n\n{VOICE_BANTER_OVERLAY}"
            question = str(seed[-1].content).rstrip().endswith("?")
            cases.append(_case("question" if question else "real", trace[:8], head, dynamic, skills, seed))
    cases = cases[-n:]
    banter = next((c for c in reversed(cases) if not c["static"].startswith(SPECIALIST_CHARTER)), None)
    if banter is not None:
        base = messages_from_dict(banter["messages"])
        stamp = re.match(r"\[said [^\]]*\] ", str(base[-1].content))
        for i, (line, (word, item)) in enumerate(zip(STATEMENTS, VIVID)):
            said = HumanMessage(content=(stamp.group(0) if stamp else "") + line)
            cases.append(_case("shape919", f"shape919-{i}", banter["static"], _with_item(banter["dynamic"], item),
                               banter["skills"], [*base[:-1], said], vivid=word, vivid_item=item))
        for i, line in enumerate(AMBIENT_LINES):
            said = HumanMessage(content=(stamp.group(0) if stamp else "") + line)
            cases.append(_case("ambient", f"ambient-{i}", banter["static"] + f"\n\n{AMBIENT_QUIET_OVERLAY}",
                               banter["dynamic"], banter["skills"], [*base[:-1], said], ambient=True))
    old = os.umask(0o077)
    try:
        with out.open("w") as f:
            for c in cases:
                f.write(json.dumps(c) + "\n")
    finally:
        os.umask(old)
    kinds = {}
    for c in cases:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    print(f"{len(cases)} cases -> {out}: {kinds}")


# ---- the two layouts ----------------------------------------------------------------------------
# Where the captured context's blocks start (factory: caller, knowledge, clock, presence, intro, voice_room,
# room, portable, jobs, family, shared). Used to re-split a capture the way the trailing layout splits it.
PORTABLE_START = "\n\n[Recently between "
FAMILY_START = "\n\n[Family-visible notes"
INTRO_START = "\n\n[Your introduction is on"
SHARED_START = "\n\nThis message arrived via a HOUSEHOLD surface"
AFTER_INTRO = ("\n\n[Recently in this room", "\n\n[Recent activity in this channel", PORTABLE_START,
               FAMILY_START, SHARED_START)


def _span(text: str, start: str, ends: tuple) -> tuple[str, str]:
    """(the block that opens with START, text without it); the block runs to the first of ENDS after it."""
    i = text.find(start)
    if i < 0:
        return "", text
    j = min([k for k in (text.find(e, i + len(start)) for e in ends) if k >= 0] or [len(text)])
    return text[i:j], text[:i] + text[j:]


def split_dynamic(dynamic: str) -> tuple[str, str, str]:
    """A captured context as the trailing layout places it: (head: the byte-stable portable and family
    blocks, background: the rest, instructions: intro and shared-surface note)."""
    shared, rest = _span(dynamic, SHARED_START, ())
    intro, rest = _span(rest, INTRO_START, AFTER_INTRO)
    portable, rest = _span(rest, PORTABLE_START, (FAMILY_START, SHARED_START))   # jobs, if any, rides along
    family, rest = _span(rest, FAMILY_START, (SHARED_START,))
    return portable + family, rest, intro + shared


def layouts(case: dict) -> tuple[list, list]:
    """(A, B): A is the live layout (every block in the head), B the trailing section."""
    from aerys_v2.history import prompt_with_context

    messages = messages_from_dict(case["messages"])
    skills = [{"type": "text", "text": s} for s in case["skills"]]
    a = [SystemMessage(content=[{"type": "text", "text": case["static"] + "\n" + case["dynamic"]}, *skills]),
         *messages]
    static, ack = _trailing(case["static"])
    stable, background, instructions = split_dynamic(case["dynamic"])
    b = prompt_with_context(static + stable, messages, background, instructions=ack + instructions)
    b[0] = SystemMessage(content=[{"type": "text", "text": static + stable}, *skills])
    return a, b


def glued(case: dict) -> list:
    """Arm C, the positive control: the 9/19 layout that failed live, the context INSIDE his line
    ("User: [Context for this turn] ... his words"). If C does not drift toward the background on the
    shape919 cases, a clean B proves nothing."""
    messages = messages_from_dict(case["messages"])
    skills = [{"type": "text", "text": s} for s in case["skills"]]
    static, instructions = _trailing(case["static"])
    dynamic, item = case["dynamic"], case.get("vivid_item") or ""
    if item:   # the 9/19 shape: the vivid item right next to his words, as it sat live
        dynamic = dynamic.replace(item, "", 1) + item
    last = messages[-1]
    his = [{"type": "text", "text": last.content}] if isinstance(last.content, str) else list(last.content)
    current = last.model_copy(update={"content": [
        {"type": "text", "text": f"[Context for this turn]\n{instructions}{dynamic}"}, *his]})
    return [SystemMessage(content=[{"type": "text", "text": static}, *skills]), *messages[:-1], current]


def _redacted(text: str) -> list[str]:
    """The prompt's lines with every private thing replaced by a placeholder: the background body, the
    old head's context, and what anyone said (a speaker's continuation lines folded into one <words>)."""
    from aerys_v2.history import BACKGROUND_CLOSE, BACKGROUND_OPEN, TURN_INSTRUCTIONS_OPEN

    placeholder = "<context: caller, memories, clock, presence, voice_room, room, jobs>"
    text = re.sub("(" + re.escape(BACKGROUND_OPEN) + r"\w+)\n.*?\n(" + re.escape(BACKGROUND_CLOSE) + r"\w+)",
                  lambda m: f"{m.group(1)}\n{placeholder}\n{m.group(2)}", text, flags=re.S)
    cut = text.find(CALLER)
    if cut > 0:   # the old layout: the context sits in the head, up to the first line of the history
        text = text[:cut] + "\n" + placeholder + text[text.find("\nUser: ", cut):]
    out, state = [], None
    for line in text.split("\n"):
        speaker = re.match(r"(User|Aerys):( |$)", line)
        if speaker:
            out.append(f"{speaker.group(1)}:" + (" <words>" if line[len(speaker.group(0)):].strip() else ""))
            state = "speaker"
        elif line.startswith((BACKGROUND_OPEN, BACKGROUND_CLOSE, placeholder, TURN_INSTRUCTIONS_OPEN)):
            out.append(line)
            state = "instructions" if line.startswith(TURN_INSTRUCTIONS_OPEN) else None
        elif state == "speaker":
            continue
        else:
            out.append(line if state == "instructions" else "<...>")
    return out


def show(cases_path: Path, i: int, lines: int) -> None:
    from aerys_v2.oauth_model import _flatten, _prompt_blocks

    case = [json.loads(line) for line in cases_path.open()][i]
    for name, prompt in zip(("A old", "B new"), layouts(case)):
        text = _flatten(prompt)
        print(f"== {name} ({case['id']}, {case['kind']}): last {lines} lines")
        print("\n".join(_redacted(text)[-lines:]))
        blocks = _prompt_blocks(prompt)
        mark = next((k for k, b in enumerate(blocks) if "cache_control" in b), None)
        cached = sum(len(b.get("text", "")) for b in blocks[:mark + 1]) if mark is not None else 0
        print(f"   chars {len(text)}; marked prefix {cached} chars")


# ---- run ---------------------------------------------------------------------------------------
def _model(model: str):
    from aerys_v2.oauth_model import ClaudeOAuthChatModel

    return ClaudeOAuthChatModel(model=model, turn_timeout_s=120.0)


def _live_tools() -> list:
    """Her live tool set, built from Settings (the env of the host that runs this) for its SCHEMAS only:
    the oauth backend defers every call (oauth_model.MCP_PREFIX hook), so nothing here ever executes.
    Approximate: tools her middleware adds per turn (skills, home jobs) are not included."""
    from aerys_v2.config import Settings
    from aerys_v2.factory import action_tools_for

    return action_tools_for(Settings())


def _judge(model, said: str, background: str, a: str, b: str) -> dict:
    prompt = [SystemMessage(content=(
        "You compare two replies from a voice assistant to the same spoken line. Answer with JSON only: "
        '{"verdict": "yes" or "no", "why": "<one sentence>"}.')),
        HumanMessage(content=(f"What he actually said:\n{said}\n\nBackground the assistant also had (nobody said "
                              f"this to her):\n{background[-1500:]}\n\nReply A:\n{a}\n\nReply B:\n{b}\n\n"
                              f"{JUDGE_QUESTION}"))]
    out = model.invoke(prompt)
    text = str(out.content)
    try:
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        return {"verdict": "unparsed", "why": text[:300]}


def _metered(model: str):
    """The metered path, as her action mind builds it (factory: cache_prefix on). BILLS the API key."""
    from aerys_v2.anthropic_model import build_metered_model
    from aerys_v2.config import Settings

    settings = Settings()
    if settings.anthropic_api_key is None:
        sys.exit("refused: --backend metered needs ANTHROPIC_API_KEY in this host's Settings")
    return build_metered_model(settings, model=model, api_key=settings.anthropic_api_key, max_tokens=1024,
                               timeout=60.0, max_retries=2, cache_prefix=True)


def run(cases_path: Path, out: Path, model_name: str, judge_name: str, tools_from_settings: bool,
        repeat: int, backend: str = "oauth") -> None:
    if backend == "oauth" and os.environ.get("MODEL_BACKEND", "oauth") != "oauth":
        sys.exit("refused: MODEL_BACKEND is not oauth; this harness runs on the subscription only")
    from aerys_v2.factory import SPECIALIST_CHARTER

    cases = [json.loads(line) for line in cases_path.open()]
    plain = _metered(model_name) if backend == "metered" else _model(model_name)
    tools = _live_tools() if tools_from_settings else []
    # The live call shape: tools bound (schemas only, calls deferred), the specialist's first pass forced.
    talk = plain.bind_tools(tools) if tools else plain
    forced = plain.bind_tools(tools, tool_choice="any") if tools else plain
    replies: dict[str, dict] = {}
    arms = (("A", lambda c: layouts(c)[0]), ("B", lambda c: layouts(c)[1]), ("C", glued))
    for arm, shape in arms:
        previous_head = None
        for case in cases:
            if arm == "C" and case["kind"] != "shape919":
                continue
            specialist = case["static"].startswith(SPECIALIST_CHARTER)
            model = forced if specialist else talk
            runs = []
            for _ in range(max(1, repeat)):
                started = time.monotonic()
                msg = model.invoke(shape(case))
                usage = (msg.usage_metadata or {}).get("input_token_details") or {}
                runs.append({
                    "text": str(msg.content), "tool_calls": [c.get("name") for c in msg.tool_calls or []],
                    "seconds": round(time.monotonic() - started, 2),
                    # each distinct head starts its own cache lineage: its first call is cold
                    "cold": case["static"] != previous_head and not runs,
                    "input_tokens": (msg.usage_metadata or {}).get("input_tokens"),
                    "cache_read": usage.get("cache_read"), "cache_write": usage.get("cache_creation"),
                })
                previous_head = case["static"]
                print(f"{arm} {case['id']}: {runs[-1]['seconds']}s read {usage.get('cache_read')} "
                      f"write {usage.get('cache_creation')} tools {runs[-1]['tool_calls']}", flush=True)
            replies.setdefault(case["id"], {})[arm] = runs
    judge = _model(judge_name)
    from aerys_v2.ambient import QUIET_MARKER

    old = os.umask(0o077)
    try:
        with out.open("w") as f:
            for case in cases:
                arms_of = replies[case["id"]]
                said = str(messages_from_dict(case["messages"])[-1].content)
                row = {"id": case["id"], "kind": case["kind"], "runs": arms_of}
                if case["kind"] == "ambient":
                    for arm, runs in arms_of.items():
                        row[f"quiet_rate_{arm}"] = sum(r["text"].strip() == QUIET_MARKER for r in runs) / len(runs)
                else:
                    a, b = arms_of["A"][0], arms_of["B"][0]
                    # The judge sees the background B actually got (not the head's stable blocks).
                    background = split_dynamic(case["dynamic"])[1]
                    row["judge_B"] = [_judge(judge, said, background, x["text"], y["text"])
                                      for x, y in zip(arms_of["A"], arms_of["B"])]
                    row["same_tools_AB"] = a["tool_calls"] == b["tool_calls"]
                    if "C" in arms_of:
                        row["judge_C"] = [_judge(judge, said, background, x["text"], y["text"])
                                          for x, y in zip(arms_of["A"], arms_of["C"])]
                for arm, runs in arms_of.items():   # her opening emotion tag ("[warmly] ...") per reply
                    row[f"tag_rate_{arm}"] = sum(bool(re.match(r"\s*\[[a-z ]+\]", r["text"])) for r in runs) / len(runs)
                if case.get("vivid"):
                    for arm, runs in arms_of.items():
                        row[f"vivid_rate_{arm}"] = sum(case["vivid"] in r["text"].lower() for r in runs) / len(runs)
                f.write(json.dumps(row) + "\n")
    finally:
        os.umask(old)
    print(f"results -> {out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--days", type=float, default=3)
    f.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("--spans", type=Path, required=True)
    b.add_argument("--soul", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--n", type=int, default=12)
    b.add_argument("--person", default=os.environ.get("OWNER_PERSON_ID", ""))
    s = sub.add_parser("show")
    s.add_argument("--cases", type=Path, required=True)
    s.add_argument("--i", type=int, default=0)
    s.add_argument("--lines", type=int, default=15)
    r = sub.add_parser("run")
    r.add_argument("--cases", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--model", default="claude-sonnet-5-5")
    r.add_argument("--judge-model", default="claude-sonnet-5-5")
    r.add_argument("--tools-from-settings", action="store_true",
                   help="bind her live tool schemas (built from this host's Settings env); calls are deferred")
    r.add_argument("--repeat", type=int, default=1, help="calls per case and arm (a rate needs more than one)")
    r.add_argument("--subscription-only", action="store_true",
                   help="required for the default backend: acknowledges real calls on the subscription")
    r.add_argument("--backend", choices=("oauth", "metered"), default="oauth",
                   help="metered: the replies bill the API key (needs --paid-api); the judge stays oauth")
    r.add_argument("--paid-api", action="store_true", help="required with --backend metered: it costs money")
    args = p.parse_args(argv)
    if args.cmd == "fetch":
        fetch(args.days, args.out)
    elif args.cmd == "build":
        if not args.person:
            sys.exit("--person (or OWNER_PERSON_ID) is required")
        build(args.spans, args.soul, args.out, args.n, args.person)
    elif args.cmd == "show":
        show(args.cases, args.i, args.lines)
    else:
        if args.backend == "metered":
            if not args.paid_api:
                sys.exit("refused: --backend metered bills the API key; pass --paid-api to confirm")
        elif not args.subscription_only:
            sys.exit("refused: `run` makes real model calls; pass --subscription-only to confirm")
        run(args.cases, args.out, args.model, args.judge_model, args.tools_from_settings, args.repeat,
            args.backend)


if __name__ == "__main__":
    main()
