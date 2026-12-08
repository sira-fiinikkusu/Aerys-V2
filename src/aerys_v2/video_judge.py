"""Jev looks at a video's frames and judges what Aerys said about it (#305; owner 12/07 09:59: "shouldnt we have a guardian
judge that checks to make sure the new statement is more accurate about the "video" before setting that? ... her new
comment could just be... nothing of substance which would harm the later lookup").

Jev (TypeSafe System One) sees the frames she watched (as images: Jev 1.14 takes pictures), the look's timeline text
(what was said, the sounds, the cuts) and her description; on a later look, her earlier description too. It answers
yes/no judgements; the decision is code (the TypeSafe rule). video_memory keeps her words only on a clear yes, and a
later look replaces earlier words only when Jev judges the new ones more accurate AND at least as detailed. Anything
else (Jev down, slow, unsure, a bad answer) is None: nothing changes.
"""
from __future__ import annotations

import base64
import logging
import math
from dataclasses import dataclass

log = logging.getLogger(__name__)

MODEL = "jev-1.14.0"
#: Off the turn (after her reply), so it can take longer than the in-turn judges; pictures make it slower.
TIMEOUT_S = 15.0
YES = 0.7
#: Per-question bars where measurement put the line elsewhere. "accurate", 12/07, real Jev, 3 judgements per note:
#: - his lights clip: correct notes 0.48-0.81; one planted error 0.02-0.42 (unlit walls 0.29-0.42, an invented dog
#:   0.08, snow 0.09-0.11, "sunny afternoon" 0.02; earlier a made-up "golden retriever" 0.02);
#: - 3 public test clips + his other lights clip, her model's notes: correct 0.39-0.83 (median 0.745); each rewritten
#:   with ONE small false detail ("three-car garage", a tentacle color, a camera move): 0.06-0.76 (median 0.585).
#: So "accurate" catches a wrong gist and invented things, NOT one small wrong detail (no bar separates those). 0.5
#: keeps most correct notes and refuses the gross errors; video_memory therefore puts only the gist in her memory.
BARS = {"accurate": 0.5}
#: Jev is shown EVERY frame she saw (Codex vmem r4: no cap of ours on the evidence for her memory; a look holds at
#: most 100 frames, the model's own limit). Real Jev took 48 and 100 frames and judged right in under a second.
#: Each side 280..1568 px (TypeSafe's limits, never resized for us): frames outside are left out, and logged.
MIN_SIDE, MAX_SIDE = 280, 1568
#: No length of ours (owner 12/07 19:42: "(a) would be nice", after Kael found his own 12,000-character cap meant a
#: 10-15 minute talky video was never judged, so never remembered). Jev is shown the whole timeline, her whole note and
#: her whole earlier words, never cut (Codex vmem r2 #1: the judge sees every word it approves); its own ceiling is
#: the only one, and frames and words SHARE it. Measured 12/07 (real frames at the look's 512 px, made-up speech):
#: 12 frames: 97,212 characters (~90 min of talk) judged, 130,027 refused; 43 frames: 33,033 (~30 min) judged;
#: 65 frames: 10,720 (~10 min) judged, 21,713 (~20 min) refused. A long video's overview look is at most 48 frames.
#: Jev's refusal ("max_tokens_exceeded") is TooLong here: said, not retried. Judging in pieces (owner's option b) is
#: not built; it waits on his call if real watches hit this.


class TooLong(Exception):
    """Jev's own limit: the timeline (with the frames) is more than it reads in one look."""


def _too_long(exc: BaseException) -> bool:
    """Jev's 'max_tokens_exceeded', read from the SDK error's own body (Codex vmem57 #2: the rendered text can carry
    only the message, e.g. '400 Input exceeds model context'), with the text as a fallback."""
    body = getattr(exc, "body", None)
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, dict) and detail.get("error_type") == "max_tokens_exceeded":
        return True
    return "max_tokens_exceeded" in str(exc)


def _noul(instructions: str, true: str, false: str) -> dict:
    return {"type": "noul", "instructions": instructions, "criteria": {"true": true, "false": false}}


ABOUT = ("`frame_1` ... `frame_N` are pictures taken across one video, in order; `timeline` is what was heard in it "
         "(speech, sounds) and where it cuts; `description` is what Aerys said about the video after watching it.")

QUESTIONS = {
    "describes": _noul(
        "Does `description` say what is in this video (what the frames show or what happens in it)?",
        "It names things that can be seen or heard in the video: the subject, the setting, what happens "
        "(\"the roofline is lit in warm white and the hedge has blue lights\").",
        "It is only a reaction, a thank-you, a question, or talk about something else (\"oh nice!\", \"love it\", "
        "\"want me to keep a still?\"), or it says she couldn't see or hear it."),
    "accurate": _noul(
        "Is everything `description` says about the video consistent with the frames and `timeline`?",
        "Every claim about the video matches what the frames show or what the timeline says.",
        "It states something about the video that the frames or the timeline contradict, or that isn't there "
        "(a wrong color, a wrong object, a person or event that doesn't appear)."),
}
LATER = {
    "more_accurate": _noul(
        "Compared with `earlier`, is `description` the more accurate account of this video (judged by the frames "
        "and `timeline`)?",
        "`description` gets the video right where `earlier` got it wrong, or both are right.",
        "`earlier` is more accurate, or `description` adds a mistake `earlier` didn't have."),
    "as_detailed": _noul(
        "Does `description` say at least as much specific about what is in this video as `earlier` does?",
        "It keeps the substance: the subject, the setting and the notable details are all there or better.",
        "It says less about the video than `earlier` (\"yep, same one\", a reaction, a shorter vaguer take)."),
}


@dataclass(frozen=True)
class Verdict:
    keep: bool
    scores: dict


def _score(v) -> float | None:
    return float(v) if (not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
                        and 0.0 <= v <= 1.0) else None


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a JPEG's frame header, or None (pure Python: her image has no Pillow)."""
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        length = int.from_bytes(data[i + 2:i + 4], "big")
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h, w = int.from_bytes(data[i + 5:i + 7], "big"), int.from_bytes(data[i + 7:i + 9], "big")
            return (w, h) if w and h else None
        i += 2 + length
    return None


MALFORMED = "malformed"


def fit_frame(b64: str) -> str | None:
    """The frame as it is when it's inside TypeSafe's limits (each side 280..1568 px; never resized for us), None
    when its size is outside them (left out, a documented exclusion), MALFORMED when it isn't a readable JPEG. The
    forge's frames are 512 px (overview) or 768 px (zoom) on the long edge."""
    try:
        size = jpeg_size(base64.b64decode(b64, validate=True))
    except Exception:
        return MALFORMED
    if not size:
        return MALFORMED
    if min(size) < MIN_SIDE or max(size) > MAX_SIDE:
        return None
    return b64


class VideoJudge:
    """judge(frames_b64, timeline, description, earlier=None) -> Verdict | None (None: unavailable; change nothing)."""

    def __init__(self, client: object, *, model: str = MODEL, timeout_s: float = TIMEOUT_S):
        self.client, self.model, self.timeout_s = client, model, timeout_s

    def __call__(self, frames: list[str], timeline: str, description: str, earlier: str | None = None) -> Verdict | None:
        if not str(description or "").strip():
            return None
        fitted = [fit_frame(b) for b in frames]                 # every frame she was given, before any sampling
        if MALFORMED in fitted:
            log.warning("video judge: %d of %d frames aren't readable JPEGs; not judged, nothing changes",
                        fitted.count(MALFORMED), len(fitted))
            return None
        usable = [f for f in fitted if f]
        if len(usable) < len(fitted):
            log.info("video judge: %d of %d frames left out (outside %d..%d px)", len(fitted) - len(usable),
                     len(fitted), MIN_SIDE, MAX_SIDE)
        shown = usable
        if not shown:
            log.warning("video judge: no frame within Jev's size limits; not judged, nothing changes")
            return None
        assets = {f"frame-{i}": {"type": "image", "format": "jpg", "data_base64": b} for i, b in enumerate(shown, 1)}
        state = {"about": ABOUT, "timeline": str(timeline or ""), "description": str(description),
                 **{f"frame_{i}": f"frame-{i}" for i in range(1, len(shown) + 1)}}
        questions = dict(QUESTIONS)
        if earlier:
            state["earlier"] = str(earlier)
            state["about"] += " `earlier` is what she said about the same video the last time she looked."
            questions.update(LATER)
        try:
            response = self.client.system_one(state=state, questions=questions, model=self.model,
                                              timeout=self.timeout_s,
                                              extra_headers={"TypeSafe-Danger-Zone-Images": "true"},
                                              extra_body={"assets": assets})
            scores = {q: _score(response.answers[q].noul) for q in questions}
        except Exception as exc:  # noqa: BLE001 -- unavailable means nothing changes
            if _too_long(exc):
                log.warning("video judge: more than Jev reads in one look (%d characters of timeline, %d frames)",
                            len(str(timeline or "")), len(shown))
                raise TooLong from None
            log.warning("video judge: Jev unavailable", exc_info=True)
            return None
        if any(v is None for v in scores.values()):
            log.warning("video judge: a bad score from Jev; nothing changes")
            return None
        return Verdict(keep=all(v >= BARS.get(q, YES) for q, v in scores.items()), scores=scores)


def video_judge_for(settings) -> VideoJudge | None:
    key = getattr(settings, "typesafe_api_key", None)
    if not key:
        return None
    try:
        from typesafe_sdk import RetryPolicy, TypeSafeClient

        client = TypeSafeClient(api_key=key.get_secret_value(), model=MODEL, timeout=TIMEOUT_S,
                                retry=RetryPolicy(max_retries=0))
    except Exception:  # noqa: BLE001
        log.warning("video judge unavailable (no TypeSafe SDK); videos won't enter her memory", exc_info=True)
        return None
    return VideoJudge(client)
