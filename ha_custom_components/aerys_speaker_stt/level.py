"""How loud a satellite's sentence arrived, as numbers (#330 / T-44: somebody in the next room is farther away).

Measure only: nothing decides on it. Numbers never words, and no audio is kept. No Home Assistant import here, so it can
be tested alone; no numpy and no audioop (gone in Python 3.13).

Trust neither number yet: the satellites raise a quiet voice themselves (automatic gain in their XMOS chip), so `speech`
says little about distance. `snr` survives a steady gain, but that one can move within a sentence. Only the same words
said near and far on each satellite will tell."""
from __future__ import annotations

import math
from array import array

FRAME_S = 0.03
#: Digital silence, and the least a clip needs to have both a voice and a pause in it.
FLOOR_DB, MIN_FRAMES = -96.0, 10


def _db(power: float) -> float:
    return max(FLOOR_DB, 10 * math.log10(power / 32768.0 ** 2)) if power > 0 else FLOOR_DB


def clip_level(pcm: bytes, rate: int) -> dict | None:
    """A PCM16 mono clip's numbers, dB below full scale: `speech` (its loud frames, 90th percentile), `noise` (its quiet
    ones, 10th), `snr` (the gap), `peak`, and `seconds`. None when it is too short to tell a voice from a pause."""
    size = max(1, int(rate * FRAME_S))
    samples = array("h")
    samples.frombytes(pcm[:len(pcm) // 2 * 2])
    frames = sorted(sum(x * x for x in samples[i:i + size]) / size
                    for i in range(0, len(samples) - size + 1, size))
    if len(frames) < MIN_FRAMES:
        return None
    speech, noise = _db(frames[int(.9 * (len(frames) - 1))]), _db(frames[int(.1 * (len(frames) - 1))])
    peak = max(max(samples), -min(samples))
    return {"speech": round(speech, 1), "noise": round(noise, 1), "snr": round(speech - noise, 1),
            "peak": round(_db(float(peak) ** 2), 1), "seconds": round(len(samples) / rate, 1)}
