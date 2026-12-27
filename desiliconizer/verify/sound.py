"""What an output of the chip sounds like: the bare transistors run, and the voltage at the pads becomes a WAV file.

Nothing about notes or lengths is known here. The frequency of an analog oscillator cannot be read from a photo, so the
clock is given by the user; it sets pitch and tempo together, not the relation between the notes.
"""
from __future__ import annotations

import wave
from dataclasses import dataclass

import numpy as np

from .fast import trace

PULSE = 16                 # clock edges that the power-on pulse lasts


@dataclass
class Recording:
    pads: list             # for every pad [(edge, value), ...]
    edges: int
    hz: float              # clock cycles per second

    @property
    def seconds(self):
        return self.edges / (2 * self.hz)

    def tones(self, least=4, slack=0.02):
        """[(start in s, length in s, frequency)] of the first pad: stretches in which its period stays the same."""
        up = np.array([e for e, v in self.pads[0] if v], float)
        if len(up) < 2:
            return []
        gap, out, a = np.diff(up), [], 0
        for i in range(1, len(gap) + 1):
            if i == len(gap) or abs(gap[i] - gap[a]) > slack * gap[a]:
                if i - a >= least:
                    out.append((up[a] / (2 * self.hz), (up[i] - up[a]) / (2 * self.hz), 2 * self.hz / float(np.mean(gap[a:i]))))
                a = i
        return out

    def samples(self, rate=44100, level=0.5):
        """Mean voltage between the pads (or of the only one) in every sample, without its slow part."""
        step = 2 * self.hz / rate                            # clock edges per sample
        grid = np.arange(int(self.edges / step) + 1) * step
        x = np.zeros(max(len(grid) - 1, 0))
        for sign, ev in zip((1.0, -1.0), self.pads):
            t = np.array([e for e, _ in ev] + [self.edges], float)
            area = np.r_[0.0, np.cumsum(np.diff(t) * np.array([v for _, v in ev], float))]
            x += sign * np.diff(np.interp(grid, t, area)) / step
        if not len(x):
            return x.astype(np.int16)
        k = rate // 25                                       # a loudspeaker passes no direct current
        run = np.cumsum(np.r_[0.0, np.pad(x, (k, k), "edge")])
        x = x - (run[2 * k:] - run[:-2 * k])[:len(x)] / (2 * k)
        return np.round(x / max(np.abs(x).max(), 0.05) * level * 32767).astype(np.int16)

    def save(self, path, rate=44100):
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes(self.samples(rate).astype("<i2").tobytes())
        return path


def named(d, said):
    """The nets that a project names for its sound, ``{"net", "hz", "pulse", "outputs"}``, as ids. ValueError if one is missing."""
    if not said.get("net") or not said.get("hz") or not said.get("outputs"):
        raise ValueError("the clock net, its frequency and the output pad or pads must be named")
    nets = {str(n.id): n.id for n in d.nets} | {n.name: n.id for n in d.nets}
    missing = [n for n in (said["net"], said.get("pulse"), *said["outputs"]) if n and n not in nets]
    if missing:
        raise ValueError(f"no such net: {', '.join(missing)} (names can be given in the GUI; they count from the next analysis on)")
    return dict(clock=nets[said["net"]], hz=float(said["hz"]), pulse=nets[said["pulse"]] if said.get("pulse") else None,
                outputs=[nets[n] for n in said["outputs"]])


def record(d, clock, outputs, *, hz, seconds, pulse=None, compiled=True) -> Recording:
    """Let the chip run from its clock alone. ``pulse``: a net that is high for a moment at power-on."""
    if not 1 <= len(outputs) <= 2:
        raise ValueError("one output pad, or the two between which a loudspeaker lies")
    edges = int(2 * hz * seconds)
    script = [("set", clock, 0), ("clock", clock, edges)] if pulse is None else [
        ("set", pulse, 1), ("set", clock, 0), ("clock", clock, PULSE), ("set", pulse, 0), ("clock", clock, edges)]
    got = trace(d, script, outputs, compiled=compiled)
    skip = PULSE if pulse is not None else 0
    pads = []
    for n in outputs:
        before = [v for e, v in got[n] if e <= skip][-1]
        pads.append([(0, before), *((e - skip, v) for e, v in got[n] if e > skip)])
    return Recording(pads, edges, hz)
