"""Listen to the extracted UM66T: do the tones at its output pads fit the notes of "Für Elise", in pitch and in length?

    python benchmarks/um66t_melody.py projects/um66t-19l/output/design.json

The transistors get a clock and a power-on pulse, nothing else. The program knows no melody; the notes below are for
scoring only. They are the opening of the piece (Beethoven, WoO 59, public domain), with a length in sixteenths each.
Notes of the left hand and two low notes that the chip leaves out count for the note before them.
"""
import argparse
import json
import sys
from pathlib import Path
import re

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from desiliconizer.ir.model import Design
from desiliconizer.verify.sound import record

_A = "E5 D#5 E5 D#5 E5 B4 D5 C5 A4:4 E4 A4 B4:3 E4"
SCORE = (f"{_A} G#4 B4 C5:4 {_A} C5 B4 A4:3 B4 C5 D5 E5:3 G4 F5 E5 D5:3 F4 E5 D5 C5:4 D5 C5 B4:4 {_A} C5 B4 A4:4").split()
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def notes(score=SCORE):
    """[(semitones above C0, length in sixteenths)]"""
    out = []
    for n in score:
        name, sharp, octave, length = re.fullmatch(r"([A-G])(#?)(\d)(?::(\d))?", n).groups()
        out.append((STEP[name] + bool(sharp) + 12 * int(octave), int(length or 1)))
    return out


def compare(tones, want=None):
    """``tones``: [(start, length, frequency)]. Pitch counts within half a semitone, after one common shift for the clock.

    The chip repeats its melody and starts anywhere in it, depending on the state in which it wakes up. So the notes are
    compared from the place that fits best.
    """
    want = want or notes()
    if not len(tones):
        return dict(tones=0, notes=len(want))
    return max((_from(tones, want, k) for k in range(len(want))), key=lambda r: (r["right_pitch"] + r["right_length"], -r["starts_at_note"]))


def _from(tones, want, k):
    n = min(len(tones), len(want))
    pitch, length = np.array([want[(k + i) % len(want)] for i in range(n)], float).T
    heard = 12 * np.log2([f for _, _, f in tones[:n]])
    off = heard - pitch
    off = off - np.median(off)
    good = np.abs(off) < 0.5
    out = dict(tones=len(tones), notes=len(want), starts_at_note=k + 1, right_pitch=int(good.sum()), largest_error_in_semitones=None)
    if good.any():
        off = off - (off[good].max() + off[good].min()) / 2      # the clock is free, so the error is split evenly
        out["largest_error_in_semitones"] = round(float(np.abs(off[good]).max()), 2)
    start, own = np.array([q[:2] for q in tones[:n]]).T
    lasts = np.append(np.diff(start), np.inf)                    # up to the next note
    gap = np.median((lasts - own)[:-1]) if n > 1 else 0.0
    ends = np.array([(k + i) % len(want) == len(want) - 1 for i in range(n)])
    lasts = np.where(ends | ~np.isfinite(lasts), own + gap, lasts)              # behind the last note the chip pauses before it starts again
    unit = np.median(lasts / length)
    ratio = lasts / unit
    return {**out, "right_length": int((np.abs(ratio - length) < 0.25).sum()), "sixteenth_in_seconds": round(float(unit), 4)}


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("design"), a.add_argument("--clock", default="osc"), a.add_argument("--pulse", default="power_on")
    a.add_argument("--out", nargs="+", default=["out1", "out2"]), a.add_argument("--hz", type=float, default=44_830), a.add_argument("--seconds", type=float, default=30.4)
    a = a.parse_args()
    d = Design.from_json(open(a.design).read())
    net = {n.name: n.id for n in d.nets}
    r = record(d, net[a.clock], [net[n] for n in a.out], hz=a.hz, seconds=a.seconds, pulse=net[a.pulse])
    print(json.dumps(compare(r.tones()), indent=1))


if __name__ == "__main__":
    main()
