"""Find out what the two ROMs of the UM66T mean, and write it to ``program.json`` for the melody editor of the browser page.

    python benchmarks/um66t_program.py projects/um66t-19l/output/design.json projects/um66t-19l/program.json

Given by hand: where the places of the ROMs lie in the photo, and the nets that ``um66t_readout.py`` drives. Everything else is
measured on the extracted transistors. Groups of places are turned over, and the outputs tell which place holds which bit of which
slot: ten runs number all 384 of them, nine more confirm it. Then the chip plays every tone and every length.
No melody is known here.
"""
import argparse
import copy
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import um66t_readout as U
from desiliconizer.ir.model import Design
from desiliconizer.verify.fast import trace
from desiliconizer.verify.sound import record

ROMS = dict(notes=dict(x=[3181, 3275, 3405, 3499, 3629, 3723, 3852, 3947, 4076, 4170, 4299, 4394, 4524, 4618, 4748, 4843],
                       y=[3547, 3594, 3690, 3738, 3802, 3849, 3949, 3997, 4060, 4107, 4206, 4253, 4317, 4365, 4464, 4510, 4576, 4623, 4723, 4770, 4835, 4881, 4979, 5027]),
            tones=dict(x=[2308, 2400, 2527, 2622, 2751, 2846, 2973, 3070, 3201, 3291, 3421, 3517, 3645, 3741, 3870, 3963],
                       y=[1845, 1953, 1992, 2099, 2134, 2241, 2280]))
HZ = 44_830                                                # any clock would do; only counts of its edges are kept


class Chip:
    def __init__(self, d):
        self.d, self.net = d, {n.name: n.id for n in d.nets}
        self.bits, self.clock, self.ready, (self.reset, self.general), watch, _ = U._setup(d)
        self.outs = watch[:6]
        self.at, self.line = {}, {}
        for rom, q in ROMS.items():
            for j, y in enumerate(q["y"]):
                for i, x in enumerate(q["x"]):
                    self.at[rom, i, j] = next(t for t in d.transistors if t.type == "pmos" and any(b[0] - 6 <= x <= b[2] + 6 and b[1] - 8 <= y <= b[3] + 8 for b in t.parts))
                    if self.at[rom, i, j].gate != d.vdd:
                        self.line[rom, i] = self.at[rom, i, j].gate
        self.own = {k: int(t.gate != d.vdd) for k, t in self.at.items()}

    def number(self, k):
        rom, i, j = k
        return i + 16 * j + (384 if rom == "tones" else 0)

    def wired(self, bit):
        """The design with other content: one transistor for every place."""
        share = {}
        for t in self.at.values():
            share[t.id] = share.get(t.id, 0) + 1
        q = copy.copy(self.d)
        q.transistors = [t for t in self.d.transistors if t.id not in share]
        q.transistors += [replace(t, id=10_000 + self.number(k), gate=self.line[k[:2]] if bit[k] else self.d.vdd, w=t.w / share[t.id], fingers=[]) for k, t in self.at.items()]
        return q

    def read(self, bit, steps=64):
        """[(address, bits)] in the order in which the counter takes them. The clock, two resets and the precharge come from outside."""
        idle = max(n.id for n in self.d.nets) + 1          # belongs to nothing; its edges only number the moments
        s = [("set", self.reset, 0), ("set", self.general, 1), ("set", self.clock, 0), ("set", self.ready, 1), ("clock", self.clock, 2), ("set", self.general, 0), ("set", self.reset, 1)]
        n, when = 2, []
        for _ in range(steps):
            s += [("set", self.ready, 0), ("clock", self.clock, 2), ("set", self.ready, 1), ("clock", idle, 2)]
            n += 4
            when.append(n - 1)
        t = trace(self.wired(bit), s, [*self.bits, *self.outs])
        value = lambda q, e: [v for i, v in t[q] if i <= e][-1]                                       # noqa: E731
        return [(sum(value(b, e) << k for k, b in enumerate(self.bits)), [value(o, e) for o in self.outs]) for e in when]

    def slots(self):
        """For every slot, in the order of play, the places of its six bits."""
        ks = [k for k in self.at if k[0] == "notes"]
        turn = lambda b, inv: {**self.own, **{k: self.own[k] ^ ((self.number(k) + 1 >> b & 1) ^ inv) for k in ks}}         # noqa: E731
        with ThreadPoolExecutor(6) as ex:
            base, *got = ex.map(self.read, [self.own] + [turn(b, i) for i in (0, 1) for b in range(9)])
        if len({a for a, _ in base}) != 64 or any([a for a, _ in g] != [a for a, _ in base] for g in got):
            raise SystemExit("the counter does not go through 64 addresses")
        self.order = [a for a, _ in base]
        out = []
        for s, (_, code) in enumerate(base):
            out.append([])
            for b in range(6):
                n, inv = (sum((g[s][1][b] != code[b]) << i for i, g in enumerate(got[a:a + 9])) for a in (0, 9))
                if n + inv != 511 or not n or self.own["notes", (n - 1) % 16, (n - 1) // 16] != code[b]:
                    raise SystemExit(f"bit {b} of slot {s} is not decided by one place")
                out[-1].append(n - 1)
        if len({k for s in out for k in s}) != 384:
            raise SystemExit("some places are without effect")
        return out

    def play(self, slots, codes, seconds):
        by = {self.number(k): k for k in self.at}
        bit = dict(self.own)
        for s, c in zip(slots, codes):
            for k, v in zip(s, c):
                bit[by[k]] = int(v)
        r = record(self.wired(bit), self.net["osc"], [self.net["out1"], self.net["out2"]], hz=HZ, seconds=seconds, pulse=self.net["power_on"])
        return [(round(a * 2 * HZ), round(n * 2 * HZ), HZ / f / 2) for a, n, f in r.tones()]


def count(value):
    """Clock cycles that the seven-bit register needs from this value to its end state: x7 + x6 + 1, end at six zeros."""
    s, n = [value >> k & 1 for k in range(7)], 1
    while any(s[:6]):
        s, n = s[1:] + [s[0] ^ s[1]], n + 1
    return n


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("design"), a.add_argument("out")
    a = a.parse_args()
    chip = Chip(Design.from_json(Path(a.design).read_text()))
    slots = chip.slots()
    print("every one of the 384 places decides one bit of one slot")
    # tones: column i of the second ROM belongs to code i, which the sound confirms below
    tones = {f"{i:04b}": [chip.number(("tones", i, j)) for j in range(7)] for i in range(16)}
    counts = [count(v) for v in range(128)]
    want = {c: counts[sum(chip.own["tones", i, j] << j for j in range(7))] for i, c in enumerate(tones)}
    codes = list(tones)
    with ThreadPoolExecutor(4) as ex:
        # every tone between two others that are not alike, and then the four lengths of one tone
        jobs = [ex.submit(chip.play, slots, [c for x in codes[k:k + 4] for c in (x + "00", "101000" if x != "1010" else "011100")] + ["000000"] * 40, 3.3) for k in range(0, 16, 4)]
        long = ex.submit(chip.play, slots, ["101000", "011100", "101001", "011100", "101010", "011100", "101011", "011100"] + ["000000"] * 40, 5.2)
        heard, long = [j.result() for j in jobs], long.result()
    first = min(q[0][0] for q in heard + [long])
    unit = round((long[1][0] - long[0][0]))
    silent = []
    for k, q in enumerate(heard):
        for i, c in enumerate(codes[4 * k:4 * k + 4]):
            t = [f for s, _, f in q if abs(s - first - 2 * i * unit) < 0.2 * unit]
            if not t:
                silent.append(c)
            elif abs(t[0] / want[c] - 1) > 0.01:
                raise SystemExit(f"tone {c}: heard a count of {t[0]:.1f}, expected {want[c]}")
    start = [s for s, _, _ in long]
    lengths = {c[4:]: round((start[2 * i + 1] - start[2 * i]) / unit) for i, c in enumerate(["101000", "101001", "101010", "101011"])}
    unit = round((start[7] - start[0]) / (sum(lengths.values()) + 3))
    print("silent", silent, "lengths", lengths, "unit", unit, "clock edges")
    # where to find the nets that count the slots: the middle of a gate on each
    gate = [next(t for t in chip.d.transistors if t.gate == b).parts[0] for b in chip.bits]
    address = [[(b[0] + b[2]) // 2, (b[1] + b[3]) // 2] for b in gate]
    out = dict(about="Places given by hand, meaning measured on the extracted transistors by benchmarks/um66t_program.py", roms=ROMS, slots=slots, tone_bits=4,
               lengths=lengths, unit=unit, tones={c: v for c, v in tones.items() if c not in silent}, silent=silent, counts=counts,
               address=address, order=chip.order)
    Path(a.out).write_text("{" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in out.items()) + "}\n")


if __name__ == "__main__":
    main()
