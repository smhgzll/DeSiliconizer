"""Draw a metal-gate CMOS die with a known netlist, in the look of a real micrograph.

Layout style: nets are horizontal wires, transistors are vertical diffusion strips below
them. Where a wire is a strip's gate it widens and the diffusion is interrupted; where it
is a source or drain there is a contact; everywhere else the strip just passes under.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .circuits import Circuit

NF, PF, PD, ND = range(4)
STRIP, WIRE, GATE, PITCH_X, PITCH_Y, MARGIN = 40, 18, 38, 92, 84, 150
TIE_DY, STUB = 50, 32               # strap distance from its gate; diffusion shown past the last contact


@dataclass
class SynthDie:
    image: np.ndarray
    classes: np.ndarray                 # class map without metal
    metal: np.ndarray
    transistors: list                   # (type, gate, source, drain)
    devices: list                       # same order: (type, x, y) of each channel
    seeds: list = field(default_factory=list)
    net_points: dict = field(default_factory=dict)   # net -> (x, y) on its metal


def _order_rows(strips):
    """Wire order such that every strip meets its nets in sequence; repeats are allowed."""
    rows = []

    def fits(seq):
        for s in (seq, seq[::-1]):
            pos, used = -1, []
            for n in s:
                k = next((i for i in range(pos + 1, len(rows)) if rows[i] == n), None)
                if k is None:
                    break
                used.append(k)
                pos = k
            else:
                return used if s is seq else used[::-1]
        return None
    seqs = [[n for n in p if n not in ("*", "vdd", "gnd")] for _, p in strips]
    for s in sorted(seqs, key=len, reverse=True):
        while fits(s) is None:                      # extend by the part that is still missing
            best = s
            for k in range(len(s), 0, -1):
                if fits(s[:k]) is not None and fits(s[:k]) == sorted(fits(s[:k])):
                    best = s[k:]
                    break
            rows.extend(best)
    return rows, [fits(s) for s in seqs]


def render(c: Circuit, *, seed=0, noise=2.5, scratches=0) -> SynthDie:
    rng = np.random.default_rng(seed)
    rows, place = _order_rows(c.strips)
    strips = [(t, p, r) for (t, p), r in zip(c.strips, place)]
    first, jump = {}, []
    for i, n in enumerate(rows):                     # repeated wires of a net are joined below the metal
        if n in first:
            jump.append((first[n], i))
        first[n] = i
    P = [q for q in strips if q[0] == "pmos"]
    N = [q for q in strips if q[0] == "nmos"]
    nx = len(P) + len(jump) + len(N) + 1
    W, H = MARGIN * 2 + nx * PITCH_X + 60, MARGIN * 2 + len(rows) * PITCH_Y + 120
    cls = np.full((H, W), NF, np.uint8)
    metal = np.zeros((H, W), np.uint8)
    hide = np.zeros((H, W), np.uint8)                # no outline below gates
    wy = lambda r: MARGIN + 60 + r * PITCH_Y                                    # noqa: E731
    xwell = MARGIN + (len(P) + len(jump)) * PITCH_X + PITCH_X // 2
    cv2.rectangle(cls, (xwell, 60), (W - 60, H - 60), PF, -1)
    use = {i: [] for i in range(len(rows))}
    rings, rims, devices, bars, gate_boxes, spans = [], [], [], [], [], []

    def contact(x, r, kind):
        use[r].append(x)
        (rings if kind == ND else rims).append((x, wy(r)))

    def strip(x, typ, path, where):
        d = PD if typ == "pmos" else ND
        nets = [n for n in path if n not in ("*", "vdd", "gnd")]
        pos = dict(zip(range(len(nets)), where))
        k, down = 0, len(where) < 2 or where[0] < where[-1]
        seq = []
        for i, n in enumerate(path):
            if n in ("*", "vdd", "gnd"):
                seq.append((n, None))
            else:
                seq.append((n, pos[k]))
                k += 1
        real = [r for _, r in seq if r is not None]
        y0, y1 = wy(min(real)) - STUB, wy(max(real)) + STUB
        for end, i in ((0, 0), (1, len(seq) - 1)):
            if seq[i][0] in ("vdd", "gnd"):          # supply strap across the strip's end
                r = seq[1][1] if end == 0 else seq[-2][1]
                top = (end == 0) == down
                y = wy(r) - TIE_DY if top else wy(r) + TIE_DY
                y0, y1 = (y, y1) if top else (y0, y)
                bars.append((x, y))
        cv2.rectangle(cls, (x - STRIP // 2, y0), (x + STRIP // 2, y1), int(d), -1)
        for i, (n, r) in enumerate(seq):
            if r is None:
                continue
            if i % 2:                                # channel
                gate_boxes.append((x, wy(r), d))
                use[r].append(x)
                devices.append((typ, x, wy(r)))
            else:
                contact(x, r, d)
        spans.append((x, y0, y1))

    x = MARGIN + PITCH_X // 2
    for q in P:
        strip(x, *q)
        x += PITCH_X
    for a, b in jump:
        cv2.rectangle(cls, (x - STRIP // 2, wy(a) - STUB), (x + STRIP // 2, wy(b) + STUB), PD, -1)
        contact(x, a, PD)
        contact(x, b, PD)
        spans.append((x, wy(a) - STUB, wy(b) + STUB))
        x += PITCH_X
    x += PITCH_X
    order = P + N
    for q in N:
        strip(x, *q)
        x += PITCH_X
    points = {}
    for r, xs in use.items():
        y = wy(r)
        # A wire stops inside its last contact or goes on past the block, as on real dies.
        # It also covers every strip it passes: real diffusion is hardly ever far from metal
        # (2-3 % of its area lies more than 33 px away on the reference die).
        # A wire that only passes a strip must clear it, or its end would look like a contact.
        clear = STRIP // 2 + 18
        over = [q for q, a, b in spans if a < y < b and q not in xs]
        a, b = (min([min(xs) - 7] + [q - clear for q in over]), max([max(xs) + 7] + [q + clear for q in over])) if r % 3 == 0 else (MARGIN - 40, W - MARGIN + 40)
        cv2.rectangle(metal, (a, y - WIRE // 2), (b, y + WIRE // 2 - 1), 1, -1)
        points.setdefault(rows[r], ((min(xs) + max(xs)) // 2, y))
    for x, y, d in gate_boxes:
        cv2.rectangle(metal, (x - STRIP // 2 - 9, y - GATE // 2), (x + STRIP // 2 + 9, y + GATE // 2 - 1), 1, -1)
        cv2.rectangle(cls, (x - STRIP // 2, y - 17), (x + STRIP // 2, y + 17), int(NF if d == PD else PF), -1)
        cv2.rectangle(hide, (x - STRIP // 2 - 6, y - GATE // 2 + 1), (x + STRIP // 2 + 6, y + GATE // 2 - 2), 1, -1)
    for x, y in bars:
        cv2.rectangle(metal, (x - 26, y - 9), (x + 26, y + 8), 1, -1)
    img = _paint(cls, metal, hide, rings, rims, rng, noise)
    truth = []
    c2 = Circuit(c.name)
    c2.strips = [(t, p) for t, p, _ in order]
    truth = c2.transistors()
    die = SynthDie(img, cls, metal, truth, devices, [], points)
    die.seeds = _seeds(cls, metal)
    for _ in range(scratches):
        x, y = rng.integers(MARGIN, W - MARGIN), rng.integers(MARGIN, H - MARGIN)
        cv2.line(die.image, (int(x), int(y)), (int(x + rng.integers(-60, 60)), int(y + rng.integers(-60, 60))), (110, 120, 120), 3)
    return die


def _paint(cls, metal, hide, rings, rims, rng, noise):
    t = json.loads((Path(__file__).parent / "colours.json").read_text())
    knots, mu = np.array(t["knots"]), np.array(t["lab"])
    H, W = cls.shape
    m = cv2.morphologyEx(metal, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    dist = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    grid = np.arange(0, 121)
    lut = np.stack([[np.interp(grid, knots, mu[k, :, ch]) for ch in range(3)] for k in range(4)])     # 4 x 3 x 121
    di = np.minimum(dist, 120).astype(int)
    lab = lut[cls, :, di].astype(np.float32) + np.array([0, 128, 128], np.float32)
    edge = np.zeros((H, W), np.uint8)
    edge[:, 1:] |= cls[:, 1:] != cls[:, :-1]
    edge[1:] |= cls[1:] != cls[:-1]
    edge[hide > 0] = 0
    line = cv2.GaussianBlur(cv2.dilate(edge, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.2)
    lab[..., 0] -= 62 * np.minimum(line, 1)
    lab[..., 1] += 3 * np.minimum(line, 1)
    top = np.zeros_like(lab)
    top[..., 0], top[..., 1], top[..., 2] = 246, 129, 134
    top[..., 0] -= 34 * np.minimum(line, 1)          # outlines stay faintly visible on the metal
    for x, y in rings:
        for r, v in ((8, 40),):
            cv2.circle(top, (int(x), int(y)), r, (246 - v, 131, 131), 2, cv2.LINE_AA)
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)[..., None]
    rim = np.exp(-((dist - 3.2) / 2.0) ** 2) * (m == 0)
    lab[..., 0] -= 46 * rim
    mark = np.zeros((H, W), np.float32)
    for x, y in rims:                                # p+ contacts show only as a darker rim beside the wire
        for s in (-1, 1):
            yy = y + s * (WIRE // 2 + 4)
            cv2.ellipse(mark, (int(x), int(yy)), (8, 4), 0, 0, 360, 1.0, -1)
    lab[..., 0] -= 26 * cv2.GaussianBlur(mark, (0, 0), 1.5)
    lab = lab * (1 - a) + top * a
    lab = cv2.GaussianBlur(lab, (0, 0), 0.9)
    g = rng.normal(0, 1, (H, W, 1)).astype(np.float32)
    lab += cv2.GaussianBlur(g, (0, 0), 0.8)[..., None] * noise * 2
    lab += rng.normal(0, 0.6, lab.shape).astype(np.float32)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _seeds(cls, metal, per_class=6, size=16):
    """Colour samples a person would mark, taken from the known class map."""
    out = []
    free = cv2.erode((metal == 0).astype(np.uint8), np.ones((11, 11), np.uint8))
    for k, name in enumerate(("NF", "PF", "PD", "ND")):
        ok = cv2.erode(((cls == k) & (free > 0)).astype(np.uint8), np.ones((size + 7, size + 7), np.uint8))
        ys, xs = np.nonzero(ok)
        if not len(ys):
            continue
        near = cv2.distanceTransform(1 - metal, cv2.DIST_L2, 3)[ys, xs]
        o = np.argsort(near)
        pick = o[np.linspace(0, len(o) * 0.95, per_class).astype(int)]
        for i in pick:
            x, y = int(xs[i]), int(ys[i])
            out.append(dict(box=[x - size // 2, y - size // 2, x + size // 2, y + size // 2], cls=name))
    return out
