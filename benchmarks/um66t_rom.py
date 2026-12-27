"""Compare the extracted UM66T melody ROM with bits read by hand. For scoring only.

The reference is Ken Shirriff's gist (https://gist.github.com/shirriff/b06676f3a909dec01a373cf7d1903611).
It states no licence, so it is not included: save its text and pass the file with --rom.
The positions below describe where this ROM lies in the photo; the extraction never sees them.
"""
import ast
import re
from collections import Counter

import numpy as np

ROWS = [y for y in range(30) if y not in (2, 7, 12, 17, 22, 27)]              # gist rows without spacers
Y = [3547, 3594, 3690, 3738, 3802, 3849, 3949, 3997, 4060, 4107, 4206, 4253, 4317, 4365, 4464, 4510, 4576, 4623, 4723, 4770, 4835, 4881, 4979, 5027]
BOX = (2950, 3540, 4960, 5030)


def columns(metal):
    """x of the vertical lines, and of the two gate columns in each group of three lines."""
    x0, y0, x1, y1 = BOX
    line = metal[y0:y1, x0:x1].mean(0) > 0.62
    e = np.flatnonzero(np.diff(np.r_[0, line.astype(int), 0]))
    wires = [(a + b) // 2 + x0 for a, b in zip(e[::2], e[1::2]) if 6 < b - a < 40]
    wires = [w for w in wires if w > 3120]
    ovals = [(wires[i] + wires[i + 1]) // 2 for g in range(8) for i in (3 * g, 3 * g + 1)]
    return wires, ovals


def read(r):
    """{(column, row): "L", "R", "open", "both" or "missing"} from the extracted circuit.

    Every ROM gate is wired to the line on its left or on its right: that is the bit. Dirt can
    split a gate, so a piece of it on the same metal beside the middle counts; see ``split``.
    """
    lbl, metal = r.raw.metal_lbl, r.features.metal
    x1 = BOX[2]
    wires, ovals = columns(metal)
    net = {i: n.id for n in r.design.nets for i in n.metal}
    gates = [s for s in r.raw.sites if s.kind == "gate" and 3100 < s.box[0] < x1 and 3500 < s.box[1] < 5060]

    def side(m, x, y):
        out = ""
        for w, name in (([w for w in wires if w < x - 30][-1], "L"), ([w for w in wires if w > x + 30][0], "R")):
            q = [net.get(int(v)) for v in lbl[max(y - 60, 0):y + 60:3, w - 3:w + 4:3].ravel() if v]
            q = [v for v in q if v is not None]
            if q and Counter(q).most_common(1)[0][0] == net.get(m):
                out += name
        return {"": "open", "LR": "both"}.get(out, out)

    seen = {}
    for j, y in zip(ROWS, Y):
        for i, x in enumerate(ovals):
            hit = _gates_at(gates, lbl, x, y)
            seen[i, j] = side(hit[0].metal, x, y) if hit else "missing"
    return seen


def _gates_at(gates, lbl, x, y, *, beside=30):
    row = [s for s in gates if s.box[1] - 8 <= y <= s.box[3] + 8]
    return ([s for s in row if s.box[0] + 4 <= x <= s.box[2] - 4]
            or [s for s in row if s.box[0] - beside <= x <= s.box[2] + beside and s.metal == lbl[y, int(x)]])


def split(r):
    """Number of ROM places where only a piece of the gate beside its middle was found."""
    lbl, gates = r.raw.metal_lbl, [s for s in r.raw.sites if s.kind == "gate"]
    full = lambda x, y: any(s.box[0] + 4 <= x <= s.box[2] - 4 and s.box[1] - 8 <= y <= s.box[3] + 8 for s in gates)      # noqa: E731
    return sum(bool(_gates_at(gates, lbl, x, y)) and not full(x, y) for y in Y for x in columns(r.features.metal)[1])


def written(r):
    """Number of ROM places with a transistor in the netlist, on the gate net of the metal there."""
    lbl, net = r.raw.metal_lbl, {i: n.id for n in r.design.nets for i in n.metal}
    parts = [(b, t.gate) for t in r.design.transistors for b in t.parts]
    return sum(any(b[1] - 8 <= y <= b[3] + 8 and b[0] - 30 <= x <= b[2] + 30 and g == net.get(int(lbl[y, int(x)])) for b, g in parts)
               for y in Y for x in columns(r.features.metal)[1])


def read_metal(r):
    """The same from the metal mask alone: on which side does the metal over a gate reach a line?"""
    m = r.features.metal[BOX[1]:BOX[3], BOX[0]:BOX[2]]
    wires, ovals = columns(r.features.metal)
    out = {}
    for j, y in zip(ROWS, Y):
        for i, x in enumerate(ovals):
            row = r.features.metal[y - 6:y + 7]
            a, b = [w for w in wires if w < x - 30][-1], [w for w in wires if w > x + 30][0]
            on = "".join(n for n, q in (("L", row[:, a:x]), ("R", row[:, x:b])) if q.min(1).mean() > 0.5)
            out[i, j] = {"": "open", "LR": "both"}.get(on, on)
    return out


def score(r, path):
    bits = ast.literal_eval(re.search(r"bits = (\{.*?\})", open(path).read(), re.S).group(1))
    seen = read(r)
    want = {(i, j): "L" if int(bits.get(f"{2 * i + 1},{j}", 0)) else "R" for i, j in seen}
    return Counter("right" if v == want[k] else "wrong" if v in ("L", "R") else v for k, v in seen.items())
