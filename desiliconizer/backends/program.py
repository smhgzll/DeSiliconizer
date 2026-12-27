"""A mask ROM that can be given another content: which places it has, and what they mean.

In such a ROM every place holds a transistor, and the metal ties its gate either to a line that selects it or to the wire
that keeps it off. To write a bit is to draw that short piece of metal to the other side, as the factory did for every melody.

Where the places are and what they mean is told by ``program.json`` in the folder of the project. It is no result of the
extraction: ``benchmarks/um66t_program.py`` makes it with positions given by hand and measures the meaning on the extracted
transistors. Positions are in pixels of the photograph, so the file outlives a new analysis.

    {"about": "...",
     "roms": {"notes": {"x": [...], "y": [...]}, "tones": {"x": [...], "y": [...]}},     places are counted row by row
     "slots": [[place of bit 0, ...], ...],            in the order of play
     "tone_bits": 4,                                   the first bits of a slot choose the tone, the others the length
     "lengths": {"00": 1, ...}, "unit": 30720,         clock edges
     "tones": {"0010": [place of bit 0, ...], ...},    "silent": ["0000", ...],
     "counts": [...],                                  clock cycles in half a period, for every value of the bits of a tone
     "address": [[x, y], ...], "order": [62, 61, ...]}     gates on the nets that count the slots, and what they count in the order of play
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SLACK = 3                                                  # units that the metal in the photo may lie beside its row; rows are 11 apart
PAD, HIGH, NECK = 10, 6, 3                                 # units: gate metal of a place, and the wire that ties it


def load(project):
    f = Path(project.folder) / "program.json" if getattr(project, "folder", None) else None
    return json.loads(f.read_text()) if f and f.exists() else None


def place(r, layout, said):
    """Find the places in the standard layout, draw them alike, and give every place a finger of a transistor of its own.

    ``layout.cells`` becomes [(transistor, finger, x0, y0, side of the line, x of the line, x of the other wire, net of the line, bit)]
    in the order of the file: first all places of the first ROM. Raises ValueError where the die does not look as described.
    """
    d, g = r.design, layout.grid
    vdd, gnd = d.vdd, d.gnd
    kind = {t.id: t for t in d.transistors}
    boxes = [(t.id, k, b) for t in d.transistors for k, b in enumerate(t.parts)]
    at = np.array([b for _, _, b in boxes], float)
    upright = [(q[1], q[2], q[3], q[4], q[0]) for q in layout.metal if q[3] - q[1] <= 4 and q[4] - q[2] > 30]
    cells, fingers, gone = [], {}, []
    for name, rom in said["roms"].items():
        xs, ys = rom["x"], rom["y"]
        ox, oy = g.offset(float(np.mean(xs)), float(np.mean(ys)))
        for y in ys:
            row = [np.flatnonzero((at[:, 0] - 6 <= x) & (x <= at[:, 2] + 6) & (at[:, 1] - 8 <= y) & (y <= at[:, 3] + 8)) for x in xs]
            tops = [b[1] for h in row if len(h) == 1 for b in layout.channels[boxes[h[0]][0]][boxes[h[0]][1]]]
            top = int(np.median(tops)) if tops else int(np.floor((y - oy) / g.unit - HIGH / 2 + 0.5))                # one height for the whole row
            for x, hit in zip(xs, row):
                if len(hit) != 1:
                    raise ValueError(f"{name}: {len(hit)} transistors at {x}, {y}")
                t, k, _ = boxes[hit[0]]
                t = kind[t]
                left = int(np.floor((x - ox) / g.unit - PAD / 2 + 0.5))
                rail = vdd if t.type == "pmos" else gnd
                mid = top + HIGH / 2
                side = [w for w in upright if w[1] <= mid <= w[3]]
                a = max((w for w in side if w[2] <= left + 2), default=None)
                b = min((w for w in side if w[0] >= left + PAD - 2), default=None)
                if a is None or b is None or (a[4] == rail) == (b[4] == rail):
                    raise ValueError(f"{name}: no line on one side and supply on the other at {x}, {y}")
                line, other = (b, a) if a[4] == rail else (a, b)
                if t.gate not in (line[4], other[4]):
                    raise ValueError(f"{name}: the gate at {x}, {y} is on neither wire")
                left = min(max(left, a[2] + 1), b[0] - PAD - 1)
                s = 1 if line is b else -1
                edge = lambda w: w[0] if w is b else w[2]                                             # noqa: E731
                f = fingers.setdefault(t.id, {})
                f.setdefault(k, []).append(len(cells))
                cells.append([t.id, k, left, top, s, edge(line), edge(other), line[4], int(t.gate == line[4])])
                gone.append((a[2], top - SLACK, b[0], top + HIGH + SLACK, a[0], b[2]))
    # the gate metal read from the photo gives way to that of the places
    keep = []
    for q in layout.metal:
        flat = q[4] - q[2] <= HIGH + 2 and any(q[2] >= c[1] and q[4] <= c[3] and q[1] < c[2] and q[3] > c[0] and q[4] > q[2] for c in gone)
        if not (flat and _between(q, gone)):
            keep.append(q)
    layout.metal = keep
    _clear(cells, keep, {t.id: vdd if t.type == "pmos" else gnd for t in d.transistors})
    # one finger for every place, also where one part of a transistor covers several
    for t, parts in fingers.items():
        out = []
        for k, f in enumerate(layout.channels[t]):
            if k not in parts:
                out.append(f)
                continue
            for c in parts[k]:
                x, y = cells[c][2:4]
                cells[c][1] = len(out)
                out.append([(x, y, x + PAD, y + HIGH, True)])
        layout.channels[t] = out
    layout.cells = [tuple(int(v) for v in c) for c in cells]
    return layout


def _clear(cells, metal, rail):
    """No metal may be left that would tie a gate to both sides once its bit is turned over."""
    for i, (t, _, x, y, s, line, other, net, _) in enumerate(cells):
        for bit, (end, own) in enumerate(((other, rail[t]), (line, net))):
            to_right = (s > 0) == bool(bit)
            box = (x, y, end, y + HIGH) if to_right else (end, y, x + PAD, y + HIGH)
            for q in metal:
                if q[0] != own and q[0] is not None and q[1] < box[2] and q[3] > box[0] and q[2] < box[3] and q[4] > box[1]:
                    raise ValueError(f"place {i}: metal of another net is in the way of its gate at {x}, {y}")


def address(r, said):
    """The nets that tell which slot is played, lowest bit first."""
    out = []
    for x, y in said.get("address", []):
        hit = {t.gate for t in r.design.transistors if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in t.parts)}
        if len(hit) != 1:
            return []                                      # the page then does not show where the melody is
        out.append(hit.pop())
    return out


def _between(q, gone):
    """Does this strip lie wholly on places and the wires beside them?"""
    x = q[1]
    row = sorted((c[4], c[5]) for c in gone if q[2] >= c[1] and q[4] <= c[3])
    for a, b in row:
        if a <= x < b:
            x = b
    return x >= q[3]


def content(said, cells):
    """The bits of every slot and the counts of every tone, as they are on the die."""
    bit = [c[8] for c in cells]
    slots = ["".join(str(bit[k]) for k in s) for s in said["slots"]]
    tones = {c: said["counts"][sum(bit[k] << i for i, k in enumerate(v))] for c, v in said["tones"].items()}
    return slots, tones
