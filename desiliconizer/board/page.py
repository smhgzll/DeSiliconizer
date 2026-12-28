"""The finished board for the browser page: ``board.js`` next to the other files of the page, drawn by ``boardview.js``.

Only plain figures leave here: where parts, tracks and names lie, and which net of the chip each piece of copper belongs to. The page
colours them with the levels of the chip it runs. Shapes of the parts are drawn by the page; KiCad's 3D models are not used.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .footprints import foot
from .layout import HOLE, SCREW, SLOT, GRID, TRACK, VIA
from .pcb import LABELS

NAME = "board.js"
HEAD = """// The chip as a circuit board of single parts, written by `desiliconizer board`. All lengths in 1/100 mm, y down.
// nets: [net of the chip or 0 if only the board has it, name]; feet: [name, body x0 y0 x1 y1, pads [x, y, w, h, hole], names of the pads];
// parts: [name, kind, value, foot, x, y, quarter turns clockwise, nets of the pads, transistors of the chip, note]; tracks: [net, 0 top or 1 bottom, x, y, x, y, ...];
// vias: [net, x, y]; signs: [name of a block, height of the letters, box].
"""


def mark(d):
    """Belongs to one reading of a chip: a board drawn from another one is not shown."""
    return hashlib.sha256(json.dumps([[t.id, t.type, t.gate, t.source, t.drain] for t in d.transistors]).encode()).hexdigest()[:12]


def keep(d, out):
    """Before the page is written: a board that does not belong to this design goes. Returns the file."""
    file = Path(out) / NAME
    if not file.exists() or f'"mark":"{mark(d)}"' not in file.read_text(encoding="utf-8")[:2000]:
        file.write_text("// No board has been drawn for this chip yet: run `desiliconizer board`.\nvar board = null;\n", encoding="utf-8")
    return file


def _lines(tracks, c):
    """Tracks that go on from each other as one line: [net, layer, x, y, x, y, ...]"""
    ends, out = defaultdict(list), []
    todo = {i: (n, k, (c(x0), c(y0)), (c(x1), c(y1))) for i, (n, k, x0, y0, x1, y1) in enumerate(tracks)}
    for i, (n, k, a, z) in todo.items():
        ends[n, k, a].append(i), ends[n, k, z].append(i)
    while todo:
        i, (n, k, a, z) = todo.popitem()
        line = [a, z]
        for _ in range(2):                         # onwards from its end, then from its beginning
            while True:
                j = next((j for j in ends[n, k, line[-1]] if j in todo), None)
                if j is None:
                    break
                _, _, a, z = todo.pop(j)
                line.append(z if a == line[-1] else a)
            line.reverse()
        out.append([n, k, *(v for p in line for v in p)])
    return out


def data(d, q):
    """What ``board.js`` holds, for a design and its finished ``Layout``."""
    from ..backends.chipsim import numbering
    b, c = q.board, lambda mm: round(100 * mm)                                                     # noqa: E731
    chip, own = numbering(d), {n.id for n in d.nets}
    index = {n: i for i, n in enumerate(sorted(b.names))}
    where = {t.id: i for i, t in enumerate(d.transistors)}
    feet, notes = {}, {}
    for p in q.placed:
        feet.setdefault(foot(p.part).name, (len(feet), p.foot))
    parts = []
    for p in q.placed:
        net_of = {p.foot.pad(pin).number: index[n] for pin, n in p.part.pins.items()}
        label = LABELS.get(p.part.value, p.part.value if p.part.kind == "J" else "tune") if p.foot.through else ""
        parts.append([p.part.ref, p.part.kind, p.part.value, feet[p.foot.name][0], c(p.x), c(p.y), p.turn, [net_of.get(z.number, -1) for z in p.foot.pads],
                      [where[t] for t in p.part.origin if t in where], notes.setdefault(p.part.note, len(notes)), *([label.upper()] if label else [])])
    pins = {f.name: [next((k for k, v in f.pins if v == z.number), z.number) for z in f.pads] for _, f in feet.values()}
    return dict(
        mark=mark(d), name=b.name, w=c(q.width), h=c(q.height), thick=160, track=c(TRACK), via=[c(VIA), c(HOLE)], screw=c(SCREW), vdd=index[b.vdd], gnd=index[b.gnd],
        slot=[c(SLOT[0] * GRID), c(SLOT[1] * GRID)], notes=list(notes),
        nets=[[chip[n] if n in own else 0, str(b.names[n])] for n in sorted(b.names)],
        feet=[[f.name, *map(c, f.body), [[c(z.x), c(z.y), c(z.w), c(z.h), c(z.drill)] for z in f.pads], pins[f.name]] for _, f in feet.values()],
        signs=[[s, c(size), *map(c, box)] for s, size, *box in q.signs], screws=[[c(x), c(y)] for x, y in q.screws],
        parts=parts, vias=[[index[n], c(x), c(y)] for n, x, y in q.vias], tracks=[[index[n], *z] for n, *z in _lines(q.tracks, c)])


def write(d, q, out):
    """``board.js`` in the folder of the page. The next look at the page has the board."""
    body = data(d, q)
    rows = lambda v: "[\n" + ",\n".join(json.dumps(z, separators=(",", ":")) for z in v) + "\n]"      # noqa: E731
    text = HEAD + "var board = {" + ",\n".join(f'"{k}":{rows(v) if k in ("parts", "vias", "tracks", "nets") else json.dumps(v, separators=(",", ":"))}' for k, v in body.items()) + "};\n"
    file = Path(out) / NAME
    file.write_text(text, encoding="utf-8")
    return file
