"""The schematic as SVG, and the neighbourhood of one net for the desktop program.

The files show the sheets of ``sheets.py``. The rest of this module draws the view of the desktop program:

Signals flow left to right by logic depth. Nearby connections are drawn as wires, distant
ones as named labels, which keeps large designs legible. Every element carries ``data-net``
or ``data-gate`` so that viewers can link it to the die photograph.
"""
from __future__ import annotations

from html import escape

from ..recon.model import REASONS
from . import backend, drawing, net_names, write_text

CSS = """text{font:11px 'DejaVu Sans Mono',monospace;fill:#1d2733}.t{font-size:10px;fill:#5b6877}.g{fill:#fff;stroke:#1d2733;stroke-width:1.4}
.k{fill:#eef4ff;stroke:#2457a6;stroke-width:1.4}.f{fill:#eefaf0;stroke:#1c7a3d;stroke-width:1.6}.c{fill:#fff4e5;stroke:#b45f06;stroke-width:1.4;stroke-dasharray:4 3}
.w{fill:none;stroke:#4a5b6e;stroke-width:1.1}.low{stroke:#c0392b}"""
COL, ROW = 210, 26


def _nodes(m):
    """One drawable node per explained net: (net, kind, inputs, confidence)."""
    out, masters = [], {f.master for f in m.flops.values()}
    ins = lambda *cs: sorted({v for q in cs for c in q for v, _ in c})                # noqa: E731
    for n, c in m.comb.items():
        out.append((n, c.kind, ins(c.on1, c.on0), c.conf))
    for n, f in m.flops.items():
        out.append((n, "DFF", list(dict.fromkeys(f.inputs)), f.conf))
    for n, k in m.keep.items():
        if n not in m.flops and n not in masters:
            out.append((n, "LATCH" if k.static else "CHARGE", ins(k.on1, k.on0), k.conf))
    return out


def svg(d, m, nets=None, title=None):
    nm = net_names(d)
    nodes = {n: (k, i, c) for n, k, i, c in _nodes(m) if nets is None or n in nets}
    level = {}
    for _ in range(len(nodes) + 1):                              # depth from registers and inputs
        moved = False
        for n, (k, ins, _) in nodes.items():
            want = 1 if k in ("DFF", "LATCH", "CHARGE") else 1 + max((level.get(v, 0) for v in ins if v in nodes and v != n), default=0)
            want = min(want, 12)
            if want > level.get(n, 0):
                level[n], moved = want, True
        if not moved:
            break
    used = sorted({v for _, ins, _ in nodes.values() for v in ins if v not in nodes})
    cols: dict = {}
    for n in sorted(nodes, key=lambda n: (level[n], min(nodes[n][1], default=0), n)):
        cols.setdefault(level[n], []).append(n)
    split, x, pos, height = [], 170, {}, 60
    for lv in sorted(cols):                                      # tall columns are folded
        for i in range(0, len(cols[lv]), 26):
            split.append(cols[lv][i:i + 26])
    for col in split:
        y = 50
        for n in col:
            h = max(ROW, 13 * len(nodes[n][1]) + 10)
            pos[n] = (x, y, h, len([c for c in split if c is col]))
            y += h + 22
        height = max(height, y)
        x += COL
    colno = {n: i for i, c in enumerate(split) for n in c}
    y, body = 50, []
    cut_y = {}
    for v in used:
        why = REASONS.get(m.cuts.get(v), "not shown here")
        cls = "c" if v in m.cuts else "g"
        body.append(f'<g id="net{v}" data-net="{v}"><title>{escape(nm[v])}: {escape(why)}</title><rect class="{cls}" x="20" y="{y}" width="84" height="18" rx="9"/>'
                    f'<text x="28" y="{y + 13}">{escape(nm[v][:11])}</text></g>')
        cut_y[v] = y + 9
        y += 24
    height = max(height, y)
    for n, (k, ins, conf) in nodes.items():
        x0, y0, h, _ = pos[n]
        cls = {"DFF": "f", "LATCH": "k", "CHARGE": "k"}.get(k, "g") + (" low" if conf < 0.7 else "")
        g = [f'<g id="net{n}" data-net="{n}"><title>{escape(nm[n])} = {k}({", ".join(escape(nm[v]) for v in ins)}), confidence {conf:.2f}</title>', _shape(k, cls, x0, y0, h)]
        g.append(f'<text x="{x0 + 104}" y="{y0 + h / 2 - 4}">{escape(nm[n])}</text><path class="w" d="M{x0 + 92} {y0 + h / 2}h34"/>')
        for i, v in enumerate(ins):
            yi = y0 + (i + 1) * h / (len(ins) + 1)
            near = v in pos and colno[v] == colno[n] - 1
            if near:
                xs, ys = pos[v][0] + 126, pos[v][1] + pos[v][2] / 2
                xm = xs + 6 + (v * 7) % 40
                g.append(f'<path class="w" data-net="{v}" d="M{xs} {ys}H{xm}V{yi}H{x0}"/>')
            elif v in cut_y and colno[n] == 0:
                xm = 110 + (v * 5) % 40
                g.append(f'<path class="w" data-net="{v}" d="M104 {cut_y[v]}H{xm}V{yi}H{x0}"/>')
            else:
                g.append(f'<path class="w" d="M{x0 - 10} {yi}h10"/><text class="t" data-net="{v}" text-anchor="end" x="{x0 - 12}" y="{yi + 3}">{escape(nm[v])}</text>')
        body.append("".join(g) + "</g>")
    head = title or f"{d.name}: {len(m.comb)} gates, {len(m.flops)} registers, {len(m.keep) - 2 * len(m.flops)} other storage nodes, {len(m.cuts)} unexplained nets"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{x + 20:.0f}" height="{height + 20:.0f}" viewBox="0 0 {x + 20:.0f} {height + 20:.0f}"><style>{CSS}</style>'
            f'<rect width="100%" height="100%" fill="#fbfcfd"/><text x="20" y="24" font-weight="bold">{escape(head)}</text>'
            f'<text class="t" x="20" y="38">green: register, blue: latch, orange dashed: not explained, red outline: low confidence</text>' + "".join(body) + "</svg>")


def _shape(k, cls, x, y, h):
    base, cy = k.rstrip("0123456789"), y + h / 2
    bub = f'<circle class="{cls}" cx="{x + 88}" cy="{cy}" r="4"/>' if base in ("INV", "NAND", "NOR", "XNOR") else f'<path class="w" d="M{x + 84} {cy}h8"/>'
    if base in ("INV", "BUF"):
        return f'<path class="{cls}" d="M{x} {y}V{y + h}L{x + 84} {cy}Z"/>' + bub
    if base in ("NAND", "AND"):
        return f'<path class="{cls}" d="M{x} {y}H{x + 50}A34 {h / 2} 0 0 1 {x + 50} {y + h}H{x}Z"/><text class="t" x="{x + 16}" y="{cy + 4}">{k}</text>' + bub
    if base in ("NOR", "OR", "XOR", "XNOR"):
        return f'<path class="{cls}" d="M{x} {y}Q{x + 58} {y} {x + 84} {cy}Q{x + 58} {y + h} {x} {y + h}Q{x + 14} {cy} {x} {y}Z"/><text class="t" x="{x + 20}" y="{cy + 4}">{k}</text>' + bub
    return f'<rect class="{cls}" x="{x}" y="{y}" width="84" height="{h}" rx="3"/><text class="t" x="{x + 12}" y="{cy + 4}">{k}</text>' + bub


def notes(dr):
    """What a reader must know about the drawing."""
    e = dr.elements
    drawn = sum(len(q.transistors) for q in e.items if q.part_of is None)
    return ["Blocks and their names were given by hand." if dr.given else "The parts were divided by how closely they are connected.",
            "Boxed names lead to another sheet, plain names stay on this one. A line over a name means inverted.",
            "Dashed symbols are read with little confidence.", f"{drawn} transistors are drawn" + (f", {len(e.hidden)} are not: they never conduct or lead nowhere." if e.hidden else ".")]


@backend("schematic", "schematic as SVG, one sheet per block")
def write(ctx, folder):
    dr, sub = ctx.drawing, folder / "schematic"
    if sub.exists():
        for old in sub.glob("*.svg"):
            old.unlink()
    return [write_text(folder / "schematic.svg", drawing.all_svg(dr, ctx.design.name, notes(dr)))] + [write_text(sub / f"{s.id}.svg", drawing.sheet_svg(s, dr)) for s in dr.sheets]
