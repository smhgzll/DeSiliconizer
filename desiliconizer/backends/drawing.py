"""Sheets as SVG. Every wire, label and symbol carries its net or element, so that viewers can link it to the die."""
from __future__ import annotations

from html import escape

U = 10                                     # pixels per unit
CSS = """.s text{font-family:'DejaVu Sans',Arial,sans-serif;fill:#1f2933}.s .w{fill:none;stroke:#1f7a4d;stroke-width:1.5}.s .d{fill:#1f7a4d}
.s .b{fill:#fffbea;stroke:#7a2020;stroke-width:1.5;stroke-linejoin:round}.s .o{fill:none;stroke:#7a2020;stroke-width:1.5}.s .low .b{stroke-dasharray:5 3}
.s .n{fill:#fff;stroke:#55606e;stroke-width:1}.s .n.in{fill:#eef4fb;stroke:#6f8fb3}.s .r{fill:none;stroke:#1f2933;stroke-width:1.6}.s .f{fill:#fff;stroke:#c9d1da}"""


def label(text):
    """A name with a line over it if it is inverted."""
    if text.startswith("~{"):
        return f'<tspan text-decoration="overline">{escape(text[2:-1])}</tspan>'
    return escape(text)


def plain(text):
    return "not " + text[2:-1] if text.startswith("~{") else text


def _path(pts, x, y, closed=False):
    return "M" + "L".join(f"{(x + a) * U:g} {(y + b) * U:g}" for a, b in pts) + ("Z" if closed else "")


def symbol(s, x, y):
    out = []
    for px, py, side, n in ((p[1], p[2], p[3], p[4]) for p in s.pins):
        dx, dy = {"l": (n, 0), "r": (-n, 0), "u": (0, n), "d": (0, -n)}[side]
        out.append(f'<path class="o" d="{_path([(px, py), (px + dx, py + dy)], x, y)}"/>')
    out += [f'<path class="{"b" if c else "o"}" d="{_path(q, x, y, c)}"/>' for q, c in s.lines]
    out += [f'<circle class="b" cx="{(x + a) * U:g}" cy="{(y + b) * U:g}" r="{r * U:g}"/>' for a, b, r in s.circles]
    out += [f'<text x="{(x + a) * U:g}" y="{(y + b) * U + z * 3.6:g}" font-size="{z * U:g}" text-anchor="{t}">{escape(q)}</text>' for a, b, q, z, t in s.texts]
    return "".join(out)


def sheet_body(s, dr, num=lambda n: n):
    """The drawing without a frame. ``num`` translates net numbers for a viewer that counts differently."""
    out, names = [], dr.names
    for q in s.parts:
        e = dr.elements.items[q.element]
        what = f"transistor {q.transistor}" if q.transistor is not None else e.kind
        tip = f"{what}: {e.words} {len(e.transistors)} transistors, confidence {e.conf:.2f}." + (f" {e.note}" if e.note else "")
        out.append(f'<g class="p{" low" if e.conf < 0.5 else ""}" data-element="{e.id}"><title>{escape(tip)}</title>{symbol(q.symbol, q.x, q.y)}</g>')
    for n, a, b, c, d in s.wires:
        out.append(f'<path class="w" data-net="{num(n)}" d="M{a * U} {b * U}L{c * U} {d * U}"/>')
    for n, x, y in s.dots:
        out.append(f'<circle class="d" data-net="{num(n)}" cx="{x * U}" cy="{y * U}" r="3"/>')
    for n, x, y, up in s.rails:
        d = f"M{x * U} {y * U}v-5M{x * U - 8} {y * U - 5}h16" if up else f"M{x * U} {y * U}v4M{x * U - 9} {y * U + 4}h18m-14 4h10m-7 4h4"
        out.append(f'<path class="r" data-net="{num(n)}" d="{d}"/>' + (f'<text x="{x * U}" y="{y * U - 9}" font-size="8" text-anchor="middle">VDD</text>' if up else ""))
    for q in s.labels:
        text = names[q.net]
        w = (len(plain(text)) - (4 if text.startswith("~{") else 0)) * 7.2 + 10
        x, y, k = q.x * U, q.y * U, -1 if q.side == "l" else 1
        shape = f"M{x} {y}l{5 * k} -7h{w * k:g}v14h{-w * k:g}z"
        box = f'<path class="n{" in" if q.side == "l" else ""}" d="{shape}"/>' if q.everywhere else ""
        out.append(f'<g class="l{" far" if q.everywhere else ""}" data-net="{num(q.net)}" data-side="{q.side}"><title>{escape(plain(text))} (net {num(q.net)})</title>{box}<text x="{x + (w / 2 + 3) * k:g}" y="{y + 3.8:g}" font-size="10.5" text-anchor="middle">{label(text)}</text></g>')
    return "".join(out)


def sheet_svg(s, dr, scale=1.0):
    w, h = s.w * U, s.h * U
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w * scale:g}" height="{h * scale:g}" viewBox="0 0 {w} {h}" class="s"><style>{CSS}</style>'
            f'<rect width="100%" height="100%" fill="#fff"/><text x="40" y="26" font-size="17" font-weight="bold">{escape(s.name)}</text>'
            f'<text x="{40 + len(s.name) * 12.4 + 14:g}" y="26" font-size="12">{escape(s.note)}</text>{sheet_body(s, dr)}</svg>')


def all_svg(dr, title, notes=()):
    """All sheets on one page."""
    from .sheets import _pack
    spots, w, h = _pack(sorted(dr.sheets, key=lambda s: -s.h), 1.4, 3)
    out = []
    for s, (x, y) in zip(sorted(dr.sheets, key=lambda s: -s.h), spots):
        out.append(f'<g id="{escape(s.id)}" transform="translate({(x + 3) * U} {(y + 9) * U})"><rect class="f" width="{s.w * U}" height="{s.h * U}" rx="6"/>'
                   f'<text x="40" y="26" font-size="17" font-weight="bold">{escape(s.name)}</text><text x="{40 + len(s.name) * 12.4 + 14:g}" y="26" font-size="12">{escape(s.note)}</text>{sheet_body(s, dr)}</g>')
    w, h = (w + 6) * U, (h + 12) * U
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" class="s"><style>{CSS}</style><rect width="100%" height="100%" fill="#f4f6f8"/>'
            f'<text x="34" y="40" font-size="24" font-weight="bold">{escape(title)}</text><text x="34" y="64" font-size="13">{escape(" ".join(notes))}</text>{"".join(out)}</svg>')
