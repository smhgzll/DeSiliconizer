"""Shapes of the schematic symbols, once for every output: SVG, KiCad and the browser page.

One unit is 1.27 mm, the grid of KiCad. The origin is the upper left corner, y points down. A pin is where a wire
ends; its lead runs from there to the body. Curves are drawn as short straight pieces.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

LEAD = 2


@dataclass
class Symbol:
    name: str                              # the same name means the same shape
    w: int
    h: int
    pins: list = field(default_factory=list)         # (name, x, y, side, length of the lead)
    lines: list = field(default_factory=list)        # [(points, is it a closed body)]
    circles: list = field(default_factory=list)      # (x, y, radius)
    texts: list = field(default_factory=list)        # (x, y, text, size, anchor: start middle end)

    def pin(self, name, y, side="l", inv=False, reach=0.0, x=None):
        """A pin at the left or right edge. ``reach``: how much further the body begins; ``inv``: with a bubble."""
        n = LEAD + reach - (1 if inv else 0)
        if side == "l":
            self.pins.append((name, 0, y, "l", n))
            if inv:
                self.circles.append((n + 0.5, y, 0.5))
        else:
            self.pins.append((name, self.w, y, "r", n))
            if inv:
                self.circles.append((self.w - n - 0.5, y, 0.5))


def arc(cx, cy, rx, ry, a, b, n=14):
    return [(round(cx + rx * math.cos(math.radians(a + (b - a) * i / n)), 3), round(cy + ry * math.sin(math.radians(a + (b - a) * i / n)), 3)) for i in range(n + 1)]


def _flags(pins):
    return "".join("n" if p.inv else "p" for p in pins if p.side == "l")


def _and(s, x, y, h, ry=None):
    """The body of an AND from x to x + 5.5."""
    s.lines.append(([(x, y)] + arc(x + 2.5, y + h / 2, 3, h / 2, -90, 90) + [(x, y + h)], True))


def _or(s, x, y, h):
    back = arc(x - 1.2, y + h / 2, 1.8, h / 2, 90, -90, 10)
    top = [(round(x - 1.2 + 6.7 * i / 16, 3), round(y + h / 2 * (i / 16) ** 2.4, 3)) for i in range(17)]     # two arcs that meet in the tip
    bottom = [(px, round(2 * y + h - py, 3)) for px, py in reversed(top)]
    s.lines.append((top + bottom + back[1:-1], True))


def _gate(kind, pins):
    ins, k = [p for p in pins if p.side == "l"], kind.lstrip("N") if kind in ("NAND", "NOR") else kind
    low, h = kind in ("NAND", "NOR", "XNOR"), max(4, 2 * len(ins))
    s = Symbol(f"{kind}{len(ins)}" + ("_" + _flags(pins) if any(p.inv for p in ins) else ""), 10, h)
    curved = kind in ("NOR", "OR", "XOR", "XNOR")
    for i, p in enumerate(ins):
        y = 2 * i + 1 if len(ins) > 1 else h // 2
        bend = 0.0
        if curved:                                                # the lead reaches into the hollow back
            u = (y - h / 2) / (h / 2)
            bend = 0.8 + 1.8 * math.sqrt(max(0.0, 1 - u * u)) - 1.2 - (0.8 if k.endswith("OR") and kind[0] == "X" or kind == "XNOR" else 0)
        s.pin(p.name, y, inv=p.inv, reach=round(max(-0.6, bend), 2))
    if curved:
        _or(s, 2.8, 0, h)
        if kind in ("XOR", "XNOR"):
            s.lines.append((arc(0.8, h / 2, 1.8, h / 2, 90, -90, 10), False))
    else:
        _and(s, 2, 0, h)
    end = 8.3 if curved else 7.5
    s.pins.append(("Y", 10, h // 2, "r", round(10 - end - (1 if low else 0), 2)))
    if low:
        s.circles.append((end + 0.5, h / 2, 0.5))
    return s


def _inv(kind):
    s = Symbol(kind, 8, 4)
    s.pin("A", 2)
    s.lines.append(([(2, 0.2), (5.4, 2), (2, 3.8)], True))
    s.pins.append(("Y", 8, 2, "r", 1.6 if kind == "INV" else 2.6))
    if kind == "INV":
        s.circles.append((5.9, 2, 0.5))
    return s


def _mux(pins, out):
    ins = [p for p in pins if p.side == "l"]
    s = Symbol("MUX2_" + _flags(pins) + ("_n" if out else ""), 9, 6)
    s.pin(ins[0].name, 1, inv=ins[0].inv)
    s.pin(ins[1].name, 3, inv=ins[1].inv)
    s.pins.append((ins[2].name, 0, 5, "l", 4.5))
    s.lines += [([(2, -0.2), (6.5, 0.9), (6.5, 3.1), (2, 4.2)], True), ([(4.5, 5), (4.5, 3.6)], False)]
    s.texts += [(2.5, 1.0, "1", 1.2, "start"), (2.5, 3.0, "0", 1.2, "start")]
    s.pins.append(("Y", 9, 2, "r", 1.5 if out else 2.5))
    if out:
        s.circles.append((7, 2, 0.5))
    return s


def _sop(pins, shape):
    groups, out = shape
    ins = [p for p in pins if p.side == "l"]
    s = Symbol("AO" + "".join(map(str, groups)) + ("I" if out else "") + ("_" + _flags(pins) if any(p.inv for p in ins) else ""), 18, 2 * len(ins))
    y, k, mids = 0, 0, []
    for g in groups:
        for i in range(g):
            s.pin(ins[k].name, y + 2 * i + 1, inv=ins[k].inv)
            k += 1
        if g > 1:
            _and(s, 2, y + 0.15, 2 * g - 0.3)
            mids.append((7.5, y + g))
        else:
            s.lines.append(([(2, y + 1), (7.5, y + 1)], False))
            mids.append((7.5, y + 1))
        y += 2 * g
    h = max(4, 2 * len(groups))
    top = s.h / 2 - h / 2
    for i, (x, yy) in enumerate(mids):                            # from every AND into the OR
        t = top + h * (i + 0.5) / len(mids)
        s.lines.append(([(x, yy), (9 - 0.25 * abs(i - (len(mids) - 1) / 2), yy), (9 - 0.25 * abs(i - (len(mids) - 1) / 2), t), (10.9, t)], False))
    _or(s, 10.8, top, h)
    s.pins.append(("Y", 18, s.h // 2, "r", 0.7 if out else 1.7))
    if out:
        s.circles.append((16.8, s.h / 2, 0.5))
    if s.h % 2:
        raise AssertionError("pins must lie on the grid")
    return s


def _box(name, pins, title, w=12, small=None, title_size=1.3):
    ins, outs = [p for p in pins if p.side == "l"], [p for p in pins if p.side == "r"]
    h = max(2 * max(len(ins), len(outs)), 4)
    s = Symbol(name, w, h + (2 if title else 0))
    top = 2 if title else 0
    s.lines.append(([(2, 0), (w - 2, 0), (w - 2, s.h), (2, s.h)], True))
    if title:
        s.texts.append((w / 2, 1.1, title, title_size, "middle"))
    for i, p in enumerate(ins):
        y = top + 2 * i + 1
        s.pin(p.name, y, inv=p.inv)
        if p.name == "CLK":
            s.lines.append(([(2, y - 0.7), (3.2, y), (2, y + 0.7)], False))
        elif small is None or p.name in small:
            s.texts.append((2.5, y, p.name.rstrip("1") if p.name in ("S1", "R1") else p.name, 1.0, "start"))
    for i, p in enumerate(outs):
        y = top + 2 * i + 1
        s.pin(p.name, y, "r", inv=p.name.endswith("'"))
        if small is None or p.name in small:
            s.texts.append((w - 2.5, y, p.name.rstrip("'"), 1.0, "end"))
    return s


def _pnand(pins):
    ins = [p for p in pins if p.side == "l" and p.name != "P"]
    h = max(4, 2 * len(ins))
    s = Symbol(f"PNAND{len(ins)}", 10, h + 2)
    s.pins.append(("P", 0, h + 1, "l", 4.5))
    s.lines.append(([(4.5, h + 1), (4.5, h - 0.05)], False))
    s.texts.append((4.5, h - 0.9, "P", 1.0, "middle"))
    for i, p in enumerate(ins):
        s.pin(p.name, 2 * i + 1)
    _and(s, 2, 0, h)
    s.pins.append(("Y", 10, h // 2, "r", 1.5))
    s.circles.append((8, h / 2, 0.5))
    return s


def _tg(pins):
    en = next(p for p in pins if p.name == "EN")
    s = Symbol("TGATE" + ("_n" if en.inv else ""), 9, 4)
    s.pins += [("A", 0, 1, "l", 2), ("EN", 0, 3, "l", 4.5), ("Y", 9, 1, "r", 2)]
    s.lines += [([(2, 0), (7, 2), (7, 0), (2, 2)], True), ([(4.5, 3), (4.5, 2 if en.inv else 1)], False)]
    if en.inv:
        s.circles.append((4.5, 1.5, 0.5))
    return s


def _pull(up):
    s = Symbol("PULLUP" if up else "PULLDOWN", 9, 2)
    s.lines += [([(3, 0.4), (7, 0.4), (7, 1.6), (3, 1.6)], True), ([(1.5, 1), (3, 1)], False)]
    s.lines.append(([(1.5, 0.2), (1.5, 1.8)], False))
    s.texts.append((1.2, 1, "VDD" if up else "GND", 0.9, "end"))
    s.pins.append(("Y", 9, 1, "r", 2))
    return s


def mos(p):
    """One transistor, upright: gate at the left, one end up, one down."""
    s = Symbol("PMOS" if p else "NMOS", 5, 6)
    s.pins += [("G", 0, 3, "l", 1.6 if p else 2.6), ("S" if p else "D", 5, 0, "u", 2), ("D" if p else "S", 5, 6, "d", 2)]
    s.lines += [([(2.6, 1.6), (2.6, 4.4)], False), ([(3.2, 1.4), (3.2, 4.6)], False), ([(3.2, 2), (5, 2)], False), ([(3.2, 4), (5, 4)], False)]
    if p:
        s.circles.append((2.1, 3, 0.5))
    return s


def for_element(e, title=""):
    """The symbol of an element; its pins are in the order of the element's pins. None for single transistors."""
    k = e.kind
    if k in ("INV", "BUF"):
        s = _inv(k)
    elif k in ("NAND", "NOR", "AND", "OR", "XOR", "XNOR"):
        s = _gate(k, e.pins)
    elif k == "MUX":
        s = _mux(e.pins, e.shape[0])
    elif k == "SOP":
        s = _sop(e.pins, e.shape)
    elif k == "PNAND":
        s = _pnand(e.pins)
        order = {p[0]: p for p in s.pins}
        s.pins = [order[p.name] for p in e.pins]
    elif k == "TG":
        s = _tg(e.pins)
    elif k == "PULL":
        s = _pull(e.shape[0])
    elif k == "MOS":
        return None
    else:
        text = {"DFF": "", "TFF": "", "LATCH": "latch", "SR": "", "STORE": "keeps", "ROM": title or "ROM"}[k]
        names = "_".join(p.name.replace("'", "n") + ("i" if p.inv else "") for p in e.pins)
        if k == "ROM":
            s = _box(f"ROM_{e.id}", e.pins, text, 26, small=())
        else:
            s = _box(f"{k}_{names}", e.pins, text, 12)
        if k == "TFF":
            s.texts.append((6, s.h - 1.1 if s.h > 4 else 2, "\u00f72", 1.6, "middle"))
        if k == "DFF" and s.h >= 4:
            s.texts.append((6, s.h - 0.9, "FF", 0.9, "middle"))
        if k == "SR":
            s.texts.append((6, s.h / 2, "SR", 1.0, "middle"))
        if k == "ROM":
            s.texts.append((13, s.h / 2 + 1, f"{len(e.transistors)} transistors", 1.0, "middle"))
    assert [p[0] for p in s.pins] == [p.name for p in e.pins], (k, s.pins, e.pins)
    return s
