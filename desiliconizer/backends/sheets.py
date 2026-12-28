"""Places the elements of a circuit on sheets, the way a person would draw them.

One sheet per block. Signals run from left to right. A connection inside a sheet is a wire if it is short and goes
forward; everything else gets a label with the name of the net: feedback, clocks and other lines with many readers,
and what comes from another sheet. Units are those of ``symbols.py``: 1.27 mm.

The result is geometry only. The SVG, the KiCad files and the browser page are all drawn from it.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from . import net_names, symbols

FAN = 4                                    # a net with more readers on one sheet is labelled
SPAN = 3                                   # a wire skips at most this many columns
CHAR = 0.95                                # width of a letter in a label
GAP = 3                                    # between two symbols of a column
WIDE = 175                                 # a longer row is continued in the next one


@dataclass
class Part:
    element: int
    symbol: symbols.Symbol
    x: int
    y: int
    nets: list                             # one per pin, in the order of the symbol
    transistor: int | None = None          # for a single transistor


@dataclass
class Label:
    net: int
    x: int
    y: int
    side: str                              # l: the text stands left of the point, r: right of it
    everywhere: bool = True                # does the net leave the sheet


@dataclass
class Sheet:
    id: str
    name: str
    note: str = ""
    w: int = 0
    h: int = 0
    parts: list = field(default_factory=list)
    wires: list = field(default_factory=list)        # (net, x1, y1, x2, y2), split at every junction
    dots: list = field(default_factory=list)         # (net, x, y)
    labels: list = field(default_factory=list)
    rails: list = field(default_factory=list)        # (net, x, y, up): the marks for VDD and GND

    def shift(self, dx, dy):
        for p in self.parts + self.labels:
            p.x, p.y = p.x + dx, p.y + dy
        self.wires = [(n, a + dx, b + dy, c + dx, e + dy) for n, a, b, c, e in self.wires]
        self.dots = [(n, x + dx, y + dy) for n, x, y in self.dots]
        self.rails = [(n, x + dx, y + dy, u) for n, x, y, u in self.rails]

    def add(self, o):
        for k in ("parts", "wires", "dots", "labels", "rails"):
            getattr(self, k).extend(getattr(o, k))


@dataclass
class Drawing:
    sheets: list
    names: dict                            # net -> name on the sheets
    elements: object
    blocks: list = field(default_factory=list)       # what was given by hand about the blocks, one dict each
    given: bool = False                    # are the blocks named by hand

    def sheet_of(self):
        return {p.element: s.id for s in self.sheets for p in s.parts}


def width(text):
    return int(len(text.replace("~{", "").replace("}", "")) * CHAR + 2.99)


# ---- one connected group of symbols
class _Node:
    def __init__(self, e, sym):
        self.e, self.sym, self.w, self.h = e, sym, sym.w, sym.h
        self.left = [(i, p[2]) for i, p in enumerate(sym.pins) if p[3] == "l"]
        self.right = [(i, p[2]) for i, p in enumerate(sym.pins) if p[3] == "r"]
        self.layer = self.y = 0
        self.up = self.down = 0


class _Pass:
    """A wire that runs past a column."""
    e = sym = None
    w = h = up = down = 0

    def __init__(self, net, layer):
        self.net, self.layer, self.y = net, layer, 0


def _isotonic(want, room):
    """Positions close to ``want`` that keep their order and at least ``room[i]`` between i and i + 1."""
    off = [0]
    for r in room:
        off.append(off[-1] + r)
    out = []                                                      # blocks (sum, number)
    for w, o in zip(want, off):
        out.append([w - o, 1])
        while len(out) > 1 and out[-2][0] / out[-2][1] > out[-1][0] / out[-1][1]:
            b = out.pop()
            out[-1][0] += b[0]
            out[-1][1] += b[1]
    pos = [round(s / n) for s, n in out for _ in range(n)]
    return [p + o for p, o in zip(pos, off)]


class _Group:
    """Lays out nodes that are joined by wires. ``wired``: net -> (node, pin index)."""

    def __init__(self, nodes, names, elsewhere, supplies):
        self.nodes, self.names, self.elsewhere, self.supplies = nodes, names, elsewhere, supplies
        self.banned = set()                                       # nets that turned out not to be drawable as wires

    def net(self, n, i):
        return n.e.pins[i].net

    def edges(self):
        drive = {}
        for n in self.nodes:
            if len(n.right) <= 2:
                for i, _ in n.right:
                    drive.setdefault(self.net(n, i), (n, i))
        reads = defaultdict(list)
        for n in self.nodes:
            for i, _ in n.left:
                reads[self.net(n, i)].append((n, i))
        self.drive = {q: s for q, s in drive.items() if q not in self.banned and 0 < len(reads[q]) <= FAN and q not in self.supplies}
        self.reads = {q: [r for r in reads[q] if r[0] is not self.drive[q][0]] for q in self.drive}

    def layers(self):
        succ, pred = defaultdict(list), defaultdict(int)
        for q, (s, _) in self.drive.items():
            for t, _ in self.reads[q]:
                succ[s].append(t)
                pred[t] += 1
        state, back, order = {}, set(), []

        def visit(root):
            stack = [(root, iter(succ[root]))]
            state[root] = 1
            while stack:
                n, it = stack[-1]
                for t in it:
                    if state.get(t) == 1:
                        back.add((n, t))
                    elif t not in state:
                        state[t] = 1
                        stack.append((t, iter(succ[t])))
                        break
                else:
                    state[n] = 2
                    order.append(n)
                    stack.pop()
        # a ring is best cut in front of the gate that closes it
        for n in sorted(self.nodes, key=lambda n: (pred[n] > 0, n.e.kind not in ("XOR", "XNOR"), n.e.box[0] if n.e.box else 0, n.e.id)):
            if n not in state:
                visit(n)
        order.reverse()
        layer = {n: 0 for n in self.nodes}
        for n in order:
            for t in succ[n]:
                if (n, t) not in back:
                    layer[t] = max(layer[t], layer[n] + 1)
        for n in reversed(order):                                 # what starts a signal stands close to its reader
            go = [layer[t] for t in succ[n] if (n, t) not in back]
            come = sum(1 for m in self.nodes for t in succ[m] if t is n and (m, n) not in back)
            if go and len(go) > come and min(go) - 1 > layer[n]:
                layer[n] = min(go) - 1
        for n in self.nodes:
            n.layer = layer[n]
        self.back = back

    def split(self):
        """Which readings become wires, and the columns with their passing wires."""
        self.links, self.passes = defaultdict(list), {}
        for q, (s, i) in self.drive.items():
            for t, j in self.reads[q]:
                if (s, t) not in self.back and 1 <= t.layer - s.layer <= SPAN:
                    self.links[q].append((t, j))
        self.cols = defaultdict(list)
        for n in self.nodes:
            self.cols[n.layer].append(n)
        for q, to in self.links.items():
            s = self.drive[q][0]
            for k in range(s.layer + 1, max(t.layer for t, _ in to)):
                self.passes[q, k] = p = _Pass(q, k)
                self.cols[k].append(p)

    def steps(self, k):
        """Wires in the channel right of column k: net -> (source, y offset, [(target, y offset)])."""
        out = {}
        for q, to in self.links.items():
            s, i = self.drive[q]
            a = (s, s.sym.pins[i][2]) if s.layer == k else (self.passes[q, k], 0) if (q, k) in self.passes else None
            b = [(t, t.sym.pins[j][2]) for t, j in to if t.layer == k + 1] + ([(self.passes[q, k + 1], 0)] if (q, k + 1) in self.passes else [])
            if a and b:
                out[q] = (a, b)
        return out

    def order(self):
        depth = max(self.cols) + 1
        ways = [self.steps(k) for k in range(depth)]
        place = {}

        def number(k):
            for i, n in enumerate(self.cols[k]):
                place[n] = i

        def crossings():
            c = 0
            for w in ways:
                e = [(place[a[0]] + a[1] / 100, place[b[0]] + b[1] / 100) for a, bs in w.values() for b in bs]
                c += sum(1 for i, p in enumerate(e) for r in e[i + 1:] if (p[0] - r[0]) * (p[1] - r[1]) < 0)
            return c
        near_l, near_r = defaultdict(list), defaultdict(list)
        for w in ways:
            for a, bs in w.values():
                for b in bs:
                    near_l[b[0]].append(a)
                    near_r[a[0]].append(b)
        for k in range(depth):
            self.cols[k].sort(key=lambda n: (n.e.box[1], n.e.id) if n.e else (0, n.net))
            number(k)
        best = (crossings(), {k: list(v) for k, v in self.cols.items()})
        for turn in range(12):
            near = near_l if turn % 2 == 0 else near_r
            for k in (range(1, depth) if turn % 2 == 0 else range(depth - 2, -1, -1)):
                at = {n: (sum(place[m] + y / 100 for m, y in near[n]) / len(near[n]) if near[n] else place[n]) for n in self.cols[k]}
                self.cols[k].sort(key=lambda n: at[n])
                number(k)
            c = crossings()
            if c < best[0]:
                best = (c, {k: list(v) for k, v in self.cols.items()})
        self.cols, self.ways, self.near = best[1], ways, (near_l, near_r)
        self.depth = depth

    def heights(self):
        for n in self.nodes:                                      # a flag above or below the symbol takes room
            for i, y in n.right:
                if self.flagged(n, i):
                    if self.flag_up(n, i):
                        n.up = max(n.up, 3 - y)
                    else:
                        n.down = max(n.down, y + 3 - n.h)
        for k in range(self.depth):
            y = 0
            for n in self.cols[k]:
                n.y = y + n.up
                y += n.up + n.h + n.down + GAP
        for turn in range(14):
            fwd = turn % 2 == 0 or turn == 13
            near = self.near[0] if fwd else self.near[1]
            for k in (range(self.depth) if fwd else range(self.depth - 1, -1, -1)):
                col = self.cols[k]
                want = []
                for n in col:
                    d = sorted(m.y + y - o for (m, y), o in zip(near[n], self.own(n, fwd)))
                    if n.e is not None and d and fwd and len(d) > 1:      # the main input runs straight
                        first = [m.y + y - o for (m, y), o in zip(near[n], self.own(n, fwd))]
                        d = [first[min(range(len(first)), key=lambda q: self.own(n, fwd)[q])]]
                    want.append(d[len(d) // 2] if d else n.y)
                room = [a.h + a.down + (GAP if a.e or b.e else 2) + b.up for a, b in zip(col, col[1:])]
                for n, y in zip(col, _isotonic(want, room)):
                    n.y = y

    def own(self, n, fwd):
        """Offsets of the pins of n that belong to the entries of ``near``."""
        out = []
        for w in self.ways:
            for a, bs in w.values():
                for b in bs:
                    if fwd and b[0] is n:
                        out.append(b[1])
                    if not fwd and a[0] is n:
                        out.append(a[1])
        return out

    # ---- labels
    def flagged(self, n, i):
        """Does an output need its name although a wire starts there: it is read by label too."""
        q = self.net(n, i)
        if q not in self.links or self.drive[q] != (n, i):
            return False
        wired = len(self.links[q])
        return q in self.elsewhere or wired < self.count[q]

    def flag_up(self, n, i):
        return i == n.right[0][0]

    def layout(self):
        self.count = Counter(self.net(n, i) for n in self.nodes for i, _ in n.left)
        for n in self.nodes:
            n.up = n.down = 0
        self.edges()
        self.layers()
        self.split()
        self.order()
        self.heights()
        return self.draw()

    def draw(self):
        g, x = Sheet("", ""), 0
        text = lambda q: width(self.names[q])                                      # noqa: E731
        everywhere = lambda q: q in self.elsewhere or q in self.supplies           # noqa: E731
        ways = self.steps
        wired_in = {(t, j) for to in self.links.values() for t, j in to}
        lead = {}
        for k in range(self.depth):
            tags = [text(self.net(n, i)) for n in self.cols[k] if n.e for i, _ in n.left if (n, i) not in wired_in]
            tags = max(tags, default=0)
            tracks = self.tracks(k - 1) if k else {}
            if tracks is None:
                return None
            x += (len(tracks) + 1 if k else 0) + tags
            for q, (a, bs) in (ways(k - 1).items() if k else ()):
                ys, yt = a[0].y + a[1], sorted({b[0].y + b[1] for b in bs})
                xs = lead[q]
                if yt == [ys]:
                    g.wires.append((q, xs, ys, x, ys))
                else:
                    tx = x - tags - len(tracks) - 1 + 1 + tracks[q]
                    g.wires.append((q, xs, ys, tx, ys))
                    stops = sorted({ys, *yt})
                    g.wires += [(q, tx, p, tx, r) for p, r in zip(stops, stops[1:])]
                    g.wires += [(q, tx, y, x, y) for y in yt]
                    g.dots += [(q, tx, y) for y in stops if (y == ys) + (y in yt) + (y > stops[0]) + (y < stops[-1]) > 2]
            far = x
            for n in self.cols[k]:
                if n.e is None:
                    lead[n.net] = x
                    continue
                g.parts.append(Part(n.e.id, n.sym, x, n.y, [p.net for p in n.e.pins]))
                for i, y in n.left:
                    if (n, i) not in wired_in:
                        g.labels.append(Label(self.net(n, i), x, n.y + y, "l", everywhere(self.net(n, i))))
                far = max(far, x + n.w + (1 if n.right else 0))
                for i, y in n.right:
                    q, px, py = self.net(n, i), x + n.w, n.y + y
                    if q in self.links and self.drive[q] == (n, i):
                        lead[q] = px
                        if self.flagged(n, i):
                            up = -2 if self.flag_up(n, i) else 2
                            g.wires += [(q, px, py, px + 1, py), (q, px + 1, py, px + 1, py + up)]
                            g.dots.append((q, px + 1, py))
                            g.labels.append(Label(q, px + 1, py + up, "r", everywhere(q)))
                            lead[q] = px + 1
                            far = max(far, px + 1 + text(q))
                    else:
                        g.labels.append(Label(q, px, py, "r", everywhere(q)))
                        far = max(far, px + text(q))
            x = far
        g.wires = [w for w in g.wires if w[1:3] != w[3:5]]
        g.w = x
        top = min(min(n.y - n.up for n in c) for c in self.cols.values() if c)
        g.h = max(max(n.y + n.h + n.down for n in c) for c in self.cols.values() if c) - top
        g.shift(0, -top)
        return g

    def tracks(self, k):
        """Which vertical line each net of a channel takes. None if two nets block each other; one is then labelled."""
        w = {q: (a[0].y + a[1], sorted({b[0].y + b[1] for b in bs})) for q, (a, bs) in self.steps(k).items()}
        w = {q: v for q, v in w.items() if v[1] != [v[0]]}
        before = {q: {r for r in w if r != q and w[r][0] in w[q][1]} for q in w}    # those that must lie further left
        order, left = [], dict(before)
        while left:
            free = [q for q in left if not left[q] & left.keys()]
            if not free:
                self.banned.add(max(left, key=lambda q: (len(self.links[q]) == 1, q)))
                return None
            q = min(free, key=lambda q: (w[q][0] < w[q][1][-1], -w[q][0] if w[q][0] < w[q][1][-1] else w[q][0], q))
            order.append(q)
            del left[q]

        def crossed(o):
            c = 0
            for i, q in enumerate(o):
                lo, hi = min(w[q][0], w[q][1][0]), max(w[q][0], w[q][1][-1])
                c += sum(lo < w[r][0] < hi for r in o[i + 1:]) + sum(lo < y < hi for r in o[:i] for y in w[r][1])
            return c
        moved = True
        while moved:                                              # neighbours change places if that saves a crossing
            moved = False
            for i in range(len(order) - 1):
                a, b = order[i], order[i + 1]
                if a not in before[b]:
                    o = order[:i] + [b, a] + order[i + 2:]
                    if crossed(o) < crossed(order):
                        order, moved = o, True
        return {q: i for i, q in enumerate(order)}


# ---- single transistors
def _columns(ts, top, bottom):
    """Transistors as chains from one supply towards the other: [[(transistor, upper net, lower net)]]."""
    left, out = list(ts), []

    def chain(a, goal):
        seen, front = {a: None}, [a]
        while front:
            n = front.pop(0)
            for t in left:
                if n in (t.source, t.drain):
                    m = t.drain if t.source == n else t.source
                    if m not in seen:
                        seen[m] = (n, t)
                        if m == goal:
                            path = []
                            while seen[m]:
                                path.append((seen[m][1], seen[m][0], m))
                                m = seen[m][0]
                            return path[::-1]
                        if m not in (top, bottom):
                            front.append(m)
        return None
    while p := chain(top, bottom):
        out.append(p)
        left = [t for t in left if all(t is not q[0] for q in p)]
    for t in left:
        a, b = t.source, t.drain
        out.append([(t, b, a) if a == bottom or b == top else (t, a, b)])
    return out


def _mos(e, by_id, names, elsewhere, supplies, beside=()):
    """The transistors of one element as upright chains side by side, in several rows if they are many.

    beside: nets that other elements of the same sheet use as well."""
    g, x, top, low, (gnd, vdd) = Sheet("", ""), 0, 0, 0, supplies
    cols = sorted(_columns([by_id[t] for t in e.transistors], vdd, gnd), key=lambda c: -len(c))
    area = sum((14 + max(width(names[t.gate]) for t, *_ in c)) * (8 * len(c) + 4) for c in cols)
    wide = max(60, (1.6 * area) ** 0.5)
    use = Counter(n for c in cols for n in {q for t, a, b in c for q in (a, b, t.gate)})
    for c in cols:
        if x > wide:
            x, top = 0, low + 3
        x += max(width(names[t.gate]) for t, *_ in c)
        y, right = top + 3, 0
        for i, (t, a, b) in enumerate(c):
            s = symbols.mos(t.type.lower().startswith("p"))
            g.parts.append(Part(e.id, s, x, y, [t.gate, a, b], t.id))
            g.labels.append(Label(t.gate, x, y + 3, "l", t.gate in elsewhere or t.gate in supplies))
            if i == 0:
                right = max(right, _end(g, a, x + 5, y, True, supplies, names, elsewhere))
            if i + 1 < len(c):
                g.wires.append((b, x + 5, y + 6, x + 5, y + 7 if (named := b in elsewhere or b in beside or use[b] > 1) else y + 8))
                if named:
                    g.wires.append((b, x + 5, y + 7, x + 5, y + 8))
                    g.wires.append((b, x + 5, y + 7, x + 6, y + 7))
                    g.dots.append((b, x + 5, y + 7))
                    g.labels.append(Label(b, x + 6, y + 7, "r", b in elsewhere))
                    right = max(right, 1 + width(names[b]))
            else:
                right = max(right, _end(g, b, x + 5, y + 6, False, supplies, names, elsewhere))
            y += 8
        g.h = low = max(low, y + 1)
        x += 5 + max(right, 1) + 1
        g.w = max(g.w, x)
    return g


def _end(g, n, x, y, up, supplies, names, elsewhere):
    d = -1 if up else 1
    g.wires.append((n, x, y, x, y + d))
    if n in supplies:
        g.rails.append((n, x, y + d, n == supplies[1]))
        return 2
    g.wires.append((n, x, y + d, x + 1, y + d))
    g.labels.append(Label(n, x + 1, y + d, "r", n in elsewhere))
    return 1 + width(names[n])


# ---- a sheet
def _pack(groups, ratio=1.5, gap=4):
    """Rectangles on a page: large ones first, each at the highest free place."""
    area = sum((g.w + gap) * (g.h + gap) for g in groups)
    best = None
    for f in (0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0):
        wide = max(max(g.w for g in groups) + gap, int((area * ratio * f) ** 0.5))
        sky, spots = [0] * (wide + 1), []
        for g in groups:
            w = g.w + gap
            at = min(range(0, wide - w + 1), key=lambda x: (max(sky[x:x + w]), x)) if wide >= w else 0
            y = max(sky[at:at + w])
            sky[at:at + w] = [y + g.h + gap] * w
            spots.append((at, y))
        w, h = max(x + g.w for (x, _), g in zip(spots, groups)), max(y + g.h for (_, y), g in zip(spots, groups))
        cost = max(w, h * ratio)
        if best is None or cost < best[0]:
            best = (cost, spots, w, h)
    return best[1:]


def _joined(nodes, pairs):
    """The nodes in groups that hang together."""
    root = {n: n for n in nodes}

    def find(n):
        while root[n] is not n:
            n = root[n]
        return n
    for a, b in pairs:
        root[find(b)] = find(a)
    sets = defaultdict(list)
    for n in nodes:
        sets[find(n)].append(n)
    return list(sets.values())


def _rows(part, names, far, supplies):
    """A group as one drawing, or as several rows if it would become too wide."""
    g = _Group(part, names, far, supplies)
    while (drawn := g.layout()) is None:
        pass
    pieces = _joined(part, [(g.drive[q][0], t) for q, to in g.links.items() for t, _ in to])
    if len(pieces) > 1:                                           # wires that became labels may leave it in pieces
        out = []
        for mine in pieces:
            inside = Counter(m.e.pins[i].net for m in mine for i, _ in m.left)
            out.append((mine, set(far) | {q for q in g.count if g.count[q] > inside[q]}))
        return [r for mine, f in out for r in _rows(mine, names, f, supplies)]
    n = -(-drawn.w // WIDE)
    if n < 2 or g.depth < 2 * n:
        return [drawn]
    at = {q: p.x for q, p in ((p.element, p) for p in drawn.parts)}
    start = [min((at[m.e.id] for m in g.cols[k] if m.e), default=0) for k in range(g.depth)]
    cuts = [0]
    for i in range(1, n):                                         # between columns with few wires, near the even split
        goal = drawn.w * i / n
        k = min(range(cuts[-1] + 1, g.depth - (n - 1 - i)), key=lambda k: abs(start[k] - goal) + sum(60 if a[0].e and a[0].e.part_of is not None else 14 for a, _ in g.steps(k - 1).values()))
        cuts.append(k)
    out = []
    for a, b in zip(cuts, cuts[1:] + [g.depth]):
        mine = [m for m in part if a <= m.layer < b]
        inside = Counter(m.e.pins[i].net for m in mine for i, _ in m.left)
        total = Counter(m.e.pins[i].net for m in part for i, _ in m.left)
        out.append((mine, set(far) | {q for q in total if total[q] > inside[q]}))
    return [r for mine, f in out for r in _rows(mine, names, f, supplies)]


def _sheet(sid, name, note, elements, d, names, elsewhere, titles):
    supplies = (0, 1)
    nodes, groups, by_id = [], [], {t.id: t for t in d.transistors}
    for e in elements:
        if e.kind == "MOS":
            groups.append(_mos(e, by_id, names, elsewhere, supplies, {n for o in elements if o is not e for n in o.nets()}))
        else:
            nodes.append(_Node(e, symbols.for_element(e, titles.get(e.id, ""))))
    # what wires can join is laid out together
    whole = _Group(nodes, names, elsewhere, supplies)
    whole.edges()
    sets = _joined(nodes, [(s, t) for q, (s, _) in whole.drive.items() for t, _ in whole.reads[q]])
    # an output that is read in another group of the same sheet is labelled as well
    for part in sets:
        inside = Counter(n.e.pins[i].net for n in part for i, _ in n.left)
        total = Counter(p.net for e in elements for p in e.pins if p.side == "l" or e.kind == "MOS")
        far = set(elsewhere) | {q for q in total if total[q] > inside[q]}
        rows = _rows(part, names, far, supplies)
        for q in (q for g in rows for q in g.labels):
            q.everywhere = q.net in elsewhere or q.net in supplies
        if len(rows) > 1:                                         # the rows of one group stay below each other
            whole = Sheet("", "")
            for g in rows:
                g.shift(0, whole.h + (4 if whole.h else 0))
                whole.add(g)
                whole.w, whole.h = max(whole.w, g.w), whole.h + g.h + (4 if whole.h else 0)
            rows = [whole]
        groups += rows
    groups.sort(key=lambda g: (-g.w * g.h, -g.h))
    spots, w, h = _pack(groups)
    s = Sheet(sid, name, note)
    for g, (x, y) in zip(groups, spots):
        g.shift(x + 4, y + 6)
        s.add(g)
    s.w, s.h = int(max(w + 8, 1.35 * len(name) + 0.74 * len(note) + 8)), int(h + 9)
    return s


# ---- blocks and names
def assign(E, blocks):
    """Gives every element its block: by the boxes on the photograph, else by its neighbours, else by distance."""
    mid = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)                          # noqa: E731
    for e in E.items:
        x, y = mid(e.box) if e.box else (-1, -1)
        e.block = next((b["id"] for b in blocks for q in b.get("boxes", ()) if q[0] <= x <= q[2] and q[1] <= y <= q[3]), "")
    at = defaultdict(set)
    for e in E.items:
        for n in e.nets():
            at[n].add(e.id)
    for _ in range(6):
        vote = {}
        for e in E.items:
            if not e.block:
                v = Counter()
                for n in set(e.nets()) - {0, 1}:
                    for o in at[n]:
                        if E.items[o].block:
                            v[E.items[o].block] += 1 / len(at[n])
                if v:
                    vote[e.id] = max(sorted(v), key=v.get)
        for i, b in vote.items():
            E.items[i].block = b
        if not vote:
            break
    for e in E.items:
        if not e.block:
            x, y = mid(e.box) if e.box else (0, 0)
            e.block = min(blocks, key=lambda b: min((max(q[0] - x, 0, x - q[2]) + max(q[1] - y, 0, y - q[3]) for q in b.get("boxes", ())), default=1e9))["id"]
    for e in E.items:
        if e.part_of is not None:
            e.block = E.items[e.part_of].block


def communities(E):
    """Blocks for a chip nobody has described: what is wired closely together."""
    import networkx as nx
    g, at = nx.Graph(), defaultdict(set)
    for e in E.items:
        g.add_node(e.id)
        for n in e.nets():
            at[n].add(e.id)
        if e.part_of is not None:
            g.add_edge(e.id, e.part_of, weight=9.0)
    for n, ids in at.items():
        if n not in (0, 1) and 1 < len(ids) <= 12:
            ids = sorted(ids)
            for i, a in enumerate(ids):
                for b in ids[i + 1:]:
                    g.add_edge(a, b, weight=g.get_edge_data(a, b, {"weight": 0})["weight"] + 1 / (len(ids) - 1))
    parts = sorted(nx.community.louvain_communities(g, seed=1), key=lambda c: (-len(c), min(c)))
    big, small = [c for c in parts if len(c) >= 4], sorted(i for c in parts if len(c) < 4 for i in c)
    out = []
    for c in big + ([set(small)] if small else []):
        last = c == set(small) and small
        out.append({"id": f"part{len(out) + 1}", "name": "Smaller parts" if last else f"Part {len(out) + 1}"})
        for i in c:
            E.items[i].block = out[-1]["id"]
    return out


def name_nets(E, d, blocks, signals=()):
    """Names that help reading. The bits of a register or a memory are numbered if their block has a prefix."""
    names = dict(net_names(d))
    names.update({n: f"d{i}" for i, n in enumerate(sorted(E.inner))})
    plain = {n for n in names if n not in (0, 1) and names[n] == f"n{n}"}
    names[0], names[1] = "GND", "VDD"
    used = set(names.values())

    def give(n, text):
        if n in plain and text not in used:
            used.add(text)
            names[n] = text
            plain.discard(n)
    for q in signals:                                             # named by hand: the net at the gate of the transistor at this place
        x, y = q["gate"]
        t = [t for t in d.transistors if t.bbox[0] <= x <= t.bbox[2] and t.bbox[1] <= y <= t.bbox[3]]
        if t:
            give(t[0].gate, q["name"])
    for b in blocks:
        p = b.get("prefix")
        if not p:
            continue
        mine = [e for e in E.items if e.block == b["id"]]
        regs = chain([e for e in mine if e.kind in ("DFF", "TFF")], mine)
        for i, e in enumerate(regs):
            for q in e.pins:
                if q.side == "r":
                    give(q.net, f"~{{{p}{i}}}" if q.name.endswith("'") else f"{p}{i}")
        i = 0
        for e in mine:
            if e.kind == "ROM":
                for q in e.pins:
                    if q.side == "r":
                        give(q.net, f"{p}{i}")
                        i += 1
    for _ in range(3):                                            # the other side of an inverter
        for e in E.items:
            if e.kind == "INV":
                a, y = e.pins[0].net, e.pins[-1].net
                if a not in plain and y in plain and a not in (0, 1):
                    t = names[a]
                    give(y, t[2:-1] if t.startswith("~{") else f"~{{{t}}}")
                    bare = t[2:-1] if t.startswith("~{") else t
                    give(y, bare + "_B" if t.startswith("~{") else f"~{{{bare}_B}}")       # a second, stronger copy
    return names


def chain(regs, mine):
    """Registers in the order in which they feed each other."""
    reads = defaultdict(list)
    for e in mine:
        for q in e.pins:
            if q.side == "l":
                reads[q.net].append(e)
    ids = {e.id for e in regs}

    def after(e):
        seen, front, out = {e.id}, [e], []
        for _ in range(3):
            step = []
            for f in front:
                for n in f.nets("r"):
                    for o in reads[n]:
                        if o.id not in seen and o.kind not in ("XOR", "XNOR"):
                            seen.add(o.id)
                            (out if o.id in ids else step).append(o)
            front = step
        return out
    nxt = {e.id: after(e) for e in regs}
    fed = {o.id for v in nxt.values() for o in v}
    order, seen = [], set()
    for e in sorted(regs, key=lambda e: (e.id in fed, e.box[1] if e.box else 0, e.id)):
        while e is not None and e.id not in seen:
            seen.add(e.id)
            order.append(e)
            e = next((o for o in nxt[e.id] if o.id not in seen), None)
    return order


def draw(d, E, about=None):
    """All sheets of a circuit. ``about``: the hand-written description of the chip's blocks and signals, if there is one."""
    blocks = (about or {}).get("blocks")
    given = bool(blocks)
    if given:
        assign(E, blocks)
    else:
        blocks = communities(E)
    names = name_nets(E, d, blocks, (about or {}).get("signals", ()))
    where = defaultdict(set)
    for e in E.items:
        for p in e.pins:
            where[p.net].add(e.block)
        if e.kind == "MOS":
            for t in d.transistors:
                if t.id in e.transistors:
                    for n in (t.gate, t.source, t.drain):
                        where[n].add(e.block)
    pads = {n.id for n in d.nets if n.kind == "signal" and net_names(d)[n.id] != f"n{n.id}"}
    out = []
    for b in blocks:
        mine = [e for e in E.items if e.block == b["id"]]
        if not mine:
            continue
        elsewhere = {n for n, s in where.items() if len(s) > 1 or n in pads}
        titles = {e.id: b["name"] for e in mine if e.kind == "ROM"}
        out.append(_sheet(b["id"], b["name"], b.get("role", ""), mine, d, names, elsewhere, titles))
    return Drawing(out, names, E, blocks, given)

