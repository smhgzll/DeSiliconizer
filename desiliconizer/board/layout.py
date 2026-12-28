"""Places the parts of a board and draws its tracks.

Four layers: tracks on the top and on the bottom, a whole layer of ground and one of supply between them. Every pad of
a rail goes down to its layer through a hole of its own, so only signals need tracks.

The parts lie in equal slots. Every block of the chip has a rectangle of its own with its name on it; the rectangles
lie to each other as the blocks do on the die, and so do the parts inside them. What the chip does not have (clock,
supply) stands in a row at the upper edge, below the connectors. The searching itself is done by ``layout.cpp``, which is built on first use.
"""
from __future__ import annotations

import math
import subprocess
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..verify.fast import build
from .footprints import Foot, foot

SOURCE = Path(__file__).with_name("layout.cpp")
GRID = 0.35                                        # mm between two tracks, centre to centre
TRACK, CLEAR, VIA, HOLE = 0.2, 0.15, 0.55, 0.3     # width of a track, distance, diameter of a via and of its hole
SLOT = (14, 12)                                    # cells
SIDE, HEAD, FOOT = 8, 32, 24                       # cells beside, above and below the slots
FILL = 0.88                                        # share of the slots that are used
SCREW, WASHER = 3.2, 6.4                           # mm
ROUNDS = 60


@dataclass
class Placed:
    part: object
    foot: Foot
    x: float
    y: float
    turn: int = 0                                  # quarters, clockwise as seen from above

    def at(self, x, y):
        for _ in range(self.turn):
            x, y = -y, x
        return self.x + x, self.y + y

    def box(self, x0, y0, x1, y1):
        (a, b), (c, d) = self.at(x0, y0), self.at(x1, y1)
        return min(a, c), min(b, d), max(a, c), max(b, d)

    def pads(self):
        """(net, pad, x0, y0, x1, y1)"""
        for pin, net in self.part.pins.items():
            p = self.foot.pad(pin)
            yield net, p, *self.box(p.x - p.w / 2, p.y - p.h / 2, p.x + p.w / 2, p.y + p.h / 2)


@dataclass
class Layout:
    board: object
    width: float
    height: float
    placed: list
    tracks: list = field(default_factory=list)     # (net, 0 top or 1 bottom, x0, y0, x1, y1)
    vias: list = field(default_factory=list)       # (net, x, y)
    screws: list = field(default_factory=list)     # (x, y)
    unrouted: list = field(default_factory=list)   # nets
    slots: tuple = ()                              # columns, rows, x and y of the upper left corner
    log: list = field(default_factory=list)
    signs: list = field(default_factory=list)      # (name of a block, height of its letters, x0, y0, x1, y1)

    def length(self):
        return sum(math.hypot(q[4] - q[2], q[5] - q[3]) for q in self.tracks)


def _run(mode, job, tell):
    exe = build(SOURCE, "layout")
    if exe is None:
        raise ValueError("drawing a board needs a C++ compiler (g++ or clang++)")
    p = subprocess.Popen([exe, mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    said = []

    def listen():
        for line in p.stderr:
            said.append(line.strip())
            tell(line.strip())
    ear = threading.Thread(target=listen, daemon=True)
    ear.start()
    hand = threading.Thread(target=lambda: (p.stdin.write(job), p.stdin.close()), daemon=True)
    hand.start()
    out = p.stdout.read()
    ear.join(), hand.join()
    if p.wait():
        raise RuntimeError(f"the board layout failed in step {mode!r}: {' '.join(said[-3:])}")
    return out.split("\n"), said


@dataclass
class Area:
    """A rectangle of slots for one block of the chip."""
    name: str
    parts: list                                    # indices into the parts of the board
    x: float = 0.0                                 # its middle on the die
    y: float = 0.0
    box: tuple = ()                                # first column and row, and those behind the last
    sign: int = 0                                  # slots its name takes
    size: float = 0.0                              # height of the letters, mm

    @property
    def need(self):
        return math.ceil(len(self.parts) / FILL) + self.sign


LETTER, LEAST = 2.6, 1.3                           # height of the names of the blocks, mm


def _sign(area, columns):
    """Slots for the name of a block, written in its upper left corner."""
    wide = 0.95 * len(area.name)
    area.size = min(LETTER, max((columns * SLOT[0] * GRID - 1.5) / wide, LEAST)) if area.name else 0.0
    area.sign = math.ceil((area.size * wide + 1.5) / (SLOT[0] * GRID)) if area.name else 0
    return area.sign <= columns


def _divide(areas, box, size, memo):
    """Cut a rectangle of slots into one per block, so that they lie as on the die. (cost, {index: box})"""
    key = tuple(i for i, _ in areas), box
    if key in memo:
        return memo[key]
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 1 or h < 1 or w * h < sum(a.need for _, a in areas):
        return 1e18, {}
    if len(areas) == 1:
        i, a = areas[0]
        ratio = w * SLOT[0] / (h * SLOT[1])
        off = math.hypot((x0 + x1) / 2 / size[0] - a.x, (y0 + y1) / 2 / size[1] - a.y)
        narrow = max(ratio, 1 / ratio)
        fits = w * h - max(0, a.need)
        memo[key] = (len(a.parts) * (off * 4 + max(narrow - 1.6, 0) ** 1.5 * 0.4) + (1e6 if not _sign(a, w) or fits < 0 else 0), {i: box})
        return memo[key]
    options = []
    total = sum(a.need for _, a in areas)
    for across in (True, False):
        row = sorted(areas, key=lambda q: (q[1].x if across else q[1].y, q[0]))
        for k in range(1, len(row)):
            first = sum(a.need for _, a in row[:k])
            pos = [(a.x if across else a.y) for _, a in row]
            clear = pos[k] - pos[k - 1]                                  # how far apart they lie on the die at this cut
            even = min(first, total - first) / total
            options.append((-(clear * 2 + even), across, k, first, row))
    options.sort(key=lambda q: q[:4])
    best = (1e18, {})
    for _, across, k, first, row in options[:6 if len(areas) < 5 else 3]:
        n = w if across else h
        m = min(max(round(n * first / total), 1), n - 1) if n > 1 else 0
        for c in {m, m + 1, m - 1} if len(areas) < 5 else {m}:
            if not 0 < c < n:
                continue
            one = (x0, y0, x0 + c, y1) if across else (x0, y0, x1, y0 + c)
            two = (x0 + c, y0, x1, y1) if across else (x0, y0 + c, x1, y1)
            a = _divide(tuple(sorted(row[:k], key=lambda q: q[0])), one, size, memo)
            if a[0] >= best[0]:
                continue
            b = _divide(tuple(sorted(row[k:], key=lambda q: q[0])), two, size, memo)
            if a[0] + b[0] < best[0]:
                best = a[0] + b[0], {**a[1], **b[1]}
    memo[key] = best
    return best


def _spread(items, x0, y0, x1, y1, closed, out):
    """Halve the slots and the parts, by turns across and along, until every part has a slot. ``items``: (x, y, key)."""
    if not items:
        return
    room = [(x, y) for y in range(y0, y1) for x in range(x0, x1) if (x, y) not in closed]
    if len(items) == 1 or (x1 - x0 == 1 and y1 - y0 == 1):
        cx, cy = (x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2
        room.sort(key=lambda q: abs(q[0] - cx) + abs(q[1] - cy))
        for (_, _, key), q in zip(items, room, strict=False):
            out[key] = q
        return
    wide = (x1 - x0) * SLOT[0] >= (y1 - y0) * SLOT[1] and x1 - x0 > 1 or y1 - y0 == 1
    items = sorted(items, key=lambda q: (q[0], q[1], q[2]) if wide else (q[1], q[0], q[2]))
    if wide:
        m = (x0 + x1) // 2
        a, b, near = (x0, y0, m, y1), (m, y0, x1, y1), sum(q[0] < m for q in room)
    else:
        m = (y0 + y1) // 2
        a, b, near = (x0, y0, x1, m), (x0, m, x1, y1), sum(q[1] < m for q in room)
    k = min(near, max(len(items) - (len(room) - near), round(len(items) * near / len(room))))
    _spread(items[:k], *a, closed, out)
    _spread(items[k:], *b, closed, out)


def _where(parts, nets_at):
    """Parts without a place on the die lie where the parts are that they are connected to."""
    at = {i: p.at for i, p in enumerate(parts) if p.at}
    for _ in range(8):
        for i, p in enumerate(parts):
            if p.at:
                continue
            near = [at[k] for n in p.pins.values() for k in nets_at.get(n, ()) if k != i and k in at]
            if near:
                at[i] = (sum(q[0] for q in near) / len(near), sum(q[1] for q in near) / len(near))
    x = sorted(q[0] for q in at.values()) or [0]
    for i in range(len(parts)):
        at.setdefault(i, (x[0], 0))
    return at


def _blocks(parts, free, at, blocks):
    """Areas for the blocks: a part belongs to the box it lies in on the photograph, else to the nearest one."""
    if not blocks:
        return [Area("", list(free))]
    def far(b, x, y):
        return min((max(q[0] - x, 0, x - q[2]) + max(q[1] - y, 0, y - q[3]) for q in b["boxes"]), default=1e9)
    out = [Area(b["name"], []) for b in blocks]
    for i in free:
        out[min(range(len(blocks)), key=lambda k: far(blocks[k], *at[i]))].parts.append(i)
    out = [a for a in out if a.parts]
    for a in out:
        a.x, a.y = (sum(at[i][k] for i in a.parts) / len(a.parts) for k in (0, 1))
    x0, x1, y0, y1 = (f(a.__dict__[k] for a in out) for k in "xy" for f in (min, max))
    for a in out:                                  # as shares of the board
        a.x, a.y = 0.1 + 0.8 * (a.x - x0) / max(x1 - x0, 1), 0.1 + 0.8 * (a.y - y0) / max(y1 - y0, 1)
    return out


def place(b, *, blocks=(), moves=None, seed=1, tell=lambda s: None):
    """A Layout without tracks. ``blocks``: [{"name": , "boxes": [[x0, y0, x1, y1]]}] on the photograph."""
    feet = [foot(p) for p in b.parts]
    rails = (b.vdd, b.gnd)
    small = [i for i, f in enumerate(feet) if not f.through]
    big = [i for i, f in enumerate(feet) if f.through]
    shared = [i for i in small if b.parts[i].kind == "C" and set(b.parts[i].pins.values()) == set(rails) and feet[i].name == "C_0603"]
    ours = [i for i in small if not b.parts[i].at and i not in set(shared)]                      # not on the chip: a row of their own
    free = sorted(set(small) - set(shared) - set(ours))
    nets_at = defaultdict(list)
    for i in small:
        for n in set(b.parts[i].pins.values()) - set(rails):
            nets_at[n].append(i)
    at = _where(b.parts, nets_at)
    areas = _blocks(b.parts, free, at, [q for q in blocks if q.get("boxes")])
    many = Counter({k: sum(b.parts[i].kind in ("nmos", "pmos") for i in a.parts) for k, a in enumerate(areas)})
    total = max(sum(many.values()), 1)
    quota = {k: int(len(shared) * n / total) for k, n in many.items()}
    for k, _ in sorted(many.items(), key=lambda q: -(len(shared) * q[1] / total % 1))[: len(shared) - sum(quota.values())]:
        quota[k] += 1
    rest, supply = list(shared), {}
    for k, a in enumerate(areas):                  # the capacitors of the supply lie evenly between the others
        supply[k], rest = rest[: quota.get(k, 0)], rest[quota.get(k, 0):]
        a.parts = a.parts + supply[k]
        _sign(a, 99)
    xs, ys = sorted(at[i][0] for i in free), sorted(at[i][1] for i in free)
    k = len(free) // 200
    w, h = max(xs[-1 - k] - xs[k], 1), max(ys[-1 - k] - ys[k], 1)
    slots = max(1, sum(a.need for a in areas))
    nx = max(1, round(math.sqrt(slots * min(max(w / h, 0.5), 2.0) * SLOT[1] / SLOT[0])))         # the shape of the die
    heads = sum(feet[i].yard[2] - feet[i].yard[0] + 8 for i in big) / GRID / SLOT[0]
    nx = max(nx, math.ceil(heads + 2 * WASHER / GRID / SLOT[0]))         # the connectors have to fit side by side
    extra = Area("ADDED: SUPPLY AND CLOCK" if blocks else "", ours)
    if ours:
        _sign(extra, nx)
        extra.box = 0, 0, nx, math.ceil((len(ours) / FILL + extra.sign) / nx)
    first = extra.box[3] if ours else 0
    ny = first + max(1, math.ceil(slots / nx))
    while True:
        cost, boxes = _divide(tuple(enumerate(areas)), (0, first, nx, ny), (nx, ny), {})
        if boxes and cost < 1e6 and all(_sign(areas[i], q[2] - q[0]) and (q[2] - q[0]) * (q[3] - q[1]) >= len(areas[i].parts) + areas[i].sign for i, q in boxes.items()):
            break
        nx, ny = (nx + 1, ny) if nx * SLOT[0] < (ny - first) * SLOT[1] else (nx, ny + 1)
        if ours:
            extra.box = 0, 0, nx, first
    for i, q in boxes.items():
        areas[i].box = q
    slot, closed, lattice = {}, set(), set()
    owner = [-1] * (nx * ny)
    for k, a in enumerate([*areas, *([extra] if ours else [])]):
        x0, y0, x1, y1 = a.box
        mine = set()
        for y in range(y0, y1):
            for x in range(x0, x1):
                if y == y0 and x - x0 < a.sign:
                    closed.add((x, y))
                else:
                    owner[y * nx + x] = k
                    mine.add((x, y))
        caps = supply.get(k, [])
        if caps:
            cols = min(max(1, round(math.sqrt(len(caps) * (x1 - x0) * SLOT[0] / ((y1 - y0) * SLOT[1])))), x1 - x0)
            rows = math.ceil(len(caps) / cols)
            for q, i in enumerate(caps):
                r, c = divmod(q, cols)
                row = min(len(caps) - r * cols, cols)
                want = x0 + (c + 0.5) * (x1 - x0) / row - 0.5, y0 + (r + 0.5) * (y1 - y0) / rows - 0.5
                slot[i] = min(mine - lattice, key=lambda s: ((s[0] - want[0]) ** 2 + (s[1] - want[1]) ** 2, s))
                lattice.add(slot[i])
        _spread([(*at[i], i) for i in a.parts if i not in set(caps)], *a.box, closed | lattice, slot)
    width, height = (2 * SIDE + nx * SLOT[0]) * GRID, (HEAD + FOOT + ny * SLOT[1]) * GRID
    left, top = SIDE * GRID, HEAD * GRID
    px, py = SLOT[0] * GRID, SLOT[1] * GRID
    # through-hole parts in the strip at the upper edge
    fixed, x = [], WASHER + 4
    gap = (width - 2 * x - sum(feet[i].yard[2] - feet[i].yard[0] for i in big)) / max(len(big), 1)
    for i in big:
        f = feet[i]
        x += gap / 2
        fixed.append(Placed(b.parts[i], f, round(x - f.yard[0], 3), 5.2))
        x += f.yard[2] - f.yard[0] + gap / 2
    number = {n: k for k, n in enumerate(sorted(b.names))}
    points = [(-1 if n in rails else number[n], (q[0] + q[2]) / 2 - left, (q[1] + q[3]) / 2 - top) for p in fixed for n, _, *q in p.pads()]
    moves = moves or 4000 * len(small)
    job = [f"{nx} {ny} {px} {py} 0.35 {moves} {seed} {len(small)} {len(number)} {len(points)}", " ".join(map(str, owner))]
    for i in small:
        p, f, s = b.parts[i], feet[i], slot[i]
        job.append(f"{len(p.pins)} {s[1] * nx + s[0]} 0 {(i in set(shared)) + 2 * f.half} {(s[0] + .5) * px} {(s[1] + .5) * py}")
        job += [f"{-1 if n in rails else number[n]} {f.pad(k).x} {f.pad(k).y - f.lift}" for k, n in p.pins.items()]
    job += [f"{n} {a} {c}" for n, a, c in points]
    out, said = _run("place", "\n".join(job) + "\n", tell)
    placed = list(fixed)
    for i, line in zip(small, out, strict=False):
        s, turn = map(int, line.split())
        p = Placed(b.parts[i], feet[i], left + (s % nx + 0.5) * px, top + (s // nx + 0.5) * py, turn)
        p.x, p.y = (round(v, 4) for v in p.at(0, -feet[i].lift))
        placed.append(p)
    m = WASHER / 2 + 1
    signs = [(a.name, a.size, *(left + a.box[0] * px, top + a.box[1] * py, left + a.box[2] * px, top + a.box[3] * py))
             for a in [*areas, *([extra] if ours else [])] if a.name]
    return Layout(b, round(width, 3), round(height, 3), placed, slots=(nx, ny, left, top), log=said, signs=signs,
                  screws=[(m, m), (width - m, m), (m, height - m), (width - m, height - m)])


def _cells(x0, y0, x1, y1, more):
    """First and last cells whose middle lies in the rectangle, widened by ``more``."""
    e = 1e-6
    return (math.ceil((x0 - more) / GRID - 0.5 + e), math.ceil((y0 - more) / GRID - 0.5 + e),
            math.floor((x1 + more) / GRID - 0.5 - e), math.floor((y1 + more) / GRID - 0.5 - e))


def route(q, *, rounds=ROUNDS, tell=lambda s: None):
    """Draw the tracks of a Layout."""
    b = q.board
    nx, ny = round(q.width / GRID), round(q.height / GRID)
    nets, pads = [], []                            # a pad of a rail is a net of its own: each one gets its own hole
    number = {}
    for p in q.placed:
        for net, pad, *box in p.pads():
            rail = net in (b.vdd, b.gnd)
            if rail:
                k = len(nets)
                nets.append(net)
            elif (k := number.get(net)) is None:
                k = number[net] = len(nets)
                nets.append(net)
            pads.append((k, int(rail and not pad.drill), 2 if pad.drill else 0, *_cells(*box, -0.05), *_cells(*box, CLEAR + TRACK / 2),
                         *_cells(*box, CLEAR + VIA / 2), *_cells(*box, VIA / 2)))
        for pad in p.foot.pads:                    # pads without a net
            if pad.number not in {p.foot.pad(k).number for k in p.part.pins}:
                box = p.box(pad.x - pad.w / 2, pad.y - pad.h / 2, pad.x + pad.w / 2, pad.y + pad.h / 2)
                pads.append((-1, 0, 2 if pad.drill else 0, *_cells(*box, -0.05), *_cells(*box, CLEAR + TRACK / 2), *_cells(*box, CLEAR + VIA / 2), *_cells(*box, VIA / 2)))
    r = WASHER / 2
    closed = [_cells(x - r, y - r, x + r, y + r, VIA / 2) for x, y in q.screws]
    closed += [(0, 0, nx - 1, 1), (0, ny - 2, nx - 1, ny - 1), (0, 0, 1, ny - 1), (nx - 2, 0, nx - 1, ny - 1)]
    job = [f"{nx} {ny} {rounds} {len(nets)} {len(pads)} {len(closed)}"] + [" ".join(map(str, p)) for p in pads + closed]
    out, said = _run("route", "\n".join(job) + "\n", tell)
    q.log += said
    q.tracks, q.vias, q.unrouted = [], [], []

    def mm(c):
        return round((c % nx + 0.5) * GRID, 4), round((c // nx + 0.5) * GRID, 4)
    for line in out:
        if not line:
            continue
        what, *v = line.split()
        v = [int(z) for z in v]
        if what == "t":
            q.tracks.append((nets[v[0]], v[1], *mm(v[2]), *mm(v[3])))
        elif what == "v":
            q.vias.append((nets[v[0]], *mm(v[1])))
        else:
            q.unrouted.append(nets[v[0]])
    return q


def faults(q):
    """An own look at the finished drawing: (pairs of nets that come too close, nets that are not joined)."""
    from shapely import STRtree
    from shapely.geometry import LineString, Point, box
    b = q.board
    things = []                                    # (net, layers, shape, reaches the inner layers)
    for p in q.placed:
        things += [(net, (0, 1) if pad.drill else (0,), box(*r), bool(pad.drill)) for net, pad, *r in p.pads()]
    things += [(n, (layer,), LineString([(x0, y0), (x1, y1)]).buffer(TRACK / 2), False) for n, layer, x0, y0, x1, y1 in q.tracks]
    things += [(n, (0, 1), Point(x, y).buffer(VIA / 2), True) for n, x, y in q.vias]
    root = list(range(len(things)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    close = set()
    for layer in (0, 1):
        mine = [i for i, t in enumerate(things) if layer in t[1]]
        shapes = [things[i][2] for i in mine]
        for a, z in STRtree(shapes).query(shapes, predicate="dwithin", distance=CLEAR - 1e-3).T:
            if a >= z:
                continue
            i, k = mine[a], mine[z]
            if things[i][0] != things[k][0]:
                close.add(tuple(sorted((things[i][0], things[k][0]))))
            elif shapes[a].intersects(shapes[z]):
                root[find(i)] = find(k)
    parts, plane = defaultdict(set), {}
    for i, (net, _, _, deep) in enumerate(things):
        if deep and net in (b.vdd, b.gnd):         # the inner layer joins them
            root[find(i)] = find(plane.setdefault(net, i))
    for i, t in enumerate(things):
        parts[t[0]].add(find(i))
    return sorted(close), sorted(n for n, r in parts.items() if len(r) > 1)
