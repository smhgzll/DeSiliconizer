"""The circuit as symbols that a person can read: gates, selectors, flip-flops, memories, single transistors.

The logic model says what every net does. This module says what to draw for it:

* every transistor belongs to exactly one element, or to the list of those that are not drawn, with the reason;
* a function is shown as the plainest symbol that computes it. If two inputs are always opposite, one of them is
  left out, and what looks like a complex gate is often a selector or an XOR;
* a memory is one box: its cell array, its decoders and the inverters that only serve it;
* what no rule explains is drawn as transistors, not as a guess.

Nothing here depends on a file format. ``backends/sheets.py`` places the elements on sheets.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .switch import MAX_VARS, isop, truth

WORDS = {
    "INV": "Turns its input over.",
    "BUF": "Passes its input on.",
    "NAND": "Low only if all inputs are high.",
    "NOR": "High only if all inputs are low.",
    "AND": "High only if all inputs are high.",
    "OR": "Low only if all inputs are low.",
    "XOR": "High if the two inputs differ.",
    "XNOR": "High if the two inputs are equal.",
    "MUX": "A selector: S chooses which of the two inputs is passed on.",
    "SOP": "Several AND gates into one OR, built as a single gate.",
    "DFF": "Remembers one bit. It takes over D at the edge of its clock and keeps it until the next one.",
    "TFF": "Changes its state at every edge of its clock, so it halves the frequency.",
    "LATCH": "Remembers one bit. It follows D while EN is active and keeps the last value otherwise.",
    "STORE": "Keeps its value on the wire itself until one of the two conditions sets it anew.",
    "PNAND": "A NAND that is charged first through P and read afterwards.",
    "TG": "A switch: passes the signal while EN is active.",
    "ROM": "A memory whose content is fixed by the metal layer: a transistor is wired to its line or it is not.",
    "SR": "Two gates that hold each other: the upper input sets the bit, the lower one clears it, in between it is kept.",
    "PULL": "A transistor that always conducts. It works as a resistor and holds the wire at one level while nothing else drives it.",
    "MOS": "Single transistors that no rule turns into a gate.",
}


@dataclass
class Pin:
    name: str
    net: int
    side: str = "l"                        # l: read by the element, r: driven by it
    inv: bool = False                      # drawn with a bubble


@dataclass
class Element:
    kind: str
    pins: list
    transistors: list
    conf: float = 1.0
    shape: tuple = ()                      # what the symbol needs to know beyond its pins
    note: str = ""
    box: tuple = ()                        # on the photograph
    part_of: int | None = None             # logic in front of a register that is built into it
    id: int = 0
    block: str = ""

    @property
    def words(self):
        return WORDS.get(self.kind, "")

    def nets(self, side=None):
        return [p.net for p in self.pins if side in (None, p.side)]


@dataclass
class Elements:
    items: list
    inner: dict                            # nets that exist only in the drawing (between the two parts of one register) -> name
    hidden: dict = field(default_factory=dict)       # transistor -> why it is not drawn

    def of_transistor(self):
        return {t: e.id for e in self.items if e.part_of is None for t in e.transistors}


# ---- functions
def _vars(*cubes):
    return sorted({v for cs in cubes for c in cs for v, _ in c})


def _cof(cubes, var, val):
    return frozenset(frozenset(q for q in c if q[0] != var) for c in cubes if (var, 1 - val) not in c)


def minimal(cubes):
    """The same function with few cubes. Leaves functions of very many inputs alone."""
    v = _vars(cubes)
    if not v or len(v) > min(MAX_VARS, 10):
        return frozenset(cubes)
    t = truth(cubes, v)
    return frozenset(isop(t, t, v)[0])


def inverse(cubes):
    v = _vars(cubes)
    if len(v) > min(MAX_VARS, 10):
        return None
    t = ~truth(cubes, v) & ((1 << (1 << len(v))) - 1)
    return frozenset(isop(t, t, v)[0])


def symbol(on1):
    """(kind, inputs as [(name, net, inverted)], shape) of the plainest symbol for a function; None if it is constant."""
    f1 = minimal(on1)
    f0 = inverse(f1)
    if not f1 or frozenset() in f1:
        return None
    v, plain = _vars(f1), "ABCDEFGHJKLMNP"
    named = lambda lits: [(plain[i] if i < len(plain) else f"I{i}", n, inv) for i, (n, inv) in enumerate(lits)]      # noqa: E731
    if f0 is None:
        return "SOP", *_sop(f1, False)
    if len(v) == 1:
        return ("BUF" if (v[0], 1) in next(iter(f1)) else "INV"), [("A", v[0], False)], ()
    if len(v) == 2 and len(f1) == 2 and all(len(c) == 2 for c in f1):
        same = frozenset([(v[0], 1), (v[1], 1)]) in f1
        return ("XNOR" if same else "XOR"), named([(n, False) for n in v]), ()
    if len(v) == 3:
        for s in v:
            a, b = minimal(_cof(f1, s, 1)), minimal(_cof(f1, s, 0))
            if len(a) == len(b) == 1 and len(next(iter(a))) == len(next(iter(b))) == 1:
                (na, va), (nb, vb) = next(iter(next(iter(a)))), next(iter(next(iter(b))))
                if na != nb:
                    out = not va and not vb                       # both turned over: say it once, at the output
                    return "MUX", [("1", na, not va and not out), ("0", nb, not vb and not out), ("S", s, False)], (out,)
    if len(f0) == 1:                                              # low in one case only
        lits = sorted(next(iter(f0)))
        if any(q for _, q in lits):
            return "NAND", named([(n, not q) for n, q in lits]), (len(lits),)
        return "OR", named([(n, False) for n, _ in lits]), (len(lits),)
    if len(f1) == 1:
        lits = sorted(next(iter(f1)))
        if sum(q for _, q in lits) * 2 > len(lits):
            return "AND", named([(n, not q) for n, q in lits]), (len(lits),)
        return "NOR", named([(n, bool(q)) for n, q in lits]), (len(lits),)
    size = lambda f: sum(map(len, f)) + len(f)                                                                      # noqa: E731
    return ("SOP", *_sop(f0, True)) if size(f0) <= size(f1) else ("SOP", *_sop(f1, False))


def _sop(cubes, out):
    groups = sorted((sorted(c) for c in cubes), key=lambda c: (-len(c), c))
    pins = [(f"{chr(65 + i % 26)}{j + 1}", n, not q) for i, c in enumerate(groups) for j, (n, q) in enumerate(c)]
    return pins, (tuple(len(c) for c in groups), out)


# ---- the circuit
class Builder:
    def __init__(self, d, lg, m):
        self.d, self.lg, self.m = d, lg, m
        self.T = {t.id: t for t in d.transistors}
        self.rails = {d.vdd, d.gnd}
        self.owner, self.items, self.inner, self.hidden = {}, [], {}, {}
        self.reads, self.ends = defaultdict(set), defaultdict(set)
        for t in d.transistors:
            self.reads[t.gate].add(t.id)
            self.ends[t.source].add(t.id)
            self.ends[t.drain].add(t.id)
        self.inv = {g.output: g for g in d.gates if g.type == "INV" and len(g.inputs) == 1}
        self.new = max((n.id for n in d.nets), default=0) + 1000

    # -- help
    def root(self, n):
        flip = 0
        while n in self.lost:
            n, flip = self.lost[n], flip ^ 1
        r, i = self.lg.alias.find(n)
        return r, i ^ flip

    def lose(self):
        """Inverters of which one transistor ends nowhere: {output: input}. Both gates and the output are there, the wire to the supply is not."""
        d, half = self.d, {}
        for t in d.transistors:
            near, far = (d.vdd, d.gnd) if t.type == "pmos" else (d.gnd, d.vdd)
            if near not in (t.source, t.drain) or t.gate in self.rails:
                continue
            n = t.drain if t.source == near else t.source
            if n in self.rails or len(self.ends[n]) < 2 or not self.reads[n]:
                continue
            ends = [self.T[i] for i in self.ends[n] if i != t.id]
            o = next((u for u in ends if u.type != t.type and u.gate == t.gate), None)
            if o is None or any(u.type == t.type and near in (u.source, u.drain) or far in (u.source, u.drain) for u in ends):
                continue
            x = o.drain if o.source == n else o.source
            if x not in self.rails and len(self.ends[x]) == 1 and not self.reads[x]:
                half[n] = t.gate, [t.id, o.id]
        return half

    def opposite(self, a, b):
        (ra, ia), (rb, ib) = self.root(a), self.root(b)
        return ra == rb and ia != ib

    def plain(self, *cubes):
        """The cubes with one net for all that are always equal or opposite; prefers the net that comes first in the signal path."""
        v = _vars(*cubes)
        group = defaultdict(list)
        for n in v:
            group[self.root(n)[0]].append(n)
        swap = {}
        for g in group.values():
            if len(g) > 1:
                first = min(g, key=lambda n: (self._depth(n), n))
                for n in g:
                    swap[n] = first, self.root(n)[1] ^ self.root(first)[1]
        if not swap:
            return cubes
        out = []
        for cs in cubes:
            new = set()
            for c in cs:
                q = {(swap[n][0], b ^ swap[n][1]) if n in swap else (n, b) for n, b in c}
                if not any((n, 1 - b) in q for n, b in q):
                    new.add(frozenset(q))
            out.append(minimal(new) if new else frozenset())
        return tuple(out)

    def _depth(self, n):
        k = 0
        while n in self.inv and k < 20:
            n, k = self.inv[n].inputs[0], k + 1
        return k

    def free(self, ts):
        return all(t not in self.owner for t in ts)

    def add(self, kind, pins, ts, conf=None, **more):
        e = Element(kind, pins, sorted(ts), min((self.T[t].ev.conf for t in ts), default=1.0) if conf is None else conf, **more)
        e.id = len(self.items)
        if ts:
            b = [self.T[t].bbox for t in ts]
            e.box = (int(min(q[0] for q in b)), int(min(q[1] for q in b)), int(max(q[2] for q in b)), int(max(q[3] for q in b)))
        self.items.append(e)
        if e.part_of is None:
            for t in ts:
                self.owner[t] = e.id
        return e

    def take(self, e, ts):
        """More transistors for an element."""
        e.transistors = sorted({*e.transistors, *ts})
        for t in ts:
            self.owner[t] = e.id
        b = [self.T[t].bbox for t in e.transistors]
        e.box = (int(min(q[0] for q in b)), int(min(q[1] for q in b)), int(max(q[2] for q in b)), int(max(q[3] for q in b)))
        e.conf = min(e.conf, *(self.T[t].ev.conf for t in ts)) if ts else e.conf

    def read_outside(self, n, e):
        """Does anything but this element listen to the net, or is it a pad or a named net?"""
        return any(self.owner.get(t) != e.id for t in self.reads[n]) or any(self.owner.get(t) != e.id for t in self.ends[n])

    # -- transistors that do nothing
    def idle(self):
        d = self.d
        for t in d.transistors:
            tied = t.gate == (d.vdd if t.type == "pmos" else d.gnd)
            if tied and t.id not in self.array:
                self.hidden[t.id] = "always off"
            elif t.source == t.drain:
                self.hidden[t.id] = "both ends on one net"
        self.owner.update(dict.fromkeys(self.hidden, -1))

    # -- memories
    def memories(self):
        d, arrays = self.d, [set(b.members["transistors"]) for b in self.d.blocks if b.type == "transistor_array"]
        for g in d.gates:                                         # the rows of a decoder are gates to the logic
            for a in arrays:
                if a & set(g.transistors):
                    a |= set(g.transistors)
        nets = lambda ts: {n for t in ts for n in (self.T[t].gate, self.T[t].source, self.T[t].drain)} - self.rails    # noqa: E731
        lines = lambda ts: {n for t in ts for n in (self.T[t].source, self.T[t].drain)} - self.rails                  # noqa: E731
        merged = []
        for a in arrays:                                          # a decoder and the cells whose lines it drives
            a = set(a)
            for b in [b for b in merged if lines(a) & nets(b) and lines(b) & nets(a) or len(lines(a) & nets(b)) + len(lines(b) & nets(a)) > 3]:
                merged.remove(b)
                a |= b
            merged.append(a)
        self.array = set().union(*merged) if merged else set()
        self.idle()
        for a in merged:
            word = {n for n in lines(a) if any(t in a for t in self.reads[n])}          # driven by the decoder, read by the cells
            for ts in self.groups(lambda t: t.id not in self.owner and t.id not in a):  # columns the array finder has missed
                if len({self.T[t].gate for t in ts} & word) >= 3:
                    a |= set(ts)
            own = lines(a)
            for t in d.transistors:                               # charges a line, or is a cell that was never wired
                ends = {t.source, t.drain} - self.rails
                if t.id in a or not ends or not ends <= own:
                    continue
                if self.hidden.get(t.id) == "always off" or t.id not in self.owner and self.rails & {t.source, t.drain}:
                    a.add(t.id)
                    self.hidden.pop(t.id, None)
            self.roms.append(self.add("ROM", [], a))
            self.serve(self.roms[-1])

    def finish_memories(self):
        """What is still loose at the lines of a memory selects or charges them; gates that only turn its address over belong to it too."""
        for e in self.roms:
            while True:
                own = {n for t in e.transistors for n in (self.T[t].source, self.T[t].drain)} - self.rails
                more = [t for n in own for t in self.ends[n] if t not in self.owner]
                if not more:
                    break
                self.take(e, more)
            self.serve(e)
            self.rom_pins(e)
            while True:
                have = {self.root(n)[0] for n in e.nets("l")}
                x = next((x for x in self.items if x.kind in ("NOR", "NAND", "INV") and x.transistors and {self.root(n)[0] for n in x.nets("l")} <= have
                          and self.reads[x.nets("r")[0]] and all(self.owner.get(t) == e.id for t in self.reads[x.nets("r")[0]])), None)
                if x is None:
                    break
                self.take(e, x.transistors)
                x.transistors = []
                self.rom_pins(e)
        self.compact()

    def tidy(self):
        """An inverter whose output no symbol shows only makes the second phase for selectors and registers. It joins one of them."""
        shown = {n for e in self.items for n in e.nets("l")}
        for x in self.items:
            if x.kind != "INV" or not x.transistors:
                continue
            o = x.nets("r")[0]
            users = [self.owner[t] for t in self.reads[o] if self.owner.get(t, -1) >= 0]
            if o in shown or not users or self.named(o):
                continue
            self.take(self.items[max(sorted(set(users)), key=users.count)], x.transistors)
            x.transistors = []
        self.compact()

    def compact(self):
        self.items = [x for x in self.items if x.transistors or x.part_of is not None]
        new = {x.id: i for i, x in enumerate(self.items)}
        self.owner = {t: new.get(i, i) for t, i in self.owner.items()}
        for i, x in enumerate(self.items):
            x.id = i
            x.part_of = None if x.part_of is None else new[x.part_of]

    def serve(self, e):
        """Inverters that nothing but this element listens to belong to it."""
        while True:
            more = [g for n, g in self.inv.items() if self.free(g.transistors) and self.reads[n] | self.ends[n] - set(g.transistors)
                    and all(self.owner.get(t) == e.id for t in self.reads[n] | self.ends[n] - set(g.transistors))]
            if not more:
                return
            for g in more:
                self.take(e, g.transistors)

    def close(self, e):
        """Inverters on the way from a net of the element back into it: they hold the bit."""
        inside = lambda n: any(self.owner.get(t) == e.id for t in self.reads[n] | self.ends[n])                        # noqa: E731
        back = {}

        def leads(n, depth=0):
            if n not in back:
                back[n] = False
                back[n] = inside(n) or depth < 4 and any(leads(o, depth + 1) for o, g in self.inv.items() if g.inputs == [n] and self.free(g.transistors))
            return back[n]
        out = {n for t in e.transistors for n in (self.T[t].source, self.T[t].drain)} - self.rails - {p.net for p in e.pins if p.side == "l"}
        todo, got = list(out), []
        while todo:
            n = todo.pop()
            for o, g in self.inv.items():
                if g.inputs == [n] and self.free(g.transistors) and leads(o):
                    self.take(e, g.transistors)
                    got.append(o)
                    todo.append(o)
        return got

    def rom_pins(self, e):
        ts = set(e.transistors)
        ends = {n for t in ts for n in (self.T[t].source, self.T[t].drain)} - self.rails
        gates = {self.T[t].gate for t in ts} - self.rails - ends
        by = {}
        for n in sorted(gates):                                   # a line and its opposite are one input
            r, i = self.root(n)
            if r not in by or (i, self._depth(n)) < (by[r][1], self._depth(by[r][0])):
                by[r] = n, i
        left = sorted(n for n, _ in by.values())
        right = sorted(n for n in ends if self.read_outside(n, e))
        e.pins = [Pin(f"I{i}", n) for i, n in enumerate(left)] + [Pin(f"O{i}", n, "r") for i, n in enumerate(right)]
        cells = sum(1 for t in ts if t in self.array)
        e.note = f"{len(ts)} transistors, {cells} of them in the regular arrays"

    # -- storage
    def groups(self, want):
        """Sets of transistors that are connected through their ends."""
        par = {}

        def find(x):
            while par.setdefault(x, x) != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        ts = [t for t in self.d.transistors if want(t)]
        for t in ts:
            for n in (t.source, t.drain):
                if n not in self.rails:
                    par[find(("t", t.id))] = find(("n", n))
        out = defaultdict(list)
        for t in ts:
            out[find(("t", t.id))].append(t.id)
        return list(out.values())

    def gates_of_pass(self):
        """[(a, b, gate of the NMOS, gate of the PMOS, ids)] for every pair that forms a transmission gate."""
        by = defaultdict(list)
        for t in self.d.transistors:
            if t.id not in self.owner and t.source != t.drain and not {t.source, t.drain} <= self.rails:
                by[frozenset((t.source, t.drain))].append(t)
        out = []
        for k, ts in by.items():
            for n in [t for t in ts if t.type == "nmos"]:
                p = next((t for t in ts if t.type == "pmos" and self.opposite(t.gate, n.gate)), None)
                if p:
                    ts = [t for t in ts if t not in (n, p)]
                    out.append((*sorted(k), n.gate, p.gate, [n.id, p.id]))
        return out

    def clocked_inverter(self, s, q):
        """The four transistors that write the opposite of q onto s while a clock allows it, with the gate of the clocked NMOS."""
        got = []
        for typ, rail in (("nmos", self.d.gnd), ("pmos", self.d.vdd)):
            for a in self.ends[s]:
                a = self.T[a]
                mid = a.drain if a.source == s else a.source
                if a.type != typ or a.id in self.owner or mid in self.rails or len(self.ends[mid]) != 2:
                    continue
                b = self.T[next(t for t in self.ends[mid] if t != a.id)]
                if b.type == typ and b.id not in self.owner and rail in (b.source, b.drain) and q in (a.gate, b.gate) and a.gate != b.gate:
                    got.append((b.gate if a.gate == q else a.gate, [a.id, b.id]))
                    break
        return (got[0][0], got[0][1] + got[1][1]) if len(got) == 2 and self.opposite(got[0][0], got[1][0]) else None

    def latches(self, pairs):
        """Transmission gate, inverter and a clocked inverter back to the start: one bit. Two in a row are a flip-flop."""
        found = {}
        tgs = self.gates_of_pass()
        for a, b, gn, gp, ts in tgs:
            for s, x in ((a, b), (b, a)):
                for n, g in self.inv.items():
                    if g.inputs == [s] and self.free(g.transistors):
                        c = self.clocked_inverter(s, n)
                        if c and self.opposite(c[0], gn) and s not in found:
                            found[s] = dict(s=s, d=x, q=n, en=gn, enp=gp, ts=[*ts, *c[1], *g.transistors])
        done = set()
        for s, w in found.items() if pairs else ():               # the slave takes the output of the master
            k = next((v for v in found.values() if w["d"] in (v["q"], v["s"]) and v["s"] != s and self.opposite(v["en"], w["en"])), None)
            if not k or k["s"] in done or s in done or not self.free(k["ts"] + w["ts"]):
                continue
            through = 1 if w["d"] == k["q"] else 0                # the storage node of the slave: D or its opposite
            true, false = (w["q"], s) if through else (s, w["q"])
            clk, rising = self.clock(w["en"], w["enp"])
            done |= {s, k["s"]}
            (r, i), (r2, i2) = self.root(k["d"]), self.root(true)
            data = [] if r == r2 and i != i2 else [Pin("D", k["d"])]                               # it loads its own opposite: no D
            e = self.add("DFF" if data else "TFF", data + [Pin("CLK", clk, inv=not rising), Pin("Q", true, "r"), Pin("Q'", false, "r")], k["ts"] + w["ts"],
                         note="two latches on opposite phases of one clock")
            self.settle(e)
        for s, w in () if pairs else found.items():
            if s not in done and self.free(w["ts"]):
                clk, high = self.clock(w["en"], w["enp"])
                e = self.add("LATCH", [Pin("D", w["d"]), Pin("EN", clk, inv=not high), Pin("Q", s, "r"), Pin("Q'", w["q"], "r")], w["ts"], note="static latch")
                self.settle(e)

    def clock(self, n, p):
        """Of the two gate nets of a pass gate, the one nearer to the source, and whether high opens the gate."""
        return (n, True) if (self._depth(n), n) <= (self._depth(p), p) else (p, False)

    def settle(self, e):
        """Take in the inverters that only serve the element, and drop outputs that nobody reads."""
        self.serve(e)
        keep = [p for p in e.pins if p.side == "l" or self.read_outside(p.net, e)]
        outs = [p for p in keep if p.side == "r"]
        e.pins = keep if outs else [p for p in e.pins if p.side == "l"] + [next(p for p in e.pins if p.side == "r")]

    def flops(self):
        blocks = {b.members["q"]: b for b in self.d.blocks if b.type == "dff"}
        for n, f in self.m.flops.items():
            b = blocks.get(n)
            ts = b.members["transistors"] if b else []
            if not ts or not self.free(ts):
                continue
            pins, d1 = [], self.plain(f.on1)[0]
            me = self.root(n)
            toggles = len(d1) == 1 and len(next(iter(d1))) == 1 and (lambda q: self.root(q[0])[0] == me[0] and self.root(q[0])[1] ^ me[1] ^ q[1] == 0)(next(iter(next(iter(d1)))))
            front = []
            if not toggles:
                pins.append(self.feed("D", f.on1, f.on0, front))
            pins.append(Pin("CLK", *self.wired(f.clock, f.rising, ts)))
            for nm, c in (("S", f.aset), ("R", f.areset)):
                if c:
                    pins.append(self.feed(nm, c, None, front))
            e = self.add("TFF" if toggles else "DFF", pins, ts, min(f.conf, b.ev.conf), note=b.ev.note)
            seen = {}
            for o in [n, *self.close(e)]:                         # of nets that are always equal one is enough
                if self.read_outside(o, e) or o == n:
                    seen.setdefault(self.root(o)[1] ^ me[1], o)
            e.pins += [Pin("Q'" if k else "Q", o, "r") for k, o in sorted(seen.items())]
            for x in front:
                x.part_of, x.transistors, x.box, x.conf = e.id, list(e.transistors), e.box, e.conf
            self.settle(e)

    def wired(self, n, high, ts):
        """The net of a clock pair that really goes to these transistors, nearest to its source, and whether its bubble is needed."""
        r, i = self.root(n)
        near = [q for q in {self.T[t].gate for t in ts} - self.rails if self.root(q)[0] == r]
        if not near:
            return n, "l", not high
        q = min(near, key=lambda q: (self._depth(q), q))
        return q, "l", not (high ^ (self.root(q)[1] != i))

    def feed(self, name, on1, on0, front):
        """An input of a register. A function in front of it becomes a symbol of its own, on a net that exists only in the drawing."""
        c = self.plain(on1)[0]
        if len(c) == 1 and len(next(iter(c))) == 1:
            (n, v), = next(iter(c))
            return Pin(name, n, inv=not v)
        got = symbol(c)
        if got is None:
            return Pin(name, self.d.vdd if frozenset() in c else self.d.gnd)
        kind, ins, shape = got
        self.new += 1
        self.inner[self.new] = f"to {name}"
        e = self.add(kind, [Pin(a, n, inv=i) for a, n, i in ins] + [Pin("Y", self.new, "r")], [], shape=shape, part_of=-1,
                     note="built into the register behind it" + ("; loads only while one of its conditions holds" if on0 is not None else ""))
        front.append(e)
        return Pin(name, self.new)

    def stores(self):
        """Latches of the logic model, and nets that keep their charge."""
        latch = {b.members["q"]: b for b in self.d.blocks if b.type == "latch"}
        gate = {g.output: g for g in self.d.gates}
        for n, k in self.m.keep.items():
            src = latch.get(n) or gate.get(n)
            ts = (src.members["transistors"] if n in latch else src.transistors) if src else []
            if not ts or not self.free(ts) or n in self.m.flops:
                continue
            on1, on0 = self.plain(k.on1, k.on0)
            v = _vars(on1, on0)
            conf, note = min(k.conf, src.ev.conf), src.ev.note
            pre = self.precharged(n, ts)
            if pre:
                e = self.add("PNAND", [Pin("P", pre[0])] + [Pin("ABCDEFGH"[i], q) for i, q in enumerate(pre[1])] + [Pin("Y", n, "r")], ts, conf, shape=(len(pre[1]),), note=note)
                continue
            made = None
            for s in v:
                for lv in (1, 0):
                    a1, a0 = minimal(_cof(on1, s, lv)), minimal(_cof(on0, s, lv))
                    rest1, rest0 = _cof(on1, s, 1 - lv), _cof(on0, s, 1 - lv)
                    if a1 and a0 and inverse(a1) == a0 and len(a1) == 1 and len(next(iter(a1))) == 1 and not rest1 and not rest0:
                        (x, b), = next(iter(a1))
                        made = [Pin("D", x, inv=not b), Pin("EN", s, inv=not lv), Pin("Q", n, "r")]
            if made:
                self.settle(self.add("LATCH", made, ts, conf, note=note))
            else:
                self.add("STORE", [Pin("ABCDEFGHJKLMN"[i] if i < 13 else f"I{i}", q) for i, q in enumerate(v)] + [Pin("Y", n, "r")], ts, conf,
                         shape=(on1, on0), note=note)

    def precharged(self, n, ts):
        """(gate of the pull-up, inputs) if one PMOS charges the net and one chain of NMOS discharges it."""
        d = self.d
        p = [self.T[t] for t in ts if self.T[t].type == "pmos"]
        ns = [self.T[t] for t in ts if self.T[t].type == "nmos"]
        if len(p) != 1 or not ns or {p[0].source, p[0].drain} != {n, d.vdd}:
            return None
        at, order, left = n, [], list(ns)
        while left:
            nx = [t for t in left if at in (t.source, t.drain)]
            if len(nx) != 1:
                return None
            t = nx[0]
            left.remove(t)
            order.append(t.gate)
            at = t.drain if t.source == at else t.source
        return (p[0].gate, order) if at == d.gnd and len(order) > 1 else None

    # -- logic
    def gates(self):
        for g in sorted(self.d.gates, key=lambda g: g.output):
            c = self.m.comb.get(g.output)
            if c is None or not self.free(g.transistors):
                continue
            got = symbol(self.plain(c.on1)[0])
            if got is None:
                continue
            kind, ins, shape = got
            left_out = set(_vars(c.on1, c.on0)) - {n for _, n, _ in ins}
            note = g.ev.note + ("; also wired to " + ", ".join(f"n{n}" for n in sorted(left_out)) + ", always the opposite of another input or equal to it" if left_out else "")
            self.add(kind, [Pin(a, n, inv=i) for a, n, i in ins] + [Pin("Y", g.output, "r")], g.transistors, min(c.conf, g.ev.conf), shape=shape, note=note)

    def bits(self):
        """Two NAND or NOR gates of which each reads the other."""
        by = {e.nets("r")[0]: e for e in self.items if e.kind in ("NAND", "NOR") and not any(p.inv for p in e.pins)}
        for a, x in sorted(by.items()):
            b = next((n for n in x.nets("l") if n in by and a in by[n].nets("l") and by[n].kind == x.kind and n > a), None)
            if b is None or not x.transistors or not by[b].transistors:
                continue
            y, low = by[b], x.kind == "NAND"
            ins = [[p.net for p in g.pins if p.side == "l" and p.net != o] for g, o in ((x, b), (y, a))]
            e = self.add("SR", [Pin(f"S{i + 1}", n, inv=low) for i, n in enumerate(ins[0])] + [Pin(f"R{i + 1}", n, inv=low) for i, n in enumerate(ins[1])]
                         + [Pin("Q", a if low else b, "r"), Pin("Q'", b if low else a, "r")], x.transistors + y.transistors, min(x.conf, y.conf),
                         shape=(len(ins[0]), len(ins[1])), note=f"two {x.kind} gates that feed each other")
            x.transistors, y.transistors = [], []
            e.pins = [p for p in e.pins if p.side == "l" or self.read_outside(p.net, e)] or e.pins

    def pulled(self):
        """A chain of NMOS against one PMOS that is not a gate to the logic because both may conduct at once."""
        for ts in self.groups(lambda t: t.id not in self.owner):
            out = [n for n in {x for t in ts for x in (self.T[t].source, self.T[t].drain)} - self.rails if self.reads[n]]
            if len(out) == 1:
                pre = self.precharged(out[0], ts)
                if pre:
                    self.add("PNAND", [Pin("P", pre[0])] + [Pin("ABCDEFGH"[i], q) for i, q in enumerate(pre[1])] + [Pin("Y", out[0], "r")], ts,
                             shape=(len(pre[1]),), note="one PMOS against a chain of NMOS")

    def switches(self):
        """Transmission gates that are left: two on one net with opposite clocks are a selector."""
        tgs = self.gates_of_pass()
        used = set()
        for i, (a, b, gn, gp, ts) in enumerate(tgs):
            for j, (c, e, hn, hp, us) in enumerate(tgs[:i]):
                y = {a, b} & {c, e}
                if len(y) == 1 and not {i, j} & used and self.opposite(gn, hn):
                    y, = y
                    s, high = self.clock(gn, gp)
                    x1, x0 = (a if b == y else b), (c if e == y else e)
                    if self.drives(x1) + self.drives(x0) == 0 and self.drives(y):
                        continue                                  # the other way round: one source, two targets
                    one, zero = (x1, x0) if high else (x0, x1)
                    self.add("MUX", [Pin("1", one), Pin("0", zero), Pin("S", s), Pin("Y", y, "r")], ts + us, shape=(False,), note="two transmission gates")
                    used |= {i, j}
        for i, (a, b, gn, gp, ts) in enumerate(tgs):
            if i not in used:
                s, high = self.clock(gn, gp)
                x, y = (a, b) if self.drives(a) >= self.drives(b) else (b, a)
                self.add("TG", [Pin("A", x), Pin("EN", s, inv=not high), Pin("Y", y, "r")], ts, note="transmission gate; which side is the source is a guess")

    def drives(self, n):
        return int(n in self.m.comb or n in self.m.keep or any(n in e.nets("r") for e in self.items))

    def rest(self):
        d = self.d
        for t in d.transistors:                                   # an end that touches nothing else
            if t.id in self.owner:
                continue
            for n in (t.source, t.drain):
                if n not in self.rails and len(self.ends[n]) == 1 and not self.reads[n] and not self.named(n):
                    self.hidden[t.id] = "one end leads nowhere: a wire was missed, or the transistor is a spare"
                    self.owner[t.id] = -1
        for t in d.transistors:                                   # held by a transistor that never switches
            far = {t.source, t.drain} - self.rails
            if t.id not in self.owner and t.gate in self.rails and len(far) == 1:
                self.add("PULL", [Pin("Y", far.pop(), "r")], [t.id], shape=(d.vdd in (t.source, t.drain),), note="its gate is tied so that it always conducts")
        for ts in self.groups(lambda t: t.id not in self.owner):
            nets = {n for t in ts for n in (self.T[t].source, self.T[t].drain)} - self.rails
            outs = sorted(n for n in nets if self.reads[n] or self.named(n) or any(self.owner.get(t) not in (None, -1) for t in self.ends[n]))
            ins = sorted({self.T[t].gate for t in ts} - self.rails)
            self.add("MOS", [Pin(f"G{i}", n) for i, n in enumerate(ins) if n not in outs] + [Pin(f"N{i}", n, "r") for i, n in enumerate(outs)], ts,
                     note="drawn as transistors: no rule explains them")

    def named(self, n):
        return bool(self._names.get(n))

    def run(self):
        self._names = {n.id: n.name for n in self.d.nets if n.name and n.name != f"n{n.id}" and n.id not in self.rails}
        self.array, self.roms, self.lost = set(), [], {}
        half = self.lose()
        self.lost = {n: g for n, (g, _) in half.items()}
        self.memories()
        self.latches(True)
        self.flops()
        self.latches(False)
        self.stores()
        self.gates()
        for n, (g, ts) in half.items():
            if self.free(ts):
                self.add("INV", [Pin("A", g), Pin("Y", n, "r")], ts, note="the wire from one of its two transistors to the supply was not found")
        self.bits()
        self.pulled()
        self.switches()
        self.finish_memories()
        self.rest()
        self.compact()
        self.tidy()
        return Elements(self.items, self.inner, self.hidden)


def build_elements(d, lg, m):
    return Builder(d, lg, m).run()
