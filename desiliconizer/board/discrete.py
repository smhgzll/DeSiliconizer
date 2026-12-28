"""From the transistors of a chip to parts that can be bought and soldered.

A transistor in a shop is not a transistor on a die:

* they all have the same strength. Where the chip needs a weak one, it is drawn long and narrow. On the board a
  resistor does that. A weak transistor that always conducts is nothing but a resistor and becomes one. Where the chip
  has a strong one, several stand side by side.
* source and body are joined inside the package, so a diode lies across every channel. It does no harm if the source
  points to the supply rail. A switch between two signals has no such end: it becomes two transistors, source to source.
* a wire that keeps its level only as charge gets a capacitor: against leakage if it has to keep it for long, and in any
  case against its neighbours, and so that what was read is still there when the next stage takes it over. The chip has
  such capacitors too: wide transistors that never conduct.
* what reads such a wire gets its new level a little later than the control lines change, through a resistor and a small
  capacitor. On the chip these wires are the longest and slowest, and the latches behind them count on it.
* an input for which no driver was found is tied to ground, the level at which the simulator leaves it.
* clock lines are slower than on the chip. A resistor in every switch between two signals keeps new data back until both
  phases of the clock have changed.

Every part names the transistors of the chip it stands for. What has no counterpart there is marked as added.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..ir.model import Design, Evidence, Net, Transistor

WEAK = 3.0                 # resistance against the usual transistor of the kind from which on it is meant to be weak
LOAD, SERIES = 10_000, 2_200           # ohms: in place of a weak transistor, in series with one that also switches
LINK = 1_000                           # ohms: in place of a transistor that always joins two signals
LEAK, DROOP = 100e-9, 1.0              # amperes through closed channels at worst, volts a kept level may lose
OHM, FARAD = 5.0, 50e-12 / 0.4         # one unit of resistance and of capacitance in the simulator (2N7002)
STRONG, MOST = 1.6, 8     # strength against the usual one from which on several are used, and how many at most
WIDE = 2.5                 # width of a transistor that never conducts, against the usual one, from which on it is a capacitor
STORE = 1e-9                           # farads in its place, and the least on a wire that is not always driven
HALF = "half of a switch between two signals"
LATE = 100e-12                         # farads behind the resistor of a wire that is read late
E12 = (1.0, 1.5, 2.2, 3.3, 4.7, 6.8)


@dataclass
class Part:
    ref: str
    kind: str                          # nmos | pmos | R | C | D | J (connector)
    value: str
    pins: dict                         # pad -> net
    at: tuple = ()                     # where its transistor lies on the photograph
    origin: tuple = ()                 # transistors of the chip; empty: added
    note: str = ""
    size: float = 0.0                  # ohms or farads


@dataclass
class Board:
    name: str
    vdd: int
    gnd: int
    parts: list = field(default_factory=list)
    names: dict = field(default_factory=dict)
    left_out: dict = field(default_factory=dict)       # reason -> transistors of the chip

    def count(self):
        return Counter(p.kind for p in self.parts)

    def new_net(self, name):
        n = max(self.names) + 1
        self.names[n] = name
        return n

    def add(self, kind, value, pins, at=(), origin=(), note="", size=0.0):
        letter = {"nmos": "Q", "pmos": "Q"}.get(kind, kind)
        self._last[letter] = k = self._last[letter] + 1
        self.parts.append(Part(f"{letter}{k}", kind, value, pins, tuple(at), tuple(origin), note, size))
        return self.parts[-1]

    def __post_init__(self):
        self._last = Counter()


def ohms(v):
    return f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"


def farads(v):
    return f"{v * 1e6:g}u" if v >= 0.999e-6 else f"{v * 1e9:g}n" if v >= 0.999e-9 else f"{v * 1e12:g}p"


def standard(v):
    """The next larger value that is sold."""
    e = 10.0 ** math.floor(math.log10(v))
    return next((k * e for k in E12 if k * e >= v * 0.999), 10 * e)


def _many(weak):
    """How many equal transistors stand for one of this strength."""
    return min(MOST, round(1 / weak)) if 1 / weak >= STRONG else 1


def _middle(t):
    return (t.bbox[0] + t.bbox[2]) / 2, (t.bbox[1] + t.bbox[3]) / 2


def _always(d, t):
    """True: conducts all the time, False: never, None: switches."""
    if t.gate not in (d.vdd, d.gnd):
        return None
    return (t.type == "nmos") == (t.gate == d.vdd)


def used(d, outside=()):
    """(transistors that matter, {reason: those that do not}). ``outside``: nets that lead to a pad."""
    out, live = defaultdict(list), []
    for t in d.transistors:
        if t.source == t.drain:
            out["both ends on the same net"].append(t.id)
        elif _always(d, t) is False:
            out["never conducts"].append(t.id)
        else:
            live.append(t)
    keep = {d.vdd, d.gnd, *outside}
    while True:                                    # a channel that ends nowhere carries nothing
        ends = Counter(n for t in live for n in (t.source, t.drain))
        gates = {t.gate for t in live}
        dead = [t for t in live if any(ends[n] == 1 and n not in gates and n not in keep for n in (t.source, t.drain))]
        if not dead:
            return live, dict(out)
        out["one end leads nowhere"] += [t.id for t in dead]
        gone = {t.id for t in dead}
        live = [t for t in live if t.id not in gone]


def _toward_rail(d, live):
    """{(type, net)}: inner nets of a chain from which current of this kind only goes on to its own rail."""
    gates, ends = {t.gate for t in live}, defaultdict(list)
    for t in live:
        ends[t.source].append(t)
        ends[t.drain].append(t)

    def inner(n, kind):
        return n not in (d.vdd, d.gnd) and n not in gates and all(t.type == kind for t in ends[n])

    def leads(n, kind, without):
        rail, seen, todo = d.gnd if kind == "nmos" else d.vdd, {n}, [n]
        while todo:
            q = todo.pop()
            if not inner(q, kind):
                return False
            for t in ends[q]:
                m = t.drain if t.source == q else t.source
                if t is without or m == rail or m in seen:
                    continue
                seen.add(m)
                todo.append(m)
        return True
    return leads


def discrete(d, *, holds=None, drifts=(), loose=(), outside=(), brake=1_000, late=2_200):
    """The board for a design.

    ``holds``: {net: seconds it has to keep a level alone without being driven}, ``drifts``: all nets that are without a
    driver at times, ``loose``: nets that nothing ever drives.
    """
    live, left = used(d, outside)
    b = Board(d.name, d.vdd, d.gnd, names={n.id: n.name for n in d.nets}, left_out=left)
    usual = {k: float(np.median([t.l / t.w for t in live if t.type == k] or [1.0])) for k in ("nmos", "pmos")}
    leads = _toward_rail(d, live)
    same = defaultdict(list)
    for t in live:
        same[t.type, t.gate, *sorted((t.source, t.drain))].append(t)
    switches = defaultdict(list)                   # the NMOS and the PMOS between two nets share one resistor
    for (kind, gate, a, z), ts in same.items():
        t, rail, other = max(ts, key=lambda t: t.w / t.l), d.gnd if kind == "nmos" else d.vdd, d.vdd if kind == "nmos" else d.gnd
        ids, at = tuple(q.id for q in ts), _middle(t)
        weak = (1 / sum(q.w / q.l for q in ts)) / usual[kind]
        if _always(d, t):
            tied = {a, z} & {d.vdd, d.gnd}
            r = LOAD if tied else LINK
            b.add("R", ohms(r), {"1": a, "2": z}, at, ids, "a transistor that always conducts", r)
            continue
        value = {"nmos": "2N7002", "pmos": "BSS84"}[kind]
        if rail in (a, z) or other in (a, z):
            src = rail if rail in (a, z) else (z if a == other else a)
            drn = z if src == a else a
            if weak >= WEAK:
                mid = b.new_net(f"{b.names[drn]}_r{len(b.parts)}")
                b.add("R", ohms(SERIES), {"1": drn, "2": mid}, at, ids, f"drawn {weak:.0f} times weaker than usual", SERIES)
                drn = mid
            for k in range(_many(weak)):
                b.add(kind, value, {"G": gate, "S": src, "D": drn}, at, ids, "one of several side by side" if _many(weak) > 1 else "")
            continue
        down = [n for n in (a, z) if leads(n, kind, t)]
        if down:                                   # inside a chain to the rail: the diode never conducts
            src = down[0]
            for k in range(_many(weak)):
                b.add(kind, value, {"G": gate, "S": src, "D": z if src == a else a}, at, ids, "one of several side by side" if _many(weak) > 1 else "")
        else:
            switches[a, z].append((kind, gate, at, ids))
    for (a, z), qs in switches.items():
        kinds = {k for k, *_ in qs}
        if brake and len(kinds) == 2:              # a complete switch: new data waits until the clock has changed
            mid = b.new_net(f"{b.names[a]}_s{len(b.parts)}")
            b.add("R", ohms(brake), {"1": a, "2": mid}, qs[0][2], sum((q[3] for q in qs), ()), "keeps data back while the clock changes", brake)
            a = mid
        for kind, gate, at, ids in qs:
            mid = b.new_net(f"{b.names[gate]}_m{len(b.parts)}")
            for end in (a, z):
                b.add(kind, {"nmos": "2N7002", "pmos": "BSS84"}[kind], {"G": gate, "S": mid, "D": end}, at, ids, HALF)
    near = {}
    for p in b.parts:
        for n in p.pins.values():
            near.setdefault(n, p.at)
    reads = {p.pins["G"] for p in b.parts if "G" in p.pins}
    for n in sorted(set(loose) & reads):
        b.add("R", ohms(LOAD), {"1": n, "2": d.gnd}, near[n], (), "no driver was found for this input", LOAD)
    want = {n: (max(LEAK * s / DROOP, STORE), (), f"keeps the level for up to {s * 1e3:.2g} ms without a driver") for n, s in (holds or {}).items() if n not in loose}
    width = float(np.median([t.w for t in live] or [1.0]))
    for t in d.transistors:
        if _always(d, t) is False and t.w >= WIDE * width:
            for n in {t.source, t.drain} - {d.vdd, d.gnd}:
                c, ids, note = want.get(n, (0, (), ""))
                want[n] = (max(c, STORE), (*ids, t.id), note if c > STORE else "a wide transistor that never conducts")
    for n in sorted(set(drifts) - set(loose)) if late else ():
        readers = [p for p in b.parts if p.pins.get("G") == n]
        if readers:
            m = b.new_net(f"{b.names[n]}_in")
            for p in readers:
                p.pins["G"] = m
            b.add("R", ohms(late), {"1": n, "2": m}, near[n], (), "passes the level on after the control lines", late)
            b.add("C", farads(LATE), {"1": m, "2": d.gnd}, near[n], (), "passes the level on after the control lines", LATE)
    for n, (c, ids, note) in sorted(want.items()):
        if n in near:
            c = standard(c)
            b.add("C", farads(c), {"1": n, "2": d.gnd}, near[n], ids, note, c)
    return b


def as_design(b, spread=0.0, seed=0):
    """The board as a design for the simulator, in units of a 2N7002. ``spread``: random tolerance of every part."""
    rnd, ts = np.random.default_rng(seed), []
    ev = Evidence("rule", 1.0)

    def add(kind, g, s, dr, w, l):
        ts.append(Transistor(len(ts), kind, g, s, dr, float(w), float(l), (0, 0, 1, 1), ev))
    side = defaultdict(float)                      # the simulator takes the best of several channels, so equal ones are joined here
    for p in b.parts:
        f = float(np.exp(rnd.uniform(-1, 1) * math.log1p(spread)))
        if p.kind in ("nmos", "pmos"):
            side[p.kind, p.pins["G"], p.pins["S"], p.pins["D"]] += f
        elif p.kind == "R":
            k = math.sqrt(p.size * f / OHM)        # a resistor passes both levels well: one channel of each kind
            add("nmos", b.vdd, p.pins["1"], p.pins["2"], 20 / k, 20 * k)
            add("pmos", b.gnd, p.pins["1"], p.pins["2"], 20 / k * math.sqrt(2.5), 20 * k / math.sqrt(2.5))
        elif p.kind == "C":
            for n in {p.pins["1"], p.pins["2"]} - {b.vdd, b.gnd}:
                add("nmos", b.gnd, n, b.gnd, 200 * p.size * f / FARAD, 1)
    for (kind, *pins), f in side.items():
        add(kind, *pins, 20 * f, 20)
    kinds = {b.vdd: "power", b.gnd: "ground"}
    return Design(b.name, [Net(n, s, kinds.get(n, "signal")) for n, s in b.names.items()], ts)


def diodes(b):
    """[(anode, cathode)] of the diodes inside the transistors that could conduct from one signal to another."""
    out = [(p.pins["S"], p.pins["D"]) if p.kind == "nmos" else (p.pins["D"], p.pins["S"])
           for p in b.parts if p.kind in ("nmos", "pmos") and p.note != HALF]          # two diodes face to face never conduct
    rails = (b.vdd, b.gnd)
    return sorted({(a, c) for a, c in out if a not in rails and c not in rails})
