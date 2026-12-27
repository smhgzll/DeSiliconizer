"""Logic model for output backends: what each net does, free of any HDL.

Every net that feeds something gets exactly one meaning:

    comb   always driven; ``on1`` is its function
    keep   storage: becomes 1 when ``on1`` holds, 0 when ``on0`` holds, otherwise keeps its value
    cut    not explained by the extraction; becomes an input of the generated design

Cuts are never filled in by guesswork. They are listed with their reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..ir.model import Design
from .logic import Logic
from .switch import complementary

REASONS = {
    "no driver": "nothing drives this net (input, pad or broken wire)",
    "input": "comes from outside: a bond pad, or a transmission gate without a driver behind it",
    "conflict": "extracted drivers contradict each other",
    "unresolved": "too many paths for exact analysis",
    "pullup": "only a pull-up was found",
    "pulldown": "only a pull-down was found",
    "floating": "no path to a supply was found",
}


@dataclass
class Comb:
    net: int
    on1: frozenset
    on0: frozenset
    kind: str                 # INV, NAND2 ...
    conf: float = 1.0


@dataclass
class Keep:
    net: int
    on1: frozenset
    on0: frozenset
    static: bool = True
    conf: float = 1.0


@dataclass
class Flop:
    """Edge-triggered reading of a master/slave latch pair (an inference)."""
    net: int
    master: int
    clock: int
    rising: bool
    on1: frozenset            # condition for loading 1 into ``net``
    conf: float = 1.0
    inverted: bool = False    # the slave holds the complement of the master
    aset: frozenset = frozenset()       # condition that sets ``net`` whatever the clock does
    areset: frozenset = frozenset()
    on0: frozenset | None = None        # condition for loading 0, if there are times when neither is loaded

    @property
    def inputs(self):
        return [self.clock] + sorted({v for cs in (self.on1, self.on0 or (), self.aset, self.areset) for c in cs for v, _ in c})


@dataclass
class LogicModel:
    name: str
    comb: dict = field(default_factory=dict)
    keep: dict = field(default_factory=dict)
    cuts: dict = field(default_factory=dict)          # net -> reason
    flops: dict = field(default_factory=dict)
    outputs: list = field(default_factory=list)       # driven, but nothing inside listens
    vdd: int | None = None
    gnd: int | None = None

    def order(self, broken=()):
        """Combinational nets, sources first; members of loops last, unless ``broken`` opens the loops."""
        out, left = [], dict(self.comb)
        while left:
            ready = [n for n, c in left.items() if not any(v in left and v != n and v not in broken for q in c.on1 for v, _ in q)]
            if not ready:
                return out + sorted(left)
            for n in sorted(ready):
                out.append(n)
                del left[n]
        return out

    def feedback(self):
        """A few gates without which no combinational path leads back to its start.

        Latches made of ordinary gates are such paths. A simulator without delays never settles when
        both sides of one are released at once, and an FPGA has no use for them either, so whoever
        writes synchronous logic puts a register behind each of these gates.
        """
        reads = {n: {v for q in c.on1 | c.on0 for v, _ in q} & set(self.comb) for n, c in self.comb.items()}
        cut = {n for n, r in reads.items() if n in r}
        while True:
            left = {n: r - cut for n, r in reads.items() if n not in cut}
            while True:                                 # peel off what no path returns to, from both ends
                fed = {v for r in left.values() for v in r}
                size, left = len(left), {n: r & left.keys() for n, r in left.items() if n in fed and r & left.keys()}
                if len(left) == size:
                    break
            if not left:
                return cut
            out = dict.fromkeys(left, 0)
            for r in left.values():
                for v in r:
                    out[v] += 1
            cut.add(max(sorted(left), key=lambda n: len(left[n]) * out[n]))

    @property
    def coverage(self):
        n = len(self.comb) + len(self.keep) + len(self.cuts)
        return (len(self.comb) + len(self.keep)) / n if n else 0.0


def build_model(d: Design, lg: Logic) -> LogicModel:
    m = LogicModel(d.name, vdd=d.vdd, gnd=d.gnd)
    tr = {t.id: t for t in d.transistors}
    sure = lambda dr: min((tr[i].ev.conf for i in dr.transistors), default=0.0)          # noqa: E731
    names = {g.output: g.type for g in d.gates}
    gated = {t.gate for t in d.transistors} - {d.vdd, d.gnd}
    for n, dr in lg.raw.items():
        k = lg.kinds[n]
        if n not in gated and k != "latch" and n not in names:
            continue
        if k == "static":
            m.comb[n] = Comb(n, dr.on1, dr.on0, names.get(n, "COMPLEX"), sure(dr))
        else:                                          # feedback that only holds the value adds nothing
            on1 = frozenset(c for c in dr.on1 if (n, 1) not in c)
            on0 = frozenset(c for c in dr.on0 if (n, 0) not in c)
            m.keep[n] = Keep(n, on1, on0, k != "dynamic_latch" and k != "tristate", sure(dr))
    alias = lg.alias
    for q in lg.flops:
        s, w = q.slave, q.master
        r, inv = alias.find(s.net)
        # clock and data are given in representative nets, which are ordinary nets themselves
        on1, on0 = (w.on0, w.on1) if q.inverted else (w.on1, w.on0)
        m.flops[s.net] = Flop(s.net, w.net, s.clock, bool(s.level), on1, min(sure(lg.drives[s.net]), sure(lg.drives[w.net])),
                              bool(q.inverted), q.aset, q.areset, None if complementary(on1, on0) else on0)
    used = {v for g in (*m.comb.values(), *m.keep.values()) for c in g.on1 | g.on0 for v, _ in c}
    used |= {v for f in m.flops.values() for v in f.inputs}
    for n in sorted((used | gated) - {d.vdd, d.gnd}):
        if n not in m.comb and n not in m.keep:
            m.cuts[n] = lg.kinds.get(n, "no driver")
    used |= gated
    m.outputs = sorted(n for n in (*m.comb, *m.keep) if n not in used)
    return m
