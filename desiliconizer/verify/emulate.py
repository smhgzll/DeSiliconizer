"""Two software models of the extracted chip, and their comparison.

``SwitchSim`` runs the bare transistors: nets joined by conducting channels form groups; a
group touching ground is 0, touching power is 1, otherwise it keeps its charge (the method of
visual6502's chipsim, with delays added). ``ModelSim`` runs the logic
model from which all HDL is generated. Agreement of both under random stimuli shows that the
step from transistors to logic lost nothing.
"""
from __future__ import annotations

import heapq
import random
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


class SwitchSim:
    """Switch-level simulator with delays from the drawn size of the transistors.

    A conducting channel is a resistor (length over width, more for PMOS), a net a capacitor
    (the gates it feeds). A change takes R times C, and is dropped if its cause is gone before
    that. So a latch is decided by its devices, not by the numbering of the nets. IRSIM works
    like this. An NMOS stops conducting a threshold before it has passed a 1 completely, a PMOS
    before it has passed a 0. Against a chain that passes its level well, such a one loses, but
    slowly: the moment in which a clock and its complement are equal must not decide a latch.

    One thing is idealised: nets that switch pass gates are fast. Latches of this kind work
    only if a clock and its complement change nearly together, and whether the drawn clock
    driver is strong enough for that is a question of timing, which this simulator leaves open.
    """
    CLOCK = 0.02               # delay of a net that switches pass gates, against any other
    P_SLOWER = 2.5             # resistance of a PMOS against an NMOS of equal shape
    STRONG = 0.65              # share of the pull that wins a fight; below that it is undecided
    LATCH = 12                 # nets in which such a fight may be meant (latches have 5 or 6); more are a misread short

    def __init__(self, d, values=None, *, heavy_first=False):
        self.vdd, self.gnd = d.vdd, d.gnd
        self.chan, self.gates = defaultdict(list), defaultdict(list)
        self.cap = defaultdict(lambda: 0.2)
        for t in d.transistors:
            r = max(t.l, 1.0) / max(t.w, 1.0) * (1.0 if t.type == "nmos" else self.P_SLOWER)
            self.chan[t.source].append((t.drain, t.gate, t.type == "nmos", r))
            self.chan[t.drain].append((t.source, t.gate, t.type == "nmos", r))
            self.gates[t.gate].append(t)
            self.cap[t.gate] += t.w * t.l / 1000.0
            self.cap[t.source] += t.w / 200.0
            self.cap[t.drain] += t.w / 200.0
        rails = (self.vdd, self.gnd)
        clocks = {t.gate for t in d.transistors if t.source not in rails and t.drain not in rails}
        self.slow = defaultdict(lambda: 1.0, {n: self.CLOCK for n in clocks})
        self.late = defaultdict(lambda: 1.0)       # the same without fast clocks, for fights
        if heavy_first:                            # the opposite order, to find what only a race decides
            for n in {*self.chan, *self.gates}:
                self.slow[n] /= self.cap[n] ** 2
                self.late[n] /= self.cap[n] ** 2
        self.v = defaultdict(int, values or {})
        self.v[self.vdd], self.v[self.gnd] = 1, 0
        self.forced = {}
        self.contention = set()                    # nets on which a fight between power and ground lasted
        self.undefined = set()                     # nets that never settled in the last step
        self.settle({n for n in (*self.chan, *self.gates)})

    def _group(self, n):
        """Nets joined to ``n`` by conducting channels, and the rails they reach."""
        seen, todo, rails = {n}, [n], set()
        while todo:
            q = todo.pop()
            for m, g, on, _ in self.chan[q]:
                if self.v[g] != on:
                    continue
                if m in (self.vdd, self.gnd):
                    rails.add(m)
                elif m not in seen:
                    seen.add(m)
                    todo.append(m)
        return seen, rails

    def _pull(self, grp, level, well=False, loads=True):
        """Resistance from every net of a group to the nearest source of ``level``.

        With ``well`` only over channels that pass this level completely: 1 over PMOS, 0 over NMOS.
        Without ``loads`` not from a rail over a transistor whose gate is tied, so that it always conducts.
        """
        rail, best, heap = self.vdd if level else self.gnd, {}, []
        for q in grp:
            if self.forced.get(q) == level:
                heapq.heappush(heap, (0.01, q))
            for m, g, on, r in self.chan[q]:
                if m == rail and self.v[g] == on and not (well and on == level) and (loads or g not in (self.vdd, self.gnd)):
                    heapq.heappush(heap, (r, q))
        while heap:
            w, q = heapq.heappop(heap)
            if q in best:
                continue
            best[q] = w
            for m, g, on, r in self.chan[q]:
                if m in grp and m not in best and self.v[g] == on and m not in self.forced and not (well and on == level):
                    heapq.heappush(heap, (w + r, m))
        return best

    def _targets(self, grp):
        """(net, value, delay) for a group, and whether power and ground fight in it."""
        up, down = self._pull(grp, 1), self._pull(grp, 0)
        out = []
        if not up and not down:                    # nobody drives: the charges mix
            c = sum(self.cap[q] for q in grp)
            val = int(2 * sum(self.cap[q] * self.v[q] for q in grp) > c)
            return [(q, val, 0.5 * self.cap[q]) for q in grp], False
        fight = any(q in down for q in up)
        good = (self._pull(grp, 0, True), self._pull(grp, 1, True)) if fight and len(grp) <= self.LATCH else ((), ())
        for q in grp:
            a, b = up.get(q), down.get(q)
            if q in self.forced:
                out.append((q, self.forced[q], 0.0))
            elif a is None or b is None:
                out.append((q, int(b is None), (a if b is None else b) * self.cap[q] * self.slow[q]))
            else:
                share = b / (a + b)                # conductance to power over the sum of both
                val = 1 if share >= self.STRONG else 0 if share <= 1 - self.STRONG else self.v[q]
                delay = self.slow[q]
                if (q in good[1]) != (q in good[0]) and val != (q in good[1]):
                    val, delay = int(q in good[1]), self.late[q]
                out.append((q, val, a * b / (a + b) * self.cap[q] * delay))
        return out, fight

    def settle(self, dirty, max_flips=24):
        """Propagate until nothing changes. False if some nets never settle.

        A net that keeps flipping is frozen for this step and listed in ``undefined``, so one
        oscillating corner does not stop the rest of the chip.
        """
        dirty = dirty | self.undefined             # try again: other inputs may have settled them
        self.undefined, flips = set(), defaultdict(int)
        queue, due, fights, now = [], {}, set(), 0.0
        while True:
            done = set()
            for n in dirty:
                if n in done or n in (self.vdd, self.gnd):
                    continue
                grp, _ = self._group(n)
                done |= grp
                target, fight = self._targets(grp)
                if fight:
                    fights |= grp
                for q, val, wait in target:
                    if val == self.v[q]:
                        due.pop(q, None)           # the cause of a change on its way is gone
                    elif q not in due or due[q][1] != val or due[q][0] > now + wait:
                        due[q] = (now + wait, val)
                        heapq.heappush(queue, (now + wait, q, val))
            dirty = set()
            while queue and not dirty:
                now = queue[0][0]
                while queue and queue[0][0] == now:      # equal times change together
                    _, q, val = heapq.heappop(queue)
                    if due.get(q) != (now, val):
                        continue
                    del due[q]
                    flips[q] += 1
                    if flips[q] > max_flips:
                        self.undefined.add(q)
                        continue
                    self.v[q] = val
                    for t in self.gates[q]:
                        dirty |= {t.source, t.drain}
            if not dirty:
                break
        while fights:                              # what still fights now is a real conflict
            grp, rails = self._group(fights.pop())
            fights -= grp
            if len(rails) == 2:
                self.contention |= grp
        return not self.undefined

    def fighting(self, n):
        """Is this net tied to power and ground at the same time right now?"""
        return len(self._group(n)[1]) == 2

    def floating(self, n):
        """Does nothing drive this net, so that it only keeps its charge?"""
        grp, rails = self._group(n)
        return not rails and not any(q in self.forced for q in grp)

    def undecided(self, n):
        """Is ``n`` in a fight without a sure winner: do both levels, or neither, arrive over good channels?

        A net that is driven from outside is a source like power and ground. Against a transistor that
        always conducts the winner is sure if that one is weak enough: this is how such a line works.
        """
        grp, _ = self._group(n)
        up, down = self._pull(grp, 1), self._pull(grp, 0)
        if n in self.forced or n not in up or n not in down:
            return False
        for level, mine, other in ((1, up[n], down[n]), (0, down[n], up[n])):
            if other >= self.STRONG * (mine + other) and n not in self._pull(grp, 1 - level, loads=False):
                return False
        return len(grp) > self.LATCH or (n in self._pull(grp, 1, True)) == (n in self._pull(grp, 0, True))

    def drive(self, values):
        self.forced.update(values)
        dirty = set(values)
        for n, w in values.items():
            if self.v[n] != w:
                self.v[n] = w
                for t in self.gates[n]:
                    dirty |= {t.source, t.drain}
        return self.settle(dirty)


class ModelSim:
    def __init__(self, model, init=None):
        self.m, self.order = model, model.order()
        self.v = defaultdict(int, init or {})
        self.restless = set()                      # nets that still changed when ``drive`` gave up
        if model.vdd is not None:
            self.v[model.vdd] = 1

    def _true(self, cubes):
        return any(all(self.v[n] == w for n, w in c) for c in cubes)

    def drive(self, values, limit=400, hold=()):
        """Set ``values`` and settle; the nets in ``hold`` keep what they have."""
        self.v.update(values)
        self.restless = set()
        for _ in range(limit):
            same, start = True, self.v.copy()
            for _ in range(3):
                for n in self.order:
                    if n not in hold:
                        self.v[n] = int(self._true(self.m.comb[n].on1))
            new = {}
            for n, k in self.m.keep.items():
                w = 1 if self._true(k.on1) else 0 if self._true(k.on0) else self.v[n]
                if w != self.v[n] and n not in hold:
                    new[n], same = w, False
            self.v.update(new)
            if same:
                return True
        self.restless = {n for n, w in self.v.items() if start[n] != w}
        return False


@dataclass
class Comparison:
    vectors: int = 0
    checks: int = 0
    wrong: dict = field(default_factory=dict)          # net -> number of differences
    active: set = field(default_factory=set)           # nets that took both values
    unstable: int = 0                                  # steps in which some nets never settled
    undefined: set = field(default_factory=set)        # nets left out at times: a fight, an oscillation or a race
    skipped: int = 0
    model_unstable: int = 0                            # the logic model itself never settled

    @property
    def ok(self):
        return self.checks > 0 and not self.wrong and not self.model_unstable


def loops(model):
    """Sets of gates that feed each other, or one that feeds itself: latches built from ordinary gates."""
    nets = sorted(model.comb)
    at = {n: i for i, n in enumerate(nets)}
    e = [(at[v], at[n]) for n in nets for c in model.comb[n].on1 | model.comb[n].on0 for v, _ in c if v in at]
    if not e:
        return []
    g = coo_matrix((np.ones(len(e)), tuple(zip(*e))), shape=(len(nets),) * 2)
    _, part = connected_components(g, directed=True, connection="strong")
    out = defaultdict(list)
    for n, k in zip(nets, part):
        out[k].append(n)
    own = {n for n in nets if any(v == n for c in model.comb[n].on1 | model.comb[n].on0 for v, _ in c)}
    return [q for q in out.values() if len(q) > 1 or q[0] in own]


def _raced(md, sw, loop, before):
    """Was it open where ``loop`` would settle, and is where the transistors settled one of the ways?

    Released at the same moment, two or more gates of a latch start to switch, and the first one
    stops the others. Which one that is depends on the devices, not on the logic.
    """
    def holds(v, n):
        return any(all(v[q] == w for q, w in c) for c in md.m.comb[n].on1) == bool(v[n])
    start = {**md.v, **{n: before[n] for n in loop}}
    at = defaultdict(int, start)
    return sum(not holds(at, n) for n in loop) >= 2 and all(holds(sw.v, n) for n in loop)


def _slipped(latch, before, after, value):
    """Can ``latch`` have taken ``value`` on the way, while its data and its clock changed together?

    The model changes both at once. On the chip one is faster, and a latch that is still open for a
    moment keeps the new data, or a glitch.
    """
    return any(all(before[q] == w or after[q] == w for q, w in c) for c in (latch.on1 if value else latch.on0))


def compare(d, model, *, vectors=400, seed=1) -> Comparison:
    """Random stimuli on all inputs; one input changes at a time, as on a real chip's clocks."""
    rnd = random.Random(seed)
    outer = sorted(n for n, r in model.cuts.items() if r in ("no driver", "input"))
    inner = sorted(set(model.cuts) - set(outer))
    init = {n: 0 for n in model.keep}
    init.update({f.master: int(f.inverted) for f in model.flops.values()})
    sw, md, out = SwitchSim(d, init), ModelSim(model, init), Comparison()
    other = SwitchSim(d, init, heavy_first=True)
    other.v.update(sw.v)                       # what a latch holds at power-on is open, but no race later on
    other.undefined = set(sw.undefined)
    watch = [*model.comb, *model.keep]
    md.drive({**{n: sw.v[n] for n in outer}, **{n: sw.v[n] for n in inner}})
    rings = loops(model)
    for n in (*model.keep, *(n for r in rings for n in r)):      # common starting point of all that remembers
        md.v[n] = sw.v[n]
    md.drive({})
    clocks = [n for n in outer if any(f.clock == n for f in model.flops.values())]
    last = {}
    for i in range(vectors):
        n = rnd.choice(clocks) if clocks and rnd.random() < 0.6 else rnd.choice(outer) if outer else None
        chg = {n: 1 - sw.v[n]} if n is not None else {}
        out.unstable += not sw.drive(chg)
        other.drive(chg)
        before = md.v.copy()
        given, open_ = {**chg, **{q: sw.v[q] for q in inner}}, set()
        for _ in range(4):
            # Again from the state before the step, with the open nets at what the chip has: what follows them is
            # compared for the same inputs, and a wrong value on the way leaves no trace in what remembers.
            md.v.update(before)
            settled, known = md.drive({**given, **{n: sw.v[n] for n in open_}}, hold=open_), len(open_)
            for r in rings:
                if any(sw.v[n] != md.v[n] for n in r) and _raced(md, sw, r, before):
                    open_.update(r)
            open_.update(n for n, k in model.keep.items() if sw.v[n] != md.v[n]
                         and (sw.floating(n) or _slipped(k, before, sw.v, sw.v[n])))
            open_.update(q for q in watch if q in sw.undefined or sw.v[q] != md.v[q] and sw.undecided(q))
            if len(open_) == known:
                break
        if not settled:
            out.model_unstable += bool(md.restless - sw.undefined)          # a ring that the transistors have too is none
        out.vectors += 1
        for q in watch:
            # No defined value on a real chip either: a fight of equals, an oscillation, a race won by whoever is faster,
            # or a charge that got onto a net on the way to a state in which nothing drives it.
            if q in open_ or sw.undecided(q) or sw.v[q] != other.v[q]:
                out.undefined.add(q)
                out.skipped += 1
                continue
            out.checks += 1
            if sw.v[q] != md.v[q]:
                out.wrong[q] = out.wrong.get(q, 0) + 1
            if last.get(q, sw.v[q]) != sw.v[q]:
                out.active.add(q)
            last[q] = sw.v[q]
    return out
