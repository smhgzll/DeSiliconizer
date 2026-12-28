"""Long runs of the bare transistors.

``SwitchSim`` needs milliseconds for a clock edge. A slow counter behind an oscillator needs millions of them, so
``fastsim.cpp`` does the same in compiled form. It is built on first use with the C++ compiler of the
system and kept in the user's cache folder. Without a compiler the Python simulator does the work.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

from .emulate import SwitchSim

SOURCE = Path(__file__).with_name("fastsim.cpp")


def compiler():
    return next((p for c in (os.environ.get("CXX"), "c++", "g++", "clang++") if c and (p := shutil.which(c))), None)


def build(source, name):
    """Path of a C++ program of this package, built if need be; None without a compiler."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "desiliconizer"
    out = cache / f"{name}-{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}{'.exe' if os.name == 'nt' else ''}"
    if out.exists():
        return out
    cxx = compiler()
    if cxx is None:
        return None
    cache.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{out.stem}-{os.getpid()}.part")   # two runs may build at the same time
    got = subprocess.run([cxx, "-std=c++17", "-O2", "-o", str(part), str(source)], capture_output=True, text=True)
    if got.returncode:
        raise RuntimeError(f"{source.name} does not compile with {cxx}:\n{got.stderr[-2000:]}")
    part.replace(out)
    return out


def binary():
    """Path of the compiled simulator."""
    return build(SOURCE, "fastsim")


def trace(d, script, watch, *, compiled=True, timeout=None):
    """{net: [(edge, value), ...]}: what the nets in ``watch`` do while ``script`` runs.

    ``script``: ("set", net, value) holds a net at a value, ("clock", net, n) toggles it n times. Edges are
    counted over the whole script. The first entry of every net is its value after power-on.
    """
    exe = binary() if compiled else None
    return _compiled(exe, d, script, watch, timeout) if exe else _python(d, script, watch)


def measure(d, script, pairs=(), *, compiled=True, timeout=None):
    """({net: (edges alone, edges)}, {(a, b): edges}) over a whole script.

    First: the longest time every net kept a level as charge, because nothing drove it: as the largest of the nets
    joined to it at that moment, and at all.
    Second: for every pair, after how many edges a was 1 and b was 0.
    """
    exe = binary() if compiled else None
    if exe:
        lines = _run(exe, d, [*(("pair", a, b) for a, b in pairs), *script, ("hold", 0, 0), ("pairs", 0, 0)], (), timeout)
        rows = [q.split() for q in lines]
        return {int(q[1]): (int(q[2]), int(q[3])) for q in rows if q[0] == "hold"}, {(int(q[1]), int(q[2])): int(q[3]) for q in rows if q[0] == "pair"}
    sim, hits = _Watched(d), {tuple(p): 0 for p in pairs}
    for what, net, k in script:
        if what == "set":
            sim.drive({net: k})
            continue
        for _ in range(k):
            sim.edge += 1
            sim.drive({net: 1 - sim.v[net]})
            for a, b in hits:
                hits[a, b] += int(sim.v[a] and not sim.v[b])
    alone, adrift = ({n: max(m, sim.edge - sim.since[k].get(n, sim.edge)) for n, m in sim.longest[k].items()} for k in (0, 1))
    return {n: (alone.get(n, 0), k) for n, k in adrift.items() if k}, hits


class _Watched(SwitchSim):
    """Notes since which edge every net keeps its level as charge: as the largest of its group, and at all."""

    def __init__(self, d):
        self.edge, self.since, self.longest = 0, ({}, {}), (defaultdict(int), defaultdict(int))
        super().__init__(d)

    def _targets(self, grp):
        driven = bool(self._pull(grp, 1) or self._pull(grp, 0))
        keeper = None if driven else max(grp, key=lambda q: (self.cap[q], -q))
        for q in grp:
            for k, yes in enumerate((q == keeper, not driven)):
                if yes:
                    self.since[k].setdefault(q, self.edge)
                    self.longest[k][q] += 0
                elif q in self.since[k]:
                    self.longest[k][q] = max(self.longest[k][q], self.edge - self.since[k].pop(q))
        return super()._targets(grp)


def _python(d, script, watch):
    sim, edge, out = SwitchSim(d), 0, defaultdict(list)

    def look():
        for n in watch:
            if not out[n] or out[n][-1][1] != sim.v[n]:
                out[n].append((edge, int(sim.v[n])))
    look()
    for what, net, k in script:
        if what == "set":
            sim.drive({net: k})
            look()
            continue
        for _ in range(k):
            sim.drive({net: 1 - sim.v[net]})
            edge += 1
            look()
    return dict(out)


def _run(exe, d, script, watch, timeout):
    nets = 1 + max([d.vdd, d.gnd, *watch, *(q for t in d.transistors for q in (t.gate, t.source, t.drain)), *(n for _, n, _ in script),
                    *(k for what, _, k in script if what == "pair")])
    job = [f"{nets} {d.vdd} {d.gnd} {len(d.transistors)}"]
    job += [f"{t.gate} {t.source} {t.drain} {int(t.type == 'nmos')} {float(t.w)!r} {float(t.l)!r}" for t in d.transistors]
    job += [" ".join(map(str, [len(watch), *watch])), *(f"{what} {n} {k}" for what, n, k in script)]
    got = subprocess.run([str(exe)], input="\n".join(job) + "\n", capture_output=True, text=True, timeout=timeout)
    if got.returncode:
        raise RuntimeError(f"the simulator stopped with code {got.returncode}: {got.stderr[-500:]}")
    return got.stdout.splitlines()


def _compiled(exe, d, script, watch, timeout):
    out = {n: [] for n in watch}
    for line in _run(exe, d, script, watch, timeout):
        edge, net, value = map(int, line.split())
        out[net].append((edge, value))
    return out
