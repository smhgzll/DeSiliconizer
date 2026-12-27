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


def binary():
    """Path of the compiled simulator, built if need be; None without a compiler."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "desiliconizer"
    out = cache / f"fastsim-{hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]}{'.exe' if os.name == 'nt' else ''}"
    if out.exists():
        return out
    cxx = compiler()
    if cxx is None:
        return None
    cache.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{out.stem}-{os.getpid()}.part")   # two runs may build at the same time
    got = subprocess.run([cxx, "-std=c++17", "-O2", "-o", str(part), str(SOURCE)], capture_output=True, text=True)
    if got.returncode:
        raise RuntimeError(f"the simulator does not compile with {cxx}:\n{got.stderr[-2000:]}")
    part.replace(out)
    return out


def trace(d, script, watch, *, compiled=True, timeout=None):
    """{net: [(edge, value), ...]}: what the nets in ``watch`` do while ``script`` runs.

    ``script``: ("set", net, value) holds a net at a value, ("clock", net, n) toggles it n times. Edges are
    counted over the whole script. The first entry of every net is its value after power-on.
    """
    exe = binary() if compiled else None
    return _compiled(exe, d, script, watch, timeout) if exe else _python(d, script, watch)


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


def _compiled(exe, d, script, watch, timeout):
    nets = 1 + max([d.vdd, d.gnd, *watch, *(q for t in d.transistors for q in (t.gate, t.source, t.drain)), *(n for _, n, _ in script)])
    job = [f"{nets} {d.vdd} {d.gnd} {len(d.transistors)}"]
    job += [f"{t.gate} {t.source} {t.drain} {int(t.type == 'nmos')} {float(t.w)!r} {float(t.l)!r}" for t in d.transistors]
    job += [" ".join(map(str, [len(watch), *watch])), *(f"{what} {n} {k}" for what, n, k in script)]
    got = subprocess.run([str(exe)], input="\n".join(job) + "\n", capture_output=True, text=True, timeout=timeout)
    if got.returncode:
        raise RuntimeError(f"the simulator stopped with code {got.returncode}: {got.stderr[-500:]}")
    out = {n: [] for n in watch}
    for line in got.stdout.splitlines():
        edge, net, value = map(int, line.split())
        out[net].append((edge, value))
    return out
