#!/usr/bin/env python3
"""Does the board of single transistors do what the extracted UM66T does?

melody    the whole melody on the board, with every part exact and with random tolerances
diodes    does a diode inside a transistor ever conduct from one signal to another?
analog    a few clock edges of the whole board in ngspice, with transistors of low and high threshold; every gate voltage is
          compared with the switch-level simulator (about a minute per window)
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
from desiliconizer import board  # noqa: E402
from desiliconizer.board.discrete import HALF, as_design, diodes  # noqa: E402
from desiliconizer.board.pcb import lengths  # noqa: E402
from desiliconizer.board.spice import deck  # noqa: E402
from desiliconizer.ir.model import Design  # noqa: E402
from desiliconizer.project import Project  # noqa: E402
from desiliconizer.verify import fast, sound  # noqa: E402
from um66t_melody import compare  # noqa: E402

# Settings of ngspice, tried in this order until it gets to the end: at times it gives up on the first steps, and says so. Less precise ones
# give false errors.
SETTINGS = ("reltol=0.001 abstol=1e-10 vntol=1e-4 chgtol=1e-15 method=gear", "reltol=0.0003 abstol=1e-11 vntol=3e-5 chgtol=1e-16 method=gear",
            "reltol=0.001 abstol=1e-10 vntol=1e-4 chgtol=1e-15 method=trap")
WINDOWS = [(first, vtn, vtp, copper) for first, vtn, vtp, copper in (
    (1000, 2.0, 1.7, 8e-12), (26897, 2.0, 1.7, 8e-12), (40010, 2.0, 1.7, 8e-12), (25889, 2.0, 1.7, 8e-12), (25889, 1.2, 1.0, 8e-12),
    (25889, 2.4, 2.0, 8e-12), (25889, 1.2, 2.0, 8e-12), (25889, 2.4, 1.0, 8e-12), (25889, 2.4, 2.0, "drawn"), (25889, 1.2, 1.0, "drawn"), (26897, 2.0, 1.7, "drawn"))]
PER_MM = 0.12e-12                                  # farads of a 0.2 mm track above a layer of copper


def script(c, edges):
    return [("set", c["pulse"], 1), ("set", c["clock"], 0), ("clock", c["clock"], sound.PULSE), ("set", c["pulse"], 0), ("clock", c["clock"], edges)]


def melody(b, c, spread, seed, seconds):
    r = sound.record(as_design(b, spread, seed), **c, seconds=seconds)
    return {"tolerance": spread, "seed": seed, **compare(r.tones())}


def analog(b, c, tracks, first, vtn, vtp, copper, edges=5, volts=5.0):
    """Start ngspice from the state that the switch-level simulator reaches, and compare the edges after it."""
    e, half = as_design(b), 1 / (2 * c["hz"])
    wiring = {n: PER_MM * mm for n, mm in tracks.items()} if copper == "drawn" else copper
    nets = sorted({n for t in e.transistors for n in (t.gate, t.source, t.drain)} - {b.vdd, b.gnd})
    seen = fast.trace(e, script(c, first + edges), nets)
    at = first + sound.PULSE

    def value(n, edge):
        return [v for k, v in seen[n] if k <= edge][-1]
    start = {n: value(n, at) for n in nets}
    ends = {}
    for p in b.parts:                              # the diodes hold the point between two transistors at one of its ends
        if p.note == HALF:
            ends.setdefault((p.pins["S"], p.kind), []).append(start.get(p.pins["D"], int(p.pins["D"] == b.vdd)))
    start |= {m: (min if kind == "nmos" else max)(v) for (m, kind), v in ends.items()}
    forced = (c["clock"], c["pulse"])
    read = sorted({p.pins["G"] for p in b.parts if "G" in p.pins} - {b.vdd, b.gnd, *forced})
    v0 = start[c["clock"]]
    sources = [f"vosc n{c['clock']} 0 pulse({volts * v0} {volts * (1 - v0)} {half * .02:g} 30n 30n {half - 30e-9:g} {2 * half:g})", f"vpon n{c['pulse']} 0 0"]
    out = " ".join(f"v(n{n})" for n in read)
    text = deck(b, volts=volts, vtn=vtn, vtp=vtp, copper=wiring, start={n: v for n, v in start.items() if n not in forced}, sources=sources)
    where = {"edge": first, "vtn": vtn, "vtp": vtp, "wiring_pF": "as drawn" if copper == "drawn" else copper * 1e12}
    for tries, fine in enumerate(SETTINGS, 1):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "board.cir"
            f.write_text(text + f"\n.options klu {fine}\n.save i(vsupply) {out}\n.tran {half:g} {half * (edges + .01):g} 0 {half / 50:g} uic\n.control\nrun\nlinearize\n"
                         f"set wr_vecnames\nset wr_singlescale\nwrdata {tmp}/out.txt i(vsupply) {out}\nquit\n.endc\n.end\n")
            got = subprocess.run(["ngspice", "-b", str(f)], capture_output=True, text=True, timeout=900)
            said = got.stdout + got.stderr
            if "aborted" not in said and Path(f"{tmp}/out.txt").exists():        # what an aborted run writes is not a result
                m = np.loadtxt(f"{tmp}/out.txt", skiprows=1)
                break
    else:
        return {**where, "not_finished": re.sub(r"\s+", " ", said[-300:])}
    wrong = {b.names[n] for j, n in enumerate(read) for i in range(1, len(m)) if (m[i, 2 + j] > volts / 2) != bool(value(n, at + i))}
    return {**where, "tries": tries, "values": len(read) * (len(m) - 1), "wrong_nets": sorted(wrong), "mA": round(-1e3 * float(m[1:, 1].mean()), 1)}


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", nargs="*", default=["melody", "diodes"], help="melody, diodes, analog"), a.add_argument("--project", default="projects/um66t-19l")
    a.add_argument("--seconds", type=float, default=37.0), a.add_argument("--jobs", type=int, default=4)
    a = a.parse_args()
    p = Project.load(a.project)
    d = Design.from_json((Path(p.output) / "design.json").read_text())
    c = sound.named(d, p.clock)
    b = board.bare(board.build(d, c))
    print(json.dumps({"parts": dict(b.count())}), flush=True)
    jobs = []
    if "melody" in a.what:
        jobs += [lambda q=q: {"melody": melody(b, c, *q, a.seconds)} for q in ((0.0, 0), (0.3, 1), (0.3, 2), (0.5, 3))]
    if "diodes" in a.what:
        pairs = diodes(b)
        jobs.append(lambda: {"diodes": len(pairs), "conduct": [f"{b.names[x]} > {b.names[y]}" for (x, y), n in fast.measure(as_design(b), script(c, int(8 * c["hz"])), pairs)[1].items() if n]})
    if "analog" in a.what:
        if not shutil.which("ngspice"):
            sys.exit("ngspice is not installed")
        file = Path(p.output) / "board" / f"{p.name}.kicad_pcb"
        tracks = lengths(b, file) if file.exists() else {}
        if tracks:
            print(json.dumps({"tracks_m": round(sum(tracks.values()) / 1000, 1), "longest_net_mm": round(max(tracks.values()))}), flush=True)
        jobs += [lambda q=q: {"analog": analog(b, c, tracks, *q)} for q in WINDOWS if tracks or q[3] != "drawn"]
    with ThreadPoolExecutor(a.jobs) as pool:
        for r in pool.map(lambda f: f(), jobs):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
