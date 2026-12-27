#!/usr/bin/env python3
"""Reproducible measurements: synthetic dies with a known netlist, and the UM66T photograph.

    python benchmarks/run.py [--rom gist.txt] [--json out.json] [--skip-um66t]
"""
import argparse
import json
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

import cv2                                                       # noqa: E402

from desiliconizer.pipeline import run                           # noqa: E402
from desiliconizer.project import Annotations, Project           # noqa: E402
from desiliconizer.recon.model import build_model                # noqa: E402
from desiliconizer.segmentation.metalgate import CLASSES, tile_at        # noqa: E402
from desiliconizer.synthdie import circuits, render              # noqa: E402
from desiliconizer.verify import lvs                             # noqa: E402
from desiliconizer.verify.emulate import SwitchSim, compare      # noqa: E402


def synthetic(job):
    name, seed, noise, scratches = job
    die = render.render(circuits.ALL[name](), seed=seed, noise=noise, scratches=scratches)
    with tempfile.TemporaryDirectory() as tmp:
        cv2.imwrite(f"{tmp}/die.png", die.image)
        t = time.time()
        r = run(Project(Path(tmp), name, {"top": "die.png"}, annotations=Annotations(seeds=die.seeds)).save())
    dev, fixed = lvs.from_design(r.design)
    exact = lvs.isomorphic(dev, die.transistors, fixed_a=fixed, fixed_b=lvs.RAILS) is not None
    return dict(circuit=name, seed=seed, noise=noise, scratches=scratches, transistors=len(die.transistors), found=len(dev),
                exact=exact, issues=len(r.design.issues), seconds=round(time.time() - t, 2))


def divider(d, n=1024):
    """Run the counters found on the chip's bare transistors: how many stages divide exactly by two?"""
    out = []
    for b in (b for b in d.blocks if b.type == "ripple_counter"):
        clk, bits = b.members["clock"], b.members["bits"]
        sim, seen = SwitchSim(d), {q: [] for q in bits}
        for i in range(2 * n):
            sim.drive({clk: i % 2})
            for q in bits:
                seen[q].append(sim.v[q])
        good = [abs(sum(a != c for a, c in zip(v, v[1:])) - (2 * n >> k + 1)) <= 1 for k, v in enumerate(seen.values())]
        out.append(dict(stages=len(bits), dividing=sum(good)))
    return out


def um66t(folder, rom=None):
    t = time.time()
    r = run(Project.load(ROOT / folder))
    d, m = r.design, build_model(r.design, r.logic)
    c = compare(d, m, vectors=600)
    labels = json.loads((Path(__file__).parent / "um66t_labels.json").read_text())
    hit = lambda pts: sum(CLASSES[r.seg.label[tile_at(r.seg.tiles, x, y)]] == k for x, y, k in pts)            # noqa: E731
    out = dict(project=folder, seconds=round(time.time() - t, 1), transistors=dict(Counter(q.type for q in d.transistors)), nets=len(d.nets),
               explained_signal_nets=round(m.coverage, 3), open_nets=len(m.cuts), gates=len(d.gates), storage_nodes=len(m.keep), flip_flops=len(m.flops),
               labels={k: [hit(labels[k]), len(labels[k])] for k in ("tuned", "validation")}, counters_on_bare_transistors=divider(d),
               transistors_against_model=dict(comparisons=c.checks, differ=len(c.wrong), undefined_nets=len(c.undefined), left_out=c.skipped),
               issues=dict(Counter(i.kind for i in d.issues)), stage_seconds=r.timings)
    from um66t_rom import read, read_metal, score, split, written
    out["melody_rom_places"] = dict(transistor_in_netlist=written(r), seen_in_part=split(r))
    if "metal" in r.project.images:                      # another die with another melody: the reference does not apply
        a, b = read(r), read_metal(r)
        out["melody_rom_against_metal_mask"] = dict(Counter("same" if a[k] == b[k] else a[k] if a[k] not in ("L", "R") else "differs" for k in a))
        from um66t_readout import read_out, run_free
        out["melody_rom_read_by_its_own_transistors"] = read_out(r)
        out["melody_rom_read_without_outside_clock_or_precharge"] = run_free(r)
    elif rom:
        out["melody_rom"] = dict(score(r, rom))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rom"), p.add_argument("--json"), p.add_argument("--skip-um66t", action="store_true"), p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    # Seeds below 100 were used during development. Do not tune on these.
    jobs = [(n, s, q, k) for n in circuits.ALL for s, q, k in
            ((101, 2.5, 0), (102, 2.5, 0), (103, 4.0, 0), (104, 4.0, 0), (105, 6.0, 0), (106, 2.5, 3), (107, 2.5, 10))]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = dict(synthetic=list(ex.map(synthetic, jobs)))
    for q in res["synthetic"]:
        print(f"{q['circuit']:8} seed {q['seed']} noise {q['noise']:3} scratches {q['scratches']:2}: {q['found']:3} of {q['transistors']:3} transistors, "
              f"{'netlist exact' if q['exact'] else 'NETLIST DIFFERS'}, {q['issues']} issues, {q['seconds']} s")
    print(f"exact netlists: {sum(q['exact'] for q in res['synthetic'])} of {len(res['synthetic'])}")
    if not a.skip_um66t:
        if not (ROOT / "um66t/die2.jpg").exists():
            print("UM66T skipped: run scripts/fetch_um66t.py first")
        else:
            res["um66t"] = [um66t(f, a.rom) for f in ("projects/um66t", "projects/um66t-assisted", "projects/um66t-19l")
                            if all(Project.load(ROOT / f).image_path(k).exists() for k in Project.load(ROOT / f).images)]
            print(json.dumps(res["um66t"], indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
