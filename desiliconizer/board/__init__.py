"""A circuit board that does what the chip does, from transistors, resistors, capacitors and diodes only.

``discrete`` turns the transistors of the die into parts one can buy, ``support`` adds what the chip needs around it,
``layout`` places the parts and draws the tracks, ``pcb`` writes the KiCad file and has it checked.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from ..verify import fast, sound
from . import layout, pcb
from .discrete import as_design, diodes, discrete, used
from .support import support

WATCH = 5.0                # seconds of the chip that are watched to see how long its wires keep a level
UNKNOWN = 1e-3             # seconds a wire has to keep its level if no clock is known


def habits(d, clock=None, outside=(), seconds=WATCH):
    """What the parts have to be chosen for: (holds, drifts, loose), see ``discrete``."""
    live, _ = used(d, outside)
    gates, ends, own = {t.gate for t in live}, defaultdict(set), defaultdict(bool)
    rails = (d.vdd, d.gnd)
    for t in live:
        for a, z in ((t.source, t.drain), (t.drain, t.source)):
            ends[a].add(t.type)
            own[a] |= z in rails
    if clock is None:                              # nothing can run: take every wire behind a switch for one that keeps charge
        shared = {n for n in ends if n in gates and n not in rails and not own[n]}
        return dict.fromkeys(shared, UNKNOWN), sorted(shared), sorted(n for n in gates if n not in ends and n not in rails)
    c, hz, pulse = clock["clock"], clock["hz"], clock.get("pulse")
    total = int(2 * hz * seconds)
    script = [("set", pulse, 1)] if pulse is not None else []
    script += [("set", c, 0), ("clock", c, sound.PULSE)]
    script += [("set", pulse, 0)] if pulse is not None else []
    script += [("clock", c, total)]
    seen, _ = fast.measure(d, script)
    known = {c, pulse, *rails}
    loose = {n for n, (_, k) in seen.items() if n in gates and n not in known and k >= 0.998 * total}
    holds = {n: k / (2 * hz) for n, (k, _) in seen.items() if k and n not in known and n not in loose and (n in gates or len(ends[n]) == 2)}
    return holds, sorted(n for n in seen if n in gates and n not in known and n not in loose), sorted(loose)


def build(d, clock=None, outside=()):
    """The parts for a design. ``clock``: {"clock": net, "hz": , "pulse": net, "outputs": [net, ...]}, as from ``sound.named``."""
    said = clock or {}
    pads = list(said.get("outputs", ()))
    out = [n for n in {*outside, *pads, said.get("clock"), said.get("pulse")} if n is not None]
    holds, drifts, loose = habits(d, clock, out)
    b = discrete(d, holds=holds, drifts=drifts, loose=loose, outside=out)
    return support(b, clock=said.get("clock"), hz=said.get("hz"), pulse=said.get("pulse"), outputs=pads, pads=outside)


def bare(b):
    """The board without its own clock and power-on pulse, for the simulator, which gives both."""
    from dataclasses import replace
    return replace(b, parts=[p for p in b.parts if not p.note.startswith("added:")])


def compare(d, b, clock, seconds=6.0, spread=0.0, seed=0):
    """Do the chip and the board play the same? {"chip": tones, "board": tones, "same": , "of": how many could be compared}"""
    with ThreadPoolExecutor(2) as pool:
        one, two = pool.map(lambda x: sound.record(x, **clock, seconds=seconds), (d, as_design(bare(b), spread, seed)))
    chip, board = one.tones()[:-1], two.tones()[:-1]           # the last one is cut off
    def close(p, q):
        return abs(p[2] / q[2] - 1) < 0.01 and abs(p[1] - q[1]) < 0.03
    best, of = 0, min(len(chip), len(board))
    for k in range(-3, 4):                         # they may wake up at another place of the melody
        a, z = (chip[k:], board) if k >= 0 else (chip, board[-k:])
        n = min(len(a), len(z))
        if n and sum(bool(close(p, q)) for p, q in zip(a, z, strict=False)) / n > best / max(of, 1):
            best, of = sum(bool(close(p, q)) for p, q in zip(a, z, strict=False)), n
    return {"chip": len(chip), "board": len(board), "same": best, "of": of, "seconds": seconds}


def pictures(file, folder):
    """Views, tracks and files for the maker of the board, all drawn by KiCad."""
    exe = shutil.which("kicad-cli")
    if exe is None:
        return []
    f, made = Path(file), []
    fab = folder / "gerbers"
    fab.mkdir(exist_ok=True)
    copper = "F.Cu,In1.Cu,In2.Cu,B.Cu,F.Paste,F.SilkS,B.SilkS,F.Mask,B.Mask,Edge.Cuts"
    jobs = {
        "top.png": ["render", "--side", "top", "--quality", "basic", "-w", "2400", "-h", "2400", "--background", "opaque"],
        "near.png": ["render", "--side", "top", "--quality", "high", "--perspective", "--rotate", "-40,0,25", "--zoom", "4", "-w", "2000", "-h", "1300", "--background", "opaque"],
        "tracks_top.pdf": ["export", "pdf", "--mode-single", "--layers", "F.Cu,F.SilkS,F.Mask,Edge.Cuts"],
        "tracks_bottom.pdf": ["export", "pdf", "--mode-single", "--layers", "B.Cu,Edge.Cuts"],
        "gerbers/": ["export", "gerbers", "--layers", copper],
        "gerbers/ (drill)": ["export", "drill"],
    }

    def do(job):
        name, args = job
        name = name.split(" ")[0]
        target = folder / name
        got = subprocess.run([exe, "pcb", *args, "-o", str(target) + ("/" if name.endswith("/") else ""), str(f)], capture_output=True, text=True, timeout=900)
        return name if got.returncode == 0 and target.exists() else f"{name} failed: {(got.stderr or got.stdout)[-200:]}"
    with ThreadPoolExecutor(3) as pool:
        made += pool.map(do, jobs.items())
    return made


def write(d, folder, *, name=None, title=None, clock=None, blocks=(), outside=(), seed=1, checks=True, tell=print):
    """Draw the board of a design into a folder. Returns what was found out about it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = name or d.name
    tell("watching the chip to choose the parts" if clock else "no clock is known: the parts are chosen without running the chip")
    b = build(d, clock, outside)
    many = b.count()
    tell(f"{len(b.parts)} parts: {many['nmos']} NMOS, {many['pmos']} PMOS, {many['R'] + many['RV']} resistors, {many['C']} capacitors, {many['D']} diodes, {many['J']} connectors")
    said = {"parts": len(b.parts), "kinds": dict(many), "nets": len({n for p in b.parts for n in p.pins.values()}),
            "transistors_of_the_chip": len(d.transistors), "left_out": {k: len(v) for k, v in b.left_out.items()},
            "added": sum(not p.origin for p in b.parts), "diodes_between_signals": len(diodes(b)), "built": False}
    if clock and clock.get("outputs"):
        tell("running the board and the chip side by side")
        said["played"] = compare(d, b, clock)
        tell(f"  {said['played']['same']} of {said['played']['of']} tones are the same")
    tell("placing the parts")
    q = layout.place(b, blocks=blocks, seed=seed, tell=lambda s: tell("  " + s))
    tell(f"drawing the tracks on {q.width / 10:.1f} x {q.height / 10:.1f} cm")
    layout.route(q, tell=lambda s: tell("  " + s))
    said |= {"size_mm": [q.width, q.height], "tracks_m": round(q.length() / 1000, 1), "vias": len(q.vias), "unrouted": sorted({b.names[n] for n in q.unrouted})}
    close, apart = layout.faults(q)
    said |= {"too_close": [[b.names[a], b.names[z]] for a, z in close], "not_joined": [b.names[n] for n in apart]}
    tell(f"  own check of the drawing: {len(close)} pairs of nets too close, {len(apart)} nets not joined")
    file = folder / f"{name}.kicad_pcb"
    file.write_text(pcb.text(q, title or f"{name.upper().replace('_', ' ')} built from {len(b.parts)} single parts"), encoding="utf-8")
    file.with_suffix(".kicad_pro").write_text(pcb.rules(name))
    ok, png = cv2.imencode(".png", pcb.picture(q))
    if ok:
        (folder / "tracks.png").write_bytes(png.tobytes())
    (folder / "parts.csv").write_text(pcb.parts_list(b, {p.part.ref: p.foot for p in q.placed}))
    (folder / "positions.csv").write_text(pcb.positions(q))
    if checks:
        tell("KiCad checks the board")
        found = pcb.check(file)
        said["kicad"] = None if found is None else dict(found)
        tell("  not run: kicad-cli is not installed" if found is None else f"  {sum(found.values())} findings {dict(found) or ''}")
        said["files"] = list(dict.fromkeys(pictures(file, folder)))
    (folder / "board.json").write_text(json.dumps(said, indent=1) + "\n")
    return said, q
