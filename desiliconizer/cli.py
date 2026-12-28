"""Command line: desiliconizer <command>. Every GUI function that computes something is here too."""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

from . import __version__


def _say(stage, frac=None, text=""):
    print(f"[{stage}] {text}" if text else f"[{stage}]", file=sys.stderr, flush=True)


def _run(a):
    from .pipeline import run
    from .project import Project
    p = Project.load(a.project)
    for problem in p.check_images() or ():
        print(f"warning: {problem}", file=sys.stderr)
    return run(p, None if a.quiet else (lambda f, s, t="": t and _say(s, f, t)))


def cmd_new(a):
    from .project import Project
    folder, im = Path(a.folder), Path(a.image).resolve()
    if (folder / "project.json").exists():
        sys.exit(f"{folder} already holds a project")
    folder.mkdir(parents=True, exist_ok=True)
    images = {"top": str(im)}
    for role, path in (("active", a.active), ("metal", a.metal)):
        if path:
            images[role] = str(Path(path).resolve())
    if a.resize:                                             # all coordinates then refer to the resized copies
        import cv2
        for role, path in images.items():
            v = cv2.imread(path)
            if v is None:
                sys.exit(f"cannot read image {path}")
            images[role] = str((folder / f"{role}.png").resolve())
            cv2.imwrite(images[role], cv2.resize(v, None, fx=a.resize, fy=a.resize, interpolation=cv2.INTER_AREA if a.resize < 1 else cv2.INTER_CUBIC))
    scale = a.scale / (a.resize or 1) if a.scale else None
    p = Project(folder, a.name or folder.name, images, technology=a.technology, um_per_px=scale)
    p.sha256 = {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in images.items()}
    p.save()
    print(f"created {folder / 'project.json'}\nNext: mark a few colour samples in the GUI (desiliconizer gui {folder}), then: desiliconizer run {folder}")


def cmd_run(a):
    from .output import write_all
    r = _run(a)
    ctx = write_all(r, a.out, checks=not a.no_checks, fpga=a.fpga, formats=a.formats, note=(lambda *_: None) if a.quiet else (lambda s, t: _say(s, None, t)))
    d, m = r.design, ctx.model
    t = Counter(q.type for q in d.transistors)
    print(f"{d.name}: {t['pmos']} PMOS + {t['nmos']} NMOS, {len(d.nets)} nets, {len(m.comb)} gates, {len(m.keep)} storage nodes, {len(m.flops)} flip-flops")
    print(f"explained signal nets: {m.coverage:.0%} ({len(m.cuts)} open)")
    for c in ctx.checks:
        print(f"  {c.state:8} {c.name}: {c.detail.splitlines()[0] if c.detail else ''}")
    print(f"written to {a.out or r.project.output}")
    return 1 if any(c.state == "FAILED" for c in ctx.checks) else 0


def cmd_info(a):
    from . import technology
    from .backends import load_all
    from .verify.tools import find_tool
    print("DeSiliconizer", __version__, "\nTechnologies:", ", ".join(technology.available()))
    print("Output formats:", *(f"\n  {n:10} {b.about}" for n, b in load_all().items()))
    print("External tools:", *(f"\n  {t:20} {find_tool(t) or 'not installed'}" for t in ("yosys", "iverilog", "verilator", "ngspice", "nextpnr-himbaechel", "gowin_pack", "openFPGALoader")))


def cmd_trace(a):
    from .trace import explain
    r = _run(a)
    at = lambda s: s if s in ("vdd", "gnd") else tuple(int(v) for v in s.split(","))        # noqa: E731
    way = explain(r, at(a.start), at(a.end))
    if not way:
        print("not connected")
        return 1
    for conf, note, xy in way:
        print(f"{conf:5.2f}  {note}  at {xy}")


def cmd_synth(a):
    import cv2
    from .project import Annotations, Project
    from .synthdie import circuits, render
    die = render.render(circuits.ALL[a.circuit](), seed=a.seed, scratches=a.scratches)
    out = Path(a.folder)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "die.png"), die.image)
    Project(out, a.circuit, {"top": "die.png"}, annotations=Annotations(seeds=die.seeds)).save()
    (out / "truth.txt").write_text("\n".join(" ".join(t) for t in die.transistors) + "\n")
    print(f"{len(die.transistors)} transistors; analyse with: desiliconizer run {out}")


def cmd_stitch(a):
    import cv2
    from .imaging.stitch import stitch
    names = sorted(a.images)
    if len(names) % a.columns:
        sys.exit(f"{len(names)} images do not fill rows of {a.columns}")
    grid = [[cv2.imread(n) for n in names[i:i + a.columns]] for i in range(0, len(names), a.columns)]
    out = stitch(grid, a.overlap)
    cv2.imwrite(a.out, out[0] if isinstance(out, tuple) else out)
    print("wrote", a.out)


def cmd_gui(a):
    try:
        from .gui.app import main as gui
    except ImportError as e:
        sys.exit(f"the GUI needs PySide6 (pip install 'desiliconizer[gui]'): {e}")
    return gui(a.project)


def cmd_view(a):
    import webbrowser
    from .project import Project
    from .backends import Context, chipsim
    p = Project.load(a.project)
    page, stored = Path(p.output) / "chipsim" / "index.html", Path(p.output) / "design.json"
    if a.rebuild or not page.exists():
        r = _run(a)
        chipsim.write(Context(r.design, r.logic, result=r), page.parents[1])
    elif stored.exists():                                  # the page of the last analysis, with the program and the clock of today
        from .ir.model import Design
        chipsim.write_program(Design.from_json(stored.read_text()), p, page.parent)
        if not (page.parent / "layout.js").exists():
            print("This page is from an older version: it shows the shapes of the photo and cannot be edited. --rebuild runs the analysis again.", file=sys.stderr)
    print(page)
    if not a.no_open:
        webbrowser.open(page.resolve().as_uri())


def cmd_play(a):
    from .project import Project
    from .verify import sound
    p = Project.load(a.project)
    said = {**p.clock, **{k: v for k, v in (("net", a.clock), ("hz", a.hz), ("pulse", a.pulse), ("outputs", a.out)) if v}}
    if not {"net", "hz", "outputs"} <= said.keys():
        sys.exit("name the clock net (--clock), its frequency (--hz) and the output pad or pads (--out)")
    stored = Path(p.output) / "design.json"
    if a.rebuild or not stored.exists():
        d = _run(a).design
    else:
        from .ir.model import Design
        d = Design.from_json(stored.read_text())
        print(f"transistors from {stored} (--rebuild analyses the photo again)")
    try:
        r = sound.record(d, **sound.named(d, said), seconds=a.seconds)
    except ValueError as e:
        sys.exit(str(e))
    for start, length, f in r.tones():
        print(f"{start:8.3f} s  {length:6.3f} s  {f:8.1f} Hz")
    target = Path(a.wav or Path(p.output) / "sound.wav")
    target.parent.mkdir(parents=True, exist_ok=True)
    print("wrote", r.save(target), f"({r.seconds:.1f} s; clock {float(said['hz']):g} Hz as given, it cannot be read from a photo)")


def cmd_board(a):
    from . import board
    from .backends import chipsim, read_blocks
    from .board import page
    from .project import Project
    from .verify import sound
    p = Project.load(a.project)
    said = {**p.clock, **{k: v for k, v in (("net", a.clock), ("hz", a.hz), ("pulse", a.pulse), ("outputs", a.out_pads)) if v}}
    stored = Path(p.output) / "design.json"
    if a.rebuild or not stored.exists():
        d = _run(a).design
    else:
        from .ir.model import Design
        d = Design.from_json(stored.read_text())
        print(f"transistors from {stored} (--rebuild analyses the photo again)")
    clock = sound.named(d, said) if {"net", "hz", "outputs"} <= said.keys() else None
    folder = Path(a.folder or Path(p.output) / "board")
    got, drawn = board.write(d, folder, name=p.name, clock=clock, blocks=(read_blocks(p) or {}).get("blocks", ()), seed=a.seed, checks=not a.no_checks, tell=lambda s: print(s, flush=True))
    print(f"wrote {folder}")
    view = Path(p.output) / "chipsim"
    if not a.folder and (view / "index.html").exists():         # the browser page of the same analysis shows the board from now on
        chipsim.write_program(d, p, view)
        page.write(d, drawn, view)
        print("the browser page shows it under Board: desiliconizer view", a.project)
    if got["unrouted"] or got["not_joined"] or got["too_close"]:
        print(f"the board is not usable: {len(got['unrouted'])} nets could not be drawn, {len(got['not_joined'])} are not joined, {len(got['too_close'])} pairs come too close", file=sys.stderr)
        return 1


def parser():
    p = argparse.ArgumentParser(prog="desiliconizer", description="From Silicon to Source: turn die photographs into netlists and HDL.")
    p.add_argument("--version", action="version", version=__version__)
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("new", help="create a project from a die photograph")
    q.add_argument("folder"), q.add_argument("image"), q.add_argument("--name"), q.add_argument("--technology", default="metalgate_cmos")
    q.add_argument("--active", help="aligned or alignable photo of the diffusion layer"), q.add_argument("--metal", help="photo of the metal layer")
    q.add_argument("--scale", type=float, help="micrometres per pixel of the given image")
    q.add_argument("--resize", type=float, help="store a copy enlarged by this factor, for images at another scale than the technology expects"), q.set_defaults(fn=cmd_new)
    q = s.add_parser("run", help="analyse a project and write all outputs")
    q.add_argument("project"), q.add_argument("--out"), q.add_argument("--formats", nargs="*", help="only these formats"), q.add_argument("--quiet", action="store_true")
    q.add_argument("--no-checks", action="store_true"), q.add_argument("--fpga", action="store_true", help="also build the FPGA bitstream with open tools"), q.set_defaults(fn=cmd_run)
    q = s.add_parser("trace", help="explain why two points are connected")
    q.add_argument("project"), q.add_argument("start", help="x,y or vdd or gnd"), q.add_argument("end"), q.add_argument("--quiet", action="store_true"), q.set_defaults(fn=cmd_trace)
    q = s.add_parser("view", help="watch the transistors run in the browser")
    q.add_argument("project"), q.add_argument("--rebuild", action="store_true", help="analyse again first"), q.add_argument("--no-open", action="store_true", help="only write the page")
    q.add_argument("--quiet", action="store_true"), q.set_defaults(fn=cmd_view)
    q = s.add_parser("play", help="run the transistors and save what the output pads do as sound")
    q.add_argument("project"), q.add_argument("--clock", help="net that the oscillator drives"), q.add_argument("--hz", type=float, help="its frequency")
    q.add_argument("--pulse", help="net that is high for a moment at power-on"), q.add_argument("--out", nargs="+", help="output pad, or two with the loudspeaker between them")
    q.add_argument("--seconds", type=float, default=10.0), q.add_argument("--wav", help="file to write"), q.add_argument("--rebuild", action="store_true", help="analyse again first"), q.add_argument("--quiet", action="store_true"), q.set_defaults(fn=cmd_play)
    q = s.add_parser("board", help="draw the chip as a circuit board of single transistors, resistors, capacitors and diodes")
    q.add_argument("project"), q.add_argument("--folder", help="where to write (output/board)"), q.add_argument("--clock", help="net that the oscillator drives")
    q.add_argument("--hz", type=float, help="its frequency"), q.add_argument("--pulse", help="net that is high for a moment at power-on"), q.add_argument("--out", nargs="+", dest="out_pads", help="output pad, or two")
    q.add_argument("--seed", type=int, default=1), q.add_argument("--no-checks", action="store_true", help="without KiCad"), q.add_argument("--rebuild", action="store_true", help="analyse again first")
    q.add_argument("--quiet", action="store_true"), q.set_defaults(fn=cmd_board)
    q = s.add_parser("synth", help="draw a test die with a known netlist")
    q.add_argument("circuit", choices=["gates", "shift", "counter", "reset_counter", "lfsr"]), q.add_argument("folder"), q.add_argument("--seed", type=int, default=0), q.add_argument("--scratches", type=int, default=0), q.set_defaults(fn=cmd_synth)
    q = s.add_parser("stitch", help="join overlapping photographs, given row by row")
    q.add_argument("out"), q.add_argument("images", nargs="+"), q.add_argument("--columns", type=int, required=True), q.add_argument("--overlap", type=float, default=0.2), q.set_defaults(fn=cmd_stitch)
    q = s.add_parser("gui", help="open the desktop application")
    q.add_argument("project", nargs="?"), q.set_defaults(fn=cmd_gui)
    s.add_parser("info", help="show formats, technologies and installed tools").set_defaults(fn=cmd_info)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return a.fn(a) or 0
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
