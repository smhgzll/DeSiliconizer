"""Writes the output directory of one analysis and checks what was written."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .backends import Context, images, kicad, load_all, report, verilog, write_text
from .recon.model import build_model
from .verify.emulate import compare
from .verify.tools import run_tool


@dataclass
class Check:
    name: str
    state: str                 # passed | FAILED | not run
    detail: str = ""


def _check(name, run, detail=""):
    return Check(name, {True: "passed", False: "FAILED", None: "not run"}[run.ok], detail or ("" if run.ok else run.log[-600:]))


def verify(ctx, out: Path, *, fpga=False, note=lambda *_: None):
    """Run every check that the installed tools allow. Nothing is reported as passed that did not run."""
    d, m, name = ctx.design, ctx.model, verilog.ident(ctx.design.name)
    res = []
    c = compare(d, m, vectors=600)
    n = len(m.comb) + len(m.keep)
    res.append(Check("Transistors against logic model (random stimuli, own switch-level simulator)", "passed" if c.ok else "FAILED" if c.checks else "not run",
                     f"{c.checks} comparisons on {n} nets, {len(c.active)} nets changed at least once, {len(c.wrong)} nets differ"
                     + (f"; {len(c.undefined)} nets left out in {c.skipped} further comparisons, because the extracted transistors give them no defined value there" if c.undefined else "")
                     + (f"; the logic model never settled in {c.model_unstable} steps" if c.model_unstable else "")))
    ctx.compare = c
    work = out / "work"
    work.mkdir(exist_ok=True)

    def simulate():
        r = run_tool("iverilog", "-g2012", "-o", "work/tb.vvp", "testbench.v", "gate_level.v", "reconstructed_rtl.v", cwd=out)
        q = [_check("Verilog compiles (Icarus)", r)]
        if r.ok:
            s = run_tool("vvp", "-n", "work/tb.vvp", cwd=out, timeout=60)
            last = re.search(r"compared .*errors", s.log)
            s.ok = s.ok and "RESULT: PASS" in s.log
            q.append(_check("Inferred registers against extracted gates (Icarus simulation)", s, last.group(0) if last else s.log[-400:]))
        return q

    def lint():
        r = run_tool("verilator", "--lint-only", "-Wno-fatal", "--top-module", f"{name}_gates", "gate_level.v", cwd=out)
        return [_check("Verilator reads the gate-level netlist", r, "" if not r.ok else f"{r.log.count('%Warning')} warnings")]

    def switch():
        return [_check("Switch-level Verilog compiles (Icarus)", run_tool("iverilog", "-g2012", "-t", "null", "switch_level.v", cwd=out))]

    def spice():
        text = f"* syntax check\n.include {out.resolve() / 'transistor_netlist.spice'}\nVDD vdd 0 3\n" \
               f"X1 vdd 0 {' '.join(f'p{i}' for i in range(len(m.cuts)))} {d.name.replace('-', '_')}\n.control\nop\nquit 0\n.endc\n.end\n"
        (work / "check.cir").write_text(text)
        r = run_tool("ngspice", "-b", "check.cir", cwd=work, timeout=90)
        found = bool(r.ok)
        if r.ok is not None:                            # ngspice reports most problems only as text
            bad = re.findall(r"(?im)^.*(?:error on line|unknown (?:model|subckt|device|parameter)|can't find|too few|too many nodes).*$", r.log)
            r.ok = not bad and "Circuit:" in r.log
            r.log = "\n".join(bad) or r.log
        return [_check("SPICE netlist loads (ngspice)", r, ("operating point found" if found else "no operating point found, expected while nets are open") if r.ok else "")]

    def synth():
        r = run_tool("yosys", "-p", f"read_verilog -sv reconstructed_rtl.v gate_level.v; synth -top {name}_gates; check; stat", cwd=out)
        k = re.findall(r"(\d+) cells\b|Number of cells: +(\d+)", r.log)            # the last count is that of the whole design
        return [_check("Gate-level netlist synthesizes (Yosys)", r, f"{max(k[-1])} cells" if r.ok and k else "")]

    def schematic():
        name, folder = kicad.file_name(d.name), out / "kicad"
        if not (folder / f"{name}.kicad_sch").exists():
            return []
        pins = kicad.project_files(ctx.drawing, ctx.about, name, d.name)[1]
        bad = kicad.check(folder, name, pins)
        return [Check("Schematic connects the same pins (KiCad reads it and exports its netlist)", "not run" if bad is None else "FAILED" if bad else "passed",
                      "KiCad is not installed" if bad is None else "; ".join(bad[:5]) if bad else f"{len(pins)} pins on {len(ctx.drawing.sheets)} sheets")]
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(lambda f: f(), (simulate, lint, switch, spice, synth, schematic)):
            res += r
    if fpga:
        from .backends import gowin
        note("verify", "FPGA synthesis, placement and bitstream")
        runs = gowin.build(out, name)
        for r, what in zip(runs, ("synthesis (Yosys)", "placement and routing (nextpnr)", "bitstream (Apicula)")):
            res.append(_check(f"FPGA {what}", r, utilisation(out / "fpga" / "gowin", r)))
    return res


def utilisation(folder, run):
    if not run.ok:
        return ""
    if run.tool == "yosys":
        s = (folder / "utilisation.txt").read_text() if (folder / "utilisation.txt").exists() else ""
        cells = {}
        for a, b in re.findall(r"^\s+(\d+)\s+(LUT\d|DFF\w*|ALU|MUX2_LUT\d)\s*$", s, re.M) + [(b, a) for a, b in re.findall(r"^\s+(LUT\d|DFF\w*|ALU|MUX2_LUT\d)\s+(\d+)\s*$", s, re.M)]:
            k = "LUT" if a.startswith("LUT") or b.startswith("LUT") else "FF" if b.startswith("DFF") else b
            cells[k] = cells.get(k, 0) + int(a)
        return ", ".join(f"{v} {k}" for k, v in cells.items())
    if run.tool == "nextpnr-himbaechel":
        u = re.findall(r"(LUT4|DFF|IOB|ALU):\s*(\d+)/\s*(\d+)\s+(\d+)%", run.log)
        f = re.findall(r"Max frequency for clock.*?: ([\d.]+) MHz", run.log)
        return ", ".join(f"{a} {b}/{c} ({p}%)" for a, b, c, p in u) + (f", clock up to {f[-1]} MHz" if f else "")
    return ""


def write_all(r, out=None, *, formats=None, checks=True, fpga=False, note=lambda *_: None):
    """Write every format. Returns the Context with the check results."""
    out = Path(out or r.project.output)
    out.mkdir(parents=True, exist_ok=True)
    d, m = r.design, build_model(r.design, r.logic)
    ctx = Context(d, r.logic, m, r)
    dump = lambda q: json.dumps([asdict(x) for x in q], indent=1, default=int)              # noqa: E731
    note("export", "netlists")
    write_text(out / "transistors.json", dump(d.transistors))
    write_text(out / "connections.json", json.dumps(dict(nets=[asdict(n) for n in d.nets], contacts=[asdict(c) for c in d.contacts],
                                                         issues=[asdict(i) for i in d.issues]), indent=1, default=int))
    write_text(out / "logic_gates.json", dump(d.gates))
    write_text(out / "functional_blocks.json", dump(d.blocks))
    write_text(out / "design.json", d.to_json())
    for name, b in load_all().items():
        if formats is None or name in formats:
            note("export", b.about)
            b.write(ctx, out)
    if formats is None or "images" in formats:
        note("export", "annotated die and layer images")
        images.write(r, out)
    if checks:
        note("verify", "simulation, synthesis and equivalence checks")
        ctx.checks = verify(ctx, out, fpga=fpga, note=note)
    write_text(out / "verification_report.html", report.html(ctx, out))
    return ctx
