"""Files written by the backends, checked with the real tools where installed."""
import json

import gdstk
import pytest
from conftest import need
from helpers import design

from desiliconizer.backends import Context, gowin, verilog
from desiliconizer.output import write_all
from desiliconizer.recon.blocks import find_blocks
from desiliconizer.recon.logic import recognise
from desiliconizer.recon.model import build_model
from desiliconizer.synthdie import circuits
from desiliconizer.verify.emulate import SwitchSim, compare
from desiliconizer.verify.tools import run_tool

EXPECTED = """annotated_die.png transistors.json connections.json logic_gates.json functional_blocks.json transistor_netlist.spice gate_level.v
reconstructed_rtl.v layout.gds schematic.svg testbench.v verification_report.html fpga/gowin/build.tcl fpga/gowin/src/pins.cst layers/metal.png
chipsim/index.html chipsim/segdefs.js chipsim/transdefs.js chipsim/nodenames.js""".split()
CASES = [(circuits.gates, ()), (circuits.shift, (3,)), (circuits.counter, (4,)), (circuits.lfsr, (4,)), (circuits.reset_counter, (3,))]


def model(make, args):
    d, ids = design(make(*args))
    lg = recognise(d)
    find_blocks(d, lg)
    return Context(d, lg, build_model(d, lg)), ids


@pytest.mark.parametrize("make,args", CASES)
def test_logic_equals_transistors(make, args):
    ctx, ids = model(make, args)
    c = compare(ctx.design, ctx.model, vectors=800)
    # During a reset power and ground meet at the inverter of the first stage, on the real chip too.
    allowed = {ids["sb0"]} if make is circuits.reset_counter else set()
    assert c.ok and not c.unstable and c.undefined <= allowed and len(c.active) == len(ctx.model.comb) + len(ctx.model.keep)


def test_comparison_finds_a_wrong_gate():
    ctx, ids = model(circuits.gates, ())
    g = ctx.model.comb[ids["n2"]]
    g.on1, g.on0 = g.on0, g.on1
    assert not compare(ctx.design, ctx.model, vectors=100).ok


def test_switch_simulator_counts():
    d, ids = design(circuits.counter(3))
    s, seen = SwitchSim(d), []
    for i in range(33):
        s.drive({ids["clk"]: i % 2})
        if i % 2 == 0:
            seen.append(sum(s.v[ids[f"q{k}"]] << k for k in range(3)))
    steps = {(b - a) % 8 for a, b in zip(seen, seen[1:])}
    assert steps <= {1} or steps <= {7}


def test_switch_simulator_resets():
    """During the reset both levels reach every latch; the chain that passes its level well wins."""
    d, ids = design(circuits.reset_counter(3))
    s, q = SwitchSim(d), lambda: sum(s.v[ids[f"q{k}"]] << k for k in range(3))
    for start in range(5):
        for i in range(2 * start + 1):
            s.drive({ids["clk"]: i % 2})
        s.drive({ids["rst"]: 1})
        assert q() == 7
        s.drive({ids["clk"]: 0})
        assert q() == 7
        s.drive({ids["rst"]: 0})
        for want in (6, 5, 4):
            s.drive({ids["clk"]: 1})
            assert q() == want
            s.drive({ids["clk"]: 0})


@need("iverilog")
@pytest.mark.parametrize("make,args", CASES)
def test_registers_equal_gates(make, args, tmp_path):
    ctx, _ = model(make, args)
    verilog.write(ctx, tmp_path)
    r = run_tool("iverilog", "-g2012", "-o", "tb", "testbench.v", "gate_level.v", "reconstructed_rtl.v", cwd=tmp_path)
    assert r.ok, r.log
    assert "RESULT: PASS" in run_tool("vvp", "-n", "tb", cwd=tmp_path).log


@need("iverilog")
def test_testbench_can_fail(tmp_path):
    ctx, _ = model(circuits.lfsr, (3,))
    verilog.write(ctx, tmp_path)
    f = tmp_path / "reconstructed_rtl.v"
    t = f.read_text()
    assert "assign fb = " in t
    f.write_text(t.replace("assign fb = ", "assign fb = 1'b1 ^ "))
    run_tool("iverilog", "-g2012", "-o", "tb", "testbench.v", "gate_level.v", "reconstructed_rtl.v", cwd=tmp_path)
    assert "RESULT: FAIL" in run_tool("vvp", "-n", "tb", cwd=tmp_path).log


def nand_latch():
    """Two gates that feed each other, set and reset by low inputs."""
    c = circuits.Circuit("latch")
    c.nand("s", "qn", "q")
    c.nand("r", "q", "qn")
    c.inv("q", "y")
    return c


def enabled_register():
    """A register whose first latch listens only while ``en`` is high, and keeps its charge otherwise."""
    c = circuits.Circuit("enabled")
    c.inv("clk", "clkb")
    c.inv("en", "enb")
    c.inv("dn", "d")
    c.strips += [("nmos", ["d", "en", "*", "clkb", "m"]), ("pmos", ["d", "enb", "*", "clk", "m"])]
    c.inv("m", "mb")
    c.cinv("mb", "m", "clk", "clkb")
    c.tgate("mb", "s", "clk", "clkb")
    c.inv("s", "q")
    c.cinv("q", "s", "clkb", "clk")
    c.inv("q", "y")
    return c


def simulate(ctx, folder, edit=lambda t: t):
    verilog.write(ctx, folder)
    f = folder / "reconstructed_rtl.v"
    f.write_text(edit(f.read_text()))
    r = run_tool("iverilog", "-g2012", "-o", "tb", "testbench.v", "gate_level.v", "reconstructed_rtl.v", cwd=folder)
    assert r.ok, r.log
    return run_tool("vvp", "-n", "tb", cwd=folder, timeout=20).log


def test_one_gate_opens_each_loop():
    ctx, ids = model(nand_latch, ())
    cut = ctx.model.feedback()
    assert len(cut) == 1 and cut <= {ids["q"], ids["qn"]}
    left = ctx.model.order(cut)
    reads = {n: {v for c in ctx.model.comb[n].on1 for v, _ in c} for n in left}
    assert all(left.index(v) < left.index(n) for n in left for v in reads[n] if v in reads and v not in cut)
    assert not model(circuits.gates, ())[0].model.feedback()


@need("iverilog")
def test_a_latch_of_gates_settles_when_released_from_both_sides(tmp_path):
    """Without delays this loop swings forever, and the simulation never ends."""
    ctx, _ = model(nand_latch, ())
    assert len(ctx.model.cuts) == 2                     # s and r, which often rise together under random inputs
    assert "RESULT: PASS" in simulate(ctx, tmp_path)


@need("iverilog")
def test_a_register_keeps_its_value_without_its_enable(tmp_path):
    ctx, ids = model(enabled_register, ())
    f, = ctx.model.flops.values()
    assert f.on0 is not None and ids["en"] in f.inputs
    assert "RESULT: PASS" in simulate(ctx, tmp_path)
    # a register that loads at every edge is told apart
    f.on0 = None
    assert "RESULT: FAIL" in simulate(ctx, tmp_path)


@need("yosys")
def test_formal_equivalence_of_the_combinational_part(tmp_path):
    """Yosys proves that both descriptions compute the same function, for all inputs."""
    ctx, _ = model(circuits.gates, ())
    verilog.write(ctx, tmp_path)
    r = run_tool("yosys", "-p", "read_verilog -sv gate_level.v reconstructed_rtl.v; proc; opt_clean; "
                 "equiv_make gates_gates gates_rtl eq; hierarchy -top eq; equiv_simple; equiv_status -assert", cwd=tmp_path)
    assert r.ok, r.log[-800:]


def test_everything_is_written(synth, tmp_path):
    _, r = synth("shift")
    ctx = write_all(r, tmp_path)
    assert not [f for f in EXPECTED if not (tmp_path / f).is_file()]
    assert not [c for c in ctx.checks if c.state == "FAILED"], ctx.checks
    n = len(r.design.transistors)
    assert len(json.loads((tmp_path / "transistors.json").read_text())) == n
    cell = gdstk.read_gds(tmp_path / "layout.gds").top_level()[0]
    assert sum(p.layer == 5 for p in cell.polygons) == n
    report = (tmp_path / "verification_report.html").read_text()
    assert "cannot prove that the extraction itself matches the chip" in report


def test_unexplained_nets_stay_visible():
    c = circuits.gates()
    c.strips = [s for s in c.strips if s != ("pmos", ["vdd", "n2", "y"])]
    c.inv("y", "z")
    d, ids = design(c)
    lg = recognise(d)
    m = build_model(d, lg)
    text = verilog.gate_level(d, m)
    assert "input  wire y" in text and "only a pull-down was found" in text
    top, _ = gowin.top(d, m, "tang_primer_20k", 65536)
    assert "NOT known chip behaviour" in top


def test_a_named_sound_output_reaches_the_board():
    """Also if it is none of the nets shown on the LEDs."""
    d, _ = design(circuits.shift(8))
    m = build_model(d, recognise(d))
    quiet = next(n for n in m.comb if n not in gowin.signals(d, m, 6))
    top, leds = gowin.top(d, m, "tang_primer_20k", 44_830, audio_net=quiet)
    assert leds[0] == quiet and len(leds) == 6 and ".bit_in(sig[0])" in top
