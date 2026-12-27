"""Netlist to logic, without images."""
import random
from collections import Counter

import pytest
from helpers import design

from desiliconizer.backends.verilog import switch_level
from desiliconizer.recon.blocks import find_blocks
from desiliconizer.recon.logic import recognise
from desiliconizer.recon.model import build_model
from desiliconizer.recon.switch import isop, truth
from desiliconizer.synthdie import circuits
from desiliconizer.verify.emulate import compare


def analyse(c):
    d, ids = design(c)
    lg = recognise(d)
    find_blocks(d, lg)
    return d, lg, ids


def test_gates():
    d, lg, ids = analyse(circuits.gates())
    assert Counter(g.type for g in d.gates) == {"NAND2": 1, "NOR2": 1, "INV": 1}
    assert not [i for i in d.issues if i.kind == "drive_conflict"]


@pytest.mark.parametrize("make,bits,kind", [(circuits.shift, 4, "shift_register"), (circuits.counter, 4, "ripple_counter"),
                                            (circuits.lfsr, 3, "lfsr"), (circuits.lfsr, 5, "lfsr")])
def test_blocks(make, bits, kind):
    d, lg, _ = analyse(make(bits))
    found = [b for b in d.blocks if b.type == kind]
    assert len(found) == 1 and found[0].params["bits"] == bits
    assert sum(b.type == "dff" for b in d.blocks) == bits
    if kind == "lfsr":
        assert found[0].params["taps"] == [bits - 2, bits - 1] and not found[0].params["xnor"]


def test_a_real_conflict_is_reported():
    c = circuits.gates()
    c.strips.append(("nmos", ["gnd", "a", "y"]))              # a second pull-down fights the inverter
    d, _, _ = analyse(c)
    assert any(i.kind in ("drive_conflict", "contention") for i in d.issues)


def test_missing_device_becomes_a_cut():
    c = circuits.gates()
    c.strips = [s for s in c.strips if s != ("pmos", ["vdd", "n2", "y"])]
    c.inv("y", "z")
    d, lg, ids = analyse(c)
    m = build_model(d, lg)
    assert m.cuts[ids["y"]] == "pulldown" and ids["z"] in m.comb


@pytest.mark.parametrize("bits", [2, 3])
def test_counter_with_reset(bits):
    """Its latches are pulled both ways during a reset; the better chain decides."""
    d, lg, ids = analyse(circuits.reset_counter(bits))
    found = [b for b in d.blocks if b.type == "ripple_counter"]
    assert len(found) == 1 and found[0].params["bits"] == bits
    assert len(lg.flops) == bits
    for f in lg.flops:                                        # rst alone forces every stage, and always the same way
        forced = {frozenset(c) for c in f.aset} | {frozenset(c) for c in f.areset}
        assert forced == {frozenset([(ids["rst"], 1)])}
    assert not [i for i in d.issues if i.kind == "drive_conflict"]


def test_two_good_chains_stay_a_conflict():
    """Strength settles nothing if both chains pass their level well."""
    c = circuits.gates()
    c.strips.append(("nmos", ["gnd", "a", "y"]))
    d, _, ids = analyse(c)
    assert any(i.kind == "drive_conflict" and ids["y"] in i.refs for i in d.issues)


def test_isop_covers_what_it_must_and_nothing_else():
    rng = random.Random(1)
    for _ in range(300):
        order = list(range(rng.randint(1, 5)))
        full = (1 << (1 << len(order))) - 1
        low = rng.getrandbits(1 << len(order))
        high = low | rng.getrandbits(1 << len(order))
        cubes, table = isop(low, high, order)
        assert low & ~table == 0 and table & ~high & full == 0
        assert truth(cubes, order) == table


def held_low(length=80, stages=1, parallel=0):
    """A line that p-channels pull up and one long n-channel, always on, pulls down; a gate listens to it."""
    c = circuits.Circuit("load")
    c.inputs, c.outputs = ["a", "b", "c"], ["z"]
    chain = ["vdd"]
    for g in ("a", "b", "c")[:stages]:
        chain += [g, "*"]
    c.strips += [("nmos", ["gnd", "vdd", "y"]), ("pmos", [*chain[:-1], "y"])]
    if parallel:
        c.strips.append(("nmos", ["gnd", "c", "y"]))
    c.inv("y", "z")
    d, ids = design(c)
    load = next(t for t in d.transistors if t.gate == d.vdd)
    load.l = length
    return d, ids, load


def test_a_long_transistor_that_is_always_on_holds_a_line():
    """It loses against the chain on the other side, so the line has a value in every case."""
    d, ids, load = held_low(stages=2)
    lg = recognise(d)
    y = ids["y"]
    assert lg.kinds[y] == "static" and not [i for i in d.issues if i.kind == "drive_conflict"]
    assert d.meta["weak_loads"] == [load.id]
    gate = next(g for g in d.gates if g.output == y)
    assert load.id in gate.transistors and "always conducts" in gate.ev.note
    raw, order = lg.raw[y], sorted([ids["a"], ids["b"]])
    assert truth(raw.on1, order) == 0b0001 and truth(raw.on0, order) == 0b1110          # high only while both gates are low


def test_the_model_of_a_held_line_does_what_the_transistors_do():
    d, ids, _ = held_low(stages=2)
    m = build_model(d, recognise(d))
    c = compare(d, m, vectors=200)
    assert c.ok and c.checks > 200 and not c.undefined


@pytest.mark.parametrize("length,stages", [(5, 1), (20, 3)])
def test_a_load_that_is_not_weak_enough_stays_a_conflict(length, stages):
    """Of equal strength, or facing a chain of three: nobody knows who wins."""
    d, ids, _ = held_low(length, stages)
    lg = recognise(d)
    assert lg.kinds[ids["y"]] == "conflict" and not d.meta["weak_loads"]


def test_a_chain_that_helps_the_load_must_not_meet_the_other_side():
    d, ids, _ = held_low(stages=1, parallel=1)
    lg = recognise(d)
    assert lg.kinds[ids["y"]] == "conflict"                                              # a and c low and high at once: power meets ground


def test_the_switch_level_verilog_makes_the_load_weak():
    d, _, load = held_low(stages=2)
    m = build_model(d, recognise(d))
    text = switch_level(d, m)
    assert f"rtranif1 #(0.02) m{load.id} " in text and text.count("rtranif") == 1
