"""Running the bare transistors, and comparing them with the logic model."""
import random
from dataclasses import replace

from desiliconizer.ir.model import Design, Evidence, Transistor
from desiliconizer.recon.logic import recognise
from desiliconizer.recon.model import build_model
from desiliconizer.synthdie import circuits
from desiliconizer.verify.emulate import SwitchSim, compare, loops
from helpers import design


def test_divider_from_the_image_divides_on_bare_transistors(synth):
    """No gate, latch or counter is known to the simulator: only switches taken from the picture."""
    _, r = synth("counter")
    b = next(q for q in r.design.blocks if q.type == "ripple_counter")
    clk, bits = b.members["clock"], b.members["bits"]
    sim, seen = SwitchSim(r.design), {n: [] for n in bits}
    for i in range(128):
        assert sim.drive({clk: i % 2})
        for n in bits:
            seen[n].append(sim.v[n])
    edges = [sum(a != q for a, q in zip(v, v[1:])) for v in seen.values()]
    assert all(abs(e - (128 >> (k + 1))) <= 1 for k, e in enumerate(edges))


def test_fighting_drivers_are_undefined_not_wrong():
    """Two inverters on one wire. Neither simulator can know who wins, so it must not count."""
    d, ids = design(circuits.gates())
    m = build_model(d, recognise(d))
    inv = next(n for n, c in m.comb.items() if len(c.on1) == 1 and len(next(iter(c.on1))) == 1)
    other = next(n for n in m.cuts if (n, 0) not in next(iter(m.comb[inv].on1)))
    ev = Evidence("image", 1)
    for k, (t, rail) in enumerate((("pmos", d.vdd), ("nmos", d.gnd))):
        d.transistors.append(Transistor(9000 + k, t, other, rail, inv, 10, 5, (0, 0, 5, 5), ev))
    c = compare(d, m)
    assert inv in c.undefined and inv not in c.wrong and c.skipped


def outside_against_inverter(broken=False):
    """An inverter on a wire that is also driven from outside, over a pass gate; a second one listens to it."""
    d, ids = design(circuits.gates())
    m = build_model(d, recognise(d))
    inv = next(n for n, c in m.comb.items() if len(c.on1) == 1 and len(next(iter(c.on1))) == 1)
    free = [n for n in m.cuts if (n, 0) not in next(iter(m.comb[inv].on1))]
    new = max(n for t in d.transistors for n in (t.gate, t.source, t.drain)) + 1
    ev = Evidence("image", 1)
    add = [("nmos", d.vdd, new, inv), ("pmos", inv, d.vdd, new + 1), ("nmos", inv, d.gnd, new + 1)]
    for k, (t, g, s, q) in enumerate(add):
        d.transistors.append(Transistor(9000 + k, t, g, s, q, 40 if k == 0 else 10, 5, (0, 0, 5, 5), ev))
    m.comb[new + 1] = replace(m.comb[inv], net=new + 1, on1=frozenset({frozenset({(inv, int(broken))})}),
                              on0=frozenset({frozenset({(inv, int(not broken))})}))
    m.cuts[new] = "no driver"
    return d, m, inv, new + 1


def test_a_driver_from_outside_counts_as_a_source_in_a_fight():
    d, m, inv, after = outside_against_inverter()
    c = compare(d, m)
    assert inv in c.undefined and not c.wrong          # and what follows it is compared for the value it has


def test_a_wrong_gate_behind_an_undefined_net_is_still_found():
    d, m, inv, after = outside_against_inverter(broken=True)
    assert set(compare(d, m).wrong) == {after}


def released_latch():
    """Two crossed NANDs whose inputs come from one signal: both are let go at the same moment."""
    c = circuits.Circuit("latch")
    c.inputs, c.outputs = ["e"], ["y", "z"]
    c.inv("e", "s"), c.inv("e", "r")
    c.nand("s", "qb", "q"), c.nand("r", "q", "qb")
    c.inv("q", "y"), c.inv("qb", "z")
    return design(c)


def test_a_race_in_a_latch_of_gates_is_open():
    d, ids = released_latch()
    m = build_model(d, recognise(d))
    assert [sorted(r) for r in loops(m)] == [sorted((ids["q"], ids["qb"]))]
    c = compare(d, m, vectors=60)
    assert c.ok and {ids["q"], ids["qb"]} <= c.undefined


def test_a_wrong_gate_in_a_latch_is_still_found():
    d, ids = released_latch()
    m = build_model(d, recognise(d))
    g = m.comb[ids["q"]]                                     # NOR instead of NAND
    one, two = (next(iter(v)) for v in sorted(g.on1, key=sorted))
    m.comb[ids["q"]] = replace(g, on1=frozenset({frozenset({one, two})}), on0=frozenset({frozenset({(one[0], 1)}), frozenset({(two[0], 1)})}))
    assert not compare(d, m, vectors=60).ok


def forgotten_latch(broken=False):
    """Two crossed inverters that nothing ever sets, and an inverter behind them. They keep what they had at power-on."""
    c = circuits.Circuit("keeper")
    c.inputs, c.outputs = ["a"], ["x", "y"]
    c.inv("a", "x")
    c.inv("q", "qb"), c.inv("qb", "q")
    c.inv("q", "y")
    d, ids = design(c)
    m = build_model(d, recognise(d))
    if broken:
        g = m.comb[ids["y"]]
        m.comb[ids["y"]] = replace(g, on1=g.on0, on0=g.on1)
    return d, m, ids


def test_what_hangs_on_a_power_on_state_is_compared_too():
    d, m, ids = forgotten_latch()
    c = compare(d, m, vectors=60)
    assert c.ok and not c.undefined and not c.skipped


def test_a_wrong_gate_behind_a_power_on_state_is_found():
    d, m, ids = forgotten_latch(broken=True)
    assert set(compare(d, m, vectors=60).wrong) == {ids["y"]}


def test_result_does_not_depend_on_net_numbers(synth):
    """A latch must be decided by its devices. Net numbers once decided it, and hid that for long."""
    _, r = synth("counter")
    d, seen = r.design, set()
    clk = next(b for b in d.blocks if b.type == "ripple_counter").members["clock"]
    bits = next(b for b in d.blocks if b.type == "ripple_counter").members["bits"]
    for seed in range(6):
        ids = [n.id for n in d.nets]
        new = random.Random(seed).sample(ids, len(ids)) if seed else ids
        m = dict(zip(ids, new))
        e = Design(d.name, [replace(n, id=m[n.id]) for n in d.nets],
                   [replace(t, gate=m[t.gate], source=m[t.source], drain=m[t.drain]) for t in d.transistors])
        sim, out = SwitchSim(e), []
        for i in range(32):
            sim.drive({m[clk]: i % 2})
            out.append(tuple(sim.v[m[q]] for q in bits))
        seen.add(tuple(out))
    assert len(seen) == 1


def test_a_ring_that_never_settles_on_the_chip_either_is_no_fault_of_the_model():
    c = circuits.Circuit("ring")
    c.inputs, c.outputs = ["a", "e"], ["y", "r3"]
    c.inv("a", "y")
    c.nand("e", "r3", "r1"), c.inv("r1", "r2"), c.inv("r2", "r3")
    d, ids = design(c)
    got = compare(d, build_model(d, recognise(d)), vectors=60)
    assert got.unstable and not got.model_unstable and got.ok and ids["r1"] in got.undefined


def selector():
    """A dynamic latch behind a selector. Its second input is held low until it is selected, and floats then."""
    c = circuits.Circuit("sel")
    c.inputs, c.outputs = ["a", "s"], ["y"]
    c.inv("s", "sn")
    c.tgate("a", "m", "sn", "s"), c.tgate("w", "m", "s", "sn")
    c.strips += 12 * [("nmos", ["gnd", "sn", "w"])]          # a long line with much more charge than the latch
    c.inv("m", "y")
    return design(c)


def test_a_charge_from_a_path_open_for_a_moment_is_left_out():
    d, ids = selector()
    m = build_model(d, recognise(d))
    c = compare(d, m, vectors=200)
    assert ids["m"] in m.keep and c.ok and ids["m"] in c.undefined


def test_a_latch_with_the_wrong_data_is_still_found():
    d, ids = selector()
    m = build_model(d, recognise(d))
    k = m.keep[ids["m"]]
    m.keep[ids["m"]] = replace(k, on1=k.on0, on0=k.on1)
    assert not compare(d, m, vectors=200).ok
