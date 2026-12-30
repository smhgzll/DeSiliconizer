"""Supply wires known by what they feed, areas that touch both supplies, wires that work transistors, and drivers that are no gates."""
from types import SimpleNamespace

import numpy as np
import pytest

from desiliconizer.extract.connect import Link, UnionFind, _feeders, _learned, _lone_bars, _no_strips, _works_for
from desiliconizer.extract.metalgate import Site
from desiliconizer.ir.model import Evidence
from desiliconizer.recon.logic import _no_gate
from desiliconizer.segmentation.metalgate import ND, NF, PD

VDD, GND = RAILS = ("s", 1), ("s", 0)


def inverters(n, *, power=90, ground=91, first=0):
    """``n`` inverters: gate wire i, p strips 4i+1 (power) and 4i+2, n strips 4i+3 (ground) and 4i+4. (gates, links, classes)"""
    gates, links, lab = [], [], {0: NF}
    for i in range(first, first + n):
        p, po, q, qo = (4 * i + k for k in (1, 2, 3, 4))
        lab |= {p: PD, po: PD, q: ND, qo: ND}
        gates += [SimpleNamespace(metal=i + 1, a=p, b=po), SimpleNamespace(metal=i + 1, a=q, b=qo)]
        links += [Link(("m", power), ("d", p), 0.9), Link(("m", ground), ("d", q), 0.9)]
    return gates, links, lab


def named(out):
    return {q.b[1]: q.a for q in out}


def test_a_wire_that_feeds_one_type_on_many_gate_wires_is_a_supply():
    gates, links, lab = inverters(7)
    assert named(_feeders(links, gates, lab, UnionFind(), RAILS, set())) == {90: VDD, 91: GND}


def test_few_gate_wires_name_no_supply():
    gates, links, lab = inverters(3)
    assert _feeders(links, gates, lab, UnionFind(), RAILS, set()) == []


def test_the_partner_of_a_known_supply_is_the_other_one():
    gates, links, lab = inverters(7)
    links = [q for q in links if q.a != ("m", 91) or q.b[1] < 16]            # the ground line is seen at four inverters only
    out = _feeders(links, gates, lab, UnionFind(), RAILS, set())
    assert named(out) == {90: VDD, 91: GND} and all(q.ev.source == "inferred" for q in out)


def test_a_wire_that_works_as_much_as_it_feeds_is_no_supply():
    gates, links, lab = inverters(6)
    links = [q for q in links if q.a != ("m", 91)]           # no ground line that could speak for it
    gates += [SimpleNamespace(metal=90, a=100 + k, b=200 + k) for k in range(6)]
    lab |= {k: ND for k in (*range(100, 106), *range(200, 206))}
    assert 90 not in named(_feeders(links, gates, lab, UnionFind(), RAILS, set()))


def with_nmos_on_power(gates, links, lab, wires):
    """The same circuit, with an NMOS on the power line for every one of the gate ``wires``."""
    for k, g in enumerate(wires):
        a, b = 300 + 2 * k, 301 + 2 * k
        gates.append(SimpleNamespace(metal=g, a=a, b=b))
        links.append(Link(("m", 90), ("d", a), 0.9))
        lab |= {a: ND, b: ND}
    return gates, links, lab


def test_devices_worked_by_a_supply_do_not_count_against_a_line():
    known = {("m", 91)}                                      # the ground line is known, so what it "works" are misread places
    gates, links, lab = with_nmos_on_power(*inverters(7), [91] * 5)
    assert named(_feeders(links, gates, lab, UnionFind(), RAILS, known)) == {90: VDD}
    gates, links, lab = with_nmos_on_power(*inverters(7), range(400, 405))
    assert named(_feeders(links, gates, lab, UnionFind(), RAILS, known)) == {}, "the same devices on wires of their own do count"


def test_a_supply_found_makes_the_next_one_plain():
    gates, links, lab = inverters(22)                        # power seen at the first eight only, ground at the others: no pair in common
    links = [q for q in links if (q.b[1] < 32) == (q.a == ("m", 90))]
    gates, links, lab = with_nmos_on_power(gates, links, lab, [91] * 4)
    assert named(_feeders(links, gates, lab, UnionFind(), RAILS, set())) == {90: VDD, 91: GND}


def lone(*more, devices=(), kinds=None, drop=()):
    """An inverter: gate wire 1, output 2 on strips 11 (p) and 12 (n), ground on strip 13, bar 5 on the p strip 10. The bars tied to a supply."""
    lab = np.zeros(40, int)
    for t, k in {10: PD, 11: PD, 12: ND, 13: ND, **(kinds or {})}.items():
        lab[t] = k
    gates = [SimpleNamespace(metal=1, a=10, b=11), SimpleNamespace(metal=1, a=12, b=13), *(SimpleNamespace(metal=m, a=a, b=b) for m, a, b in devices)]
    links = [Link(("m", 5), ("d", 10), 0.9), Link(("m", 2), ("d", 11), 0.9), Link(("m", 2), ("d", 12), 0.9), Link(GND, ("m", 9), 0.9),
             Link(("m", 9), ("d", 13), 0.9), *more]
    uf = UnionFind()
    links = [q for k, q in enumerate(links) if k not in drop]
    for q in links:
        uf.union(q.a, q.b)
    out = _lone_bars(links, gates, lab, uf, np.zeros((40, 5), int), RAILS)
    assert all(uf.find(q.a) == uf.find(q.b) and q.ev.source == "inferred" for q in out)
    return {q.b[1]: q.a for q in out}


def test_a_bar_that_leads_nowhere_ties_a_source_to_the_body():
    assert lone() == {5: VDD}
    other = dict(kinds={14: PD, 15: PD, 16: ND, 17: ND}, devices=[(3, 14, 15), (3, 16, 17)])     # beside it one whose ground is a bar
    more = [Link(VDD, ("m", 8), 0.9), Link(("m", 8), ("d", 14), 0.9), Link(("m", 4), ("d", 15), 0.9), Link(("m", 4), ("d", 16), 0.9), Link(("m", 6), ("d", 17), 0.9)]
    assert lone(*more, **other) == {5: VDD, 6: GND}


@pytest.mark.parametrize("why,given", [
    ("it goes on to another wire", dict(more=[Link(("m", 5), ("m", 6), 0.9)])),
    ("its strip reaches another wire", dict(more=[Link(("m", 6), ("d", 10), 0.9)])),
    ("it joins p and n silicon: an output", dict(more=[Link(("m", 5), ("d", 20), 0.9)], kinds={20: ND})),
    ("it works a transistor", dict(devices=[(5, 21, 22)], kinds={21: ND, 22: ND})),
    ("the partner is not on ground, so nothing tells a source from the middle of a stack", dict(drop=(3,))),
    ("NOR: the other transistor on the strip has power already", dict(more=[Link(VDD, ("d", 23), 0.9)], devices=[(7, 10, 23)], kinds={23: PD})),
    ("NOR: the other transistor's partner pulls the same output", dict(devices=[(7, 10, 23), (7, 12, 13)], kinds={23: PD})),
])
def test_other_metal_is_no_lone_bar(why, given):
    assert lone(*given.get("more", ()), **{k: v for k, v in given.items() if k != "more"}) == {}, why


@pytest.mark.parametrize("wires,dropped", [((1, 2, 3), 3), ((1, 2), 0), ((1, 3, 4), 0)])
def test_an_area_on_both_supplies_and_more_wires_is_no_strip(wires, dropped):
    links = [Link(("m", m), ("d", 7), 0.9) for m in wires] + [Link(("m", 5), ("d", 8), 0.9)]
    out = _no_strips(links, UnionFind(), {("m", 1)}, {("m", 2)})
    assert len(out) == dropped and 3 + len(wires) - 3 not in out


def test_joined_pieces_count_as_one_area():
    links = [Link(("m", 1), ("d", 7), 0.9), Link(("m", 2), ("d", 8), 0.9), Link(("m", 3), ("d", 8), 0.9), Link(("d", 7), ("d", 8), 0.9)]
    assert set(_no_strips(links, UnionFind(), {("m", 1)}, {("m", 2)})) == {0, 1, 2}


def test_a_wire_with_a_row_of_gates_is_no_supply():
    uf = UnionFind()
    uf.union(GND, ("m", 5))
    uf.union(GND, ("m", 6))
    gates = [SimpleNamespace(metal=5)] * 4 + [SimpleNamespace(metal=6)] * 2 + [SimpleNamespace(metal=7)] * 9
    assert [q for q, _ in _works_for(uf, gates, RAILS, set())] == [(("m", 5), GND)]      # two gates may be tied to ground
    assert _works_for(uf, gates, RAILS, {("m", 5)}) == []


def test_lines_that_agree_keep_the_confidence_of_a_contact_up():
    s = Site("cover", 1, 1, 1, (0, 0, 9, 9), 1, (0, 0), (False, False), 0.0, rim=-0.4, learned=True)
    assert _learned(s) == pytest.approx(0.5)
    s.lined = True
    assert _learned(s) == 0.6
    s.rim = 3.0
    assert _learned(s) == 0.85


def driver(*parts, inputs=(1,), load=None):
    tr = {i: SimpleNamespace(id=i, type=t, gate=g, source=s, drain=d, ev=Evidence("image", 0.9)) for i, (t, g, s, d) in enumerate(parts)}
    return SimpleNamespace(inputs=list(inputs), load=load, transistors=list(tr)), tr


@pytest.mark.parametrize("parts,inputs,word", [
    ((("pmos", 1, 100, 9), ("nmos", 1, 101, 9)), (1,), ""),
    ((("pmos", 1, 100, 9), ("nmos", 1, 101, 9)), (1, 9), "itself"),
    ((("pmos", 1, 100, 9), ("pmos", 2, 101, 9)), (1, 2), "one type"),
    ((("pmos", 1, 5, 9), ("nmos", 1, 5, 9)), (1, 5), "always conducts"),
    ((("pmos", 1, 5, 9), ("nmos", 2, 5, 9)), (1, 2, 5), "")])
def test_what_nobody_draws_is_no_gate(parts, inputs, word):
    dr, tr = driver(*parts, inputs=inputs)
    why = _no_gate(9, dr, tr)
    assert word in why and bool(why) == bool(word)
