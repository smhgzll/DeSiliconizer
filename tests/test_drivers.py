"""Rules that ask the finished netlist what a place has to be."""
import cv2
import numpy as np
import pytest

from desiliconizer.extract.drivers import add_gates, lone_passages, pass_below, tied_options, turned_halves
from desiliconizer.extract.metalgate import Raw, Site
from desiliconizer.ir import Evidence
from desiliconizer.ir.model import Contact, Design, Net, Transistor
from desiliconizer.pipeline import one_way
from desiliconizer.recon.logic import recognise
from desiliconizer.segmentation.classes import ND, NF, PD, PF

EV = Evidence("image", 0.9, "")
GND, VDD = 0, 1


def chip(*devices, n=12, metal=None):
    """Devices are (type, gate, source, drain[, box])."""
    d = Design("test", [Net(i, f"n{i}", metal=(metal or {}).get(i, [100 + i])) for i in range(n)])
    d.nets[GND].kind, d.nets[VDD].kind = "ground", "power"
    for i, (t, g, s, e, *box) in enumerate(devices):
        d.transistors.append(Transistor(i, t, g, s, e, 30, 30, box[0] if box else (100 * i, 0, 100 * i + 30, 30), EV))
    return d


# --- strips that only pass below a wire

LONE = ("pmos", 2, 3, 4)
LISTENS = ("nmos", 4, GND, 5)


@pytest.mark.parametrize("more,found", [((), True), ((("nmos", 6, GND, 4),), False), ((("pmos", 6, VDD, 3),), False)])
def test_a_transistor_alone_on_both_its_nets_is_a_strip_below_a_wire(more, found):
    assert lone_passages(chip(LONE, LISTENS, *more)) == ([(0, 0, 30, 30)] if found else [])


def test_it_is_left_alone_if_no_gate_listens_or_a_supply_feeds_it():
    assert not lone_passages(chip(LONE))
    assert not lone_passages(chip(("pmos", 2, VDD, 4), LISTENS))


def test_only_the_gate_at_that_place_is_read_as_a_crossing():
    s = [Site("gate", 1, 1, 2, (x, 0, x + 30, 30), 0, (0, 0), (False, False), c) for x, c in ((0, 0.9), (100, 0.9), (4, 0.999))]
    raw = Raw(None, None, s, [], 0.5)
    assert pass_below(raw, [(0, 0, 30, 30)]) == 1
    assert [q.kind for q in s] == ["cross", "gate", "gate"]             # the last one was set by the user


# --- options tied for good

def option(*more, partner=("nmos", 3, GND, 4)):
    d = chip(("pmos", 3, 3, 4), partner, ("nmos", 4, GND, 5), *more)
    d.contacts.append(Contact(103, 1, 5, 5, EV))
    return d


def test_a_gate_wire_on_the_source_of_its_own_inverter_is_a_supply():
    (metal, ground, at, _), = tied_options(option())
    assert (metal, ground, at) == (103, False, (15, 15))


def test_a_wire_with_a_driver_or_without_an_inverter_is_no_option():
    assert not tied_options(option(("nmos", 6, GND, 3)))                 # driven elsewhere
    assert not tied_options(option(partner=("nmos", 6, GND, 4)))         # the other half listens to another wire
    assert not tied_options(option(partner=("nmos", 3, 7, 4)))           # and is not on the other supply


# --- the missing half of a driver

class Block:
    """Regions 1.. in groups of their own; exchanging one costs what ``price`` says."""

    def __init__(self, stats, price):
        self.grp, self.price = np.arange(len(stats)), price
        self.members = [np.array([i]) for i in range(len(stats))]
        self.centre = stats[:, :2] + stats[:, 2:4] / 2

    def other(self, g, table):
        g = np.atleast_1d(g)
        return g, float(sum(self.price.get(int(k), 50.0) for k in g))


class Regions:
    def __init__(self, tiles, label, price):
        st = [[0] * 5] + [[x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1, len(x)] for y, x in (np.nonzero(tiles == k) for k in range(1, tiles.max() + 1))]
        self.tiles, self.stats, self.label = tiles, np.array(st), np.array(label)
        self.problem = Block(self.stats, price)


def half_driver(*, price=2.0, far=PD, gate_of=6, length=96):
    """An n-channel transistor drives net 5. To the left: supply strip (1), long gate, and a region (2) read as p field."""
    m, t = np.zeros((120, 320), np.uint8), np.zeros((120, 320), np.int32)
    t[40:76, 30:50], t[40:76, 54 + length:90 + length] = 1, 2
    m[34:82, 54:50 + length] = 1                                         # the gate
    m[44:60, 70 + length:300] = 1                                        # the output, with its contact on region 2
    t[m > 0] = 0
    ml = cv2.connectedComponents(m, connectivity=4)[1]
    g, o = int(ml[50, 60]), int(ml[50, 290])
    d = chip(("nmos", 6, GND, 5), ("nmos", 5, GND, 4), n=8, metal={5: [o], gate_of: [g]})
    halves = one_way(d)[2]                                               # as the pipeline does: nothing is recognised yet
    assert 5 in halves and not d.issues
    return turned_halves(d, Regions(t, [NF, far, PF], {2: price}), ml, halves), g


def test_the_missing_half_is_found_where_a_region_is_read_the_other_way():
    (box, tiles, classes, site, _), = half_driver()[0]
    assert tiles.tolist() == [2] and classes.tolist() == [PD]
    assert (site.kind, site.metal, site.a, site.b, site.axis) == ("gate", half_driver()[1], 1, 2, 1)
    assert abs(site.box[0] - 54) <= 1 and abs(site.box[2] - 146) <= 1


@pytest.mark.parametrize("kw", [dict(price=20.0), dict(far=NF), dict(far=ND), dict(gate_of=7), dict(length=160)])
def test_no_half_is_made_up(kw):
    """The colours object, no supply strip of that kind, the gate of another driver, too long a channel."""
    assert not half_driver(**kw)[0]


def test_a_gate_is_added_once():
    new = half_driver()[0][0][3]
    raw = Raw(None, None, [Site("cross", new.metal, 1, 2, new.box, 1, (0, 0), (False, False), 0.6)], [], 0.5)
    add_gates(raw, [new])
    add_gates(raw, [new])
    assert [s.kind for s in raw.sites] == ["gate"]


# --- inputs of the chip

@pytest.mark.parametrize("pull,kind", [((), "input"), ((("nmos", VDD, GND, 3),), "input"), ((("nmos", 6, GND, 3),), "pulldown")])
def test_a_bond_pad_without_a_driver_is_an_input(pull, kind):
    """A transistor that is always on only holds the pad; one that something switches is half a driver."""
    d = chip(("nmos", 3, GND, 4), ("pmos", 3, VDD, 4), ("nmos", 4, GND, 5), ("pmos", 4, VDD, 5), *pull)
    d.meta["pads"] = [103]
    assert recognise(d).kinds[3] == kind
    assert sum(i.kind == "external_input" for i in d.issues) == (kind == "input")
    d.meta["pads"] = []
    assert recognise(d).kinds[3] != "input"
