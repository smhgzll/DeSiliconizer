"""Rules that brought the tempo registers of the UM66T to life, each on a small drawn example."""
import cv2
import numpy as np
import pytest

from desiliconizer.extract.bridged import ends_at_wire
from desiliconizer.extract.drivers import other_channels, swapped_drains
from desiliconizer.extract.hooks import hooked
from desiliconizer.extract.loose import ends_alone, slotted
from desiliconizer.extract.metalgate import Site, _behind_cracks, _edges_on, _sliver
from desiliconizer.extract.recurring import odd_ones
from desiliconizer.extract.underpass import narrows
from desiliconizer.ir import Evidence
from desiliconizer.ir.model import Design, Net, Transistor
from desiliconizer.segmentation.classes import ND, NF, PD, PF
from desiliconizer.segmentation.tiles import find_runs

EV = Evidence("image", 0.9, "")
GND, VDD = 0, 1


class Seg:
    """Regions 1, 2, ... from boxes (class, x0, y0, x1, y1); metal hides what lies below it."""

    def __init__(self, shape, metal, *boxes, price=None):
        t = np.zeros(shape, np.int32)
        for i, (_, x0, y0, x1, y1) in enumerate(boxes, 1):
            t[y0:y1, x0:x1] = i
        t[metal > 0] = 0
        st = [[0] * 5]
        for k in range(1, len(boxes) + 1):
            y, x = np.nonzero(t == k)
            st.append([x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1, len(x)])
        self.tiles, self.stats, self.label = t, np.array(st), np.array([NF, *(b[0] for b in boxes)])
        self.runs = find_runs(t, metal, max_gap=80, min_len=4)
        self.conf = np.ones(len(st))
        self.problem = Block(self.stats, price or {})


class Block:
    """Regions in groups of their own; exchanging one costs what ``price`` says."""

    def __init__(self, stats, price):
        self.grp, self.price, self.members = np.arange(len(stats)), price, [np.array([i]) for i in range(len(stats))]
        self.centre = stats[:, :2] + stats[:, 2:4] / 2

    def other(self, g, table):
        return np.atleast_1d(g), float(sum(self.price.get(int(k), 50.0) for k in np.atleast_1d(g)))


def site(kind, a, b, box, axis=0, metal=1):
    return Site(kind, metal, a, b, box, axis, (0, 0), (False, False), 0.9)


def chip(*devices, n=12, metal=None, tiles=None):
    d = Design("test", [Net(i, f"n{i}", metal=(metal or {}).get(i, []), tiles=(tiles or {}).get(i, [])) for i in range(n)])
    for i, (t, g, s, e) in enumerate(devices):
        d.transistors.append(Transistor(i, t, g, s, e, 30, 30, (100 * i, 0, 100 * i + 30, 30), EV))
    return d


# --- two strips that end at a wire

def level_crossing(edges, across, shift=0):
    """A wire of 16 px over what looks like one vertical strip 40 px wide, and the lines that the clean photo shows on it."""
    m, marks = np.zeros((160, 160), np.uint8), np.zeros((160, 160), np.float32)
    m[72:88, 10:150] = 1
    marks[20:72, 58:61] = marks[88:140, 58:61] = marks[20:72, 99:102] = marks[88:140, 99:102] = 20
    marks[72:88, 58:61] = marks[72:88, 99:102] = edges
    marks[79:81, 50:110] = np.maximum(marks[79:81, 50:110], across)
    st = np.array([[0] * 5, [60, 20, 40, 48, 1920], [60 + shift, 92, 40, 48, 1920]])
    return ends_at_wire([site("cross", 1, 2, (62, 68, 98, 92))], st, m, marks)[0]


def test_a_line_across_and_no_edges_on_the_wire_part_two_strips():
    assert level_crossing(edges=0, across=12)
    assert not level_crossing(edges=14, across=12)                  # the strip's edges run on below the wire
    assert not level_crossing(edges=0, across=0)                    # nothing shows at all: no evidence against one strip
    assert not level_crossing(edges=0, across=12, shift=20)         # not level: other rules look at that


# --- a strip that narrows below its own contact

@pytest.mark.parametrize("left,right,across,one", [(18, 0, 0, True), (0, 18, 0, True), (18, 18, 0, False), (18, 0, 12, False)])
def test_a_strip_may_narrow_on_one_side_below_a_wire(left, right, across, one):
    """The upper piece is 60 px wide; the lower one is set back on the left, on the right, or on both sides."""
    m, marks = np.zeros((160, 160), np.uint8), np.zeros((160, 160), np.float32)
    m[60:90, 20:140] = 1
    marks[74:77, 30:130] = across
    st = np.array([[0] * 5, [50, 20, 60, 40, 2400], [50 + left, 90, 60 - left - right, 40, 1600]])
    depth = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    assert narrows(st, m, depth, marks, 1, 2, (50 + left, 56, 110 - right, 94), 0) == one


# --- a gate wire that ends as a hook on the source

def hook(*, arm=True, tip=True, contact=False, beside=False):
    """Channel below a wire, the source behind it, and an arm of the same wire across the end of the source."""
    m = np.zeros((200, 240), np.uint8)
    m[60:90, 20:200] = 1                                            # the gate wire over a strip at x 60 to 100
    m[60:140, 40:52] = 1                                            # it turns back
    if arm:
        m[126:140, 40:112 if tip else 240] = 1
    if contact:
        m[104:112, 74:84] = 1
    boxes = [(PD, 60, 20, 100, 60), (PD, 60, 94, 100, 116 if beside else 124), (NF, 20, 146, 220, 190), (NF, 120, 94, 200, 144)]
    if beside:
        boxes.append((NF, 60, 118, 100, 124))
    s = Seg(m.shape, m, *boxes)
    ml = cv2.connectedComponents(m, connectivity=4)[1]
    return hooked(s, m, ml, [site("gate", 1, 2, (60, 56, 100, 98), metal=int(ml[70, 80]))])


def test_a_hook_across_the_end_of_the_source_ties_the_gate():
    (metal, strip, ground, (x, y), _), = hook()
    assert (metal, strip, ground) == (1, 2, False) and 60 <= x <= 100 and 126 <= y <= 140


@pytest.mark.parametrize("kw", [dict(arm=False), dict(tip=False), dict(contact=True), dict(beside=True)])
def test_other_wires_near_a_source_are_no_hook(kw):
    """No arm; a wire that passes by; a source with a contact of its own; body between source and arm."""
    assert not hook(**kw)


# --- one region between a gate and a thin wire, read as field

def missing_drain(*, price=4.0, gate_of=2, supply=ND, extra=()):
    """Net 3 has a p-channel transistor with gate 2. Supply strip, gate, region 2, thin wire, strip 3 of the net."""
    m = np.zeros((120, 260), np.uint8)
    m[20:100, 54:80] = m[10:110, 104:116] = 1
    s = Seg(m.shape, m, (supply, 20, 40, 50, 78), (PF, 84, 40, 100, 78), (ND, 120, 40, 170, 78), price={2: price})
    ml = cv2.connectedComponents(m, connectivity=4)[1]
    d = chip(("pmos", 2, VDD, 3), *extra, n=8, metal={gate_of: [int(ml[60, 60])]}, tiles={GND: [1], 3: [3]})
    d.vdd_, d.gnd_ = VDD, GND
    d.nets[VDD].kind, d.nets[GND].kind = "power", "ground"
    return swapped_drains(d, s, ml, {3})


def test_the_drain_that_a_driver_lacks_is_found_between_gate_and_net():
    (box, tiles, classes, _), = missing_drain()
    assert tiles.tolist() == [2] and classes.tolist() == [ND] and box == (84, 40, 100, 78)
    assert missing_drain(extra=[("nmos", 5, 4, 3)])                 # a transmission gate at the net is no driver


@pytest.mark.parametrize("kw", [dict(price=20.0), dict(gate_of=5), dict(supply=PF), dict(extra=[("nmos", 2, GND, 3)])])
def test_no_drain_is_made_up(kw):
    """The colours object; another gate; no supply strip behind it; the driver is complete."""
    assert not missing_drain(**kw)


# --- the other half of a transmission gate

INVERTER = (("pmos", 4, VDD, 5), ("nmos", 4, GND, 5))


def half_gate(*more, inverter=INVERTER, metal=(9,)):
    """Nets 6 and 7 are joined by an n-channel (gate 4); the p-channel (gate 5) leads from 7 to a strip without a contact (net 8)."""
    d = chip(*inverter, ("nmos", 4, 6, 7), ("pmos", 5, 7, 8), *more, metal={6: [9], 7: [10], 4: [11], 5: [12]}, tiles={8: [3]})
    d.nets[VDD].kind, d.nets[GND].kind = "power", "ground"
    return [q[:3] for q in other_channels(d, [site("cross", 3, 4, (10 * i, 0, 10 * i + 8, 20), metal=m) for i, m in enumerate(metal)])]


def test_both_halves_of_a_transmission_gate_lead_to_the_same_wire():
    assert half_gate() == [(9, 3, (4, 10))]
    assert half_gate(metal=(13, 9)) == [(9, 3, (14, 10))]           # another wire passes as well


def test_the_strip_may_hold_the_drain_of_the_feedback_inverter_too():
    assert half_gate(("pmos", 13, VDD, 8)) == [(9, 3, (4, 10))]
    assert not half_gate(("nmos", 13, GND, 8))                      # n and p never share a strip: the net is wrong


def test_the_inner_nodes_of_a_clocked_inverter_get_no_contact():
    """Data (13) and clock (4, 5) in series on both sides: the other half leads to an inner node, not to a wire."""
    d = chip(*INVERTER, ("nmos", 4, 6, 7), ("nmos", 13, GND, 6), ("pmos", 5, 7, 8), ("pmos", 13, VDD, 8), metal={7: [10], 4: [11], 5: [12]}, tiles={8: [3], 6: [2]})
    d.nets[VDD].kind, d.nets[GND].kind = "power", "ground"
    assert not other_channels(d, [site("cross", 3, 4, (0, 0, 8, 20), metal=9)])


def test_no_contact_is_asked_for_without_reason():
    assert not half_gate(metal=(13,))                               # the wire is somewhere else
    assert not half_gate(inverter=())                               # the two gates have nothing to do with each other
    assert not half_gate(("pmos", 2, VDD, 8), ("pmos", 2, VDD, 6))  # the strip leads on to another transistor, and the wire has its driver


# --- long contacts at transistor ends

def slot(first=14, second=0, contact=()):
    """A drain (2) with two wires across; the clean photo shows two lines across a wire where a long contact ends."""
    m, marks = np.zeros((160, 200), np.uint8), np.zeros((160, 200), np.float32)
    m[60:76, 10:190] = m[100:116, 10:190] = 1
    for y, v in ((60, first), (100, second)):
        marks[y:y + 16, 64:67] = marks[y:y + 16, 134:137] = v
    gates = [site("gate", 1, 2, (50, 20, 150, 50), metal=5)]
    alone = ends_alone(gates, int, {1, *contact})
    cross = [site("cross", 2, 2, (50, y - 4, 150, y + 20), metal=k) for k, y in ((1, 60), (2, 100))]
    return [q[:2] for q in slotted(cross, marks, m, int, alone)]


def test_the_ends_of_a_long_contact_show_which_wire_a_drain_joins():
    assert slot() == [(1, 2)] and slot(first=0, second=14) == [(2, 2)]
    assert not slot(first=4)                                        # too faint
    assert not slot(second=12)                                      # which of the two?
    assert not slot(contact=[2])                                    # it has a contact already


# --- a strip split along its edge

@pytest.mark.parametrize("behind,gap,sliver", [(True, 3, False), (True, 9, True), (False, 3, True)])
def test_a_sliver_right_beside_a_strip_is_a_part_of_it(behind, gap, sliver):
    m = np.zeros((100, 160), np.uint8)
    m[10:90, 44:66] = 1
    s = Seg(m.shape, m, (ND, 10, 30, 40, 56), (ND, 70, 30, 76, 56), (ND if behind else PF, 76 + gap, 30, 96 + gap, 66))
    pieces = _behind_cracks(s.runs, s.label, s.stats)
    gate = site("gate", 1, 2, (40, 30, 70, 44), axis=1)
    assert _sliver(s.stats, s.conf, gate, 8, behind=pieces) == sliver


# --- edges on a thin wire

@pytest.mark.parametrize("edges,across,shift,one", [(12, 0, 8, True), (0, 0, 8, False), (12, 12, 8, False), (12, 0, 25, False)])
def test_edges_on_the_wire_make_up_for_sides_that_dirt_has_moved(edges, across, shift, one):
    m, marks = np.zeros((140, 160), np.uint8), np.zeros((140, 160), np.float32)
    m[60:72, 5:155] = 1
    marks[52:80, 49:52] = marks[52:80, 99:102] = edges
    marks[64:68, 40:110] = np.maximum(marks[64:68, 40:110], across)
    s = Seg(m.shape, m, (ND, 52, 20, 98, 54), (ND, 52 + shift, 82, 98, 120))
    q = site("gate", 1, 2, (52 + shift, 54, 98, 82))
    soft, depth = cv2.GaussianBlur(marks, (0, 0), 1), cv2.distanceTransform(m, cv2.DIST_L2, 3)
    ml = cv2.connectedComponents(m, connectivity=4)[1]
    assert _edges_on(s.tiles, ml, q, m, marks, soft, depth) == one


# --- the same region in the copies of a cell

def copies(*, odd=NF, others=(ND, ND, ND, ND), moved=0, neighbour=PF, metal_differs=False):
    """Five cells with equal metal. In the first, one region is read as ``odd`` and dirt has moved its border."""
    rng = np.random.default_rng(5)
    size, m, boxes = 200, np.zeros((280, 1080), np.uint8), []
    pattern = cv2.resize(rng.integers(0, 2, (10, 10)).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    pattern[75:125, 60:140] = pattern[40:70, 50:150] = 0
    for i, c in enumerate((odd, *others)):
        x = 40 + size * i
        m[40:240, x:x + size] = pattern if not (metal_differs and i == 0) else pattern[::-1, ::-1]
        m[115:165, x + 60:x + 140] = m[80:110, x + 50:x + 150] = 0
        boxes += [(c, x + 70, 120, x + 130 - (moved if i == 0 else 0), 160), (neighbour if i == 0 else PF, x + 52, 82, x + 148, 108)]
    s = Seg(m.shape, m, *boxes)
    return [(t, c, len(v)) for t, c, v in odd_ones(s, m)]


def test_a_region_read_differently_from_all_its_copies_is_found():
    assert copies() == [(1, ND, 4)] and copies(moved=14) == [(1, ND, 4)]


@pytest.mark.parametrize("kw", [dict(odd=ND), dict(others=(ND, ND, NF, ND)), dict(others=(ND, ND, PD, PD)), dict(others=(ND, ND)),
                                dict(neighbour=NF), dict(metal_differs=True)])
def test_copies_say_nothing_if_they_are_few_or_differ(kw):
    """All alike; one copy is read like it; they disagree; only two; the cell around is another one; so is its metal."""
    assert not [q for q in copies(**kw) if q[0] == 1]
