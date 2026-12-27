"""Rules for places where dirt, a contact's dark rim or a wire on top hides what a shape is."""
from dataclasses import replace

import numpy as np
import pytest

from desiliconizer.extract import faint
from desiliconizer.extract.buried import buried
from desiliconizer.extract.connect import runs_on
from desiliconizer.extract.eaten import complete_eaten
from desiliconizer.extract.plates import folded_loads
from desiliconizer.extract.staggered import staggered_gates
from desiliconizer.segmentation.boxes import looks_p
from desiliconizer.segmentation.contacts import flush_ends, wire_tips
from desiliconizer.segmentation.fusion import descend, pairs
from desiliconizer.segmentation.metalgate import ND, NF, PD, PF, Problem
from test_clean_photo_rules import draw, site
from test_strip_repairs import drawn


# --- the end of a wire

def wire_with_rim(bite=0, at=(66, 71)):
    """A wire 10 px wide that runs down from the top and ends at y = 80; a contact's rim takes ``bite`` px off each side."""
    m = np.zeros((120, 80), np.uint8)
    m[0:81, 35:45] = 1
    m[at[0]:at[1], 45 - bite:45] = m[at[0]:at[1], 35:35 + bite] = 0
    return m


@pytest.mark.parametrize("bite", [0, 1, 2, 3])
def test_a_wire_end_is_found_though_a_contact_bites_into_it(bite):
    (_, _, a, b, v), = [t for t in wire_tips(wire_with_rim(bite)) if t[:2] == (0, 1)]
    assert v == 80 and 7 <= b - a <= 10 and 35 <= a and b <= 45


def test_a_wire_cut_through_has_no_width_behind_its_end():
    assert not [t for t in wire_tips(wire_with_rim(5, (50, 74))) if t[:2] == (0, 1) and t[4] == 80]


# --- a wire that goes on

def crossing(left=True, right=True, *, across=False):
    m = np.zeros((60, 140), np.uint8)
    m[25:35, 20 if left else 58:120 if right else 82] = 1
    return (m.T, (25, 60, 35, 80), 1) if across else (m, (60, 25, 80, 35), 0)


@pytest.mark.parametrize("across", [False, True])
@pytest.mark.parametrize("left,right,on", [(True, True, True), (True, False, False), (False, True, False)])
def test_a_wire_that_runs_on_at_both_sides_does_not_end_here(left, right, on, across):
    assert runs_on(*crossing(left, right, across=across)) is on


# --- strips of which dirt has left a part

def half_eaten(kind=ND, *, line=None, field=(), left=(74, 46, 86, 60), turned=False):
    """A strip 40 px wide goes below a wire; behind the wire only the piece ``left`` of it was read."""
    boxes = [(kind, 10, 20, 46, 60), (kind, *left), *((PF, *b) for b in field)]
    wires = [(50, 0, 70, 80), (96, 0, 110, 80)]
    rims = [((k, 0, k + 3, 80), 30) for k in (46, 71, 92, 111)]
    lines = rims + ([((72, line, 96, line + 3), 14)] if line else [])
    if turned:
        t = lambda q: (q[1], q[0], q[3], q[2])                # noqa: E731
        boxes, wires, lines = [(k, *t(q)) for k, *q in boxes], [t(q) for q in wires], [(t(q), v) for q, v in lines]
    seg, metal = drawn((120, 80) if turned else (80, 120), boxes, wires)
    marks = np.zeros(metal.shape, np.float32)
    for (x0, y0, x1, y1), v in lines:
        marks[y0:y1, x0:x1] = np.maximum(marks[y0:y1, x0:x1], v)
    return seg, metal, marks


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("kind", [ND, PD])
def test_a_strip_eaten_by_dirt_gets_back_the_width_it_has_behind_the_wire(kind, turned):
    new, done = complete_eaten(*half_eaten(kind, turned=turned))
    assert len(done) == 1
    x, y, w, h, _ = new.stats[2]
    assert (y, h) == (20, 40) if not turned else (x, w) == (20, 40)
    assert new.label[2] == kind


@pytest.mark.parametrize("how", [dict(line=42), dict(field=[(74, 20, 92, 42)]), dict(left=(74, 32, 86, 46)), dict(left=(74, 26, 86, 60))])
def test_a_strip_that_is_really_narrower_stays_so(how):
    seg = half_eaten(**how)
    new, done = complete_eaten(*seg)
    assert not done and np.array_equal(new.tiles, seg[0].tiles)


# --- a buried strip that was read as field together with its ring

def buried_strip(*, end=PD, against=2.0, contact=(6,), start=((1, 7),)):
    """A strip runs down below three wires: known at the top, read as field in the middle (2, 3) with its ring (4, 5), and known below (6)."""
    boxes = [(PD, 40, 0, 80, 30), (PF, 40, 46, 80, 70), (PF, 40, 86, 80, 110), (ND, 10, 46, 30, 110), (ND, 90, 46, 110, 110), (end, 40, 126, 80, 156)]
    seg, metal = drawn((160, 120), boxes, [(0, 32, 120, 43), (0, 72, 120, 83), (0, 112, 120, 123)])
    x = np.array([NF, *(b[0] for b in boxes)])
    U = np.full((7, 4), 40.0)
    U[np.arange(7), x] = 0
    U[[2, 3], PD] = against
    U[[4, 5], NF] = 0.5
    apart = np.zeros((4, 4))                                  # p+ needs an n ring, p field an n+ one
    apart[PD, ND] = apart[ND, PD] = apart[PF, NF] = apart[NF, PF] = 30
    a, b = np.array([2, 2, 3, 3]), np.array([4, 5, 4, 5])
    seg = replace(seg, problem=Problem(np.arange(7), x, U, a, b, np.repeat(apart[None], 4, 0), seg.stats))
    return buried(seg, dict(start), {t: {3} for t in contact})


def test_a_buried_strip_and_its_ring_are_exchanged_if_both_ends_are_known():
    (box, tiles, classes, cost, _), = buried_strip()
    assert dict(zip(tiles.tolist(), classes.tolist())) == {2: PD, 3: PD, 4: NF, 5: NF}
    assert box == (10, 46, 110, 110) and cost == pytest.approx(5.0)


@pytest.mark.parametrize("how", [dict(contact=()), dict(against=20.0), dict(start=()), dict(end=ND)])
def test_no_buried_strip_without_all_of_the_evidence(how):
    """No contact at the far end; the colours object; no gate waits for a driver; the far end is of the other type."""
    assert not buried_strip(**how)


# --- the type of a surface by its colour

@pytest.mark.parametrize("a,answer", [(139, True), (124, False), (131, None)])
def test_a_surface_is_compared_with_known_ones_as_close_to_metal(a, answer):
    metal = np.zeros((220, 220), np.uint8)
    metal[100:112] = metal[40:52] = metal[160:172] = 1
    tiles = draw(metal.shape, (5, 56, 95, 96), (125, 56, 215, 96), (5, 116, 215, 156), (90, 176, 130, 200))
    label = np.array([NF, NF, PF, PF, NF])
    lab = np.full((220, 220, 3), 128, np.uint8)
    lab[tiles == 1, 1], lab[np.isin(tiles, (2, 3)), 1] = 124, 139
    lab[tiles == 4, 1] = 160                                  # open ground looks different
    on = np.ones((30, 24), bool)
    lab[60:90, 98:122, 1] = a
    lab[60:90, 98:122:2, 1] += 1
    assert looks_p(lab, metal, tiles, label, (98, 60), on) is answer


# --- the last gate of a stack

@pytest.mark.parametrize("cut,found", [(0, 1), (3, 1), (9, 0)])
def test_the_tab_of_the_last_gate_may_end_a_little_early(cut, found):
    """The upper strip stops below the wire that comes in; the tab ends ``cut`` px before the lower strip's outline."""
    m = np.zeros((130, 160), np.uint8)
    m[10:44, 60:73] = 1                                       # the wire
    m[44:76 - cut, 58:96] = 1
    tiles = draw(m.shape, (20, 18, 55, 40), (78, 18, 120, 40), (20, 80, 90, 100))
    wires = [site("cross", 1, 2, (55, 18, 78, 42), axis=1)]
    got = staggered_gates(tiles, np.array([NF, ND, ND, ND]), m, m.astype(np.int32), wires)
    assert len(got) == found


# --- the common source of a row, squeezed between two wires

def slit(*, second=20, old=(12, 12), clean=(12, 12)):
    """Four strips end below a gate; a second wire runs ``second`` px behind it. Lines cross the slit left and right of the row."""
    m = np.zeros((200, 420), np.uint8)
    m[70:96, 20:400] = 1
    m[96 + second:126 + second, 20:400] = 1
    t = draw(m.shape, *[(70 + 70 * i, 20, 110 + 70 * i, 67) for i in range(4)], (0, 99, 420, 200))
    t[m > 0] = 0
    ridge, marks = np.zeros(m.shape, np.float32), np.zeros(m.shape, np.float32)
    for a, values in ((ridge, old), (marks, clean)):
        for x, v in zip((60, 328), values):
            a[96:96 + second, x:x + 4] = v
    row = np.array([(70, 70 + 70 * i, 110 + 70 * i, i + 1) for i in range(4)])
    row[:, 0] = 98                                            # where the field begins behind the gate
    return row, t, m, ridge, marks


def in_slit(row, t, m, ridge, marks, *, turned=False):
    if turned:
        return faint._in_slit(row, 1, True, t.T, m.T, ridge.T, marks.T, 5)
    return faint._in_slit(row, 0, True, t, m, ridge, marks, 5)


@pytest.mark.parametrize("turned", [False, True])
def test_two_wires_and_a_line_at_either_end_close_a_strip(turned):
    (corner, mask, box), = in_slit(*slit(), turned=turned)
    x0, y0, x1, y1 = box if not turned else (box[1], box[0], box[3], box[2])
    assert 60 <= x0 <= 68 and 322 <= x1 <= 332 and 96 <= y0 <= 100 and y1 == 116
    assert corner == box[:2] and mask.shape == (box[3] - box[1], box[2] - box[0])


@pytest.mark.parametrize("how", [dict(old=(12, 0)), dict(clean=(0, 12)), dict(clean=(5, 12)), dict(second=60), dict(second=6)])
def test_a_slit_that_is_open_too_wide_or_too_narrow_is_no_strip(how):
    assert in_slit(*slit(**how)) == []


# --- two regions that hold each other

SWAP = np.array([1, 0])


def held(gain=8.0, *, tie=20.0):
    """Regions 0 and 1 are both read as 0 and would both rather be 1, but a difference between them costs ``tie``; 2 and 3 are sure."""
    U = np.array([[gain / 2, 0.0], [gain / 2, 0.0], [0.0, 50.0], [50.0, 0.0]])
    same = np.array([[0.0, tie], [tie, 0.0]])
    return np.array([0, 0, 0, 1]), U, np.array([0, 2]), np.array([1, 3]), np.stack([same, np.zeros((2, 2))])


def test_two_regions_that_hold_each_other_change_together():
    x, U, ea, eb, T = held()
    assert descend(x, U, ea, eb, T).tolist() == x.tolist()    # not one at a time
    assert pairs(x, SWAP, U, ea, eb, T).tolist() == [1, 1, 0, 1]
    assert x.tolist() == [0, 0, 0, 1]                         # the input stays


def test_a_pair_that_gains_little_stays():
    x, U, ea, eb, T = held(4.0)
    assert pairs(x, SWAP, U, ea, eb, T).tolist() == x.tolist()


def test_several_edges_between_the_same_two_regions_count_together():
    x, U, ea, eb, T = held()
    against = np.array([[0.0, 0.0], [0.0, 2.0]])              # two more edges, the second written the other way round
    ea, eb, T = np.r_[ea, 0, 1], np.r_[eb, 1, 0], np.concatenate([T, [against, against]])
    assert pairs(x, SWAP, U, ea, eb, T).tolist() == x.tolist()          # 8 - 2 * 2 = 4 is not enough
    assert pairs(x, SWAP, U, ea, eb, T, least=3.0).tolist() == [1, 1, 0, 1]


def test_no_neighbours_no_pairs():
    none = np.zeros(0, int)
    assert pairs(np.array([0, 1]), SWAP, np.zeros((2, 2)), none, none, np.zeros((0, 2, 2))).tolist() == [0, 1]


# --- a wire that ends right at the far edge of a strip

def flush(*, beyond=0, inner=0, edge=12, plate=False, turned=False):
    """A wire 12 px wide comes from below, crosses a strip at y = 40..62 and ends ``beyond`` px short of its upper edge."""
    m = np.zeros((140, 120), np.uint8)
    m[40 + beyond:, 54:66] = 1
    if plate:
        m[8:40, 54:100] = 1
    t = draw(m.shape, (10, 40, 51, 62), (69, 40, 110, 62), (10, 68, 51, 140), (69, 68, 110, 140))
    marks = np.zeros(m.shape, np.float32)
    marks[63:66] = edge
    if inner:
        marks[51:54, 54:66] = inner
    return flush_ends(m.T, t.T, marks.T) if turned else flush_ends(m, t, marks)


def test_a_wire_that_ends_flush_with_a_strip_shows_no_contact():
    assert flush() == [(60, 40)] and flush(turned=True) == [(40, 60)]


@pytest.mark.parametrize("how", [dict(beyond=6), dict(inner=14), dict(edge=30), dict(plate=True)])
def test_more_strip_beyond_the_end_or_a_rim_speak_for_a_contact(how):
    assert flush(**how) == []


# --- a weak transistor folded up below a plate

def plate(*, third=None, field=PF, side=140, joined=False, turned=False):
    """A plate 140 px wide with a strip that ends at its upper left and one at its lower right."""
    x1, y1 = 60 + side, 60 + side
    m = np.zeros((y1 + 80, x1 + 80), np.uint8)
    m[60:y1, 60:x1] = 1
    boxes = [(10, 68, 57, 86), (x1 + 3, y1 - 26, x1 + 50, y1 - 8), (10, 92, 57, y1), (x1 + 3, 60, x1 + 50, y1 - 32)]
    lab = [NF, ND, ND, field, field]
    if third is not None:
        boxes.append((90, 20, 110, 57))
        lab.append(third)
    t = draw(m.shape, *boxes)
    sites = [site("cross", 1, 2, (0, 0, 9, 9), metal=5)] if joined else []
    if turned:
        t, m = t.T, m.T
    return folded_loads(t, np.array(lab), m, m.astype(np.int32), sites)


@pytest.mark.parametrize("turned", [False, True])
def test_two_strips_that_end_at_a_plate_are_a_long_transistor(turned):
    (m, a, b, box, axis, length, note), = plate(turned=turned)
    assert m == 1 and {a, b} == {1, 2} and axis == (0 if turned else 1)
    assert length == pytest.approx(140 * 140 / (2 * 26), rel=0.1) and "folded" in note
    assert box[2 + (axis == 0) * 1] - box[(axis == 0) * 1] == pytest.approx(140, abs=3)


@pytest.mark.parametrize("how", [dict(third=ND), dict(third=PD), dict(field=NF), dict(side=300), dict(side=50), dict(joined=True)])
def test_other_plates_are_no_transistor(how):
    """A third strip or one of another kind, another body, a pad, a mere wide wire, or one strip that passes below."""
    assert plate(**how) == []
