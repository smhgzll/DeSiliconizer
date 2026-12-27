"""Rules that a clean photo of the metal makes possible, each on a small drawn example."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from desiliconizer.extract.alike import look_alikes
from desiliconizer.extract.bridged import below_supply, bridges
from desiliconizer.extract.connect import Link, UnionFind, _ask_equals, _outvoted, _rejoin, _rings_on, _side_by_side, _taps, bare_round
from desiliconizer.extract.cracked import crumbs_at, one_piece
from desiliconizer.extract import faint
from desiliconizer.extract.loose import loose_ends
from desiliconizer.extract.metalgate import Site, _bends, _one_channel, _one_reading, covered, in_line
from desiliconizer.extract.plates import plate_gates
from desiliconizer.extract.slanted import slanted
from desiliconizer.extract.staggered import staggered_gates
from desiliconizer.ir import Evidence
from desiliconizer.segmentation.contacts import filled_crossings
from desiliconizer.segmentation.fusion import descend
from desiliconizer.segmentation.metalgate import ND, NF, PD, PF, askable, open_way
from desiliconizer.segmentation.repair import cracks
from desiliconizer.segmentation.slits import between_edges, n_or_p
from desiliconizer.segmentation.tiles import Runs, find_runs

ONE = lambda *v: np.array(v)                                  # noqa: E731


def draw(shape, *boxes):
    """Region numbers 1, 2, ... of the given boxes (x0, y0, x1, y1)."""
    t = np.zeros(shape, np.int32)
    for i, (x0, y0, x1, y1) in enumerate(boxes, 1):
        t[y0:y1, x0:x1] = i
    return t


def stats_of(t):
    out = [[0] * 5]
    for k in range(1, t.max() + 1):
        y, x = np.nonzero(t == k)
        out.append([x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1, len(x)] if len(x) else [0] * 5)
    return np.array(out)


def site(kind, a, b, box, axis=0, metal=1, conf=0.9):
    return Site(kind, metal, a, b, box, axis, (0, 0), (False, False), conf)


# --- metal

@pytest.mark.parametrize("gap,found", [(4, 1), (15, 0)])
def test_pieces_of_metal_closer_than_any_are_drawn_are_one(gap, found):
    m = np.zeros((80, 200), np.uint8)
    m[30:45, 10:90] = m[30:45, 90 + gap:180] = 1
    got = cracks(m)
    assert len(got) == found
    if found:
        x0, y0, x1, y1 = got[0].box
        assert x0 >= 88 and x1 <= 92 + gap and y0 >= 28 and y1 <= 47


def test_places_with_equal_metal_are_found_and_others_are_not():
    rng = np.random.default_rng(5)
    cell = cv2.resize(rng.integers(0, 2, (9, 9)).astype(np.uint8), (180, 180), interpolation=cv2.INTER_NEAREST)
    m = np.zeros((500, 1100), np.uint8)
    m[100:280, 100:280] = m[200:380, 420:600] = cell
    m[100:280, 800:980] = cell[::-1]
    got = look_alikes(m, [(190, 190)])[0]
    assert len(got) == 1 and np.abs(got[0, :2] - (510, 290)).max() <= 3


# --- ways and lines between regions

def two_strips(gap, line=0.0, speck=0.0, dirt=0.0):
    """Two regions of one class one above the other; an outline or a speck lies between them."""
    y1 = 60 + gap
    t = draw((160, 120), (20, 20, 80, 60), (20, y1, 80, y1 + 40))
    marks, ridge = np.zeros(t.shape, np.float32), np.zeros(t.shape, np.float32)
    mid = 60 + gap // 2
    marks[mid - 1:mid + 1], ridge[mid - 1:mid + 1] = line, 3 * line
    marks[mid - 1:mid + 1, 20:50] = np.maximum(marks[mid - 1:mid + 1, 20:50], speck)
    ridge[mid - 1:mid + 1, 40:70] = np.maximum(ridge[mid - 1:mid + 1, 40:70], dirt)
    r = Runs(ONE(1), ONE(2), ONE(20), ONE(79), ONE(59), ONE(y1), ONE(0), ONE(0))
    return bool((askable(r) & open_way(r, askable(r), t, np.zeros(t.shape, np.uint8), ridge, marks))[0])


@pytest.mark.parametrize("gap", [6, 30])
def test_a_line_leaves_no_way_through_but_a_speck_does(gap):
    assert two_strips(gap) and two_strips(gap, speck=30, dirt=40)
    assert not two_strips(gap, line=6)


def test_no_way_is_asked_for_across_metal_or_over_a_long_gap():
    r = Runs(ONE(1, 1), ONE(2, 2), ONE(20, 20), ONE(79, 79), ONE(59, 59), ONE(75, 130), ONE(8, 0), ONE(0, 0))
    assert not askable(r).any()


@pytest.mark.parametrize("line,joined", [(0, True), (20, False)])
def test_a_strip_cut_on_the_first_photo_only_is_one_piece(line, joined):
    t = draw((120, 200), (20, 40, 90, 70), (98, 40, 180, 70))
    marks = np.zeros(t.shape, np.float32)
    marks[36:74, 92:96] = line
    assert bool(one_piece(t, np.array([NF, PD, PD]), np.zeros(t.shape, np.uint8), marks)) == joined
    assert not one_piece(t, np.array([NF, PD, ND]), np.zeros(t.shape, np.uint8), marks)


def test_a_crumb_beside_a_strap_belongs_to_the_strip_below_it():
    t = draw((100, 120), (40, 34, 50, 42), (20, 70, 110, 95))
    lab = np.array([NF, PD, PD])
    assert crumbs_at((30, 46, 26, 14), t, lab, PD, stats_of(t)) == [1]
    assert crumbs_at((30, 46, 26, 14), t, lab, ND, stats_of(t)) == []


# --- labels

def test_a_lone_region_follows_what_its_neighbours_say():
    U = np.zeros((4, 2))
    U[1:, 1] = 5.0                                            # three regions are sure of label 0
    U[0] = 1.0, 0.0                                           # the first leans to 1
    differ = np.array([[0.0, 1.0], [1.0, 0.0]])
    x = descend(np.array([1, 0, 0, 0]), U, np.array([0, 0, 3]), np.array([1, 2, 0]), np.stack([differ] * 3))
    assert x.tolist() == [0, 0, 0, 0]


def test_regions_between_the_same_two_wires_are_compared_with_each_other():
    m = np.zeros((1000, 80), np.uint8)
    m[:, 10:20] = m[:, 44:54] = 1
    t = draw(m.shape, *[(24, 10 + 90 * i, 40, 80 + 90 * i) for i in range(11)])
    groups = between_edges(m, t, stats_of(t))
    assert len(groups) == 1 and len(groups[0][0]) == 11
    label = np.array([0] + [NF] * 5 + [PF] * 6)               # the last one is n-type in truth
    shade = np.where(np.arange(12) <= 5, 100.0, 120.0) + np.arange(12) % 3
    shade[11] = 101
    got = n_or_p(groups, shade[:, None], label)
    assert got[11] > 0 and all(got[k] > 0 for k in range(1, 6)) and all(got[k] < 0 for k in range(6, 11))


# --- gates

def test_a_crossing_beside_a_gate_of_the_same_metal_belongs_to_the_gate():
    g, c = site("gate", 1, 2, (20, 50, 60, 76)), site("cross", 1, 2, (64, 50, 76, 64))
    lab = np.array([NF, PD, PD])
    none = Runs(*(np.zeros(0, int) for _ in range(8)))
    out = _one_reading([g, c], none, lab)
    assert [s.kind for s in out] == ["gate"] and out[0].box == (20, 50, 76, 76)
    far = site("cross", 1, 2, (90, 50, 102, 64))
    assert len(_one_reading([site("gate", 1, 2, (20, 50, 60, 76)), far], none, lab)) == 2


def test_a_channel_hidden_in_the_middle_by_a_wire_is_one():
    a, b = site("gate", 1, 2, (20, 50, 40, 76)), site("gate", 1, 3, (56, 50, 80, 76))
    wire = site("cross", 2, 3, (42, 80, 54, 110), axis=1)
    assert [s.box for s in _one_channel([a, b, wire]) if s.kind == "gate"] == [(20, 50, 80, 76)]
    assert len(_one_channel([site("gate", 1, 2, (20, 50, 40, 76)), site("gate", 1, 3, (56, 50, 80, 76))])) == 2


def test_metal_over_a_part_of_the_strip_only_does_not_cover_it():
    m = np.zeros((60, 100), np.uint8)
    m[20:46, 10:50] = 1
    assert covered(m, (10, 20, 50, 46), 0) == 1 and covered(m, (10, 20, 90, 46), 0) == 0.5


@pytest.mark.parametrize("shift,same", [(2, True), (20, False)])
def test_two_ends_below_a_wire_are_one_strip_if_their_sides_are_in_line(shift, same):
    t = draw((120, 140), (30, 10, 70, 50), (30 + shift, 66, 70 + shift, 110))
    assert in_line(t, site("cross", 1, 2, (30, 50, 70, 66)), 13) == same


def test_two_strips_that_end_below_one_plate_are_a_transistor():
    m = np.zeros((260, 260), np.uint8)
    m[80:220, 40:220] = 1
    t = draw(m.shape, (70, 20, 100, 76), (130, 20, 160, 76))
    lab, ml = np.array([NF, PD, PD]), m.astype(np.int32)
    got = plate_gates(t, lab, m, ml, [])
    assert len(got) == 1 and {got[0][1], got[0][2]} == {1, 2} and "rule" in got[0][5]
    assert not plate_gates(t, lab, m, ml, [site("cross", 1, 1, (70, 76, 100, 90))])            # the plate has a meaning already
    assert not plate_gates(t, np.array([NF, PD, ND]), m, ml, [])


def test_a_gate_whose_wire_covers_one_strip_after_the_other():
    """The wire comes in low over the left strip and leaves high over the right one."""
    m = np.zeros((160, 200), np.uint8)
    m[60:100, 70:120] = 1                                     # the tab
    m[86:100, 10:70] = 1
    m[60:74, 120:190] = 1
    t = draw(m.shape, (36, 20, 66, 82), (36, 104, 66, 150), (124, 20, 154, 56), (124, 78, 154, 150))
    lab, ml = np.array([NF, PD, PD, PD, PD]), m.astype(np.int32)
    wires = [site("cross", 1, 2, (36, 82, 66, 104)), site("cross", 3, 4, (124, 56, 154, 78))]
    got = staggered_gates(t, lab, m, ml, wires)
    assert len(got) == 1 and got[0][4] == 1
    strip = {1: "left", 2: "left", 3: "right", 4: "right"}
    assert {strip[got[0][1]], strip[got[0][2]]} == {"left", "right"}
    assert not staggered_gates(t, np.array([NF, PD, PD, ND, ND]), m, ml, wires)


# --- strips and contacts

def row_of_strips(shift, n=5, pitch=60):
    """Strips above and below a thin wire; between two plain ones the others go on ``shift`` px to the side."""
    boxes, lab = [], [NF]
    for i in range(n):
        d = shift if 0 < i < n - 1 else 0
        boxes += [(40 + pitch * i, 20, 66 + pitch * i, 96), (40 + pitch * i + d, 112, 66 + pitch * i + d, 190)]
        lab += [PD, PD]
    t = draw((210, 80 + pitch * n), *boxes)
    m = np.zeros(t.shape, np.uint8)
    m[98:110] = 1
    r = find_runs(t, m, max_gap=40)
    sites = [site("cross", int(r.a[i]), int(r.b[i]), (int(r.p0[i]), 97, int(r.p1[i]) + 1, 111)) for i in range(len(r)) if r.axis[i] == 0 and r.metal[i] > 5]
    # as if plain crossings had been met a few times
    return t, np.array(lab), m, sites + [s for s in sites if s.box[0] == 40] * 3


def test_strips_that_shift_below_a_wire_keep_their_order():
    t, lab, m, sites = row_of_strips(20)
    got, _ = slanted(t, lab, m, sites)
    assert {(a, b) for _, a, b, *_ in got} == {(3, 4), (5, 6), (7, 8)}
    lab = lab.copy()
    lab[4] = ND
    assert not slanted(t, lab, m, sites)[0]                   # one pair of different kinds: the count does not fit


def test_a_contact_as_long_as_the_strip_is_wide_shows_by_its_strong_rim():
    m, marks, rows = np.zeros((400, 120), np.uint8), np.zeros((400, 120), np.float32), []
    marks[:, 39:42] = marks[:, 79:82] = 14                    # the outline of the strip, seen through the metal
    for i in range(6):
        y = 30 + 60 * i
        m[y:y + 16] = 1
        rows.append(((40, y, 80, y + 16), 0, 1))
    marks[150:166, 39:42] = marks[150:166, 79:82] = 60
    assert set(filled_crossings(marks, m, rows)) == {2}
    assert filled_crossings(marks, m, rows[:4]) == {2: 0.0}   # few others to compare with, but darker than any crossing
    assert not filled_crossings(marks * 0.4, m, rows[:4])     # that is not so dark


def test_a_crossing_cut_by_a_speck_is_one_place():
    lab, uf = np.array([NF, PD, PD, PD]), UnionFind()
    uf.union(("d", 1), ("d", 1))
    a, b = site("cross", 1, 2, (20, 50, 40, 64)), site("cross", 1, 3, (46, 50, 70, 64))
    cross, inside = _rejoin([a, b], uf, lab)
    assert [s.box for s in cross] == [(20, 50, 70, 64)] and len(inside) == 1
    assert len(_rejoin([site("cross", 1, 2, (20, 50, 40, 64)), site("cross", 1, 3, (90, 50, 110, 64))], uf, lab)[0]) == 2


def test_the_width_of_a_channel_in_pieces_is_that_of_the_whole():
    piece = lambda x0, x1, axis=0: (0, 0, 0, 0, 0, 0, (x0, 50, x1, 76), SimpleNamespace(axis=axis), 0)        # noqa: E731
    assert _side_by_side([piece(20, 40), piece(43, 60)]) == 40
    assert _side_by_side([piece(20, 40), piece(60, 80)]) == 0 and _side_by_side([piece(20, 40), piece(43, 60, 1)]) == 0


def outvote(n_true):
    """Two strips on both sides of a gate; the metal holds a contact to the wrong one."""
    ev = lambda c: Evidence("image", c, "contact")            # noqa: E731
    base, uf = {}, UnionFind()
    kept = [Link(("m", 9), ("d", 1), 0.95, (50, 50), ev(0.95))]
    uf.union(("m", 9), ("d", 1))
    refused = [Link(("m", 9), ("d", 2), 0.9, (50, 200 + 100 * i), ev(0.9)) for i in range(n_true)]
    gate = SimpleNamespace(a=1, b=2, metal=4)
    return _outvoted(refused, kept, [gate], uf, base, lambda q: (*q.site, *q.site)), kept


def test_several_contacts_of_the_other_side_say_more_than_one():
    got, kept = outvote(3)
    assert len(got) == 1 and got[0][0] == kept and "3 contacts" in got[0][1]
    assert not outvote(1)[0]


def catch_cuts(monkeypatch, module):
    """What a rule would cut out of the regions: [(class, pieces)]."""
    calls = []

    def cut(seg, metal, found, **_):
        calls.extend(found)
        return seg, [(q[1][0][2], [0], "") for q in found]
    monkeypatch.setattr(module, "_cut", cut)
    return calls


@pytest.mark.parametrize("gating,fed,tied", [(False, False, True), (True, False, False), (False, True, False)])
def test_a_contact_open_to_the_body_ties_its_metal_to_a_supply(gating, fed, tied):
    """Not if the metal drives a gate, nor, where no diffusion lies beside it, if it feeds a strip."""
    uf, links = UnionFind(), [Link(("m", 5), ("d", 8), 0.95, (10, 10), Evidence("image", 0.95, "contact"))] if fed else []
    gates = [SimpleNamespace(metal=5 if gating else 6, plain=False)]
    vdd, gnd = ("s", 1), ("s", 0)
    out = _taps([(5, (50, 50), [], True, False)], links, gates, uf, (vdd, gnd))
    assert [q.a for q in out] == ([gnd] if tied else [])
    assert len(_taps([(5, (50, 50), [7], False, False)], links, [gates[0]] if gating else [], uf, (vdd, gnd))) == (0 if gating else 2)


@pytest.mark.parametrize("bare,second,fed,tied", [(True, None, False, True), (False, None, False, False), (True, True, False, True),
                                                  (True, False, False, False), (True, None, True, False)])
def test_a_gate_wire_that_ends_on_the_bare_body_is_tied_to_it(bare, second, fed, tied):
    """``second``: another contact of the wire, in the body of the same kind (True) or of the other (False)."""
    uf, links = UnionFind(), [Link(("m", 5), ("d", 8), 0.95, (10, 10), Evidence("image", 0.95, "contact"))] if fed else []
    found = [(5, (50, 50), [], False, bare)] + ([(5, (90, 50), [], not second, True)] if second is not None else [])
    out = _taps(found, links, [SimpleNamespace(metal=5, plain=False)], uf, (("s", 1), ("s", 0)))
    assert {q.a for q in out} == ({("s", 1)} if tied else set())


def test_a_faint_outline_round_a_contact_is_seen():
    """A strip whose outline is faint must not pass for the bare body; the edge of the wire itself does not count."""
    m = np.zeros((120, 120), np.uint8)
    m[:66, 53:67] = 1
    edge = 40 * cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    assert bare_round(edge, m)(60, 58)
    strip = edge.copy()
    cv2.rectangle(strip, (38, 36), (82, 80), 9, 3)
    assert not bare_round(strip, m)(60, 58)


def equal_crossings(n_with):
    """Six equal cells with a crossing each; the first is asked for, ``n_with`` of the others show a contact."""
    m, _, _, at = cells()
    box = lambda p: (p[0] - 10, p[1] - 8, p[0] + 10, p[1] + 8)                                  # noqa: E731
    cross = [site("cross", i, i, box(p), metal=20 + i) for i, p in enumerate(at, 1)]
    links = [Link(("m", 20 + s.a), ("d", s.a), 0.95, s, Evidence("image", 0.95, "contact seen in the metal photo")) for s in cross[1:1 + n_with]]
    got = []
    left = _ask_equals(m, links, cross, [cross[0]], np.array([NF] + [PD] * 6), lambda s, ev: got.append((s, ev)), [])
    return got, left


def test_equal_places_tell_whether_a_crossing_has_a_contact():
    got, left = equal_crossings(5)
    assert len(got) == 1 and got[0][1].source == "rule" and not left
    got, left = equal_crossings(2)
    assert not got and len(left) == 1


@pytest.mark.parametrize("below,found", [("gate", True), ("wire", False)])
def test_strips_that_end_side_by_side_below_a_gate_have_a_common_source(below, found, monkeypatch):
    """Behind the bar lies a strip whose outline is too faint, so that it is one region with the field."""
    thick = 26 if below == "gate" else 12
    m = np.zeros((330, 520), np.uint8)
    m[100:100 + thick, 40:480] = 1
    boxes = [(60 + 70 * i, 20, 90 + 70 * i, 97) for i in range(6)]
    t = draw(m.shape, *boxes, (0, 103 + thick, 520, 330))     # the last one: field, the strip in it not told apart
    marks, y0, y1 = np.zeros(m.shape, np.float32), 100 + thick, 150 + thick
    marks[y1:y1 + 3, 40:483] = marks[y0:y1, 38:41] = marks[y0:y1, 480:483] = 9                 # faint
    lab = np.array([NF] + [ND] * 6 + [PF])
    seg = SimpleNamespace(tiles=t, label=lab, stats=stats_of(t), runs=find_runs(t, m, max_gap=70))
    calls = catch_cuts(monkeypatch, faint)
    faint.common_strips(seg, m, m.astype(np.int32), set(), np.zeros(m.shape, np.float32), marks)
    assert len(calls) == int(found)
    if found:
        (c, [(_, mask, (x0, y, x1, y2))]), = calls
        assert c == ND and x0 < 60 and x1 > 440 and abs(y2 - y1) <= 6 and y - y0 <= 4
        assert not faint.common_strips(seg, m, m.astype(np.int32), {1}, np.zeros(m.shape, np.float32), marks)[1]     # below a supply line


@pytest.mark.parametrize("belongs,has_drain,found", [(True, True, True), (True, False, False), (False, True, False)])
def test_the_source_behind_the_gate_of_a_missing_half_is_found(belongs, has_drain, found, monkeypatch):
    """A net with a PMOS only: its n strip ends below the same gate, and faint lines behind it lead to a known strip."""
    m = np.zeros((260, 200), np.uint8)
    m[100:126, 20:180] = 1
    t = draw(m.shape, (70, 40, 120, 97), (0, 129, 200, 259), (125, 150, 190, 180))
    t[150:180, 60:122] = 2
    marks = np.zeros(m.shape, np.float32)
    marks[129:182, 68:71] = marks[129:182, 119:122] = marks[180:183, 68:122] = 9
    lab = np.array([NF, ND if has_drain else NF, PF, ND])
    seg = SimpleNamespace(tiles=t, label=lab, stats=stats_of(t), runs=find_runs(t, m, max_gap=70))
    calls = catch_cuts(monkeypatch, faint)
    faint.other_half(seg, m, m.astype(np.int32), np.zeros(m.shape, np.float32), marks, [(ND, {1} if belongs else {9}, {1})])
    assert len(calls) == int(found)
    if found:
        (c, [(_, _, (x0, y0, x1, y1))]), = calls
        assert c == ND and 66 <= x0 <= 74 and 116 <= x1 <= 124 and y1 <= 184
        assert not faint.other_half(seg, m, m.astype(np.int32), np.zeros(m.shape, np.float32), marks, [(ND, {1}, {2})])[1]      # another gate


def test_a_ring_on_the_wire_beside_is_no_contact_of_this_one():
    ml = np.zeros((128, 128), np.int32)
    ml[20:100, 40:60], ml[20:100, 64:84] = 1, 2
    grid = {(0, 0): [(61, 50, "free"), (50, 50, "own")], (1, 0): [(65, 50, "other")]}
    got = _rings_on(site("cross", 1, 1, (40, 40, 60, 60), metal=1), grid, ml)
    assert sorted(q[2] for q in got) == ["free", "own"]


def strip_below_supply(edges=True, supplies=(1,), shift=0, same=True):
    """A strip runs on below a supply line and a second wire; in the slit between them dirt hides it."""
    m = np.zeros((160, 300), np.uint8)
    m[:, 100:134], m[:, 152:176] = 1, 1
    ml = m.astype(np.int32)
    ml[:, 152:176] *= 2
    t = draw(m.shape, (20, 60, 98, 96), (136, 40, 150, 120), (178, 60 + shift, 280, 96 + shift))
    marks = np.zeros(m.shape, np.float32)
    marks[59:62, 20:98] = marks[95:98, 20:98] = marks[59:62, 178:280] = marks[95:98, 178:280] = 20
    if edges:
        for a, b in ((100, 134), (152, 176)):
            marks[59:62, a:b] = marks[95:98, a:b] = 20
    lab = np.array([NF, PD, NF, PD if same else ND])
    return [q[:2] for q in below_supply(t, lab, stats_of(t), m, ml, marks, set(supplies))]


def test_a_strip_goes_on_below_a_supply_line_if_the_metal_shows_its_edges():
    assert strip_below_supply() == [(1, 3)]
    assert not strip_below_supply(edges=False)                # both end there
    assert not strip_below_supply(supplies=(7,))              # an ordinary wire may be a gate
    assert not strip_below_supply(shift=14) and not strip_below_supply(same=False)


def loose_drain(ring=20, second=0, linked=(), foreign=False):
    """A wire ends at the corner of a drain (2) and does not cross it; a second wire passes on the other side."""
    m = np.zeros((200, 240), np.uint8)
    m[100:130, 60:140] = 1                                    # the gate, source (1) below and drain (2) above it
    m[20:60, 76:92] = 1                                       # wire that ends at the drain
    m[:96, 150:166] = 1                                       # wire beside it
    t = draw(m.shape, (60, 134, 140, 180), (60, 44, 146, 96), (96, 20, 146, 40))
    t[m > 0] = 0
    rim = np.zeros((100, 120), np.uint8)
    rim[26, 42], rim[34, 79] = ring, second
    lab = np.array([NF, PD, PD, PD if foreign else NF])
    ml = cv2.connectedComponents(m, connectivity=4)[1]
    gate = site("gate", 1, 2, (60, 100, 140, 130), metal=int(ml[110, 100]))
    got = loose_ends(rim, m, ml, t, lab, stats_of(t), [gate], int, {1, *linked})
    return [(("end", "beside")[int(k == ml[50, 158])], r, xy, z) for k, r, xy, z in got]


def test_a_drain_without_a_contact_gets_the_one_whose_ring_shows():
    assert loose_drain() == [("end", 2, (84, 52), 20)]
    assert not loose_drain(ring=7)                            # too weak
    assert not loose_drain(linked=[2])                        # it has a contact
    assert not loose_drain(second=18)                         # which of the two?
    assert loose_drain(ring=0, second=18)[0][0] == "beside"
    assert not loose_drain(foreign=True)                      # another strip lies there too


# --- places with equal metal

def cells(n=6, size=200, seed=3):
    """A row of equal cells: a strip runs through a pattern of metal. Returns metal, region numbers, labels and places."""
    rng = np.random.default_rng(seed)
    m, boxes, lab, at = np.zeros((size + 80, n * size + 80), np.uint8), [], [NF], []
    pattern = cv2.resize(rng.integers(0, 2, (8, 8)).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    pattern[80:125] = 0
    for i in range(n):
        x = 40 + size * i
        m[40:40 + size, x:x + size] = pattern
        boxes.append((x + 10, 40 + 88, x + size - 10, 40 + 116))
        lab.append(PD)
        at.append((x + size // 2, 40 + 102))
    return m, boxes, lab, at


def cut_strip(alike=True):
    m, boxes, lab, at = cells()
    x0, y0, x1, y1 = boxes[2]
    x = at[2][0]
    boxes[2] = (x0, y0, x - 4, y1)
    boxes.append((x + 4, y0, x1, y1))
    lab.append(PD)
    if not alike:                                             # there is a gap at all the other places too
        for i in (0, 1, 3, 4, 5):
            x0, y0, x1, y1 = boxes[i]
            boxes[i] = (x0, y0, at[i][0] - 4, y1)
            boxes.append((at[i][0] + 4, y0, x1, y1))
            lab.append(PD)
    t = draw(m.shape, *boxes)
    strip = lambda k: int(k)                                  # noqa: E731
    return {(q.a, q.b) for q in bridges(t, np.array(lab), stats_of(t), m, np.full(m.shape, 4, np.float32), strip)}


def test_a_strip_parted_at_one_of_many_equal_places_is_joined():
    assert cut_strip() == {(3, 7)}
    assert not cut_strip(alike=False)


@pytest.mark.parametrize("narrow,wire", [(True, True), (False, False)])
def test_a_wire_that_turns_below_a_strip_is_no_gate(narrow, wire):
    """The metal is 26 px long over one half of the strip; over the other as narrow as a wire, or just as long."""
    t = draw((140, 120), (30, 20, 80, 50), (30, 80, 80, 120))
    m = np.zeros(t.shape, np.uint8)
    m[52:78, 20:100] = 1
    if narrow:
        m[64:78, 55:100] = 0
        t[66:80, 58:80] = 2                                   # the strip itself comes up to the narrow part
    assert _bends(t, m, (30, 50, 80, 80), 0, 1, 2) == wire
