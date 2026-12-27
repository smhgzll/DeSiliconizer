"""What dirt and faint outlines did to strips, and how each is put right: small drawn examples."""
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from desiliconizer.extract.between import complete_slits
from desiliconizer.extract.bridged import bridges, ends_before_wire, mend
from desiliconizer.extract.consensus import as_in_copies, fill_in
from desiliconizer.extract.connect import Link
from desiliconizer.extract.loose import elbow_ends, marked_ends, with_own_contact
from desiliconizer.extract.metalgate import Site, _behind, _bends, _sliver, beside_only, side_by_side, two_islands, widen
from desiliconizer.segmentation.boxes import enclosed
from desiliconizer.segmentation.contacts import arcs_at, tip_contacts
from desiliconizer.extract.reconsider import Live, clear_pairs, readings
from desiliconizer.ir.model import Evidence
from desiliconizer.segmentation.halves import part_halves
from desiliconizer.segmentation.metalgate import ND, NF, NK, PD, PF, Problem, Segmentation, by_outlines, clear_line, unparted
from desiliconizer.segmentation.patch import paste
from desiliconizer.segmentation.supply import strip_edges
from desiliconizer.segmentation.tiles import find_runs


def drawn(shape, regions, metal=()):
    """(segmentation, metal) from boxes: ``regions`` are (class, x0, y0, x1, y1), numbered from 1."""
    T, M = np.zeros(shape, np.int32), np.zeros(shape, np.uint8)
    for x0, y0, x1, y1 in metal:
        M[y0:y1, x0:x1] = 1
    post, stats = [np.full(4, 0.25)], [(0, 0, 0, 0, 0)]
    for i, (c, x0, y0, x1, y1) in enumerate(regions, 1):
        T[y0:y1, x0:x1] = i
        post.append(np.where(np.arange(4) == c, 0.97, 0.01))
        stats.append((x0, y0, x1 - x0, y1 - y0, (x1 - x0) * (y1 - y0)))
    n = len(stats)
    none = np.zeros((0, 5), int)
    return Segmentation(T, np.array(stats, np.int32), find_runs(T, M), np.array(post), np.zeros((4, NK, 3)), np.ones((4, NK, 3)),
                        none, np.zeros(n, bool), none), M


def blank(shape, **lines):
    a = np.zeros(shape, np.float32)
    for (x0, y0, x1, y1), v in lines.get("at", ()):
        a[y0:y1, x0:x1] = v
    return a


def box_site(box, a=1, b=2, axis=0, metal=1, kind="gate"):
    return Site(kind, metal, a, b, box, axis, (0, 0), (False, False), 0.9)


# --- mend: a strip in pieces

BROKEN = [(ND, 20, 40, 70, 60), (ND, 76, 40, 140, 60)]


@pytest.mark.parametrize("clean,old,whole", [(0, 0, True), (0, 15, True), (12, 0, False), (0, 40, False)],
                         ids=["no line", "a speck in the old photo", "line in the clean photo", "line in the old photo"])
def test_a_strip_is_whole_unless_a_line_crosses_it(clean, old, whole):
    seg, metal = drawn((100, 160), BROKEN)
    line = (72, 30, 74, 70)
    new, out = mend(seg, metal, blank(metal.shape, at=[(line, clean)]), blank(metal.shape, at=[(line, old)]))
    assert bool(out) == whole and (new.tiles[50, 30] == new.tiles[50, 100]) == whole
    if whole:
        assert new.tiles[50, 73] == new.tiles[50, 30] and new.label[new.tiles[50, 30]] == ND
        assert new.stats[new.tiles[50, 30]].tolist() == [20, 40, 120, 20, 2400]


def test_a_small_piece_finds_the_side_of_a_large_region():
    seg, metal = drawn((120, 160), [(PD, 20, 10, 60, 110), (PD, 20, 96, 100, 110), (PD, 65, 40, 90, 52)])
    seg.tiles[seg.tiles == 2] = 1                             # L shaped: its box reaches further right than its side does here
    seg.stats[1] = (20, 10, 80, 100, int((seg.tiles == 1).sum()))
    new, out = mend(seg, metal, blank(metal.shape), blank(metal.shape))
    assert len(out) == 1 and new.tiles[45, 80] == new.tiles[45, 30]


@pytest.mark.parametrize("gap,old,whole", [(5, 0, True), (5, 10, False), (10, 0, False)], ids=["tight", "the old photo shows something", "room for a line"])
def test_marks_in_a_tight_gap_do_not_matter_if_the_old_photo_is_plain(gap, old, whole):
    seg, metal = drawn((100, 160), [(ND, 20, 40, 70, 60), (ND, 70 + gap, 40, 140, 60)])
    line = (70, 30, 70 + gap, 70)
    assert bool(mend(seg, metal, blank(metal.shape, at=[(line, 6)]), blank(metal.shape, at=[(line, old)]))[1]) == whole


def test_other_classes_and_metal_are_not_bridged():
    seg, metal = drawn((100, 160), [(ND, 20, 40, 70, 60), (PD, 76, 40, 140, 60)])
    assert not mend(seg, metal, blank(metal.shape), blank(metal.shape))[1]
    seg, metal = drawn((100, 160), BROKEN, metal=[(71, 0, 75, 100)])
    assert not mend(seg, metal, blank(metal.shape), blank(metal.shape))[1]


def test_the_lane_rule_needs_no_other_place():
    seg, metal = drawn((100, 160), BROKEN)
    ask = lambda old: bridges(seg.tiles, seg.label, seg.stats, metal, blank(metal.shape), lambda t: t, ridge=blank(metal.shape, at=[((72, 30, 74, 70), old)]))   # noqa: E731
    assert [(q.places, q.metal) for q in ask(0)] == [(0, 0)] and not ask(40)


# --- paste

def test_pasting_clears_the_crumbs_of_field_around_the_place():
    seg, metal = drawn((100, 160), [(PF, 60, 38, 66, 41), (PF, 100, 10, 150, 90)])
    on = np.ones((16, 40), bool)
    where = (ND, ((50, 43), on, (50, 43, 90, 59)), [], "why")
    kept, _ = paste(seg, metal, [where])
    new, out = paste(seg, metal, [where], rim=True)
    t = int(new.tiles[50, 60])
    assert (kept.tiles == 1).any() and not (new.tiles == 1).any()
    assert (new.tiles == 2).sum() == (seg.tiles == 2).sum()  # the real field a little further on stays
    assert new.label[t] == ND and new.stats[t, 4] == 640 and out[0][1].tolist() == [t] and t == len(seg.stats)


# --- a slit between two wires

def slit(edges_new, edges_old, inside=()):
    wires = [(0, 40, 160, 70), (0, 90, 160, 120)]
    seg, metal = drawn((160, 160), [(ND, 60, 10, 100, 36), (ND, 60, 124, 100, 150), *inside], metal=wires)
    marks, ridge = (blank(metal.shape, at=[((57, 0, 60, 160), v), ((100, 0, 103, 160), v)]) for v in (edges_new, edges_old))
    new, out = complete_slits(seg, metal, ridge, marks)
    return out, new.tiles[80, 80], new


def test_a_strip_lost_between_two_wires_is_completed_if_its_edges_show():
    out, t, new = slit(25, 20)
    assert len(out) == 1 and new.label[t] == ND
    assert not slit(0, 20)[0] and not slit(25, 0)[0]
    out, t, new = slit(16, 0, [(ND, 60, 76, 70, 84)])         # a part of it was found: the clean photo is enough
    assert len(out) == 1 and t == new.tiles[80, 65]


def test_a_strip_that_fills_the_slit_already_is_left_alone():
    assert not slit(25, 20, [(ND, 60, 73, 100, 87)])[0]


# --- narrow gates

def test_a_gate_goes_on_where_the_same_wire_or_a_narrow_slit_hides_one_side():
    def width(regions, metal, box):
        seg, m = drawn((160, 200), regions, metal)
        ml = cv2.connectedComponents(m, connectivity=4)[1]
        b = widen(seg.tiles, seg.stats, seg.label, ml, box_site(box, metal=int(ml[80, box[0] + 2])))
        return b[2] - b[0]
    above, bar, below = (ND, 60, 20, 100, 62), (20, 66, 180, 96), (ND, 60, 100, 72, 140)
    field = (PF, 76, 100, 180, 140)
    assert width([above, below, field], [bar], (60, 63, 72, 99)) == 12                  # field in plain sight
    assert width([above, below, field], [bar, (20, 116, 180, 140)], (60, 63, 72, 99)) >= 36       # a slit: its colours say little
    stem = (74, 96, 110, 160)
    assert width([above, below], [bar, stem], (60, 63, 72, 99)) >= 36                    # hidden below the same wire
    far = (80, 96, 110, 160)                                                             # the 8 px beside it show nothing
    assert width([above, below], [bar, far], (60, 63, 72, 99)) >= 36


# --- two strips on both sides of a wire

@pytest.mark.parametrize("edge,two", [(0, True), (10, False)], ids=["plain metal", "the edge shows on the metal"])
def test_two_islands_with_a_wire_between_them(edge, two):
    regions = [(ND, 60, 40, 78, 80), (ND, 60, 100, 78, 150), (ND, 104, 40, 130, 150), (PF, 84, 100, 98, 150)]
    seg, metal = drawn((180, 200), regions, metal=[(82, 0, 100, 96), (20, 84, 100, 96)])
    soft = blank(metal.shape, at=[((82, 36, 100, 42), edge)])
    box = (78, 40, 104, 80)
    assert two_islands(seg.tiles, seg.label, seg.stats, soft, metal, 1, 3, box, 1) == two
    assert not side_by_side(seg.tiles, seg.label, box, 1, ND)                             # that rule needs an offset as well


def test_one_strip_below_a_wire_is_no_pair_of_islands():
    seg, metal = drawn((120, 200), [(ND, 20, 40, 78, 80), (ND, 104, 40, 180, 80)], metal=[(82, 0, 100, 120)])
    assert not two_islands(seg.tiles, seg.label, seg.stats, blank(metal.shape), metal, 1, 2, (78, 40, 104, 80), 1)


@pytest.mark.parametrize("x0,two", [(70, True), (44, False)], ids=["thin at the rim only", "thin all along"])
def test_a_strip_passes_below_a_thin_wire_with_its_whole_width(x0, two):
    seg, _ = drawn((160, 200), [(PD, 40, 20, 80, 60), (PD, 40, 84, 80, 130)])
    assert beside_only(seg.stats, box_site((x0, 60, 80, 84), kind="cross")) == two


# --- regions whose surroundings were corrected

def rim_of_a_well(given):
    """n field, a narrow strip, n+; the strip's colour says next to nothing."""
    seg, _ = drawn((60, 120), [(NF, 0, 0, 40, 60), (PD, 44, 0, 60, 60), (PD, 64, 0, 120, 60)])
    U = np.array([[0, 0, 0, 0], [0, 50, 50, 50], [80, 3, 0, 80], [50, 50, 0, 2]], float)
    clash = np.zeros((4, 4))
    clash[PD, ND] = clash[ND, PD] = 15
    seg = replace(seg, problem=Problem(np.arange(4), np.array([NF, NF, PD, PD]), U, np.array([2]), np.array([3]), clash[None], seg.stats))
    return seg.with_classes([3], [ND], for_good=True) if given else seg


def test_a_region_follows_when_its_neighbour_is_corrected():
    seg, changed = rim_of_a_well(True).relaxed()
    assert changed == [2] and seg.label[2] == PF                                         # p+ does not touch n+
    assert seg.label[3] == ND                                                            # what was given stays
    assert seg.relaxed()[1] == []


def test_nothing_changes_without_a_reason():
    seg = rim_of_a_well(False)
    assert seg.relaxed()[1] == []
    assert rim_of_a_well(True).relaxed(least=20)[1] == []                                # too little to gain
    assert drawn((20, 20), [(PD, 2, 2, 10, 10)])[0].relaxed()[1] == []


# --- the same diffusion on both sides of a clear outline

def slit_beside_a_strip(line=12, *, h=60, bias=5):
    """p+ above, an outline, and a slit below it whose colours take it for p+ too."""
    seg, metal = drawn((160, 60), [(PD, 20, 20, 40, 50), (PD, 20, 58, 40, 58 + h)], metal=[(0, 0, 15, 160), (45, 0, 60, 160)])
    marks = blank(metal.shape, at=[((16, 52, 44, 56), line)])
    U = np.array([[0, 0, 0, 0], [90, 90, 0, 90], [bias, bias, 0, 90]], float)
    none = np.zeros(0, int)
    args = np.array([NF, PD, PD]), U, none, none, np.zeros((0, 4, 4)), np.arange(3), seg.runs
    return args, clear_line(seg.runs, metal, marks), seg.stats


def test_diffusion_does_not_touch_itself_across_an_outline():
    args, line, stats = slit_beside_a_strip()
    x, U = by_outlines(*args, line, stats)
    assert list(x[1:]) == [PD, NF]                                   # n field: p field would touch p+ just as well
    assert U[2].argmin() == NF and (U[1] == args[1][1]).all()        # and it stays so for the steps after this


@pytest.mark.parametrize("change", [dict(line=3), dict(line=30), dict(h=5), dict(bias=20)],
                         ids=["no clear line", "an edge of metal", "a sliver", "the colours are sure"])
def test_what_does_not_count_as_a_contradiction(change):
    args, line, stats = slit_beside_a_strip(**change)
    assert list(by_outlines(*args, line, stats)[0][1:]) == [PD, PD]


# --- contacts

def test_the_two_edges_of_a_crossing_strip_are_no_contact_window():
    seg, _ = drawn((120, 120), [(ND, 40, 10, 80, 46), (ND, 40, 74, 80, 110)])
    over, within = (33, 48, 87, 72, 0), (44, 48, 76, 72, 0)
    assert strip_edges(np.array([over, within]), seg.tiles, seg.label, seg.stats).tolist() == [True, False]


@pytest.mark.parametrize("mark,around,known,found", [(20, ND, {}, True), (3, ND, {}, False), (20, PF, {}, False), (20, ND, {1: [(60, 86)]}, False)],
                         ids=["a mark at the end", "no mark", "field around it", "has a contact already"])
def test_a_wire_that_ends_inside_diffusion_with_a_mark_has_a_contact(mark, around, known, found):
    seg, metal = drawn((160, 120), [(around, 30, 70, 90, 130)], metal=[(53, 0, 68, 96)])
    seg.tiles[:100, 48:73] = 0
    marks = blank(metal.shape, at=[((57, 84, 63, 90), mark)])
    out = marked_ends(metal, marks, metal.astype(int), seg.tiles, seg.label, known)
    assert [(m, t) for m, t, _, _ in out] == ([(1, 1)] if found else [])


def test_faint_lines_that_close_round_a_contact_mark_out_its_diffusion():
    metal = np.zeros((200, 200), np.uint8)
    metal[:100, 93:108] = 1
    ring, open_ = np.zeros((200, 200), np.float32), None
    cv2.rectangle(ring, (70, 60), (130, 125), 20, 2)
    open_ = ring.copy()
    open_[118:132, 85:115] = 0
    (x, y), on, _ = enclosed(metal, ring, ring, 100, 90)
    ys, xs = np.nonzero(on)
    assert abs(x + xs.min() - 71) <= 4 and abs(x + xs.max() - 129) <= 4 and abs(y + ys.max() - 124) <= 4
    assert enclosed(metal, open_, open_, 100, 90) is None and enclosed(metal, ring, ring, 20, 20) is None


def test_arcs_across_the_wire_show_at_a_contact_only():
    metal = np.zeros((120, 120), np.uint8)
    metal[:, 50:70] = 1
    arcs, one = blank(metal.shape, at=[((52, 50, 68, 53), 20), ((52, 66, 68, 69), 20)]), blank(metal.shape, at=[((52, 50, 68, 53), 20)])
    box = (46, 40, 74, 80)
    assert arcs_at(arcs, metal, box, 1) >= 10 > 5 > arcs_at(one, metal, box, 1)


def test_a_strip_that_ends_in_plain_sight_does_not_reach_the_wire():
    seg, metal = drawn((160, 120), [(ND, 40, 10, 80, 50), (ND, 40, 104, 80, 150)], metal=[(0, 74, 120, 100)])
    s = box_site((40, 50, 80, 104))
    both, metal_edge = blank(metal.shape, at=[((30, 53, 90, 56), 40), ((0, 71, 120, 74), 40)]), blank(metal.shape, at=[((0, 71, 120, 74), 40)])
    assert ends_before_wire([s], seg.stats, metal, both)[0] > 19 and ends_before_wire([s], seg.stats, metal, metal_edge) == [0.0]


# --- the copies of a cell

def cells(n=6, broken=None, other=None, misread=None):
    """``n`` equal cells in a row; ``broken`` misses a strip, in ``other`` everything is of the other type.

    In ``misread`` the strip is there, a little larger, but was taken for field.
    """
    regions, metal = [], []
    for i in range(n):
        x = 40 + i * 260
        c, w = (PD, NF) if i == other else (ND, PF)
        metal += [(x, 60, x + 120, 80), (x + 20, 80, x + 36, 170), (x + 60, 110, x + 150, 126), (x + 96, 126, x + 112, 190)]
        regions += [(w, x - 20, 20, x + 150, 50), (c, x + 44, 84, x + 90, 106), (w, x + 44, 130, x + 92, 200)]
        if i == misread:
            regions.append((w, x + 114, 128, x + 153, 193))
        elif i != broken:
            regions.append((c, x + 116, 130, x + 150, 190))
    return drawn((260, 40 + n * 260), regions, metal)


def test_what_a_cell_lacks_is_taken_from_its_copies():
    seg, metal = cells(broken=2)
    x = 40 + 2 * 260
    new, out = as_in_copies(seg, metal)
    assert new.label[new.tiles[160, x + 133]] == ND and all(x <= q[0][0] < x + 260 for q in out) and "copies" in out[0][2]
    assert not fill_in(*cells())                              # nothing is missing anywhere


def test_a_region_misread_as_a_whole_changes_as_a_whole():
    seg, metal = cells(misread=2)
    x = 40 + 2 * 260
    t = seg.tiles[160, x + 133]
    new, out = as_in_copies(seg, metal)
    assert new.label[t] == ND and (new.tiles == seg.tiles).all()       # no frame of field is left round it
    assert [q[1].tolist() for q in out] == [[t]]


def test_cells_of_the_other_type_do_not_vote():
    seg, metal = cells(n=6, other=2)
    assert not [q for q in fill_in(seg, metal) if 540 < q[1][2][0] < 800]


def test_four_copies_are_needed():
    seg, metal = cells(n=4, broken=2)
    assert not fill_in(seg, metal)


def test_note_on_devices_stays_with_the_regions_named():
    from desiliconizer.ir.model import Evidence
    from desiliconizer.segmentation.metalgate import note_devices
    seg, _ = drawn((100, 300), [(ND, 10, 10, 50, 30), (ND, 200, 10, 240, 30)])
    ts = [SimpleNamespace(bbox=(10, 28, 50, 60), ev=Evidence("image", 0.9, "seen")), SimpleNamespace(bbox=(200, 28, 240, 60), ev=Evidence("image", 0.9, "seen")),
          SimpleNamespace(bbox=(10, 28, 50, 60), ev=Evidence("manual", 1.0, "set by user"))]
    note_devices(seg, ts, [1], "inferred")
    assert [t.ev.note for t in ts] == ["seen; inferred", "seen", "set by user"] and ts[0].ev.conf < 0.9 == ts[1].ev.conf


@pytest.mark.parametrize("mark,turn,found", [(40, False, True), (40, True, True), (8, False, False)], ids=["seen", "the other way round", "no clear mark"])
def test_a_short_stub_beside_the_last_leg_of_a_wire_has_a_contact(mark, turn, found):
    # as at (789, 5516) of the UM66T: a wire comes down and ends in a stub of 10 px to the left, inside p+
    seg, metal = drawn((160, 160), [(PD, 40, 80, 68, 130)], metal=[(90, 0, 104, 110), (80, 98, 104, 110)])
    marks = blank(metal.shape, at=[((90, 98, 94, 110), mark)])
    tiles = seg.tiles
    if turn:
        tiles, metal, marks = (np.ascontiguousarray(a.T[:, ::-1]) for a in (tiles, metal, marks))
    ml = cv2.connectedComponents(metal, connectivity=4)[1]
    hits = elbow_ends(metal, marks, ml, tiles, seg.label, {})
    assert [q[:2] for q in hits] == ([(1, 1)] if found else [])
    if found:
        assert elbow_ends(metal, marks, ml, tiles, seg.label, {1: [hits[0][2]]}) == []   # known already


def test_a_stub_before_field_is_no_contact():
    seg, metal = drawn((160, 160), [(NF, 40, 80, 68, 130)], metal=[(90, 0, 104, 110), (80, 98, 104, 110)])
    ml = cv2.connectedComponents(metal, connectivity=4)[1]
    assert elbow_ends(metal, blank(metal.shape, at=[((90, 98, 94, 110), 40)]), ml, seg.tiles, seg.label, {}) == []


# --- a gate cannot have its own contact in its channel

@pytest.mark.parametrize("box,at,metal,source,false_gate", [
    ((20, 20, 40, 60), (30, 40), 1, "image", True), ((20, 20, 40, 60), (50, 40), 1, "image", False), ((20, 20, 40, 60), (30, 40), 2, "image", False),
    ((20, 20, 40, 60), (30, 40), 1, "inferred", False), ((20, 20, 40, 100), (30, 40), 1, "image", False)],
    ids=["contact in the channel", "contact beside it", "contact of another wire", "only inferred", "wide transistor"])
def test_a_wire_with_its_contact_in_the_channel_is_no_gate(box, at, metal, source, false_gate):
    s = box_site(box)
    contact = Link(("m", metal), ("d", 2), 0.9, at, Evidence(source, 0.9, ""))
    assert with_own_contact([s], [contact]) == ([s] if false_gate else [])


# --- arcs at the end of a wire

@pytest.mark.parametrize("arc,found", [(18, True), (4, False)], ids=["a second arc", "only the edge of the strip"])
def test_the_edge_of_the_strip_does_not_hide_the_arc_of_a_contact(arc, found):
    metal, marks = np.zeros((140, 100), np.uint8), np.zeros((140, 100), np.uint8)
    metal[10:100, 45:57] = 1
    marks[75:78, 20:80] = 25                                 # the strip begins here, on both sides of the wire too
    marks[87:90, 45:57] = arc
    out = tip_contacts(metal, marks)
    assert len(out) == found and (not found or abs(out[0][0] - 51) <= 2 and 85 < out[0][1] < 100)


# --- what goes on behind a wire, and slits cut short by dirt

def test_a_strip_that_shows_again_behind_the_wire_goes_on_below_it():
    lab = np.array([NF, PD, PD, ND])
    assert _behind(np.array([0, 2, 2, 2, 2, 2, 2, 2, 2, 0]), lab, 1) == 2
    assert _behind(np.array([0, 2, 2, 2, 2, 0, 0, 0, 0, 0]), lab, 1) == 0      # a speck
    assert _behind(np.array([3] * 10), lab, 1) == 0                            # the other type
    assert _behind(np.array([1] * 10), lab, 1) == 0


@pytest.mark.parametrize("long,sure,thin", [(22, 0.95, False), (15, 0.95, True), (22, 0.8, True)], ids=["a slit", "too short", "class in doubt"])
def test_a_slit_between_two_wires_is_a_drain(long, sure, thin):
    stats = np.array([(0, 0, 0, 0, 0), (10, 10, 20, 34, 680), (60, 10, 7, long, 7 * long)])
    assert _sliver(stats, np.array([1, 1, sure]), box_site((30, 10, 60, 10 + long), axis=1), 8) == thin


def test_pairs_with_a_clear_outline_between_them():
    seg, metal = drawn((100, 160), [(ND, 20, 40, 70, 60), (NF, 76, 40, 140, 60)])
    for strength, n in ((12, 1), (3, 0), (40, 0)):           # so strong only the edge of metal is
        seg.contacts = SimpleNamespace(metal=metal, marks=blank(metal.shape, at=[((72, 30, 74, 70), strength)]))
        seg.problem = SimpleNamespace(grp=np.arange(len(seg.stats)))
        assert len(clear_pairs(seg)) == n


# --- a wire that turns where it crosses a strip, seen on a short way only

@pytest.mark.parametrize("widths,wire", [([12] * 8 + [16] * 5, True), ([25] * 4 + [20] * 2 + [13] * 8, False), ([12] * 6 + [16] * 7, False)],
                         ids=["slim all the way", "neck of a gate", "too short"])
def test_a_short_piece_of_wire_is_told_from_the_neck_of_a_gate(widths, wire):
    n = len(widths)
    t, m = np.zeros((90, 60), np.int32), np.zeros((90, 60), np.uint8)
    for i, w in enumerate(widths):
        m[40:40 + w, 20 + i] = 1
        t[20:34 if w < 14 else 30, 20 + i] = 1               # both strips end one outline away from the metal
        t[46 + w if w < 14 else 50 + w:85, 20 + i] = 2
    assert _bends(t, m, (20, 34, 20 + n, 60), 0, 1, 2) == wire


# --- part_halves: a strip and its field in one region

def two_in_one(classes=((ND, PF), (ND, PF)), read=PF, clean=8, old=5, at=60, across=False):
    """A strip and the field right of it, cut by two wires; between the wires they were read as one region."""
    (a, b), (c, d) = classes
    boxes = [(a, 20, 10, 56, 40), (b, 64, 10, 100, 40), (read, 20, 60, 100, 85), (c, 20, 105, 56, 140), (d, 64, 105, 100, 140)]
    wires, line = [(0, 44, 120, 56), (0, 89, 120, 101)], [((at - 1, 0, at + 2, 150), 0.8), ((at, 0, at + 1, 150), 1)]
    if across:
        turn = lambda q: (q[1], q[0], q[3], q[2])             # noqa: E731
        boxes, wires, line = [(k, *turn(q)) for k, *q in boxes], [turn(q) for q in wires], [(turn(q), v) for q, v in line]
    seg, metal = drawn((120, 150) if across else (150, 120), boxes, wires)
    faint = blank(metal.shape, at=line)
    return part_halves(seg, metal, old * faint, clean * faint)


@pytest.mark.parametrize("read", [PF, ND])
@pytest.mark.parametrize("across", [False, True])
def test_a_region_is_parted_where_a_faint_line_goes_on_as_the_edge_of_a_strip(read, across):
    new, out = two_in_one(read=read, across=across)
    T = new.tiles.T if across else new.tiles
    assert len(out) == 1 and out[0][1].tolist() == [6]
    assert new.label[T[72, 30]] == ND and new.label[T[72, 90]] == PF
    assert T[72, 30] == 6 and T[72, 90] == 3 and T[72, 60] == 0
    assert new.stats[3, 4] == (new.tiles == 3).sum() and new.stats[6, 4] == (new.tiles == 6).sum()


@pytest.mark.parametrize("how", [dict(clean=0), dict(old=0), dict(at=80), dict(classes=((ND, PF), (PF, ND))), dict(classes=((ND, ND), (ND, PF))),
                                 dict(classes=((ND, NF), (ND, NF)))],
                         ids=["only in the old photo", "only in the clean photo", "not in line", "the other way round", "one strip on one side", "not its field"])
def test_a_region_stays_whole_without_all_of_the_evidence(how):
    assert two_in_one(**how)[1] == []


def test_a_line_is_followed_through_several_regions():
    seg, metal = drawn((195, 120), [(ND, 20, 10, 56, 40), (PF, 64, 10, 100, 40), (PF, 20, 60, 100, 85), (PF, 20, 105, 100, 130),
                                    (ND, 20, 150, 56, 185), (PF, 64, 150, 100, 185)], [(0, 44, 120, 56), (0, 89, 120, 101), (0, 134, 120, 146)])
    faint = blank(metal.shape, at=[((59, 0, 62, 195), 0.8), ((60, 0, 61, 195), 1)])
    new, out = part_halves(seg, metal, 5 * faint, 8 * faint)
    assert len(out) == 2 and [new.label[new.tiles[y, 30]] for y in (72, 118)] == [ND, ND]
    faint[86:] = 0                                           # the line ends in the first of them
    assert part_halves(seg, metal, 5 * faint, 8 * faint)[1] == []


# --- no line between strip and field of one type

def speck_in_a_strip(field=PF, *, line=0, costs=(3, 20), old=0):
    """A p+ strip that a speck cuts in two; below the cut it was read as p field, though its colour hardly says so."""
    seg, metal = drawn((160, 60), [(PD, 20, 20, 32, 80), (field, 20, 86, 32, 140)])
    U = np.full((3, 4), 80.0)
    U[1, [PD, PF]] = 0, costs[1]
    U[2, [PD, field]] = costs[0], 0
    seg = replace(seg, problem=Problem(np.arange(3), np.array([NF, PD, field]), U, np.array([], int), np.array([], int),
                                       np.zeros((0, 4, 4)), seg.stats))
    across = [((0, 81, 60, 85), line)] if line else []
    return unparted(seg, metal, blank(metal.shape, at=[((0, 81, 60, 85), old)] if old else []), blank(metal.shape, at=across))


def test_strip_and_field_of_one_type_need_a_line_between_them():
    assert speck_in_a_strip() == [(2, PD, 1)]
    assert speck_in_a_strip(line=12) == []                                               # the clean photo shows an outline
    assert speck_in_a_strip(old=30) == []                                                # or the other one does


def test_the_cheaper_of_both_regions_changes_and_only_if_it_is_clear_which():
    assert speck_in_a_strip(costs=(20, 3)) == [(1, PF, 2)]
    assert speck_in_a_strip(costs=(3, 4)) == []                                          # could be either
    assert speck_in_a_strip(costs=(6, 40)) == []                                         # the colour speaks against it


def test_other_pairs_may_have_a_faint_outline():
    """p+ in the substrate is the usual case; its outline is just not seen."""
    assert speck_in_a_strip(NF) == []


def strip_with_a_gate(cost):
    """Two pieces of one strip, a gate, a region read as p field, a thin wire, and the strip beyond it. The ends have contacts."""
    seg, metal = drawn((100, 170), [(PD, 10, 40, 30, 60), (PD, 38, 40, 60, 60), (PF, 86, 40, 110, 60), (PD, 122, 40, 150, 60)],
                       metal=[(62, 20, 84, 90), (112, 0, 120, 90)])
    U = np.full((5, 4), 80.0)
    for t, c in enumerate((NF, PD, PD, PF, PD)):
        U[t, c] = 0
    U[3, PD] = cost
    none = np.array([], int)
    return replace(seg, problem=Problem(np.arange(5), np.array([NF, PD, PD, PF, PD]), U, none, none, np.zeros((0, 4, 4)), seg.stats)), metal


@pytest.mark.parametrize("cost,joined,found", [(2, True, True), (9, True, False), (2, False, False)],
                         ids=["cheap", "its colour is against it", "nothing was joined"])
def test_field_that_faces_a_joined_strip_across_a_gate_is_a_strip(cost, joined, found):
    seg, metal = strip_with_a_gate(cost)
    live = Live(seg, metal, joined=[(1, 2)] if joined else [])
    live.touch[[1, 4]] = True
    got = readings(seg, live)
    assert [(v.kind, v.tiles.tolist(), v.classes.tolist(), v.gain) for v in got] == ([("dual", [3], [PD], 1)] if found else [])
