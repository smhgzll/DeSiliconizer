"""What a clean photo of the metal tells about the silicon below it: windows, rims, passages."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_supply import END, TOP, line

from desiliconizer.extract.connect import Link, UnionFind, _starved, edge_links
from desiliconizer.extract.lengthwise import _width, line_across, passages
from desiliconizer.extract.metalgate import UNSEEN, Site, _strap, _wall_to_wall, edge_beside
from desiliconizer.extract.underpass import open_ends
from desiliconizer.segmentation.classes import ND, NF, PD, PF
from desiliconizer.segmentation.contacts import confirmed, edge_windows, long_windows, off_bars, past_edge, run_on, seen_contacts, slots
from desiliconizer.segmentation.metalgate import channel_line
from desiliconizer.segmentation.tiles import only_dirt


# -- long windows -------------------------------------------------------------------------

def test_dirt_beside_a_window_does_not_hide_its_end():
    """Else the gap between two windows passes for one, and the strip below it is lost."""
    metal, ridge = line(windows=[(200, 300), (420, 520)])
    ridge[ridge == 20] = 50
    ridge[END + 6:END + 14, 299:306] = 6                     # weak, but right in line with the end
    got = [(q[0], q[2]) for q in long_windows(metal, ridge)]
    assert len(got) == 2 and all(abs(a - x) <= 5 and abs(b - y) <= 5 for (a, b), (x, y) in zip(got, [(200, 300), (420, 520)]))


# -- windows open to the edge -------------------------------------------------------------

def edge_window(runs_on=False):
    metal, marks = np.zeros((200, 260), np.uint8), np.zeros((200, 260), np.uint8)
    metal[40:100, 20:240] = 1
    marks[86:89, 80:161] = 30                                # along the edge, 12 px in
    end = 130 if runs_on else 100
    marks[86:end, 79:82] = marks[86:end, 159:162] = 30
    return metal, marks


@pytest.mark.parametrize("turns, side", [(0, 0), (1, 1), (2, 2), (3, 3)])
def test_edge_windows_on_all_four_sides(turns, side):
    metal, marks = (np.ascontiguousarray(np.rot90(q, turns)) for q in edge_window())
    got = edge_windows(metal, marks)
    assert len(got) == 1 and got[0, 4] == side
    tiles = np.where(metal > 0, 0, 7).astype(np.int32)
    assert set(past_edge(got, tiles)[0].tolist()) == {7}


def test_sides_that_go_on_beside_the_metal_are_no_window():
    assert len(edge_windows(*edge_window(runs_on=True))) == 0


@pytest.mark.parametrize("cls, linked", [(PD, True), (ND, True), (PF, False), (NF, False)])
def test_an_edge_window_joins_the_metal_to_diffusion_only(cls, linked):
    metal, marks = edge_window()
    tiles = np.zeros(metal.shape, np.int32)
    tiles[104:140, 60:180] = 1
    seg = SimpleNamespace(edges=edge_windows(metal, marks), tiles=tiles, label=np.array([0, cls]))
    assert [(m, t) for m, t, _, _ in edge_links(seg, metal.astype(int))] == ([(1, 1)] if linked else [])


# -- rims ---------------------------------------------------------------------------------

@pytest.mark.parametrize("straight", [True, False])
def test_a_rim_that_goes_on_straight_is_an_edge_of_the_silicon(straight):
    metal, marks = np.ones((120, 120), np.uint8), np.zeros((120, 120), np.uint8)
    yy, xx = np.mgrid[:120, :120]
    marks[np.abs(np.hypot(yy - 60, xx - 60) - 8) < 1.5] = 30
    if straight:
        marks[:, 51:54] = 30
    assert run_on(metal, marks, np.array([[60, 60, 8, 30]]))[0] == straight


def test_rings_of_a_scratched_photo_need_the_clean_one():
    rings = np.array([[50, 50, 30, 0], [200, 80, 40, 1], [300, 20, 25, 0]])
    assert confirmed(rings, np.array([[54, 53, 9, 9]]), None, np.array([[301, 22, 8]]))[:, 0].tolist() == [50, 300]
    assert len(confirmed(rings, None)) == 0 and len(confirmed(rings[:0], rings)) == 0


@pytest.mark.parametrize("length, height, kept", [(60, 22, False), (200, 14, False), (200, 22, True), (400, 14, True)])
def test_contacts_on_a_lone_bar_name_no_region(length, height, kept):
    metal = np.zeros((60, 500), np.uint8)
    metal[20:20 + height, 40:40 + length] = 1
    assert len(off_bars(np.array([[60, 26, 8, 30]]), metal)) == kept


# -- strips below a wire that runs along them ---------------------------------------------

def cells(line_in=(), wide=13, n=5):
    """``n`` equal cells: a strip above and one below a stretch of vertical wire 60 px long."""
    metal, marks, runs = np.zeros((200, 160 * n), np.uint8), np.zeros((200, 160 * n), np.uint8), []
    for i in range(n):
        x = 160 * i + 80
        metal[70:130, x - wide // 2:x + wide // 2 + 1] = 1
        metal[70:83, x:x + 40] = metal[117:130, x - 40:x] = 1
        if i in line_in:
            marks[99:102, x - 20:x + 21] = 20
        runs.append((2 * i + 1, 2 * i + 2, 0, 69, 130, x - 5, x + 4, 60, 10))
    a, b, axis, s, e, p0, p1, m, ln = np.array(runs).T
    r = SimpleNamespace(a=a, b=b, axis=axis, s=s, e=e, p0=p0, p1=p1, metal=m, length=ln)
    return SimpleNamespace(runs=r, label=np.array([0] + [PD] * (2 * n))), metal, marks


def test_width_is_measured_across_the_way():
    _, metal, _ = cells()
    assert _width(metal, (75, 90, 85, 110), 0) == 13
    assert _width(np.ascontiguousarray(metal.T), (90, 75, 110, 85), 1) == 13


@pytest.mark.parametrize("kw, found", [({}, 5), (dict(n=3), 0), (dict(wide=31), 0), (dict(line_in=(0, 1, 2)), 0), (dict(line_in=(1,)), 4)])
def test_a_strip_goes_on_below_a_wire_if_no_copy_shows_an_end(kw, found):
    """Too few copies, a gate's width of metal or an outline in most copies speak against it."""
    assert len(passages(*cells(**kw))) == found


# -- slots in thin wires ------------------------------------------------------------------

def wire(ends=(), straight=()):
    """A horizontal wire of 13 px; ``ends`` are (x, way it bulges) of slot ends, ``straight`` outlines that cross it."""
    metal, marks = np.zeros((120, 300), np.uint8), np.zeros((120, 300), np.uint8)
    metal[54:67, 10:290] = 1
    for x, way in ends:
        for k in range(-6, 7):
            c = x + way * round(3 * (1 - (k / 6) ** 2))
            marks[60 + k, c - 1:c + 2] = 30
    for x in straight:
        marks[30:90, x - 1:x + 2] = 30
    return metal, marks


@pytest.mark.parametrize("turn", [False, True])
def test_a_slot_in_a_thin_wire_is_found(turn):
    metal, marks = wire(ends=[(100, -1), (180, 1)])
    got = slots(metal.T, marks.T) if turn else slots(metal, marks)
    assert len(got) == 1
    x0, y0, x1, y1 = got[0, [1, 0, 3, 2]] if turn else got[0, :4]
    assert abs(x0 - 98) <= 3 and abs(x1 - 182) <= 3 and abs(y0 - 60) <= 1 and y0 == y1


@pytest.mark.parametrize("kw", [dict(straight=[100, 180]), dict(ends=[(100, 1), (180, -1)]), dict(ends=[(100, -1)])])
def test_what_crosses_a_wire_is_no_slot(kw):
    assert len(slots(*wire(**kw))) == 0


def test_a_window_has_no_other_line_inside():
    """The metal between two windows, with a strip that passes below it, is not a third one."""
    metal, ridge = line(windows=[(200, 420)])
    assert len(long_windows(metal, ridge)) == 1
    ridge[TOP - 20:END + 20, 308:311] = 40
    assert len(long_windows(metal, ridge)) == 0


# -- what an outline between two regions says ---------------------------------------------

def channel(line_at=None, open_right=False):
    """Two regions of a strip between two wires, 10 px apart."""
    metal, marks, tiles = (np.zeros((100, 80), t) for t in (np.uint8, np.uint8, np.int32))
    metal[:, 20:30] = 1
    if not open_right:
        metal[:, 50:60] = 1
    tiles[10:45, 33:47], tiles[56:90, 33:47] = 1, 2
    marks[:, 28:32] = marks[:, 48:52] = 40                   # the glow of the edges of the wires
    if line_at:
        marks[line_at:line_at + 3, 30:50] = 20
    return tiles, metal, marks


def one_run(**kw):
    a = dict(a=1, b=2, axis=0, s=45, e=56, p0=33, p1=46, metal=0, length=14) | kw
    return SimpleNamespace(**{k: np.array([v]) for k, v in a.items()})


def test_an_outline_across_a_channel_leaves_no_way_round_it():
    _, metal, marks = channel()
    assert channel_line(one_run(), metal, marks)[0] < 3
    _, metal, marks = channel(line_at=50)
    assert channel_line(one_run(), metal, marks)[0] > 10
    _, metal, marks = channel(open_right=True)
    assert np.isinf(channel_line(one_run(), metal, marks)[0])


@pytest.mark.parametrize("line_at, strength", [(None, 0), (50, 20)])
def test_edge_beside_finds_the_faintest_way(line_at, strength):
    metal, marks, tiles = (np.zeros((100, 120), t) for t in (np.uint8, np.uint8, np.int32))
    metal[46:56, 40:80] = 1                                  # ends on both sides, the regions go on
    tiles[10:43, 10:110], tiles[59:90, 10:110] = 1, 2
    if line_at:
        marks[line_at:line_at + 3, :] = strength
    assert edge_beside(tiles, metal, marks, 1, 2, (40, 46, 80, 56), 0) == strength


def test_only_dirt_leaves_outlines_and_the_neighbourhood_of_metal():
    line_, metal, marks = (np.zeros((120, 160), np.uint8) for _ in range(3))
    line_[20:23, 10:60] = 1                                  # an outline, 3 px off in the other die
    marks[23:26, 10:60] = 20
    line_[60:70, 20:40] = 1                                  # a speck
    metal[90:100, 60:150] = 1
    line_[85:88, 70:140] = 1                                 # too close to metal to tell
    got = only_dirt(line_, metal, marks)
    assert got[60:70, 20:40].all() and got.sum() == 200


@pytest.mark.parametrize("line_at, seen", [(None, True), (4, False)])
def test_line_across_reads_the_middle_of_the_wire(line_at, seen):
    marks = np.zeros((60, 80), np.uint8)
    metal = np.zeros((60, 80), np.uint8)
    metal[20:33, :] = 1
    marks[19:22] = marks[31:34] = 60                         # the wire's own edges
    if line_at:
        marks[20 + line_at:23 + line_at] = 15
    depth = cv2.distanceTransform(metal, cv2.DIST_L2, 3)
    for m, d, axis, box in ((marks, depth, 0, (10, 20, 60, 33)), (marks.T, depth.T, 1, (20, 10, 33, 60))):
        assert (line_across(m, d, box, axis) <= UNSEEN) == seen


# -- straps and strips --------------------------------------------------------------------

@pytest.mark.parametrize("hidden, tied", [(0, True), (50, True), (80, False)])
def test_a_strap_is_judged_by_what_can_be_read(hidden, tied):
    """Source on one side, body on the other. Dirt hides a part, and what is left has to be enough."""
    tiles = np.zeros((80, 140), np.int32)
    tiles[20:34, 20:120], tiles[48:70, 20:120] = 1, 2
    tiles[20:34, 20:20 + hidden] = 0
    assert _strap(tiles, np.array([0, PD, NF]), [20, 36, 100, 9]) == ([1] if tied else [])
    assert _strap(tiles, np.array([0, PD, PD]), [20, 36, 100, 9]) == []


@pytest.mark.parametrize("strength, joined", [(0, True), (20, False)])
def test_p_field_that_meets_p_diffusion_without_an_outline_is_one_strip(strength, joined):
    marks = np.zeros((100, 80), np.uint8)
    marks[49:52, 33:47] = strength
    seg = SimpleNamespace(runs=one_run(), label=np.array([0, PF, PD]))
    assert open_ends(seg, marks) == ([(1, 2)] if joined else [])


@pytest.mark.parametrize("kw, strength", [({}, 0), (dict(line_at=50), 20), (dict(line_at=50, open_right=True), 0)])
def test_an_outline_from_wall_to_wall_parts_two_strips(kw, strength):
    """Pieces of one gate: the strips lie in a channel between its metal and the next wire."""
    _, metal, marks = channel(**kw)
    got = _wall_to_wall(marks, metal, 1, 30, 1, 47, 54)      # from the left wire to the right one
    assert got == strength


# -- contacts that show no plain rim ------------------------------------------------------

def test_a_ring_at_a_corner_needs_both_photos():
    metal, marks = np.zeros((160, 160), np.uint8), np.zeros((160, 160), np.uint8)
    metal[60:74, 60:150] = metal[60:150, 60:74] = 1          # an L; the contact fills its corner
    yy, xx = np.mgrid[:160, :160]
    ring = np.abs(np.hypot(yy - 67, xx - 67) - 7) < 1.6
    edge = cv2.dilate(metal, np.ones((3, 3), np.uint8)) - cv2.erode(metal, np.ones((3, 3), np.uint8))
    marks[(edge > 0) | ring] = 30
    marks[40:120, 73:76] = marks[73:76, 40:120] = 30         # no side of the ring stops at the edge of the metal
    alone, other = seen_contacts(metal, marks), np.zeros_like(marks)
    assert not len(alone.rows) and not len(alone.both)
    assert not len(seen_contacts(metal, marks, other).both)
    other[ring] = 60
    both = seen_contacts(metal, marks, other).both
    assert len(both) == 1 and np.abs(both[0, :2] - 67).max() <= 3


def feeding(n, contact=False):
    """``n`` transistors on strip 1, that ends below metal 7 without a visible rim."""
    gate = lambda i: Site("gate", 20 + i, 1, 30 + i, (0, 0, 1, 1), 0, (0, 0), (False, False), 0.95)     # noqa: E731
    links = [Link(("m", 9), ("d", 1), 0.95)] if contact else []
    place = Site("cover", 7, 1, 1, (5, 5, 20, 20), 0, (0, 0), (False, False), 0.7, tip=True)
    return _starved([place], links, [gate(i) for i in range(n)], UnionFind())


def test_a_strip_with_many_transistors_is_fed_where_it_ends_at_metal():
    got = feeding(4)
    assert [(q.a, q.b) for q in got] == [(("m", 7), ("d", 1))]
    assert got[0].ev.source == "inferred" and got[0].conf < 0.9       # said to be an inference, not an observation
    assert not feeding(2) and not feeding(4, contact=True)            # a series stack; fed already
