"""Types of gates told by how a chip is drawn (segmentation/drawing.py), on small dies drawn here."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from desiliconizer.segmentation import channels, drawing, metalgate, wells
from desiliconizer.segmentation.tiles import find_runs

W, H = 720, 420
P_ROW, N_ROW = (100, 190), (230, 290)                        # along the bars: the wider transistors are PMOS
WELL = (20, 212, 700, 340)
GATE = 20                                                    # px across a gate


def die(rows=(P_ROW, N_ROW), well=WELL, columns=range(60, 660, 60), broken=()):
    """(opened, metal, tiles, thick, inside): gates as bars over the openings ``rows``, one contact beside every gate."""
    metal, line = np.zeros((H, W), np.uint8), np.zeros((H, W), bool)
    opening = np.zeros((H, W), bool)
    for x in columns:
        metal[rows[0][0] - 12:rows[-1][1] + 12, x:x + GATE] = 1
        for y0, y1 in rows:
            opening[y0:y1, x - 14:x + GATE + 14] = True
    edge = cv2.morphologyEx(opening.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    x0, y0, x1, y1 = well
    line[y0:y1, [x0, x0 + 1, x1 - 2, x1 - 1]] = True
    line[[y0, y0 + 1, y1 - 2, y1 - 1], x0:x1] = True
    free = (metal == 0) & ~line & ~edge
    _, tiles = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    thick = np.ones(tiles.max() + 1)
    thick[np.unique(tiles[opening & free])] = -1
    opened = np.where(metal > 0, np.where(opening, -1.0, 1.0), 0).astype(np.float32)
    for x, y in broken:
        opened[y:y + 6, x:x + GATE] = 0.8
    inside = np.zeros((H, W), bool)
    inside[y0:y1, x0:x1] = True
    return opened, metal, tiles, thick, inside


def types(d, along=1):
    middle = (d.gates.turned[:, 1] + d.gates.turned[:, 3]) / 2
    return d.type[d.row], middle


def cells(mask):
    c = wells.CELL
    return mask[c // 2::c, c // 2::c]


def test_the_wider_one_of_two_facing_rows_is_pmos():
    d = drawing.read_drawing(*die()[:4], drawn=(14, 30))
    y, at = types(d)
    assert len(y) == 20 and (y[at < 200] == -1).all() and (y[at > 200] == 1).all()
    assert d.worth > 0 and (d.sureness() > 0).all()


def test_it_does_not_matter_which_way_the_metal_runs():
    opened, metal, tiles, thick, _ = die()
    d = drawing.read_drawing(opened.T.copy(), metal.T.copy(), tiles.T.copy(), thick, drawn=(14, 30))
    y, at = types(d)
    assert (d.gates.axis == 0).all() and (y[at < 200] == -1).all() and (y[at > 200] == 1).all()


def test_rows_of_equal_width_are_opposite_but_not_told_apart():
    d = drawing.read_drawing(*die(rows=((100, 170), (230, 300)))[:4], drawn=(14, 30))
    y, at = types(d)
    assert len(set(y[at < 200])) == len(set(y[at > 200])) == 1 and y[at < 200][0] == -y[at > 200][0]
    assert np.allclose(d.own, 0) and np.allclose(d.sureness(), 0)


def test_two_pieces_in_one_opening_are_one_gate():
    d = drawing.read_drawing(*die(rows=((100, 200),), well=(20, 260, 700, 340), broken=[(x, 146) for x in range(60, 660, 60)])[:4], drawn=(14, 30))
    y, _ = types(d)
    assert len(y) == 20 and len(set(y)) == 1


def test_right_wells_reach_what_the_drawing_is_worth_and_wrong_ones_do_not():
    opened, metal, tiles, thick, inside = die()
    d = drawing.read_drawing(opened, metal, tiles, thick, drawn=(14, 30))
    right, none, turned = (d.agrees(cells(m)) for m in (inside, np.zeros_like(inside), ~inside))
    assert right == pytest.approx(d.worth) and none < 0.6 * d.worth and turned < right
    half = inside.copy()
    half[:, : W // 2 + 10] = False
    assert d.agrees(cells(half)) < right


def test_wells_go_out_from_the_gates_to_the_next_line():
    opened, metal, tiles, thick, inside = die()
    d = drawing.read_drawing(opened, metal, tiles, thick, drawn=(14, 30))
    found = d.wells(find_runs(tiles, metal), tiles, thick)
    on = tiles > 0
    assert (found[tiles] == inside)[on].mean() > 0.98 and not found[0]


def test_the_die_may_end_inside_the_photograph():
    opened, metal, tiles, thick, inside = die()
    wide = [np.pad(v, 60) for v in (opened, metal, tiles)]
    assert set(drawing.edge_of_die(wide[2])) - {0} == {tiles[0, 0]}
    d = drawing.read_drawing(*wide, thick, drawn=(14, 30))
    w = d.wells(find_runs(wide[2], wide[1]), wide[2], thick)
    assert (w[tiles] == inside)[tiles > 0].mean() > 0.98 and not w[tiles[0, 0]]


def test_a_die_without_gates_says_nothing():
    metal = np.zeros((60, 60), np.uint8)
    d = drawing.read_drawing(np.zeros((60, 60), np.float32), metal, np.ones((60, 60), np.int32), np.ones(2))
    assert d.worth == 0 and d.agrees(np.zeros((7, 7), bool)) == 0 and len(d.sureness()) == 0
    assert not d.wells(find_runs(np.ones((60, 60), np.int32), metal), np.ones((60, 60), np.int32), np.ones(2)).any()


def test_colours_that_make_no_circuit_are_not_believed(monkeypatch):
    monkeypatch.setattr(drawing, "SURE", 0.5)                # twenty gates are never as sure as those of a whole chip
    opened, metal, tiles, thick, inside = die()
    f = SimpleNamespace(metal=metal, dist=cv2.distanceTransform((metal == 0).astype(np.uint8), cv2.DIST_L2, 5), shape=metal.shape,
                        lab=np.full((*metal.shape, 3), 128, np.uint8))
    one = np.r_[0.0, np.ones(len(thick) - 1)]                # everything of one colour
    kind, body, around = metalgate._likely_types(f, [(3000.0, one)], tiles, thick, opened, ())
    assert (body[tiles] == inside)[tiles > 0].mean() > 0.98
    share = lambda m: float((kind[tiles][m & (tiles > 0) & (thick[tiles] > 0)] > 0).mean())       # noqa: E731
    assert share(~inside) > 0.95 and share(inside) < 0.05    # p field in the well, n around it
    with monkeypatch.context() as m:                         # a drawing that is sure of few gates does not take their place ...
        m.setattr(drawing, "SURE", 99.0)
        assert metalgate._likely_types(f, [(3000.0, one)], tiles, thick, opened, ())[1] is not None       # ... unless they tell nothing
        m.setattr(metalgate, "CHANCE", -9.0)
        kind, body, around = metalgate._likely_types(f, [(3000.0, one)], tiles, thick, opened, ())
        assert kind is one and body is None and not around.any()
    # colours that do make one are taken as they are
    in_well = np.bincount(tiles.ravel(), inside.ravel()) > 0.5 * np.bincount(tiles.ravel())
    good = np.where(in_well == (thick < 0), 1.0, -1.0)
    good[0] = 0
    kind, body, around = metalgate._likely_types(f, [(3000.0, one), (2900.0, good)], tiles, thick, opened, ())
    assert kind is good and body is None


def test_the_drawing_speaks_for_wells_only_where_it_is_very_sure(monkeypatch):
    opened, metal, tiles, thick, inside = die()
    f = SimpleNamespace(metal=metal, dist=cv2.distanceTransform((metal == 0).astype(np.uint8), cv2.DIST_L2, 5), shape=metal.shape,
                        lab=np.full((*metal.shape, 3), 128, np.uint8))
    in_well = np.bincount(tiles.ravel(), inside.ravel()) > 0.5 * np.bincount(tiles.ravel())
    good = np.where(in_well == (thick < 0), 1.0, -1.0)
    good[0] = 0
    kind, body, around = metalgate._likely_types(f, [(3000.0, good)], tiles, thick, opened, ())
    assert kind is good and body is None and not around.any()          # twenty gates are not enough to be that sure
    monkeypatch.setattr(metalgate, "OVERRULES", 0.5)
    kind, body, around = metalgate._likely_types(f, [(3000.0, good)], tiles, thick, opened, ())
    told = around != 0
    assert kind is good and body is None and told.any() and not told.all()
    assert ((around > 0) == inside)[told & (tiles > 0) & (thick[tiles] < 0)].all()


def test_a_large_region_below_thick_oxide_is_no_source():
    metal, opened = np.zeros((300, 400), np.uint8), np.zeros((300, 400), np.float32)
    tiles = np.zeros(metal.shape, np.int32)
    for x in range(40, 400, 60):                             # gates of 20 px, and wires of 10 px that make the two widths plain
        metal[60:240, x:x + 20] = 1
        opened[80:220, x:x + 20] = -1
        metal[:, x + 40:x + 46] = 1
        opened[:, x + 40:x + 46] = 1
    tiles[82:218, 62:78], tiles[82:218, 22:38] = 1, 2        # beside the first gate, right and left
    thick = np.array([0.0, -1.0, 1.0])
    f = SimpleNamespace(metal=metal)
    drawn = channels.beside_gates(channels.open_stretches(opened, metal), (14, 30), tiles)
    assert drawn == {1, 2}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(wells, "gate_widths", lambda widths: (14, 30))
        assert metalgate._sources_and_drains(f, tiles, opened, thick) == {1, 2}      # small ones may lie below thick oxide
        m.setattr(metalgate, "LARGE_PX", 1000)
        assert metalgate._sources_and_drains(f, tiles, opened, thick) == {1}


def test_the_last_step_keeps_the_wells_of_the_drawing():
    """Two areas of p silicon look alike. The drawing says which of them is the field of a well, also below the wire across it."""
    q = np.full((240, 640), 0.6, np.float32)
    free, says = np.ones_like(q), np.full(q.shape, -1, np.int8)
    q[80:160, 40:280] = q[80:160, 360:600] = -0.6
    says[80:160, 40:280] = 1
    for x in (150, 470):
        q[:, x:x + 20] = free[:, x:x + 20] = says[:, x:x + 20] = 0
    dist = np.full(q.shape, 5.0, np.float32)
    want = np.zeros((30, 80), bool)
    want[10:20, 5:35] = True
    for drawn, inside in ((says, want), (says[:, ::-1], want[:, ::-1])):
        assert (wells.find_wells(q, free, np.zeros_like(q), dist, drawn=drawn, alone=1.0)[0] == inside).all()


def test_source_and_drain_are_told_from_the_body_beside_the_ends_of_a_gate():
    """One gate in a well: thin oxide beside it, body at its ends on one side, and source below thick oxide on the other."""
    metal, opened, tiles = np.zeros((260, 200), np.uint8), np.zeros((260, 200), np.float32), np.zeros((260, 200), np.int32)
    metal[20:240, 90:110], opened[20:240, 90:110] = 1, -1
    for first, x in ((1, slice(70, 84)), (4, slice(116, 130))):
        tiles[20:60, x], tiles[63:190, x], tiles[193:240, x] = first, first + 1, first + 2
    tiles[100:140, 20:60] = 7                                # thin oxide that no gate speaks about: a contact
    tiles[:, 140:] = 8
    thick = np.array([0, -1, -1, -1, 1, 1, 1, -1, 1], float)
    f = SimpleNamespace(metal=metal)
    for in_well in (True, False):
        layout = SimpleNamespace(wells=lambda *a: np.r_[False, np.full(8, in_well)], gates=SimpleNamespace(box=np.array([[90, 20, 110, 240]]), axis=np.array([1])))
        kind, body = metalgate._types_by_drawing(f, layout, tiles, thick, opened, None, (14, 30))
        n = 1 if in_well else -1                             # diffusion in a well is n, its field is p
        assert kind.tolist() == [0, -n, n, -n, -n, n, -n, n, -n] and (body[1:] == in_well).all()


def test_a_gate_has_source_or_drain_on_both_sides():
    tiles = np.zeros((200, 160), np.int32)
    tiles[20:180, 40:54], tiles[20:60, 90:104], tiles[63:180, 90:104] = 1, 2, 3
    gate = [((60, 20, 80, 180), 1)]
    assert channels.bare_sides(gate, np.array([False, True, False, False]), tiles) == {3}      # the longest one along the bare side
    assert channels.bare_sides(gate, np.array([False, True, False, True]), tiles) == set()
    assert channels.bare_sides([((20, 60, 180, 80), 0)], np.array([False, True, False, False]), tiles.T) == {3}
    assert channels.bare_sides(gate, np.array([False, True, False, False]), tiles, one=True) == {3}
    assert channels.bare_sides(gate, np.zeros(4, bool), tiles, one=True) == set(), "a contact to the body has none on either side"
    assert channels.bare_sides(gate, np.zeros(4, bool), tiles) == {1, 3}
    tiles[20:180, 90:104] = 1                                # one region around the end of the metal: a contact as wide as a gate
    assert channels.bare_sides(gate, np.zeros(4, bool), tiles) == set()


def pattern(n, seed):
    """A cell of random wires, ``n`` px square, with one gate in its middle: (metal, box of the gate)."""
    rng = np.random.default_rng(seed)
    m = np.zeros((n, n), np.uint8)
    for x, y, long, across in zip(rng.integers(20, n - 90, 9), rng.integers(20, n - 90, 9), rng.integers(40, 80, 9), rng.integers(0, 2, 9)):
        m[y:y + (12 if across else long), x:x + (long if across else 12)] = 1
    c = n // 2
    m[c - 50:c + 50, c - 24:c + 24] = 0
    m[c - 40:c + 40, c - 10:c + 10] = 1
    return m, (c - 10, c - 40, c + 10, c + 40)


def test_what_is_drawn_twice_is_of_one_type():
    n = 420
    cell, (x0, y0, x1, y1) = pattern(n, 1)
    other, _ = pattern(n, 2)
    metal = np.hstack([cell, cell[:, ::-1], cell.T, other])                   # as it is, mirrored, turned, and another one
    box = np.array([(x0, y0, x1, y1), (n + x0, y0, n + x1, y1), (2 * n + y0, x0, 2 * n + y1, x1), (3 * n + x0, y0, 3 * n + x1, y1)])
    axis = np.array([1, 1, 0, 1])
    g = drawing.Gates(box, axis, np.arange(4), np.where(axis[:, None] == 1, box, box[:, [1, 0, 3, 2]]))
    assert list(zip(*map(list, drawing.repeated(g, metal)))) == [(0, 1), (0, 2), (1, 2)]


def test_parallel_bars_say_nothing_about_each_other():
    d = drawing.read_drawing(*die()[:4], drawn=(14, 30))
    bars = np.zeros((H, W), np.uint8)
    for x in range(0, W, 40):
        bars[:, x:x + GATE] = 1
    assert not len(drawing.repeated(d.gates, bars)[0])


def test_a_pattern_that_both_types_share_says_nothing():
    n = 420
    cell, (x0, y0, x1, y1) = pattern(n, 1)
    metal = np.hstack([cell, cell[:, ::-1]])
    box = np.array([(x0, y0, x1, y1), (n + x0, y0, n + x1, y1)])
    g = drawing.Gates(box, np.array([1, 1]), np.arange(2), box)
    assert len(drawing.repeated(g, metal)[0]) == 1
    assert not len(drawing.repeated(g, metal, (np.array([0]), np.array([1])))[0])


def test_drawn_twice_holds_two_rows_together():
    """The rows are of one width, so only the pattern that both share can say that they are of one type."""
    n = 420
    cell, box = pattern(n, 1)
    metal = np.hstack([cell, cell[:, ::-1]])
    opened = np.where(metal > 0, 1.0, 0).astype(np.float32)
    for x in (0, n):
        opened[box[1]:box[3], x + box[0]:x + box[2]] = -1
    tiles = (metal == 0).astype(np.int32)
    d = drawing.read_drawing(opened, metal, tiles, np.array([0.0, 1.0]), drawn=(14, 30))
    assert len(d.row) == 2 and d.row[0] != d.row[1]
    assert (d.link >= drawing.REPEATED).all() and d.type[d.row[0]] == d.type[d.row[1]]


def painted(good=True, *, seed=0):
    """A die with gates too far apart to form rows, and silicon of two colours, or of one."""
    opened, metal, tiles, thick, inside = die(columns=range(60, 660, 100))
    lab = np.full((H, W, 3), 128.0, np.float32) + np.random.default_rng(seed).normal(0, 2, (H, W, 3))
    lab[..., 1] += np.where(inside, 20, -20) if good else 0
    return opened, metal, tiles, thick, lab


@pytest.mark.parametrize("good", [True, False])
def test_colours_are_learned_from_the_gates_that_the_drawing_knows(monkeypatch, good):
    monkeypatch.setattr(drawing, "SURE", 0.5)
    opened, metal, tiles, thick, lab = painted(good)
    d = drawing.read_drawing(opened, metal, tiles, thick, drawn=(14, 30))
    nmos = d.gates.turned[:, 1] > 200
    lost = nmos & (d.gates.box[:, 0] > 440)                   # what the drawing knows of these is taken away
    away = np.isin(np.arange(len(d.type)), d.row[lost])
    assert lost.sum() == away.sum() == 2
    on = ~(away[d.a] | away[d.b])
    d = d._replace(a=d.a[on], b=d.b[on], link=d.link[on], own=np.where(away, 0, d.own), type=np.where(away, -1.0, d.type))
    x = drawing.colours_beside(d.gates, lab, metal, tiles)
    assert np.isfinite(x).all()
    e = drawing.with_colours(d, x)
    y = e.type[e.row]
    if good:
        assert (y[nmos] == 1).all() and (y[~nmos] == -1).all() and e.sureness()[e.row[lost]].min() > 0
    else:
        assert e is d                                         # colours that tell nothing are left alone


def test_a_gate_without_silicon_beside_it_has_no_colour():
    opened, metal, tiles, thick, lab = painted()
    d = drawing.read_drawing(opened, metal, tiles, thick, drawn=(14, 30))
    assert np.isnan(drawing.colours_beside(d.gates, lab, metal, np.zeros_like(tiles))).all()


@pytest.mark.parametrize("oxide", [-1.0, 1.0])
def test_thick_oxide_between_two_gates_in_line_may_part_two_types(monkeypatch, oxide):
    monkeypatch.setattr(drawing, "repeated", lambda *a: (np.zeros(0, int), np.zeros(0, int)))        # two lone bars are drawn alike as well
    metal, opened = np.zeros((200, 300), np.uint8), np.zeros((200, 300), np.float32)
    for x in (80, 180):
        metal[40:160, x:x + GATE] = 1
        opened[40:160, x:x + GATE] = -1
    tiles = np.where(metal > 0, 0, 1).astype(np.int32)
    tiles[:, 110:170] = 2                                     # what lies between them
    d = drawing.read_drawing(opened, metal, tiles, np.array([0, -1.0, oxide]), drawn=(14, 30))
    assert len(d.type) == 2
    assert np.allclose(d.link, drawing.PARTED if oxide > 0 else drawing.IN_LINE)
