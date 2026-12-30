"""Channels found from the lines beside straight gates, and what their widths say, on small drawn examples."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from desiliconizer.extract.metalgate import _part_of
from desiliconizer.pipeline import signs_of_misreading
from desiliconizer.segmentation import channels, unaided, wells
from desiliconizer.segmentation.metalgate import ND, NF, PD, PF, _as_diffusion
from desiliconizer.segmentation.tiles import find_runs

BLACK = 40.0
SMOOTH = np.ones((3, 3), np.uint8)


def gates(openings, bars=(60, 100, 140), size=(420, 220), skip=()):
    """(lightness, metal, oxide) of vertical bars. ``openings``: (y0, channel start, channel end, y1); the first and last are black lines.

    ``skip``: places whose line is not drawn, as if glare hid it."""
    light = np.full(size, 150, np.uint8)
    oxide = np.ones(size, np.float32)
    metal = np.zeros(size, np.uint8)
    for y0, a, b, y1 in openings:
        oxide[y0:y1, 20:200] = -1
        for y, v in ((y0, 20), (a, 62), (b, 62), (y1, 20)):
            if y not in skip:
                light[y - 1:y + 2, 20:200] = v
    for x in bars:
        metal[20:400, x - 8:x + 8] = 1
        light[20:400, x - 8:x + 8] = 215
    return light, metal, oxide


def found(*q, **w):
    light, metal, oxide = gates(*q, **w)
    return light, metal, oxide, channels.find_channels(light, metal, oxide, BLACK)


def ends(q):
    return sorted({(round((a + 2) / 5), round((b + 2) / 5)) for _, a, b, _ in q})


def test_a_channel_is_found_by_its_lines_alone():
    light, metal, oxide, q = found([(60, 80, 180, 200)])
    assert len(q) == 3 and all(abs(a - 80) <= 3 and abs(b - 180) <= 3 for _, a, b, _ in q)
    blind = channels.find_channels(light, metal, np.zeros_like(oxide), BLACK)          # nothing known about the oxide
    assert ends(blind) == ends(q)


def test_a_missing_line_is_made_up_for_by_the_oxide():
    *_, q = found([(60, 80, 180, 200)], skip=(200,))
    assert len(q) == 3 and all(abs(b - 180) <= 3 for _, _, b, _ in q)


def test_no_channel_without_lines():
    *_, q = found([])
    assert q == []


def test_votes_of_openings_without_a_faint_line_count_less():
    *_, clear = found([(60, 80, 180, 200), (240, 260, 300, 320)])
    *_, plain = found([(80, 80, 180, 180), (260, 260, 300, 300)])
    assert all(c for *_, c in clear) and len(plain) == 6 and not any(c for *_, c in plain)
    strong, weak = (max(v[4] for v in channels.well_votes(channels.rows_of(q))) for q in (clear, plain))
    assert 0 < weak < 0.6 * strong


def test_a_line_must_go_on_below_the_bar():
    light, metal, _ = gates([])
    light[99:102, 20:52] = 20                                # only on the left of the first bar
    bar = min(channels.straight_bars(metal), key=lambda b: b.low.min())
    assert channels.lines_across(light, metal, bar) == []
    light[99:102, 68:92] = 20
    assert [round(u + bar.start) for u, *_ in channels.lines_across(light, metal, bar)] == [100]


def test_channels_side_by_side_are_one_row():
    *_, q = found([(60, 80, 180, 200), (240, 260, 300, 320)])
    rows = sorted(channels.rows_of(q), key=lambda r: r.start)
    assert [r.members for r in rows] == [3, 3]
    assert channels.facing(rows) == [(rows[0], rows[1])]


@pytest.mark.parametrize("turned", (False, True))
def test_the_narrower_of_two_facing_rows_lies_in_a_well(turned):
    light, metal, oxide = gates([(60, 80, 180, 200), (240, 260, 300, 320)])
    if turned:
        light, metal, oxide = (np.ascontiguousarray(v.T) for v in (light, metal, oxide))
    votes = channels.well_votes(channels.rows_of(channels.find_channels(light, metal, oxide, BLACK)))
    middle = {np.sign(v): ((x0 + x1) / 2, (y0 + y1) / 2)[0 if turned else 1] for x0, y0, x1, y1, v in votes}
    assert abs(middle[1] - 280) < 6 and abs(middle[-1] - 130) < 6


@pytest.mark.parametrize("second", ((240, 260, 360, 380), (240, 250, 268, 280)), ids=("equal", "contact"))
def test_rows_that_tell_nothing_do_not_vote(second):
    *_, q = found([(60, 80, 180, 200), second])
    assert channels.well_votes(channels.rows_of(q)) == []


# --- strips in three parts ---

def strip(colours, oxide):
    """One strip of three regions below each other with lines between them: what ``three_parts`` is given."""
    tiles = np.zeros((130, 60), np.int32)
    for i, (y0, y1) in enumerate(((5, 30), (33, 93), (96, 121)), 1):
        tiles[y0:y1, 10:50] = i
    runs = find_runs(tiles, np.zeros(tiles.shape, np.uint8))
    stats = cv2.connectedComponentsWithStats((tiles > 0).astype(np.uint8), connectivity=4)[2]
    assert len(stats) == 4
    colour = np.zeros((4, 4), np.float32)
    colour[1:, :3] = colours
    return runs, colour, np.full(4, 500), np.array([0.0, *oxide]), stats


ENDS, MIDDLE = (140, 100, 126), (90, 150, 100)


def test_the_middle_of_a_strip_on_thin_oxide_is_of_the_other_type():
    a, b, say, long = unaided.three_parts(*strip((ENDS, MIDDLE, ENDS), (-1, -1, -1)))
    assert set(a) == {1, 3} and set(b) == {2} and (say < 0).all() and set(long) == {60}


@pytest.mark.parametrize("colours, oxide", (((ENDS, MIDDLE, ENDS), (1, 1, 1)), ((ENDS, MIDDLE, ENDS), (-1, 1, -1)),
                                            ((ENDS, ENDS, MIDDLE), (-1, -1, -1))), ids=("thick", "mixed", "unlike ends"))
def test_other_strips_say_nothing(colours, oxide):
    assert len(unaided.three_parts(*strip(colours, oxide))[0]) == 0


def test_the_wider_transistors_are_pmos_but_equal_ones_say_nothing():
    kind = np.array([-1.0] * 8 + [1.0] * 8)
    middles = np.repeat(np.arange(16), 2)
    parts = lambda long: (middles, middles, np.full(32, -3.0), long)                   # noqa: E731
    wide_n = np.where(middles < 8, 27, 88)
    assert unaided.wider_side(kind, parts(wide_n)) == 2 and unaided.wider_side(-kind, parts(wide_n)) == -2
    assert unaided.wider_side(kind, parts(np.full(32, 30))) == 0
    few = tuple(v[:20] for v in parts(wide_n))
    assert unaided.wider_side(kind, few) == 0                # two strips of one side are not enough
    scraps = np.where(middles < 8, 88, 11)
    assert unaided.wider_side(kind, parts(scraps)) == 0      # shorter than a wire is wide: contacts to the body, no transistors


# --- the choice of p and n ---

def test_the_edge_of_the_die_is_substrate():
    q = np.ones((400, 400), np.float32)
    q[100:300, 60:340] = -1
    free, none, dist = np.ones_like(q), np.zeros_like(q), np.full(q.shape, 5.0, np.float32)
    rim = lambda q: wells.rim_in_wells(wells.find_wells(q, free, none, dist, wide=wells.wide_areas(q, none > 0))[0])          # noqa: E731
    assert rim(q) == 0 and rim(-q) > 0.9


def halves():
    """Wells in the lower half of a die, twenty wires with two gates each: (inside, score(wire, y, length))."""
    inside = np.zeros((100, 100), bool)
    inside[50:] = True
    x = np.repeat(np.arange(20) * 40, 2)
    return inside, lambda wire, y, long=60: wells.pairs_on_wires(np.c_[wire, x, y, np.full(40, 60) if np.isscalar(long) else long], inside)


HIGH, LOW, FIRST = np.full(40, 100), np.full(40, 700), np.arange(40) % 2 == 0
TWO_EACH = np.repeat(np.arange(1, 21), 2)


def test_gates_on_one_wire_are_of_both_types():
    inside, score = halves()
    assert score(TWO_EACH, np.where(FIRST, HIGH, LOW)) > 5   # one above and one below on every wire
    assert score(TWO_EACH, np.where(TWO_EACH % 2, HIGH, LOW)) < -5                   # as many of both, but every wire has two of a kind
    assert score(np.ones(40, int), np.where(FIRST, HIGH, LOW)) == 0                  # forty gates have both types by chance
    assert wells.pairs_on_wires(np.zeros((0, 4), int), inside) == 0


def test_the_wider_transistor_of_a_pair_is_the_pmos():
    _, score = halves()
    y = np.where(FIRST, HIGH, LOW)
    alike = score(TWO_EACH, y)
    assert score(TWO_EACH, y, np.where(FIRST, 90, 40)) > alike + 5                   # the wide one outside the wells
    assert score(TWO_EACH, y, np.where(FIRST, 40, 90)) < alike - 5
    assert score(TWO_EACH, y, np.where(FIRST, 60, 55)) == alike                      # nearly alike: says nothing


def test_several_rows_of_channels_make_a_well_where_no_colour_tells():
    q = np.zeros((400, 400), np.float32)
    free, dist = np.ones_like(q), np.full(q.shape, 5.0, np.float32)
    pairs = [(x, y, x + 80, y + 80, v) for x in range(0, 400, 100) for y, v in ((60, wells.PAIR), (260, -wells.PAIR))]
    inside, _ = wells.find_wells(q, free, np.zeros_like(q), dist, pairs=pairs)
    c = wells.CELL
    assert inside[100 // c, 200 // c] and not inside[290 // c, 200 // c]


# --- a result that cannot be right says so ---

def test_a_result_that_cannot_be_right_is_marked():
    def kinds(n, p, open_share=0.3):
        metal, opened = np.ones((10, 100), np.uint8), np.zeros((10, 100), np.float32)
        opened[:, :round(100 * open_share)] = -1
        return [k for k, _ in signs_of_misreading([SimpleNamespace(type="nmos")] * n + [SimpleNamespace(type="pmos")] * p, opened, metal)]

    assert kinds(89, 119) == [] and kinds(1, 6) == []        # a handful of transistors may well be of one type
    assert kinds(2, 200) == kinds(187, 21) == ["uneven_types"]
    assert kinds(0, 0, 0) == ["oxide_not_seen"]
    assert signs_of_misreading([], None, np.ones((4, 4), np.uint8)) == []


# gate or contact: the width of the metal over thin oxide, and what lies beside a gate

def bars_on_oxide(widths, *, long=120, gap=30):
    """(oxide below the metal, metal): bars along y over thin oxide, and a wire of 17 px over thick oxide on the right."""
    wide = sum(widths) + gap * (len(widths) + 3)
    metal, opened = np.zeros((long + 60, wide), np.uint8), np.ones((long + 60, wide), np.float32)
    x = gap
    for w in widths:
        metal[10:long + 50, x:x + w] = 1
        opened[30:30 + long, x:x + w] = -1
        x += w + gap
    metal[10:long + 50, x:x + 17] = 1
    return opened, metal


def test_only_metal_over_thin_oxide_tells_the_width_of_gates():
    opened, metal = bars_on_oxide([13, 20] * 10)
    pieces = channels.open_stretches(opened, metal)
    assert len(pieces) == 20 and {channels.width_and_length(*q)[0] for q in pieces} == {13, 20}
    widths = channels.widths_over_thin_oxide(opened, metal)
    assert 17 not in widths                                  # the wire over thick oxide
    low, high = wells.gate_widths(widths)
    assert 13 < low <= 20 <= high


def test_a_piece_goes_on_where_the_oxide_is_unclear_but_not_where_it_is_thick():
    opened, metal = bars_on_oxide([20])
    at = slice(30, 50)
    opened[80:90, at] = 0.3
    assert [channels.width_and_length(*q)[1] for q in channels.open_stretches(opened, metal)] == [120]
    opened[80:90, at] = 1
    assert sorted(channels.width_and_length(*q)[1] for q in channels.open_stretches(opened, metal)) == [50, 60]


def test_the_plainest_gap_between_two_peaks_parts_the_widths():
    """Between gates of two widths there is a gap as well; compared with the peaks beside it, it is less plain (CD4035BK)."""
    widths = [13] * 900 + [16] * 60 + [19] * 900 + [21] * 1 + [23] * 200
    low, _ = wells.gate_widths(widths)
    assert 14 < low < 19


def test_edges_that_both_sides_of_a_gate_share_bound_its_channel():
    one = [[1, 0, 30], [2, 32, 200], [3, 204, 240]]
    two = [[4, 0, 28], [5, 34, 100], [6, 104, 198], [7, 206, 240]]     # source or drain in two pieces
    a, b = channels.channel_between(one, two, 240)
    assert abs(a - 31) < 3 and abs(b - 202) < 3
    assert channels.channel_between([[1, 0, 90]], [[2, 0, 88]], 90) == (0, 90)
    a, b = channels.channel_between(one, [[4, 0, 240]], 240)          # one side does not show the edges
    assert abs(a - 31) < 3 and abs(b - 202) < 3
    assert channels.channel_between(one[:2], [[4, 0, 100], [5, 102, 240]], 240) is None


def gate_with_regions():
    """A gate of 20 px along y from 20 to 220; body, source or drain, body on both of its sides."""
    tiles = np.zeros((240, 80), int)
    for first, x in ((1, slice(10, 24)), (4, slice(56, 70))):
        tiles[20:50, x], tiles[53:180, x], tiles[183:220, x] = first, first + 1, first + 2
    return tiles, [((30, 20, 50, 220), 1)]


def test_source_and_drain_lie_beside_the_channel_and_the_body_beside_the_ends():
    tiles, gate = gate_with_regions()
    assert channels.beside_gates(gate, (18, 30), tiles) == {2, 5}
    assert channels.beside_gates([((20, 30, 220, 50), 0)], (18, 30), tiles.T) == {2, 5}
    assert channels.beside_gates(gate, (24, 30), tiles) == set()      # metal narrower than a gate


def test_one_region_around_the_end_of_the_metal_is_no_source_and_drain():
    tiles, gate = gate_with_regions()
    tiles[tiles > 0] = 1
    assert channels.beside_gates(gate, (18, 30), tiles) == set()


def test_a_region_beside_a_gate_becomes_diffusion_of_the_type_its_well_asks_for():
    cls, trust = np.array([NF, PF, PD, ND, NF]), np.array([0.9, 0.9, 0.9, 0.9, 0.9])
    out, sure = _as_diffusion(cls, trust, {0, 1, 2, 3})
    assert out.tolist() == [PD, ND, PD, ND, NF]
    assert sure[2] == sure[3] == sure[4] == 0.9 and max(sure[0], sure[1]) < 0.9       # the colour spoke against it


def test_the_oxide_of_a_gate_is_judged_along_its_whole_length():
    gate = [((30, 20, 50, 220), 1)]
    assert _part_of((30, 60, 50, 90), 1, gate)
    assert not _part_of((30, 200, 50, 290), 1, gate)         # most of it lies past the end
    assert not _part_of((60, 60, 80, 90), 1, gate) and not _part_of((30, 60, 50, 90), 0, gate)


def test_the_rarest_width_between_two_peaks_is_named_with_how_rare_it_is():
    widths = [12] * 300 + [13] * 100 + [16] * 10 + [20] * 150 + [21] * 150
    rare, at, top = wells.two_widths(widths)
    assert rare < 0.1 and 14 <= at <= 18 and top in (20, 21)
    assert wells.two_widths(widths + [k for k in range(8, 40) for _ in range(150)])[0] > wells.RARE_WIDTH      # all widths alike
    assert wells.two_widths([12] * 50) is None                                               # too few to say anything
    assert wells.two_widths([12] * 500) is None                                              # one width only


def test_gates_are_listed_with_the_wire_they_hang_on():
    metal, opened = np.zeros((300, 300), np.uint8), np.zeros((300, 300), np.float32)
    metal[20:280, 40:60] = metal[20:280, 140:160] = metal[20:280, 220:232] = 1
    metal[140:150, 40:160] = 1                                                               # the first two are one wire
    for x0, x1 in ((40, 60), (140, 160), (220, 232)):
        opened[30:120, x0:x1] = -1
    q = channels.gates_on_wires(opened, metal, (16, 28))
    assert len(q) == 2 and q[0][0] == q[1][0] and {int(v) for v in q[:, 1]} == {50, 150}
    assert channels.gates_on_wires(opened, np.zeros_like(metal)).shape == (0, 4)


def test_bars_looked_at_before_give_the_same_channels():
    light, metal, oxide, q = found([(60, 80, 180, 200), (230, 250, 330, 350)])
    again = channels.find_channels(light, metal, oxide, BLACK, bars=channels.bars_with_lines(light, metal))
    assert len(q) == 6 and [v[1:] for v in again] == [v[1:] for v in q]
