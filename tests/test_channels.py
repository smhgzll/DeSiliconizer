"""Channels found from the lines beside straight gates, and what their widths say, on small drawn examples."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from desiliconizer.pipeline import signs_of_misreading
from desiliconizer.segmentation import channels, unaided, wells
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


# --- the choice of p and n ---

def test_a_reading_that_puts_a_well_at_the_edge_of_the_die_is_less_likely():
    q = np.ones((400, 400), np.float32)
    q[100:300, 60:340] = -1
    free, none, dist = np.ones_like(q), np.zeros_like(q), np.full(q.shape, 5.0, np.float32)
    seen = lambda q, **w: wells.contradiction(q, free, none, dist, wide=wells.wide_areas(q, none > 0), **w)          # noqa: E731
    assert seen(q) < seen(-q)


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
