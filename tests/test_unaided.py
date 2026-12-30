"""Colour samples found without a person, on small drawn examples."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from desiliconizer import pipeline
from desiliconizer.segmentation import metalgate, oxide, unaided, wells
from desiliconizer.segmentation.colours import colour_samples, learned_metal, told_by_samples


def die(noise=2.0):
    """Lab picture: three silicon colours in stripes, bright grainy wires across them, a black rim around the die."""
    rng = np.random.default_rng(3)
    lab = np.zeros((420, 420, 3), np.float32)
    lab[...] = (10, 128, 128)
    for i, c in enumerate(((130, 100, 128), (120, 150, 110), (90, 145, 90))):
        lab[20:400, 20 + i * 127:20 + (i + 1) * 127] = c
    metal = np.zeros(lab.shape[:2], bool)
    metal[60:400:60, 20:400] = metal[61:400:60, 20:400] = True
    metal = cv2.dilate(metal.astype(np.uint8), np.ones((15, 1), np.uint8)) > 0
    metal[:20] = metal[400:] = False
    lab[metal] = (225, 130, 126)
    grains = metal & (rng.random(metal.shape) < 0.04)
    lab[grains] = (120, 130, 126)
    return np.clip(lab + rng.normal(0, noise, lab.shape), 0, 255).astype(np.uint8), metal


def test_metal_is_found_without_samples():
    lab, metal = die()
    boxes = unaided.bare_silicon(lab)
    assert boxes and not any(metal[y0:y1, x0:x1].any() for x0, y0, x1, y1 in boxes)
    seen, like = learned_metal(lab, boxes)
    inner = np.s_[25:395, 25:395]
    assert (seen[inner] == metal[inner]).mean() > 0.97 and like.shape == metal.shape


def test_a_picture_without_metal_is_refused():
    flat = np.full((200, 200, 3), 120, np.uint8)
    with pytest.raises(ValueError, match="by hand"):
        unaided.bare_silicon(flat)


def test_two_sides_cut_the_most_outline():
    w = np.zeros((4, 4))
    for a, b, v in ((0, 1, 5), (1, 2, 5), (2, 3, 5), (0, 2, 1)):      # a chain, and one weak line that contradicts it
        w[a, b] = w[b, a] = v
    s = unaided.two_sides(w)
    assert s[0] == -s[1] == s[2] == -s[3]


def patchwork(wrong=(), seed=0):
    """Regions of both types on thick and on thin oxide: (kind, colour, area, thick, lines, strips, use). Region 0 is the open field.

    Each n region on thick oxide has an outline to a p region, a step to a thin region of its own type, and the thin ones
    are cut into strips. ``wrong``: regions that have the colour of the other type.
    """
    rng = np.random.default_rng(seed)
    n = 160
    kind = np.where(np.arange(n) % 2, -1, 1)
    thick = np.where(np.arange(n) < 80, 1.0, -1.0)
    looks = np.where(np.isin(np.arange(n), wrong), -kind, kind)
    mid = {(1, 1): (140, 100, 126, 15), (-1, 1): (135, 106, 136, 12), (1, -1): (80, 146, 90, 8), (-1, -1): (150, 78, 158, 8)}
    colour = np.array([mid[int(k), int(t)] for k, t in zip(looks, thick)], np.float32) + rng.normal(0, 1.5, (n, 4)).astype(np.float32)
    colour[0, :3] = 118, 128, 122                            # the rim of the die has a colour of its own
    lines = [(i, i + 1, 60, 1.0) for i in range(0, 80, 2)] + [((i + 3) % 80, i, 40, 1.0) for i in range(0, 80, 2)]
    lines += [(i, i + 80, 40, 1.0) for i in range(80)] + [(i, i + 1, 30, 0.3) for i in range(80, 160, 2)]
    strips = np.arange(80, 156), np.arange(84, 160)
    a, b, px, clear = map(np.array, zip(*lines))
    area = np.full(n, 300.0)
    area[0] = 1e6
    apart = np.linalg.norm((colour[a] - colour[b])[:, :3] * unaided.SCALE[:3], axis=1)
    return kind, colour, area, thick, (a, b, px.astype(float), clear, apart), strips, np.ones(n, bool)


@pytest.mark.parametrize("seed", range(3))
def test_types_follow_from_how_the_surfaces_lie(seed):
    kind, *given = patchwork(seed=seed)
    assert (np.sign(unaided.n_or_p_silicon(*given)) == kind).all()


def test_neighbours_correct_a_region_of_misleading_colour():
    kind, *given = patchwork(wrong=(41,))
    assert np.sign(unaided.n_or_p_silicon(*given)[41]) == kind[41]


def test_samples_lie_in_one_region_and_are_labelled():
    tiles = np.zeros((90, 120), np.int32)
    tiles[2:88, 2:58], tiles[2:88, 62:118] = 1, 2
    lab = np.full((90, 120, 3), 128, np.uint8)
    lab[tiles == 1], lab[tiles == 2] = (140, 100, 126), (90, 150, 90)
    stats = np.array([[0, 0, 120, 90, 0], [2, 2, 56, 86, 56 * 86], [62, 2, 56, 86, 56 * 86]])
    metal, ridge, dist = np.zeros((90, 120), np.uint8), np.where(tiles > 0, 0, 60).astype(np.uint8), np.full((90, 120), 30, np.float32)
    seen = unaided.Surfaces(lab, dist, metal, ridge, tiles, stats)
    got = seen.samples(np.array([0.0, 0.9, -0.9]))
    assert {q[4] for q in got} == {"N", "P"}
    for x0, y0, x1, y1, c in got:
        assert set(np.unique(tiles[y0:y1, x0:x1])) == {1 if c == "N" else 2}
    n, on, _, _ = told_by_samples(lab, dist, metal, got)
    assert n[40, 30] > 0.9 and n[40, 90] < -0.9
    assert abs(on[40, 30]) < 0.01 and abs(on[40, 90]) < 0.01      # whether it is diffusion was not told
    assert {q[4] for q in seen.samples()} == {"?"}


def test_a_sample_may_leave_open_what_it_is():
    lab = np.full((30, 30, 3), 128, np.uint8)
    s = colour_samples(lab, np.zeros((30, 30)), np.zeros((30, 30), np.uint8), [(0, 0, 10, 10, "N"), (0, 0, 10, 10, "PD"), (0, 0, 10, 10, 1)])
    assert [q[0] for q in s] == [(0, 3), (2,), (1,)]


# --- what differs from photograph to photograph ---

def test_black_lines_are_told_from_faint_ones_by_the_valley_between():
    dark = np.r_[np.full(300, 25), np.full(300, 35), np.full(40, 62), np.full(400, 95), np.full(400, 105)]
    level = oxide.black_level(dark, np.full(len(dark), 30.0))
    assert 40 < level < 90


def test_a_photograph_without_black_lines_says_so():
    dark = np.r_[np.full(500, 95), np.full(500, 110)]
    assert oxide.black_level(dark, np.full(len(dark), 30.0)) is None


def test_lines_of_one_kind_keep_the_usual_level():
    dark = np.random.default_rng(3).normal(40, 9, 2000).clip(0, 129)
    assert oxide.black_level(dark, np.full(len(dark), 30.0)) == oxide.BLACK


def _two_colours(a, b, shape=(120, 160)):
    lab = np.zeros((*shape, 3), np.uint8)
    lab[:, :80], lab[:, 80:] = (120, *a), (120, *b)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), lab


def test_pale_colours_are_stretched_and_vivid_ones_left_alone():
    metal = np.zeros((120, 160), np.uint8)
    bgr, lab = _two_colours((122, 124), (136, 134))
    gain = unaided.colour_gain(lab, metal)
    assert gain > 3
    out = unaided.stretched(bgr, lab, metal, gain)
    apart = lambda q: abs(int(q[60, 20, 1]) - int(q[60, 140, 1]))      # noqa: E731
    assert apart(out) > 2.5 * apart(lab)
    assert unaided.colour_gain(_two_colours((95, 96), (160, 161))[1], metal) == 1


def test_stretching_leaves_metal_as_it_is():
    bgr, lab = _two_colours((122, 124), (136, 134))
    metal = np.zeros((120, 160), np.uint8)
    metal[40:60] = 1
    out = unaided.stretched(bgr, lab, metal, 4.0)
    assert (out[40:60] == lab[40:60]).all()


def test_regions_speak_for_their_pixels_only_where_the_photograph_is_grainy():
    rng = np.random.default_rng(5)
    kind = np.ones((100, 100), np.float32)
    noisy = lambda wrong: np.where(rng.random(kind.shape) < wrong, -1.0, 1.0)      # noqa: E731
    assert metalgate.region_share(noisy(0.05), kind) == 0
    assert metalgate.region_share(noisy(0.45), kind) == metalgate.REGION
    assert metalgate.region_share(np.zeros_like(kind), kind) == 0


def test_open_field_is_found_however_many_samples_share_it():
    few = np.array([[0.9, 0.1, 0.0], [0.8, 0.1, 0.1], [0.3, 0.6, 0.1]])
    assert list(oxide._field_samples(few)) == [True, True, False]
    many = np.array([[0.3, 0.3, 0.3, 0.1], [0.3, 0.3, 0.3, 0.1]])                       # no sample makes up half of a region
    assert list(oxide._field_samples(many)) == [True, True, True, False]


# --- wells ---

def _well_with_strips():
    """In n silicon: a wide p area with an n strip in it, and p on thin oxide."""
    q = np.ones((400, 400), np.float32)
    thin = np.zeros(q.shape, bool)
    q[40:200, 40:360] = -1
    q[130:190, 60:340] = 1
    thin[240:360, 60:200] = True
    q[250:350, 70:190] = -1
    return q, thin


def test_wide_areas_are_well_or_field_and_strips_are_neither():
    q, thin = _well_with_strips()
    wide = wells.wide_areas(q, thin)
    assert wide[85, 200] == 1 and wide[225, 390] == -1
    assert (wide[250:350, 70:190] == 0).all()
    assert (wide[40:60, 40:360] == 0).all()                  # too close to the edge to be sure


def test_a_well_is_found_by_its_width_alone():
    q, thin = _well_with_strips()
    free, none = np.ones_like(q), np.zeros_like(q)
    dist = np.full(q.shape, 5.0, np.float32)
    inside, _ = wells.find_wells(q, free, none, dist, wide=wells.wide_areas(q, thin))
    c = wells.CELL
    assert inside[85 // c, 200 // c] and not inside[225 // c, 390 // c]
    assert not inside[300 // c, 130 // c]


def test_rims_at_the_edge_of_the_picture_do_not_fail():
    metal = np.zeros((60, 80), np.uint8)
    metal[:4, 10:70] = 1
    rim = np.zeros((60, 80), np.uint8)
    rim[5:8, 10:70] = 1
    light, opened = np.full((60, 80), 120, np.uint8), np.zeros((60, 80), np.float32)
    assert oxide.open_beside(opened, light, metal, rim).shape == metal.shape
    assert oxide.open_beside(opened, light[::-1].copy(), metal[::-1].copy(), rim[::-1].copy()).shape == metal.shape


def test_thin_oxide_speaks_louder_than_thick():
    f = SimpleNamespace(dist=np.array([[5.0, 5.0, 90.0, 5.0]]))
    q = metalgate._oxide_near_metal(f, np.array([[1, 2, 1, 0]]), np.array([0.0, -1.0, 1.0]), np.ones((1, 4)))
    assert q[0, 0] == 1 and q[0, 1] == -0.5                  # thin: n lies in a well; thick: the other way round, but less sure
    assert np.isnan(q[0, 2:]).all()                          # far from any metal, or no region


@pytest.mark.parametrize("unaided_, asked, changed", [(True, {}, False), (True, {"brighten": True}, True), (False, {}, True), (False, {"brighten": False}, False)])
def test_a_dark_photograph_keeps_its_lightness_where_samples_are_found_by_themselves(tmp_path, unaided_, asked, changed):
    im = np.full((200, 200, 3), 40, np.uint8)
    im[:, 60:120] = 120
    cv2.imwrite(str(tmp_path / "die.png"), im)
    project = SimpleNamespace(images={}, options={"preprocess": asked} if asked else {}, image_path=lambda role: tmp_path / "die.png")
    out = pipeline._load(project, {"unaided": unaided_}, "top", lambda text: None)
    assert (out.max() > im.max()) == changed
