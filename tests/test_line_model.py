"""The small model that learns from a photograph what its lines mean (segmentation/line_model.py), on made-up dies."""
import numpy as np
import pytest

from desiliconizer.segmentation import oxide, unaided
from desiliconizer.segmentation.line_model import OPINIONS, STEP, THICK, LineModel, alternatives, together
from desiliconizer.segmentation.tiles import find_runs


def blocks(alike_parted, *, bands=120, seed=0):
    """Bands of n and p silicon in turn on thick oxide, each cut in two halves by one more dark line.

    The line between the halves of a band parts one type (``alike_parted``: there are such lines), as at a guard band. The
    halves have nearly the same colour, bands beside each other do not. Region 0 is the open field.
    """
    rng = np.random.default_rng(seed)
    kind = np.repeat(np.where(np.arange(bands) % 2, -1, 1), 2)
    n = len(kind)
    colour = np.where(kind[:, None] > 0, (140.0, 100, 126, 12), (120.0, 118, 140, 12)) + rng.normal(0, 1.2, (n, 4))
    lines = [(i, i + 1) for i in range(0, n, 2) if alike_parted] + [(i, i + 1) for i in range(1, n - 1, 2)]
    a, b = np.array(lines).T
    apart = np.linalg.norm((colour[a] - colour[b])[:, :3] * unaided.SCALE[:3], axis=1)
    area = np.full(n, 300.0)
    area[0] = 1e6
    nothing = np.zeros(0, int), np.zeros(0, int)
    return kind, colour.astype(np.float32), area, np.ones(n), (a, b, np.full(len(a), 40.0), np.ones(len(a)), apart), nothing, np.ones(n, bool)


def model(colour, area, thick, lines, strips, use, groups=24):
    return LineModel(colour, area, thick, lines, strips, use, unaided.NONE, colour * unaided.SCALE, groups, 1, unaided._kmeans, unaided.wider_side)


@pytest.mark.parametrize("alike_parted", (True, False))
def test_the_meaning_of_lines_is_learned_from_the_photograph(alike_parted):
    kind, *given = blocks(alike_parted)
    assert (np.sign(unaided.n_or_p_silicon(*given)) == kind).all()
    m = model(*given)
    m.learn(kind * 0.99, OPINIONS[0])
    alike, unlike = np.array([1, 1, -0.6]) @ m.w[THICK], np.array([1, 1, 0.5]) @ m.w[THICK]
    assert unlike < -1                                       # between different colours: opposite types, on both dies
    assert (alike > 0) == alike_parted                       # between like colours: only where the photograph shows it


def test_one_type_for_everything_explains_nothing():
    kind, *given = blocks(True)
    m = model(*given)
    everything_n = np.full(len(kind), 0.99)
    assert m.explains(kind * 0.99) > 50 > abs(m.explains(everything_n))


def test_steps_in_the_oxide_have_one_type_more_often_than_not():
    n = 80
    kind = np.where(np.arange(n) % 2, -1.0, 1.0)
    thick = np.where(np.arange(n) < 40, 1.0, -1.0)
    colour = np.c_[120 + 10 * kind + 20 * thick, 110 - 8 * kind, 120 + 0 * kind, 12 + 0 * kind].astype(np.float32)
    a, b = np.arange(40), np.arange(40, 80)
    lines = a, b, np.full(40, 40.0), np.ones(40), np.full(40, 6.0)
    m = model(colour, np.full(n, 300.0), thick, lines, (np.zeros(0, int),) * 2, np.ones(n, bool), 8)
    assert (m.oxide == STEP).all()
    assert m.explains(kind * 0.99) > m.explains(np.where(thick < 0, -kind, kind) * 0.99)


def test_groupings_agree_on_one_direction():
    a, w = np.array([1.0, 1, -1, -1, 1, -1]), np.ones(6)
    first = [(10.0, a), (9.0, -a)]                           # one point for a ...
    second = [(20.0, -a), (14.0, a)]                         # ... and six for its opposite
    assert (together([first, second], w) == -a).all()
    assert (together([first], w) == a).all()
    assert (together([first, [(5.0, a)]], w) == a).all()     # no opposite there: nothing to choose


def test_readings_that_differ_are_all_kept():
    a, b, w = np.array([1.0, 1, 1, 1, -1, -1, -1, -1]), np.array([1.0, -1, 1, -1, 1, -1, 1, -1]), np.ones(8)
    almost = a * [1, 1, 1, 1, 1, 1, 1, 0.5]
    out = alternatives([[(10.0, a), (9.0, -a)], [(8.0, -almost), (7.0, b)]], w)
    assert len(out) == 2                                     # the opposite of a reading, and one nearly like it, count as one
    assert (np.sign(out[0]) == a).all() and abs(out[0][-1]) < 1 and (out[1] == b).all()


def test_every_reading_comes_with_both_oxides_turned():
    kind, *given = blocks(True)
    given[2][len(kind) // 2:] = -1                           # the second half on thin oxide
    found = unaided.likely_readings(*given)
    signs = {tuple(np.sign(m[[2, -1]] * kind[[2, -1]])) for _, m in found[:4]}
    assert signs == {(1, 1), (1, -1), (-1, 1), (-1, -1)}
    assert all(p[0] >= q[0] for p, q in zip(found, found[1:]))


def test_colours_are_compared_beside_a_line_and_not_as_means():
    """A field that is purple at its far end and blue at the line looks like the blue region across the line."""
    tiles = np.zeros((80, 200), np.int32)
    tiles[5:75, 5:140], tiles[5:75, 143:195] = 1, 2
    lab = np.zeros((80, 200, 3), np.float32)
    lab[...] = 134, 106, 113
    lab[:, :100] = 110, 140, 130
    runs = find_runs(tiles, np.zeros(tiles.shape, np.uint8))
    colour = np.array([[0, 0, 0, 0]] + [[*lab[tiles == i].mean(0), 12] for i in (1, 2)], np.float32)
    a, b, _, dark, apart = unaided.outlines(runs, lambda at: np.full(len(at), 60.0), colour, lab, tiles)
    assert set(zip(a, b)) == {(1, 2)} and (dark > 0.9).all()
    assert (apart < 0.1).all()
    assert np.linalg.norm((colour[1] - colour[2])[:3] * unaided.SCALE[:3]) > 3


def checks(black, *, faint=100, size=40):
    """A board of thin (dark blue) and thick (green) squares in pairs: black lines between the oxides, faint ones within a pair."""
    rng = np.random.default_rng(0)
    h, w = 8, 12
    light = np.full((h * size, w * size), 0, np.float32)
    tiles, thin = np.zeros(light.shape, np.int32), np.zeros(h * w + 1, bool)
    for r in range(h):
        for c in range(w):
            i, t = 1 + r * w + c, (c // 2 + r) % 2 == 1
            thin[i] = t
            y, x = r * size, c * size
            light[y:y + size, x:x + size] = 130
            edge = faint if c % 2 == 0 else black            # to the right: the other half of the pair, or the next oxide
            light[y:y + size, x + size - 3:x + size] = edge
            light[y + size - 3:y + size, x:x + size] = black
            tiles[y:y + size - 3, x:x + size - 3] = i
    field = np.full((2 * 100, light.shape[1]), 130, np.float32)       # open field below, in 24 pieces with faint lines between them
    pieces = np.zeros(field.shape, np.int32)
    for i in range(24):
        y, x = i // 12 * 100, i % 12 * size
        pieces[y:y + 97, x:x + size - 3] = h * w + 1 + i
    field[pieces == 0] = faint
    light, tiles = np.vstack([light, field]), np.vstack([tiles, pieces])
    return (light + rng.normal(0, 2, light.shape)).astype(np.float32), tiles, np.r_[thin, np.zeros(24, bool)]


@pytest.mark.parametrize("black", (30, 74))
def test_the_level_of_black_lines_is_learned(black):
    light, tiles, thin = checks(black)
    stats = np.array([[0, 0, 0, 0, int((tiles == i).sum())] for i in range(tiles.max() + 1)])
    which = np.where(thin[tiles], 1, 0)
    samples = [((0, 1), np.array([130.0, a, b, 12]), np.eye(4) * 4) for a, b in ((100, 126), (150, 100))]
    runs = find_runs(tiles, np.zeros(tiles.shape, np.uint8))
    level = oxide.learned_level(light, tiles, stats, runs, which, tiles > 0, samples, 44.0)
    assert black < level < 100 if black > 44 else level == 44.0        # the usual level stays where it does as well


def test_a_level_in_the_middle_of_a_plateau_is_taken():
    light, tiles, thin = checks(30, faint=100)
    stats = np.array([[0, 0, 0, 0, int((tiles == i).sum())] for i in range(tiles.max() + 1)])
    samples = [((0, 1), np.array([130.0, a, b, 12]), np.eye(4) * 4) for a, b in ((100, 126), (150, 100))]
    runs = find_runs(tiles, np.zeros(tiles.shape, np.uint8))
    level = oxide.learned_level(light, tiles, stats, runs, np.where(thin[tiles], 1, 0), tiles > 0, samples, 105.0)
    assert 45 < level < 85                                   # anything from 35 to 95 would do: far from both


def test_small_samples_at_all_distances_still_give_a_colour():
    """Forty pixels at one distance from metal are asked for; four small samples of a class may never reach that."""
    from types import SimpleNamespace

    from desiliconizer.segmentation.metalgate import CLASSES, fit_colour_model
    lab, dist = np.zeros((40, 160, 3), np.uint8), np.tile(np.linspace(1, 60, 160).astype(np.float32), (40, 1))
    lab[:10], lab[10:20], lab[20:30], lab[30:] = (120, 100, 120), (110, 140, 130), (130, 90, 150), (90, 150, 100)
    f = SimpleNamespace(lab=lab, colour_dist=dist, metal=np.zeros(dist.shape, np.uint8), ridge=np.zeros(dist.shape, np.uint8))
    seeds = [(20 * k, 10 * i + 2, 20 * k + 3, 10 * i + 5, c) for i, c in enumerate(CLASSES) for k in range(1, 7)]
    mu, sd = fit_colour_model(f, seeds)
    assert np.isfinite(mu).all() and (sd > 0).all()
    assert len({tuple(m[-1]) for m in mu}) == 4              # every class has a colour of its own
