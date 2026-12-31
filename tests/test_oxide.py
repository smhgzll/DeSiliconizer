"""The oxide below and beside metal: how lines are judged there, and what metal drawn as a gate tells."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from desiliconizer.segmentation import metalgate, oxide
from desiliconizer.segmentation.tiles import find_runs

DRAWN = (16, 28)


def bars(*spec, shape=(240, 400)):
    """Metal: upright bars (x, width, length)."""
    metal = np.zeros(shape, np.uint8)
    for x, w, long in spec:
        metal[20:20 + long, x:x + w] = 1
    return metal


def test_long_metal_as_wide_as_a_gate_is_one():
    metal = bars((20, 12, 200), (80, 20, 200), (140, 20, 50), (220, 60, 200), (330, 22, 90))
    gates = oxide.drawn_as_gates(metal, DRAWN)
    assert [bool(gates[60, x]) for x in (26, 90, 150, 250, 340)] == [False, True, False, False, True]      # wire, gate, short, pad, gate
    assert not gates[metal == 0].any()


def test_a_gate_with_a_wire_leading_to_it_ends_where_the_wire_begins():
    metal = bars((80, 20, 120))
    metal[140:230, 84:96] = 1
    gates = oxide.drawn_as_gates(metal, DRAWN)
    assert gates[100, 90] and not gates[200, 90]


def crossing(dark, wide):
    """A bar of metal between two regions, with a line of the given darkness and width along its left side."""
    metal, light = np.zeros((60, 80), np.uint8), np.full((60, 80), 130, np.uint8)
    metal[:, 30:50] = 1
    light[:, 30:50] = 230
    light[:, 30 - wide:30] = dark
    tiles = np.zeros(metal.shape, np.int32)
    tiles[:, 5:22], tiles[:, 52:75] = 1, 2
    return light, metal, tiles


def test_a_narrow_shadow_and_an_edge_differ_as_a_whole_only():
    seen = {}
    for name, wide in (("shadow", 3), ("edge", 7)):
        light, metal, tiles = crossing(50, wide)
        runs = find_runs(tiles, metal)
        at = oxide.over_metal(runs)
        assert len(at) == 1
        seen[name] = [oxide.beside_darkness(light, metal, runs, at, mean=mean)[0, 0] for mean in (False, True)]
    assert abs(seen["shadow"][0] - seen["edge"][0]) < 3
    assert seen["shadow"][1] > seen["edge"][1] + 15


@pytest.mark.parametrize("mean", [False, True])
def test_metal_with_a_line_beside_it_lies_on_the_other_side_of_the_step(mean):
    light, metal, tiles = crossing(40, 7)
    light[:, 50:57] = 40
    tiles[:, 50:57] = 0
    for thick, sign in ((1.0, -1), (-1.0, 1)):
        out, _ = oxide.around_metal(light, np.array([0, thick, thick]), tiles, metal, black=75 if mean else 50, mean=mean)
        assert np.sign(out[30, 40]) == sign


def strips(*, line=74, black=78):
    """Four strips of a colour of their own, two beside either gate, in open field; the lines around them tell next to nothing."""
    H, W = 300, 420
    lab = np.zeros((H, W, 3), np.float32)
    lab[:] = 120, 120, 130
    tiles, metal = np.ones((H, W), np.int32), np.zeros((H, W), np.uint8)
    which = np.zeros((H, W), np.int64)
    n = 1
    for x in (80, 260):
        metal[60:240, x:x + 20] = 1
        lab[60:240, x:x + 20] = 230, 128, 128
        tiles[56:244, x - 24:x + 44] = 0
        lab[56:244, x - 24:x - 20], lab[56:244, x + 40:x + 44] = (line, 128, 128), (line, 128, 128)
        for a in (x - 20, x + 22):
            n += 1
            tiles[60:240, a:a + 18] = n
            which[60:240, a:a + 18] = 1
            lab[60:240, a:a + 18] = 125, 160, 115
    stats = np.zeros((n + 1, 5), int)
    for i in range(1, n + 1):
        y, x = np.nonzero(tiles == i)
        stats[i] = x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1, len(x)
    samples = [("a", np.array([120.0, 120, 130]), np.eye(3) * 9), ("b", np.array([125.0, 160, 115]), np.eye(3) * 9)]
    runs = find_runs(tiles, metal)
    return lambda gates: oxide.thickness(lab[..., 0].astype(np.uint8), metal, tiles, stats, runs, which, tiles > 0, samples, black=black, by_metal=60, gates=gates)[1], metal


def test_what_faces_a_gate_without_a_black_line_is_thin():
    thick, metal = strips()
    assert (thick(oxide.drawn_as_gates(metal, DRAWN))[2:] < -0.5).all()
    assert thick(oxide.drawn_as_gates(metal, DRAWN))[1] > 0.5                              # the open field stays what it is
    assert (thick(None)[2:] > thick(oxide.drawn_as_gates(metal, DRAWN))[2:] + 0.3).all()


def test_a_broad_black_border_is_the_edge_of_an_opening_too():
    """A strip in a deep opening: the slope around it is as broad as a wire, and nothing else lies beside it."""
    H, W = 200, 260
    light, tiles, which = np.full((H, W), 120, np.uint8), np.ones((H, W), np.int32), np.zeros((H, W), np.int64)
    light[40:160, 60:130], tiles[40:160, 60:130] = 18, 0
    light[66:134, 86:104], tiles[66:134, 86:104], which[66:134, 86:104] = 125, 2, 1
    metal = np.zeros((H, W), np.uint8)
    stats = np.array([(0, 0, 0, 0, 0), (0, 0, W, H, int((tiles == 1).sum())), (86, 66, 18, 68, 18 * 68)])
    samples = [("a", np.array([120.0, 120, 130]), np.eye(3) * 9), ("b", np.array([125.0, 160, 115]), np.eye(3) * 9)]
    read = lambda **q: oxide.thickness(light, metal, tiles, stats, find_runs(tiles, metal), which, tiles > 0, samples, by_metal=None, largest=1, **q)[1]      # noqa: E731
    assert read()[1] > 0.4 and read()[2] < -0.5
    assert read(widest=16)[2] > -0.1


@pytest.mark.parametrize("best", [oxide.Shadow(50.0, False), oxide.Shadow(86.0, True)])
def test_the_shadow_is_taken_with_which_the_gates_lie_over_thin_oxide(monkeypatch, best):
    metal = bars(*[(20 + 40 * k, 20, 200) for k in range(8)], shape=(240, 400))
    f = SimpleNamespace(shape=metal.shape, metal=metal)
    gates = metal > 0

    def with_gates(f, thickness, tiles, rim, shadow, part):
        opened = np.where(gates, 1.0, 0.0)
        opened[:200 if shadow == best else 90] = -1.0
        between = 60 if shadow.level > 90 else 2                                            # widths that no one draws
        return None, opened[part], gates, np.r_[np.full(300, 12), np.full(200, 20), np.full(between, 16)]
    monkeypatch.setattr(metalgate, "_with_gates", with_gates)
    found = metalgate._shadow_of_metal(f, None, None, None)
    assert (found.level, found.mean) == (best.level, best.mean)


def test_a_photograph_that_shows_no_gates_keeps_the_usual_shadow(monkeypatch):
    f = SimpleNamespace(shape=(240, 400), metal=bars((20, 12, 200)))
    monkeypatch.setattr(metalgate, "_with_gates", lambda *a: (None, np.zeros((240, 400)), None, None))
    assert metalgate._shadow_of_metal(f, None, None, None) == oxide.Shadow()


def test_without_thin_oxide_nobody_asks_for_gates():
    light = cv2.GaussianBlur(crossing(60, 5)[0], (3, 3), 0)
    metal, tiles = crossing(60, 5)[1:]
    opened, thinner = oxide.around_metal(light, np.ones(3), tiles, metal, black=30)
    assert (opened[metal > 0] > 0).all() and (thinner[metal > 0] > 0).all()
