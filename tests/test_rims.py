"""Contacts told by what lies beside the metal: the model of rims.py, and wires that stop inside a strip."""
import numpy as np
import pytest

from desiliconizer.extract import rims
from desiliconizer.extract.metalgate import Site, stops_inside
from desiliconizer.segmentation.metalgate import NF, PD

FIELD, STRIP, METAL, BLACK, THIN = (120, 118, 122), (105, 140, 130), (225, 128, 128), (25, 128, 128), (150, 165, 160)


def die(n=16, seed=0):
    """Vertical wires; every second one passes an opening of the oxide: a black rim with thin oxide inside. (lab, labels, boxes)"""
    rng = np.random.default_rng(seed)
    lab = np.full((900, 60 * n + 40, 3), FIELD, np.float32)
    ml = np.zeros(lab.shape[:2], np.int32)
    open_, closed = [], []
    for i in range(n):
        x = 40 + 60 * i
        for k in range(8):
            y = 40 + 105 * k
            if i % 2:
                lab[y - 9:y + 59, x - 9:x + 24] = BLACK
                lab[y - 5:y + 55, x - 5:x + 20] = THIN
            else:                                            # the edge of something else runs along the wire, farther away
                lab[y:y + 50, x + 26:x + 29] = BLACK
            (open_ if i % 2 else closed).append(((x, y, x + 15, y + 50), i + 1, 1))
        lab[:, x:x + 15] = METAL
        ml[:, x:x + 15] = i + 1
    return np.clip(lab + rng.normal(0, 4, lab.shape), 0, 255).astype(np.uint8), ml, open_, closed


def test_learns_the_look_of_an_opening_from_the_photograph_itself():
    lab, ml, open_, closed = die(24)
    opened = np.zeros(ml.shape, np.float32)                  # nothing known: no plain wire is added to the examples
    score = rims.learn(lab, (ml > 0).astype(np.uint8), ml, opened, open_[1::2] + open_[::4], closed[1::2] + closed[::4])
    assert score is not None
    assert np.mean([score(*p) > 0 for p in open_[2::4]]) > 0.95          # held back
    assert np.mean([score(*p) < 0 for p in closed[2::4]]) > 0.95


def test_the_model_does_not_depend_on_the_direction_of_the_wire():
    lab, ml, open_, closed = die()
    turned = lab.transpose(1, 0, 2).copy()
    for (b, m, _) in (open_[0], closed[0]):
        assert np.allclose(rims.look(lab.astype(np.float32), ml, b, m, 1), rims.look(turned.astype(np.float32), ml.T.copy(), (b[1], b[0], b[3], b[2]), m, 0))


def test_too_few_examples_teach_nothing():
    lab, ml, open_, closed = die()
    assert rims.learn(lab, (ml > 0).astype(np.uint8), ml, np.zeros(ml.shape, np.float32), open_[:10], closed) is None


def test_nothing_is_said_where_other_metal_hides_both_sides():
    lab, ml, open_, _ = die()
    b, m, axis = open_[0]
    ml[(ml != m)] = 99
    assert rims.look(lab.astype(np.float32), ml, b, m, axis) is None


def crossing(stop, bend=False):
    """A strip of p+ in field with a wire that runs down from above and stops at row ``stop``."""
    tiles = np.ones((200, 200), np.int32)
    tiles[60:140, 40:160] = 2
    ml = np.zeros_like(tiles)
    ml[:stop, 92:107] = 7
    if bend:
        ml[stop - 15:stop, 92:190] = 7
    tiles[ml > 0] = 0
    lab = np.array([NF, NF, PD])
    return tiles, lab, ml, Site("cross", 7, 2, 2, (92, 60, 107, min(stop, 140)), 1, (0, 0), (False, False), 0.9)


def test_a_wire_that_stops_inside_a_strip_is_a_contact():
    assert stops_inside(*crossing(105))


@pytest.mark.parametrize("stop, bend", [(200, False), (141, False), (105, True)])
def test_a_wire_that_goes_on_or_ends_behind_the_strip_or_bends_is_none(stop, bend):
    assert not stops_inside(*crossing(stop, bend))
