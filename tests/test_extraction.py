"""Image to netlist, against dies whose netlist is known."""
import numpy as np
import pytest

from desiliconizer.segmentation.tiles import make_tiles
from desiliconizer.verify import lvs


@pytest.mark.parametrize("name", ["gates", "shift", "counter", "lfsr"])
def test_netlist_is_exact(synth, name):
    die, r = synth(name)
    dev, fixed = lvs.from_design(r.design)
    assert len(dev) == len(die.transistors)
    assert lvs.isomorphic(dev, die.transistors, fixed_a=fixed, fixed_b=lvs.RAILS) is not None


@pytest.mark.parametrize("name,seed,noise", [("gates", 3, 4.0), ("shift", 3, 4.0), ("gates", 1, 2.5), ("counter", 1, 2.5), ("counter", 2, 4.0)])
def test_other_noise(synth, name, seed, noise):
    die, r = synth(name, seed=seed, noise=noise)
    dev, fixed = lvs.from_design(r.design)
    assert lvs.isomorphic(dev, die.transistors, fixed_a=fixed, fixed_b=lvs.RAILS) is not None


def test_every_device_has_evidence(synth):
    _, r = synth("lfsr")
    for t in r.design.transistors:
        assert t.ev.source in ("image", "repair", "manual") and 0 < t.ev.conf <= 1 and t.bbox[2] > t.bbox[0]


def test_lvs_notices_a_swapped_net(synth):
    die, r = synth("gates")
    dev, fixed = lvs.from_design(r.design)
    broken = [list(q) for q in die.transistors]
    broken[0][1], broken[-1][1] = broken[-1][1], broken[0][1]
    assert lvs.isomorphic(dev, [tuple(q) for q in broken], fixed_a=fixed, fixed_b=lvs.RAILS) is None


def test_a_narrow_passage_joins_a_region_and_an_outline_does_not():
    metal, ridge = np.zeros((60, 160), np.uint8), np.zeros((60, 160), np.uint8)
    metal[:20, 60:80] = metal[23:, 60:80] = 1                # a passage 3 px high, below the opening used for tiles
    ridge[:, 118:125] = 40
    t, _, links = make_tiles(metal, ridge)
    a, b, c = t[40, 20], t[40, 100], t[40, 145]
    assert len({a, b, c, 0}) == 4 and links[a] == links[b] != links[c]
