"""Stitching, alignment, clean-up and image scale."""
import cv2
import numpy as np

from desiliconizer import technology
from desiliconizer.cli import main
from desiliconizer.imaging.enhance import flatten_illumination
from desiliconizer.imaging.features import compute_features, wire_width
from desiliconizer.imaging.register import register
from desiliconizer.imaging.stitch import stitch
from desiliconizer.pipeline import run, scale_problem
from desiliconizer.project import Annotations, Project
from desiliconizer.verify import lvs


def exact(die, r):
    dev, fixed = lvs.from_design(r.design)
    return lvs.isomorphic(dev, die.transistors, fixed_a=fixed, fixed_b=lvs.RAILS) is not None


def tiles_of(im, w, h, overlap, jitter, rng):
    """Cut an image into overlapping fields whose stage position is only roughly known."""
    H, W = im.shape[:2]
    sx, sy = int(w * (1 - overlap)), int(h * (1 - overlap))
    grid, true = [], {}
    for r in range((H - h - jitter) // sy + 1):
        row = []
        for c in range((W - w - jitter) // sx + 1):
            x, y = c * sx + int(rng.integers(0, jitter + 1)), r * sy + int(rng.integers(0, jitter + 1))
            row.append(im[y:y + h, x:x + w].copy())
            true[r, c] = (x, y)
        grid.append(row)
    return grid, true


def test_stitch_finds_true_positions(synth):
    die, _ = synth("counter")
    rng = np.random.default_rng(1)
    grid, true = tiles_of(die.image, 420, 360, 0.25, 12, rng)
    for row in grid:                                         # fields differ in noise
        for im in row:
            im[:] = np.clip(im + rng.normal(0, 2, im.shape), 0, 255).astype(np.uint8)
    assert len(true) >= 6
    out, pos, weak = stitch(grid, 0.25)
    x0, y0 = min(p[0] for p in true.values()), min(p[1] for p in true.values())
    err = [max(abs(pos[k][0] - (x - x0)), abs(pos[k][1] - (y - y0))) for k, (x, y) in true.items()]
    assert not weak and max(err) <= 1
    part = die.image[y0:y0 + out.shape[0], x0:x0 + out.shape[1]]
    m = out.sum(2) > 0
    assert np.abs(out[m].astype(int) - part[m]).mean() < 4


def test_stitch_reports_fields_without_common_content():
    rng = np.random.default_rng(0)
    a, b = (cv2.GaussianBlur(rng.integers(0, 255, (200, 200, 3), np.uint8), (0, 0), 3) for _ in range(2))
    assert stitch([[a, b]], 0.2)[2]


def test_register_recovers_rotation_and_scale(synth):
    die, _ = synth("lfsr")
    h, w = die.image.shape[:2]
    A = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), 2.0, 0.9), [0, 0, 1]])
    moved = cv2.warpPerspective(die.image, A, (w, h))
    al = register(die.image, moved)
    p = np.float32([[[100, 100], [w - 100, 100], [w - 100, h - 100], [w / 2, h / 2]]])
    back = cv2.perspectiveTransform(cv2.perspectiveTransform(p, A), al.matrix)
    assert al.ok and np.abs(back - p).max() < 1.0


def test_register_refuses_another_chip(synth):
    rng = np.random.default_rng(0)
    other = cv2.GaussianBlur(rng.integers(0, 255, (900, 900, 3), np.uint8), (0, 0), 4)
    assert not register(synth("gates")[0].image, other).ok


def test_second_layer_image_is_aligned_and_used(synth, tmp_path):
    """A shifted photo of the metal alone; the netlist must stay exact."""
    die, _ = synth("gates")
    h, w = die.image.shape[:2]
    shift = np.float32([[1, 0, 9], [0, 1, -6]])
    cv2.imwrite(str(tmp_path / "die.png"), die.image)
    cv2.imwrite(str(tmp_path / "metal.png"), cv2.warpAffine(die.image, shift, (w, h), borderMode=cv2.BORDER_REPLICATE))
    said = []
    p = Project(tmp_path, "two", {"top": "die.png", "metal": "metal.png"}, annotations=Annotations(seeds=die.seeds)).save()
    r = run(p, lambda f, s, t: said.append(t))
    assert any(t.startswith("metal: aligned") for t in said) and exact(die, r)


def test_flatten_removes_uneven_light(synth):
    die, _ = synth("counter")
    h, w = die.image.shape[:2]
    lab = cv2.cvtColor(die.image, cv2.COLOR_BGR2LAB)
    lab[..., 0] = np.clip(lab[..., 0] - np.linspace(0, 40, w)[None], 0, 255).astype(np.uint8)
    dim = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    light = lambda v: np.array([np.median(cv2.cvtColor(q, cv2.COLOR_BGR2LAB)[..., 0]) for q in np.array_split(v, 6, axis=1)])      # noqa: E731
    before, after = (light(v) - light(die.image) for v in (dim, flatten_illumination(dim, 150)))
    assert np.ptp(before) > 25 and np.ptp(after) < 0.5 * np.ptp(before)


def test_scale_check(synth):
    tech = technology.load("metalgate_cmos")
    im = synth("shift")[0].image
    f = compute_features(im)
    assert 15 <= wire_width(f.metal) <= 19 and scale_problem(tech, f.metal) is None
    small = compute_features(cv2.resize(im, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA))
    assert "--resize" in scale_problem(tech, small.metal)


def test_new_can_resize(synth, tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), synth("gates")[0].image)
    main(["new", str(tmp_path / "p"), str(tmp_path / "a.png"), "--resize", "0.5", "--scale", "0.2"])
    p = Project.load(tmp_path / "p")
    a, b = cv2.imread(str(tmp_path / "a.png")), cv2.imread(str(p.image_path("top")))
    assert abs(b.shape[0] - a.shape[0] / 2) <= 1 and p.um_per_px == 0.4 and not p.check_images()
