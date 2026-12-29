"""Surfaces told apart by samples: what every marked place looks like, together with its distance from the metal.

On many dies one class has several colours. Oxide of another thickness gives p+ another colour than below a contact, and
near a wire the field oxide is thicker than away from it. Every sample is therefore kept as a colour of its own, and a
pixel is asked which samples it looks like. The answer comes in two parts: p or n silicon, and diffusion or field.
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np

from .classes import CLASSES, ND, NF, PD, PF

STEPS = (8, 4, 4, 2)     # cells of the lookup table: lightness, a, b, px from the metal
FAR = 16                 # px; from here on the metal no longer matters
EITHER = {"N": (NF, ND), "P": (PF, PD), "?": (NF, PF, PD, ND)}      # samples of which only the type is known, or nothing
FLOOR = (30.0, 16.0, 16.0, 6.0)      # least variance of a sample: lightness, a, b, px


def metal_limit(lab, boxes, *, close=5, step=3, way=0.3):
    """(weights, limit): metal is where ``lab @ weights`` exceeds the limit. ``boxes`` are samples of bare silicon.

    The mix of lightness and tint is chosen that parts the metal best from the sample most like it. The limit lies nearer
    to that sample (``way`` of the distance), because the dark edge of a wire is darker than any silicon.
    Samples that were put on metal by mistake are left out: they are as bright as the brightest surface of the die.
    """
    light = cv2.morphologyEx(lab[..., 0], cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))       # metal is grainy
    q = [lab[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32) for x0, y0, x1, y1 in boxes]
    q = [v for v in q if len(v)]
    s = np.array([np.median(v, 0) for v in q])
    top, low = np.percentile(light[::step, ::step], 98), np.median(s[:, 0])
    fine = s[:, 0] < low + 0.7 * (top - low)
    s, q = s[fine], [v for v, k in zip(q, fine) if k]
    bright = cv2.erode((light > (s[:, 0].max() + top) / 2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    v = lab[::2, ::2][bright[::2, ::2]].astype(np.float32)
    if len(v) < 100:
        raise ValueError("no metal found that is brighter than the colour samples")
    m = np.median(v, 0)
    spread = lambda z: (1.48 * np.median(np.abs(z - np.median(z, 0)), 0)) ** 2                          # noqa: E731
    var = np.mean([spread(z) for z in q], 0) + spread(v) + 4
    mixes = [np.float32([1, a, b]) for a, b in itertools.product((-2, -1, -0.5, 0, 0.5, 1, 2), repeat=2)]
    d = max(mixes, key=lambda d: ((m - s) @ d).min() / np.sqrt((d * d * var).sum()))
    top = (s @ d).max()
    return d, float(top + way * (m @ d - top))


def learned_metal(lab, boxes, *, close=7, even=9):
    """(mask, likeness) of the metal, by ``metal_limit``; the likeness is above 0 where a pixel looks like metal.

    Grains at the edge of a wire would leave notches in the mask: most of ``even`` px around decide.
    """
    d, limit = metal_limit(lab, boxes)
    v = cv2.GaussianBlur(lab.astype(np.float32) @ d, (3, 3), 0)
    v = cv2.morphologyEx(v, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8)) - limit
    m = (v > 0).astype(np.uint8)
    return (cv2.medianBlur(m, even) if even else m), v


def colour_samples(lab, dist, metal, seeds, least=20):
    """[(classes, median, covariance)] of L, a, b and distance from metal, one for every marked place that is not metal."""
    out = []
    for x0, y0, x1, y1, c in seeds:
        q = slice(y0, y1), slice(x0, x1)
        k = metal[q] == 0
        if k.sum() >= least:
            v = np.c_[lab[q][k], np.minimum(dist[q][k], FAR)].astype(np.float64)
            out.append((EITHER.get(c) or (CLASSES.index(c),) if isinstance(c, str) else (int(c),), np.median(v, 0), np.cov(v.T) + np.diag(FLOOR)))
    return out


def told_by_samples(lab, dist, metal, seeds, only=None):
    """(n or p, diffusion or field, surprise, which) of every pixel: the first two from -1 to +1, 0 where samples of both kinds look like it.

    ``surprise`` is the distance to the nearest sample in standard deviations: much of it means that a sample is missing.
    ``which`` is the number of that sample. With ``only`` (one flag per sample) the others are left out.
    """
    s = colour_samples(lab, dist, metal, seeds)
    if only is not None:
        s = [v for v, k in zip(s, only) if k]
    axes = [(np.arange(0, n, k) + k / 2 - 0.5) for n, k in zip((256, 256, 256, FAR + 1), STEPS)]
    axes[3] = np.minimum(axes[3], FAR)
    shape = tuple(len(a) for a in axes)
    soft = cv2.GaussianBlur(lab, (3, 3), 0)
    at = np.ravel_multi_index((*(soft[..., i] // STEPS[i] for i in range(3)), (np.minimum(dist, FAR) // STEPS[3]).astype(int)), shape)
    used = np.flatnonzero(np.bincount(at.ravel(), minlength=int(np.prod(shape))))        # most colours do not occur at all
    place = np.zeros(int(np.prod(shape)), np.int32)
    place[used] = np.arange(len(used))
    at = place[at]
    cells = np.stack([a[i] for a, i in zip(axes, np.unravel_index(used, shape))], -1)
    like = np.full((4, len(cells)), -np.inf)
    near, which = np.full(len(cells), np.inf), np.zeros(len(cells), np.uint8)
    for i, (c, mu, cov) in enumerate(s):
        u = cells - mu
        z = ((u @ np.linalg.inv(cov)) * u).sum(1)
        which[z < near] = i
        near = np.minimum(near, z)
        for k in c:
            like[k] = np.logaddexp(like[k], -0.5 * z - 0.5 * np.linalg.slogdet(cov)[1])
    like -= like.max(0)
    p = np.exp(like)
    p /= p.sum(0)
    n, on = (2 * (p[NF] + p[ND]) - 1).astype(np.float32), (2 * (p[PD] + p[ND]) - 1).astype(np.float32)
    return n[at], on[at], np.sqrt(near).astype(np.float32)[at], which[at]
