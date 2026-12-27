"""What kind of outline is this?

A diffusion and a well look alike next to their outlines, and a block of regions read the
wrong way round (n for p, field for diffusion) fits together inside just as well. At its
rim it does not: there the outline of a well would have to be that of a diffusion, or the
other way round. The two are different steps in the oxide, so their profiles differ.

What each kind looks like is learnt from the die itself, from a first reading of all
regions. Every outline is judged by what was learnt elsewhere on the die, so a misread
block does not confirm itself, and the weight of the evidence is set on held-out outlines.
"""
from __future__ import annotations

import cv2
import numpy as np

from .classes import ND, NF, PD, PF

KINDS = (NF, PF), (NF, PD), (ND, PF)          # well, p+ and n+ diffusion; the n-looking side first
HALF = 9                                      # px of the profile on either side
MOVE = 900                                    # px, size of the squares that are learnt from or judged together
FOLDS = 5


def profiles(runs, metal, photos, *, longest_gap=14, least=10, clear=5):
    """Mean profiles across all bare outlines, from region ``a`` to ``b``: (index into runs, profiles, px)."""
    dist = cv2.distanceTransform((metal == 0).astype(np.uint8), cv2.DIST_L2, 3)
    r = runs
    idx, out, px = [], [], []
    h, w = metal.shape
    for i in np.flatnonzero((r.a != r.b) & (r.metal == 0) & (r.e - r.s <= longest_gap) & (r.p1 - r.p0 >= least + 4)):
        c, p0, p1 = (int(r.s[i]) + int(r.e[i]) + 1) // 2, int(r.p0[i]) + 2, int(r.p1[i]) - 1
        if c < HALF or c + HALF + 1 > (h if r.axis[i] == 0 else w):
            continue
        cut = (slice(c - HALF, c + HALF + 1), slice(p0, p1))
        across = (lambda q: q[cut]) if r.axis[i] == 0 else (lambda q: q[cut[::-1]].swapaxes(0, 1))
        ok = (across(dist) > clear).all(0)
        if ok.sum() < least:
            continue
        idx.append(i)
        px.append(int(ok.sum()))
        out.append(np.concatenate([across(q)[:, ok].astype(np.float32).mean(1) for q in photos], 1))
    return np.array(idx, int), np.array(out), np.array(px, float)


def _learn(x, kind, w):
    mean = [np.average(x[kind == k], 0, w[kind == k]) for k in range(len(KINDS))]
    cov = sum(np.cov(x[kind == k].T, aweights=w[kind == k]) for k in range(len(KINDS))) / len(KINDS)
    cov += np.eye(len(cov)) * np.trace(cov) / len(cov) * 0.05
    return mean, np.linalg.inv(cov)


def outline_evidence(runs, label, metal, photos, *, least_lines=60, cap=4.0):
    """Log-odds of all pairs of classes at the outlines between regions: (a, b, tables[4, 4]).

    ``label`` is a first reading of the regions, ``photos`` images in Lab colours. Nothing is
    returned if the die has too few outlines of one kind to learn from.
    """
    none = np.zeros(0, int), np.zeros(0, int), np.zeros((0, 4, 4))
    idx, prof, px = profiles(runs, metal, photos)
    if not len(idx):
        return none
    a, b = runs.a[idx], runs.b[idx]
    both = np.stack([prof, prof[:, ::-1]], 1).reshape(len(prof), 2, -1)             # read from a to b, and from b to a
    kind, way = np.full(len(idx), -1), np.zeros(len(idx), int)
    for k, (n, p) in enumerate(KINDS):
        for turned, (u, v) in enumerate(((n, p), (p, n))):
            hit = (label[a] == u) & (label[b] == v)
            kind[hit], way[hit] = k, turned
    if np.bincount(kind[kind >= 0], minlength=len(KINDS)).min() < least_lines:
        return none
    ax, mid, pos = runs.axis[idx], (runs.s[idx] + runs.e[idx]) // 2, (runs.p0[idx] + runs.p1[idx]) // 2
    x, y = np.where(ax == 0, pos, mid), np.where(ax == 0, mid, pos)
    fold = ((x // MOVE) * 7 + (y // MOVE) * 3) % FOLDS
    seen = both[np.arange(len(idx)), way]
    w = np.minimum(px, 60)
    like = np.zeros((len(idx), 2, len(KINDS)))
    for g in np.unique(fold):
        t = (kind >= 0) & (fold != g)
        if np.bincount(kind[t], minlength=len(KINDS)).min() < least_lines // 2:
            return none
        mean, inv = _learn(seen[t], kind[t], w[t])
        for k, m in enumerate(mean):
            z = both[fold == g] - m
            like[fold == g, :, k] = -0.5 * np.einsum("nij,jk,nik->ni", z, inv, z)

    def odds(weight):
        q = like.reshape(len(like), -1) * weight
        q = q - q.max(1, keepdims=True)
        return q - np.log(np.exp(q).sum(1, keepdims=True)) + np.log(q.shape[1])
    known = np.flatnonzero(kind >= 0)
    truth = way[known] * len(KINDS) + kind[known]
    weight = max((0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0), key=lambda t: np.average(odds(t)[known, truth], weights=w[known]))
    q = np.clip(odds(weight), -cap, cap).reshape(len(idx), 2, -1)
    table = np.zeros((len(idx), 4, 4))
    for k, (n, p) in enumerate(KINDS):
        table[:, n, p], table[:, p, n] = q[:, 0, k], q[:, 1, k]
    return a, b, table
