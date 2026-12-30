"""Was the oxide opened below this piece of metal? A small model that every photograph trains on itself.

A contact and a gate lie in an opening of the thick oxide; its rim is a black line close to the metal, often with a bright
strip of thin oxide in between. A wire over thick oxide has nothing of the kind beside it, but the edge of a diffusion or
of a well that runs along the wire looks much alike, and how much differs from photograph to photograph. So the look is not
given: the model learns it from places of the same photograph of which the drawing rules are sure, gates and metal that ends
inside a strip or in a window on one hand, crossings and lengths of wire over thick oxide on the other. No other chip is involved.

On the CD4046, for which a photograph without metal shows the truth, the rules find 410 windows of which 225 are open; with the
model 203 of these stay, and 34 of the 185 others. Of 39 contacts that rest on it alone 34 are real. They are marked as inferred.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..segmentation.channels import straight_bars

FAR = 16                    # px beside the metal that are looked at
PIECE = 36                  # px of wire that make one example
MOST = 900                  # examples of plain wire
LEAST = 60                  # examples of either kind, below that nothing is learned
SURE_OPEN = 0.0             # a narrow wire over a strip with at least this score is a contact
LED_OPEN = 0.5              # and a stretch of narrow wire where the outlines told of nothing
LINED = -0.5                # the same where dark lines run across the metal at both ends of the strip, if they tell on this photograph
# Scores below which a contact is given up, by what else speaks for it: a window in the oxide that the program found, one read
# with samples that the user gave, dark metal, metal that ends in an opening, a wire that stops at the strip.
AGAINST = {"window": 0.0, "shown": -0.6, "dark": -0.2, "end": -0.4, "stop": -0.6}


def beside(soft, ml, box, m, axis, side, *, most=60, least=4):
    """The median colour at 1 to ``FAR`` px beside metal ``m``, as one row: lightness, a, b. None if other metal is too near."""
    x0, y0, x1, y1 = box if axis == 1 else (box[1], box[0], box[3], box[2])
    M, L = (ml, soft) if axis == 1 else (ml.T, soft.transpose(1, 0, 2))
    x0, y0, x1, y1 = max(x0 - 4, 0), max(y0, 0), min(x1 + 4, M.shape[1]), min(y1, M.shape[0])
    rows = np.arange(y0, y1)[::max((y1 - y0) // most, 1)]
    on = M[rows, x0:x1] == m
    rows, on = rows[on.any(1)], on[on.any(1)]
    edge = x0 + (on.argmax(1) if side < 0 else on.shape[1] - 1 - on[:, ::-1].argmax(1))
    at = edge[:, None] + side * np.arange(1, FAR + 1)
    ok = (at.min(1, initial=0) >= 0) & (at.max(1, initial=0) < M.shape[1])
    if ok.sum() < least:
        return None
    rows, at = rows[ok, None], at[ok]
    v = L[rows, at].astype(np.float32)
    other = M[rows, at] > 0
    v[np.maximum.accumulate(other | np.c_[other[:, 1:], other[:, -1:]], 1)] = np.nan       # the edge of a wire is blurred
    known = ~np.isnan(v[..., 0]).all(0)
    if known.sum() < 5:
        return None
    v = np.nanmedian(v[:, known], 0)
    return np.concatenate([np.interp(np.arange(FAR), np.flatnonzero(known), v[:, c]) for c in range(3)])


def look(soft, ml, box, m, axis):
    """Both sides together, the darker one first; the one that can be seen twice if the other cannot; None if neither can."""
    a, b = (beside(soft, ml, box, m, axis, s) for s in (-1, 1))
    if a is None or b is None:
        a = b = a if a is not None else b
    if a is None:
        return None
    return np.concatenate([b, a] if a[:FAR].mean() > b[:FAR].mean() else [a, b])


def stops(ml, box, m, *, grow=10, far=9, sides=3):
    """Is this the end of a wire, or a pad: does metal ``m`` go on beyond at most one side of the box?"""
    x0, y0, x1, y1 = box
    n = 0
    for q in ((slice(max(y0 - grow - far, 0), max(y0 - grow, 1)), slice(x0, x1)), (slice(y1 + grow, y1 + grow + far), slice(x0, x1)),
              (slice(y0, y1), slice(max(x0 - grow - far, 0), max(x0 - grow, 1))), (slice(y0, y1), slice(x1 + grow, x1 + grow + far))):
        n += not ml[q].size or (ml[q] == m).mean() < 0.05
    return n >= sides


class Kernel:
    """Regularised least squares on -1 and +1 with a Gaussian kernel; both kinds weigh the same however many there are."""

    def __init__(self, X, y, *, ridge=1.0):
        self.mean, self.sd = X.mean(0), X.std(0) + 3         # 3 levels: what does not change at all must not count much
        self.X = (X - self.mean) / self.sd
        share = np.where(y, y.mean(), 1 - y.mean())
        self.a = np.linalg.solve(self._alike(self.X) + np.diag(2 * ridge * share), np.where(y, 1.0, -1.0))

    def _alike(self, Q):
        d = (Q ** 2).sum(1)[:, None] + (self.X ** 2).sum(1)[None] - 2 * Q @ self.X.T
        return np.exp(-np.maximum(d, 0) / self.X.shape[1])

    def __call__(self, Q):
        return self._alike((np.asarray(Q) - self.mean) / self.sd) @ self.a


def plain_wire(metal, ml, opened, *, limit=0.35):
    """[(box, metal, axis)] of straight pieces of wire over thick oxide."""
    out = []
    for bar in straight_bars(metal):
        for k in range(0, len(bar.low) - PIECE + 1, PIECE):
            lo, hi, y = int(np.median(bar.low[k:k + PIECE])), int(np.median(bar.high[k:k + PIECE])) + 1, int(bar.start + k)
            box = (lo, y, hi, y + PIECE) if bar.along == 1 else (y, lo, y + PIECE, hi)
            q = slice(box[1], box[3]), slice(box[0], box[2])
            ids = ml[q][ml[q] > 0]
            if not len(ids):
                continue
            m = int(np.bincount(ids).argmax())
            v = opened[q][(ml[q] == m) & (opened[q] != 0)]
            if len(v) and v.mean() > limit:
                out.append((box, m, int(bar.along == 1)))
    return out


def learn(lab, metal, ml, opened, open_, closed):
    """A function from (box, metal, axis) to a score, above 0 for metal in an opening; None if there is too little to learn from.

    ``open_`` and ``closed``: such places of which the rules are sure."""
    soft = cv2.GaussianBlur(lab, (3, 3), 0)
    wire = plain_wire(metal, ml, opened)
    np.random.default_rng(0).shuffle(wire)
    X = [[q for q in (look(soft, ml, *p) for p in places) if q is not None] for places in (open_, closed + wire[:MOST])]
    if min(map(len, X)) < LEAST:
        return None
    model = Kernel(np.array(X[0] + X[1]), np.arange(len(X[0]) + len(X[1])) < len(X[0]))

    return Judge(model, soft, ml)


class Judge:
    """What ``learn`` returns: scores one place, or all pieces of a straight wire at once."""

    def __init__(self, model, soft, ml):
        self.model, self.soft, self.ml = model, soft, ml

    def __call__(self, box, m, axis):
        q = look(self.soft, self.ml, box, m, axis)
        return 0.0 if q is None else float(self.model(q[None])[0])

    def pieces(self, bar, length, step):
        """The scores of the pieces of a bar that begin at 0, ``step``, 2 * ``step`` ..., as ``beside`` and ``look`` would see them."""
        M, L = (self.ml, self.soft) if bar.along == 1 else (self.ml.T, self.soft.transpose(1, 0, 2))
        rows = np.arange(bar.start, bar.start + len(bar.low))[:, None]
        sides, seen = [], []
        for edge, way in ((bar.low, -1), (bar.high, 1)):
            for _ in range(4):                               # a bar may lie a little inside its metal
                edge = edge + way * (M[rows[:, 0], np.clip(edge + way, 0, M.shape[1] - 1)] > 0)
            at = edge[:, None] + way * np.arange(1, FAR + 1)
            inside = (at >= 0) & (at < M.shape[1])
            at = np.clip(at, 0, M.shape[1] - 1)
            other = M[rows, at] > 0
            v = L[rows, at].astype(np.float32)
            v[np.maximum.accumulate(other | np.c_[other[:, 1:], other[:, -1:]], 1) | ~inside.all(1, keepdims=True)] = np.nan
            v = np.lib.stride_tricks.sliding_window_view(v, length, 0)[::step]                    # pieces, px beside, colour, rows
            v = np.sort(v, -1)                                                                    # NaN goes to the end
            n = (~np.isnan(v)).sum(-1)
            lower, upper = (np.take_along_axis(v, np.maximum(q, 0)[..., None], -1)[..., 0] for q in ((n - 1) // 2, n // 2))
            v = np.where(n > 0, (lower + upper) / 2, np.nan)
            known = ~np.isnan(v[..., 0])
            for i in np.flatnonzero(~known.all(1) & (known.sum(1) >= 5)):
                v[i] = np.stack([np.interp(np.arange(FAR), np.flatnonzero(known[i]), v[i, known[i], c]) for c in range(3)], 1)
            sides.append(v.transpose(0, 2, 1).reshape(len(v), -1))
            seen.append(known.sum(1) >= 5)
        a, b = (np.where(ok[:, None], v, w) for v, w, ok in ((sides[0], sides[1], seen[0]), (sides[1], sides[0], seen[1])))
        dark = a[:, :FAR].mean(1) > b[:, :FAR].mean(1)
        Q, any_ = np.where(dark[:, None], np.c_[b, a], np.c_[a, b]), seen[0] | seen[1]
        out = np.zeros(len(Q))
        if any_.any():
            out[any_] = self.model(Q[any_])
        return out


def led_along(score, metal, ml, *, piece=24, step=12, enough=LED_OPEN, least=2):
    """[(metal, box, axis, score)] of the stretches of straight wire that look opened to the model, wherever they are.

    ``score``: from ``learn``. At least ``least`` pieces in a row have to agree."""
    out = []
    for bar in straight_bars(metal):
        if len(bar.low) < piece:
            continue
        v, boxes, ids = score.pieces(bar, piece, step), [], []
        for k in range(0, len(bar.low) - piece + 1, step):
            lo, hi, y = int(np.median(bar.low[k:k + piece])), int(np.median(bar.high[k:k + piece])) + 1, int(bar.start + k)
            on = ml[y:y + piece, lo:hi] if bar.along == 1 else ml[lo:hi, y:y + piece]
            on = on[on > 0]
            boxes.append((lo, y, hi, y + piece) if bar.along == 1 else (y, lo, y + piece, hi))
            ids.append(int(np.bincount(on).argmax()) if len(on) else 0)
        v = np.where(ids, v, -1.0)
        k = 0
        while k < len(v):
            n = k
            while n < len(v) and v[n] >= enough and ids[n] == ids[k]:
                n += 1
            if n - k >= least:
                q = np.array(boxes[k:n])
                out.append((ids[k], (*(int(z) for z in q[:, :2].min(0)), *(int(z) for z in q[:, 2:].max(0))), int(bar.along == 1), float(np.mean(v[k:n]))))
            k = max(n, k + 1)
    return out
