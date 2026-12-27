"""Align a second photograph of the same die to the reference image."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .enhance import brighten


@dataclass
class Alignment:
    matrix: np.ndarray       # 3x3, maps moving pixels to reference pixels
    inliers: int
    rms_px: float
    ok: bool
    note: str = ""


def _gray(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    return cv2.createCLAHE(3.0, (8, 8)).apply(g)


def _metal_picture(im):
    """The metal pattern as a soft black-and-white picture: it looks alike under any light."""
    if im.ndim != 3:
        return None
    light = cv2.GaussianBlur(cv2.cvtColor(brighten(im), cv2.COLOR_BGR2LAB)[..., 0], (3, 3), 0)
    m = (light > 212).astype(np.uint8)
    return cv2.GaussianBlur(m * 255, (0, 0), 1.2) if 0.05 < m.mean() < 0.7 else None


def _plausible(H, src, shape):
    """Two photographs of one die differ by scale, rotation and slight tilt. Returns a complaint or "".

    A transform that squeezes everything into one spot has tiny errors too, so errors alone
    prove nothing.
    """
    h, w = shape
    box = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
    q = cv2.perspectiveTransform(box, H)[0]
    if not np.isfinite(q).all():
        return "transform is degenerate"
    side = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1) / np.array([w, h, w, h])
    if side.min() <= 0 or side.max() / side.min() > 1.25 or not 0.02 < side.mean() < 50:
        return "transform is distorted, not just scaled and rotated"
    if np.ptp(src, axis=0).min() < 0.3 * min(w, h):
        return "matches cover only a small part of the image"
    return ""


def register(reference, moving, *, max_side=2400, features=16000, min_inliers=25) -> Alignment:
    """Align by the metal pattern where both images show it, by brightness otherwise.

    Each image is scaled on its own, so their sizes may differ.
    """
    def small(v):
        k = min(1.0, max_side / max(v.shape[:2]))
        return k, cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else v
    (kr, a), (km, b) = small(reference), small(moving)
    tries = [(_metal_picture(a), _metal_picture(b)), (_gray(a), _gray(b))]
    out = None
    for p, q in tries:
        if p is None or q is None:
            continue
        al = _match(p, q, kr, km, features, min_inliers)
        if out is None or (al.ok, al.inliers) > (out.ok, out.inliers):
            out = al
        if al.ok and al.inliers > 200:
            break
    return out


def _match(a, b, kr, km, features, min_inliers) -> Alignment:
    det = cv2.SIFT_create(features)
    (ka, da), (kb, db) = det.detectAndCompute(a, None), det.detectAndCompute(b, None)
    bad = lambda n, why: Alignment(np.eye(3), n, np.inf, False, why)                      # noqa: E731
    if da is None or db is None or min(len(ka), len(kb)) < min_inliers:
        return bad(0, "too few features")
    m = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64}).knnMatch(db, da, k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < min_inliers:
        return bad(len(good), "too few distinctive matches")
    src = np.float32([kb[g.queryIdx].pt for g in good])
    dst = np.float32([ka[g.trainIdx].pt for g in good])
    # Repeated cells give many wrong matches. A similarity has too few degrees of freedom to
    # fit them by accident; the homography only refines what agrees with it.
    A, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0, maxIters=50000, confidence=0.9999)
    if A is None or mask.sum() < min_inliers:
        return bad(0 if A is None else int(mask.sum()), "no consistent transform")
    near = np.hypot(*(src @ A[:, :2].T + A[:, 2] - dst).T) < 12
    H, mask = cv2.findHomography(src[near], dst[near], cv2.USAC_MAGSAC, 2.0, maxIters=20000, confidence=0.9999)
    if H is None:
        return bad(0, "no consistent transform")
    inl = mask.ravel() > 0
    s, d = src[near][inl], dst[near][inl]
    n = len(s)
    if n < min_inliers:
        return bad(n, "too few matches agree")
    why = _plausible(H, s, b.shape[:2])
    if why:
        return bad(n, why)
    e = cv2.perspectiveTransform(s[None], H)[0] - d
    H = np.diag([1 / kr, 1 / kr, 1.0]) @ H @ np.diag([km, km, 1.0])
    rms = float(np.sqrt((e ** 2).sum(1).mean()) / kr)
    ok = rms < 6 / kr
    return Alignment(H / H[2, 2], n, rms, ok, "" if ok else "weak alignment, check by eye")


def warp(moving, al: Alignment, shape):
    return cv2.warpPerspective(moving, al.matrix, (shape[1], shape[0]), flags=cv2.INTER_LINEAR)
