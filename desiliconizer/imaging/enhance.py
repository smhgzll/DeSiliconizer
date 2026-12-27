"""Optional clean-up. The pipeline measures colour, so ``[preprocess]`` leaves both steps off by default."""
from __future__ import annotations

import cv2
import numpy as np


def metal_white(bgr):
    """Median colour (B, G, R) of the metal: the brightest well-filled peak of the lightness histogram."""
    light = cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2LAB)[..., 0]
    h = np.convolve(np.bincount(light.ravel(), minlength=256) / light.size, np.ones(9), "same")
    top = np.flatnonzero(h >= 0.03)
    if not len(top):
        return None
    k = int(top[-1])
    while k > 0 and h[k - 1] >= h[k]:
        k -= 1
    return np.median(bgr[::3, ::3][np.abs(light.astype(int) - k) <= 6], 0)


def brighten(bgr, *, white=247.0, enough=230.0):
    """Stretch a dark photograph until its metal is white. One gain per channel, so hues between areas stay apart.

    Photographs whose metal is bright already are returned unchanged.
    """
    m = metal_white(bgr)
    if m is None or m.min() >= enough:
        return bgr
    lut = np.clip(np.arange(256)[None] * (white / np.maximum(m, 40))[:, None], 0, 255).astype(np.uint8)
    return cv2.merge([cv2.LUT(c, lut[i]) for i, c in enumerate(cv2.split(bgr))])


def flatten_illumination(bgr, sigma=400):
    """Remove slow brightness changes across the die without touching local colour."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    k = 16
    small = cv2.resize(lab[..., 0], None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA).astype(np.float32)
    bg = cv2.GaussianBlur(small, (0, 0), sigma / k)
    bg = cv2.resize(bg, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    lab[..., 0] = np.clip(lab[..., 0].astype(np.float32) - bg + float(np.median(small)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise(bgr, strength=5):
    return cv2.bilateralFilter(bgr, 5, strength * 4, 3)


def local_contrast(bgr, clip=2.0, grid=16):
    """For viewing only: it changes brightness locally."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clip, (grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
