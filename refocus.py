"""
src/refocus.py

Baseline planar light-field refocusing (shift-and-add / synthetic aperture).

Given a light field LF[v,u,y,x,c], refocus by translating each sub-aperture view
and averaging them with optional aperture weights over (v,u).

Coordinate convention:
- u increases left->right across the angular grid, v increases top->bottom.
- Center view indices (u0, v0) default to (U//2, V//2).
- For a given alpha, we shift each view by:
    tx = alpha * (u - u0)
    ty = alpha * (v - v0)

If your refocus sweep looks "reversed", change alpha sign (e.g., use -alpha).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import cv2


def full_aperture_weights(U: int, V: int) -> np.ndarray:
    """All views equally weighted."""
    return np.ones((V, U), dtype=np.float32)


def refocus_planar(
    LF: np.ndarray,
    alpha: float,
    weights_uv: Optional[np.ndarray] = None,
    *,
    u0: Optional[float] = None,
    v0: Optional[float] = None,
    crop: int = 0,
    border_mode: int = cv2.BORDER_REFLECT101,
) -> np.ndarray:
    """
    Planar refocus (shift-and-add).

    Parameters
    ----------
    LF : array, shape (V,U,H,W,3) float32 in [0,1]
    alpha : refocus parameter (pixels of shift per 1 angular step)
    weights_uv : array, shape (V,U) weights over views; if None => full aperture
    u0, v0 : center view indices; if None => U//2, V//2
    crop : int, crop border pixels after accumulation (helps avoid boundary artifacts)
    border_mode : OpenCV border mode for warpAffine

    Returns
    -------
    refocused : array, shape (H-crop*2, W-crop*2, 3) float32 in [0,1]
    """
    if LF.ndim != 5 or LF.shape[-1] != 3:
        raise ValueError(f"Expected LF with shape (V,U,H,W,3), got {LF.shape}")

    V, U, H, W, C = LF.shape
    if weights_uv is None:
        weights_uv = full_aperture_weights(U, V)
    weights_uv = np.asarray(weights_uv, dtype=np.float32)
    if weights_uv.shape != (V, U):
        raise ValueError(f"weights_uv must have shape (V,U)=({V},{U}), got {weights_uv.shape}")

    if u0 is None:
        u0 = U // 2
    if v0 is None:
        v0 = V // 2

    w_sum = float(np.sum(weights_uv))
    if w_sum <= 0:
        raise ValueError("Sum of weights_uv must be > 0")

    acc = np.zeros((H, W, C), dtype=np.float32)

    for v in range(V):
        for u in range(U):
            w = float(weights_uv[v, u])
            if w == 0:
                continue
            du = float(u - u0)
            dv = float(v - v0)
            tx = float(alpha * du)
            ty = float(alpha * dv)

            M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
            view = LF[v, u]
            shifted = cv2.warpAffine(
                view,
                M,
                dsize=(W, H),
                flags=cv2.INTER_LINEAR,
                borderMode=border_mode,
            )
            acc += w * shifted

    acc /= w_sum
    acc = np.clip(acc, 0.0, 1.0)

    if crop > 0:
        if 2 * crop >= min(H, W):
            raise ValueError(f"crop={crop} too large for image size {H}x{W}")
        acc = acc[crop:-crop, crop:-crop]

    return acc
