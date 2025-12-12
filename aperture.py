"""
src/aperture.py

Variable aperture simulation for synthetic aperture refocusing.

The "aperture" is modeled as weights over the angular grid (v,u). Different shapes
change the bokeh / blur characteristics when refocusing.

We support shapes:
- "full"     : all ones
- "circle"   : circular mask in (u,v) space
- "hexagon"  : regular hexagon (flat-top) mask
- "heart"    : heart-shaped mask using an implicit equation

Radius is specified in angular steps (views). For a 9x9 LF, radius in [1..4] is typical.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np


ApertureShape = Literal["full", "circle", "hexagon", "heart"]


def aperture_weights(
    shape: ApertureShape,
    U: int,
    V: int,
    *,
    radius: float,
    softness: float = 0.0,
    u0: Optional[float] = None,
    v0: Optional[float] = None,
) -> np.ndarray:
    """
    Create an aperture weight matrix w[v,u].

    Parameters
    ----------
    shape : "full" | "circle" | "hexagon" | "heart"
    U, V : angular resolution
    radius : >0, in view steps (e.g., 4 for full 9x9, 2 for smaller aperture)
    softness : >=0. If >0, apply a soft falloff near the boundary (approximate).
    u0, v0 : center view indices; default U//2, V//2.

    Returns
    -------
    w : np.ndarray, shape (V,U), float32, in [0,1]
    """
    if U <= 0 or V <= 0:
        raise ValueError("U and V must be positive")
    if radius <= 0:
        raise ValueError("radius must be > 0")
    if softness < 0:
        raise ValueError("softness must be >= 0")

    if u0 is None:
        u0 = U // 2
    if v0 is None:
        v0 = V // 2

    # Build normalized coordinates
    us = np.arange(U, dtype=np.float32)
    vs = np.arange(V, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)  # shape (V,U)
    x = (uu - float(u0)) / float(radius)
    y = (vv - float(v0)) / float(radius)

    shape = shape.lower()
    if shape == "full":
        w = np.ones((V, U), dtype=np.float32)
        return w

    if shape == "circle":
        r = np.sqrt(x * x + y * y)
        inside = (r <= 1.0).astype(np.float32)
        if softness > 0:
            # soft falloff outside boundary
            outside = np.maximum(0.0, r - 1.0)
            falloff = np.exp(-(outside * outside) / (2.0 * softness * softness))
            w = np.where(r <= 1.0, 1.0, falloff).astype(np.float32)
        else:
            w = inside
        return w

    if shape == "hexagon":
        # Regular hexagon, flat-top, circumradius 1.
        # Half-plane constraints:
        # |y| <= sqrt(3)/2
        # |sqrt(3)x + y| <= sqrt(3)
        # |sqrt(3)x - y| <= sqrt(3)
        s3 = np.float32(np.sqrt(3.0))
        apothem = s3 / 2.0
        d1 = np.abs(y) - apothem
        d2 = np.abs(s3 * x + y) - s3
        d3 = np.abs(s3 * x - y) - s3
        outside = np.maximum.reduce([d1, d2, d3])  # <=0 inside
        if softness > 0:
            falloff = np.exp(-(np.maximum(0.0, outside) ** 2) / (2.0 * softness * softness))
            w = np.where(outside <= 0.0, 1.0, falloff).astype(np.float32)
        else:
            w = (outside <= 0.0).astype(np.float32)
        return w

    if shape == "heart":
        # Classic implicit heart: (x^2+y^2-1)^3 - x^2*y^3 <= 0
        f = (x * x + y * y - 1.0) ** 3 - (x * x) * (y ** 3)
        if softness > 0:
            outside = np.maximum(0.0, f)
            # f is not a true distance; we use a heuristic scaling
            scale = softness
            falloff = np.exp(-outside / (scale + 1e-6))
            w = np.where(f <= 0.0, 1.0, falloff).astype(np.float32)
        else:
            w = (f <= 0.0).astype(np.float32)
        return w

    raise ValueError(f"Unknown aperture shape: {shape!r}")


def normalize_weights(w: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalize weights so sum=1 (useful for inspection). For refocus, normalization is optional
    since refocus_planar normalizes by the sum internally.
    """
    w = np.asarray(w, dtype=np.float32)
    s = float(np.sum(w))
    if s <= eps:
        return w
    return w / s
