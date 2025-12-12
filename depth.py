"""
src/depth.py

Depth estimation from a light field via Depth-from-Focus (DfF):

1) Refocus the light field at a sweep of alpha values (planar shift-and-add)
2) Compute a focus measure for each refocused image
3) For each pixel, pick the alpha where focus is maximal -> alpha_star map
4) Compute a confidence map using best-vs-second-best focus measures
5) (Optional) post-process alpha_star for smoother depth

This yields a *relative* depth / disparity proxy, suitable for depth-aware refocus later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import cv2

from .refocus import refocus_planar, full_aperture_weights


@dataclass
class DepthFromFocusResult:
    alpha_star: np.ndarray  # (H,W) float32
    confidence: np.ndarray  # (H,W) float32 in [0,1] (heuristic)
    best_focus: np.ndarray  # (H,W) float32 (for debugging)


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB float32 [0,1] to grayscale float32 [0,1] using ITU-R BT.601 weights.
    """
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"Expected RGB image (H,W,3), got {rgb.shape}")
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return gray.astype(np.float32)


def focus_measure_tenengrad(gray: np.ndarray, *, window: int = 11) -> np.ndarray:
    """
    Tenengrad focus measure: local average of gradient magnitude squared.

    Parameters
    ----------
    gray : (H,W) float32
    window : odd int window size for box filtering

    Returns
    -------
    fm : (H,W) float32 focus measure
    """
    if gray.ndim != 2:
        raise ValueError("gray must be 2D")
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 1")

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag2 = gx * gx + gy * gy
    if window > 1:
        fm = cv2.boxFilter(mag2, ddepth=-1, ksize=(window, window), normalize=True)
    else:
        fm = mag2
    return fm.astype(np.float32)


def estimate_depth_from_focus(
    LF: np.ndarray,
    alpha_list: Iterable[float],
    *,
    weights_uv: Optional[np.ndarray] = None,
    u0: Optional[float] = None,
    v0: Optional[float] = None,
    crop: int = 0,
    focus_window: int = 11,
) -> DepthFromFocusResult:
    """
    Estimate alpha_star (relative depth/disparity proxy) from refocus sweep.

    This is a streaming implementation: it does NOT store all refocused images.

    Parameters
    ----------
    LF : (V,U,H,W,3) float32 in [0,1]
    alpha_list : list/iterable of alpha values (float)
    weights_uv : (V,U) aperture weights; defaults to full aperture
    u0,v0 : center view indices; defaults to U//2,V//2
    crop : crop border pixels for refocus before computing focus measure
    focus_window : window size for focus measure (odd)

    Returns
    -------
    DepthFromFocusResult(alpha_star, confidence, best_focus)
    """
    V, U = LF.shape[0], LF.shape[1]
    if weights_uv is None:
        weights_uv = full_aperture_weights(U, V)

    alpha_list = list(alpha_list)
    if len(alpha_list) < 3:
        raise ValueError("alpha_list should contain at least 3 values for meaningful DfF")

    # Initialize running best and second-best focus values
    first_alpha = alpha_list[0]
    I0 = refocus_planar(LF, first_alpha, weights_uv, u0=u0, v0=v0, crop=crop)
    gray0 = rgb_to_gray(I0)
    fm0 = focus_measure_tenengrad(gray0, window=focus_window)

    best_f = fm0.copy()
    second_f = np.zeros_like(fm0, dtype=np.float32)
    alpha_star = np.full_like(fm0, fill_value=float(first_alpha), dtype=np.float32)

    # Iterate remaining alphas
    for a in alpha_list[1:]:
        I = refocus_planar(LF, a, weights_uv, u0=u0, v0=v0, crop=crop)
        gray = rgb_to_gray(I)
        fm = focus_measure_tenengrad(gray, window=focus_window)

        better = fm > best_f
        # Update second best where current becomes best
        second_f = np.where(better, best_f, np.maximum(second_f, fm))
        # Update best and alpha_star
        best_f = np.where(better, fm, best_f)
        alpha_star = np.where(better, float(a), alpha_star)

    # Confidence: (best - second) / (best + eps), clipped to [0,1]
    eps = 1e-8
    confidence = (best_f - second_f) / (best_f + eps)
    confidence = np.clip(confidence, 0.0, 1.0).astype(np.float32)

    return DepthFromFocusResult(alpha_star=alpha_star, confidence=confidence, best_focus=best_f)


def postprocess_alpha_star(
    alpha_star: np.ndarray,
    confidence: Optional[np.ndarray] = None,
    *,
    median_ksize: int = 5,
    bilateral_d: int = 7,
    bilateral_sigma_color: float = 0.15,
    bilateral_sigma_space: float = 7.0,
) -> np.ndarray:
    """
    Simple post-processing: median filter + bilateral filter.

    This is heuristic, but helps reduce speckle while preserving edges.
    """
    a = alpha_star.astype(np.float32)

    if median_ksize and median_ksize >= 3 and median_ksize % 2 == 1:
        a = cv2.medianBlur(a, ksize=median_ksize)

    # Bilateral filter supports float32. sigmaColor works in same units as alpha range.
    a = cv2.bilateralFilter(a, d=bilateral_d, sigmaColor=bilateral_sigma_color, sigmaSpace=bilateral_sigma_space)

    # Optional confidence-weighted smoothing could be added later
    return a.astype(np.float32)
