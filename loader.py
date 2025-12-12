"""
src/loader.py

Light-field dataset loader for the 4D Light Field Benchmark layout used by scenes like
"bedroom" from the 4D Light Field Benchmark (Konstanz / HCI 4D dataset).

Expected scene directory contents:
- parameters.cfg
- input_Cam000.png ... input_Cam080.png  (typically 9x9 views => 81 images)

This module provides:
- find_dataset_zip(): locate a *scene zip* (e.g., bedroom.zip) near the project root
- extract_scene_zip(): extract zip to a target folder
- read_parameters_cfg(): parse parameters.cfg into a dict
- load_light_field(): load images into LF[v,u,y,x,c] float32 RGB in [0,1]
- make_view_mosaic(): tile LF into a (V*H, U*W, 3) RGB mosaic for inspection

Notes
- We use the common camera index mapping for this dataset:
    idx = v * U + u   (row-major)
    input_Cam{idx:03d}.png
  So the center view is typically Cam040 for 9x9 (u0=v0=4).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import zipfile
import shutil
import re

import numpy as np
import cv2


@dataclass(frozen=True)
class LFMeta:
    U: int
    V: int
    u0: int
    v0: int
    params: Dict[str, Union[int, float, str]]


def _coerce_value(v: str) -> Union[int, float, str]:
    v = v.strip()
    # Try int (including negatives)
    if re.fullmatch(r"[-+]?\d+", v):
        try:
            return int(v)
        except Exception:
            pass
    # Try float
    if re.fullmatch(r"[-+]?\d*\.\d+([eE][-+]?\d+)?", v) or re.fullmatch(r"[-+]?\d+([eE][-+]?\d+)", v):
        try:
            return float(v)
        except Exception:
            pass
    return v


def read_parameters_cfg(cfg_path: Union[str, Path]) -> Dict[str, Union[int, float, str]]:
    """
    Parse parameters.cfg.

    The file is INI-ish, but we only need key=value pairs. We ignore section headers and comments.
    """
    cfg_path = Path(cfg_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"parameters.cfg not found: {cfg_path}")

    params: Dict[str, Union[int, float, str]] = {}
    for line in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            # section header
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k:
            continue
        params[k] = _coerce_value(v)
    return params


def find_dataset_zip(
    scene_name: str,
    search_roots: Optional[Tuple[Union[str, Path], ...]] = None,
) -> Optional[Path]:
    """
    Locate a zip file like 'bedroom.zip' near typical repo locations.

    Returns the first match or None.
    """
    zip_name = f"{scene_name}.zip"

    if search_roots is None:
        # Common places: cwd, repo root, data/
        search_roots = (
            Path.cwd(),
            Path.cwd() / "data",
            Path.cwd().parent,
            Path.cwd().parent / "data",
        )

    for r in search_roots:
        r = Path(r)
        cand = r / zip_name
        if cand.exists():
            return cand
    return None


def extract_scene_zip(zip_path: Union[str, Path], extract_root: Union[str, Path]) -> Path:
    """
    Extract a scene zip (e.g., bedroom.zip). Returns the extracted scene directory.
    """
    zip_path = Path(zip_path)
    extract_root = Path(extract_root)
    extract_root.mkdir(parents=True, exist_ok=True)

    if not zip_path.exists():
        raise FileNotFoundError(f"Zip not found: {zip_path}")
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"Not a valid zip file: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as z:
        # Determine top-level folder(s)
        top_levels = set()
        for name in z.namelist():
            if not name or name.endswith("/"):
                continue
            parts = name.split("/")
            top_levels.add(parts[0])

        # Some zips may store files at root; treat that as the scene dir.
        if len(top_levels) == 1 and next(iter(top_levels)).lower() in {"bedroom", "scene"}:
            scene_dir = extract_root / next(iter(top_levels))
        else:
            # If files are at root, we'll use extract_root/<zip_stem>
            scene_dir = extract_root / zip_path.stem

        cfg_target = scene_dir / "parameters.cfg"
        if cfg_target.exists():
            return scene_dir

        z.extractall(path=extract_root)

        # If cfg ended up directly under extract_root, move into scene_dir for consistency
        cfg_direct = extract_root / "parameters.cfg"
        if cfg_direct.exists() and not cfg_target.exists():
            scene_dir.mkdir(parents=True, exist_ok=True)
            for p in extract_root.glob("*"):
                if p.name == scene_dir.name:
                    continue
                shutil.move(str(p), str(scene_dir / p.name))
            cfg_target = scene_dir / "parameters.cfg"

        if not cfg_target.exists():
            # fallback: search within extract_root
            found = list(extract_root.rglob("parameters.cfg"))
            if found:
                scene_dir = found[0].parent
                return scene_dir
            raise FileNotFoundError(f"parameters.cfg not found after extraction under {extract_root}")
        return scene_dir


def load_light_field(
    scene_dir: Union[str, Path],
    *,
    U: Optional[int] = None,
    V: Optional[int] = None,
    downsample: int = 1,
    enforce_shape: bool = True,
) -> Tuple[np.ndarray, LFMeta]:
    """
    Load the light field into LF[v,u,y,x,c] float32 RGB in [0,1].

    Parameters
    ----------
    scene_dir : Path to extracted scene directory (contains parameters.cfg and input_Cam*.png).
    U, V      : number of views in x/y. If None, infer from parameters.cfg (num_cams_x, num_cams_y) or default 9.
    downsample: integer >=1. If >1, downsample images by this factor using area resampling.
    enforce_shape: if True, ensure exactly U*V images exist.

    Returns
    -------
    LF : np.ndarray, shape (V, U, H, W, 3), float32 RGB in [0,1]
    meta : LFMeta
    """
    scene_dir = Path(scene_dir)
    cfg = read_parameters_cfg(scene_dir / "parameters.cfg")

    U_ = int(cfg.get("num_cams_x", U if U is not None else 9))
    V_ = int(cfg.get("num_cams_y", V if V is not None else 9))
    if U is not None:
        U_ = int(U)
    if V is not None:
        V_ = int(V)

    if downsample < 1 or int(downsample) != downsample:
        raise ValueError("downsample must be an integer >= 1")
    downsample = int(downsample)

    # Center view indices
    u0 = U_ // 2
    v0 = V_ // 2

    # Find images
    imgs = []
    missing = []
    for idx in range(U_ * V_):
        p = scene_dir / f"input_Cam{idx:03d}.png"
        if not p.exists():
            missing.append(p.name)
            imgs.append(None)
        else:
            imgs.append(p)

    if enforce_shape and missing:
        raise FileNotFoundError(f"Missing {len(missing)} view images, e.g. {missing[:5]}")

    # Load first available to infer H,W
    first_path = next((p for p in imgs if p is not None), None)
    if first_path is None:
        raise FileNotFoundError(f"No input_Cam*.png found in {scene_dir}")

    first = cv2.imread(str(first_path), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"Failed to read {first_path}")
    H0, W0 = first.shape[:2]

    H = H0 // downsample
    W = W0 // downsample
    if H <= 0 or W <= 0:
        raise ValueError(f"downsample={downsample} too large for image size {H0}x{W0}")

    LF = np.zeros((V_, U_, H, W, 3), dtype=np.float32)

    for v in range(V_):
        for u in range(U_):
            idx = v * U_ + u
            p = imgs[idx]
            if p is None:
                continue
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Failed to read {p}")
            if downsample != 1:
                bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            LF[v, u] = rgb

    meta = LFMeta(U=U_, V=V_, u0=u0, v0=v0, params=cfg)
    return LF, meta


def make_view_mosaic(LF: np.ndarray) -> np.ndarray:
    """
    Tile LF[v,u,:,:,:] into a large RGB mosaic of shape (V*H, U*W, 3).
    """
    if LF.ndim != 5 or LF.shape[-1] != 3:
        raise ValueError(f"Expected LF with shape (V,U,H,W,3), got {LF.shape}")
    V, U, H, W, _ = LF.shape
    rows = []
    for v in range(V):
        row = np.concatenate([LF[v, u] for u in range(U)], axis=1)  # (H, U*W, 3)
        rows.append(row)
    mosaic = np.concatenate(rows, axis=0)  # (V*H, U*W, 3)
    return mosaic
