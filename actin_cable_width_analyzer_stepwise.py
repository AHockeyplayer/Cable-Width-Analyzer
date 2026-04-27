#!/usr/bin/env python3
"""
Actin / actomyosin cable width analyzer with step-wise "walk-out" width measurements.

Why this version exists
-----------------------
The traced centerline can be very good, but Gaussian fits can sometimes report widths that are
too broad when the perpendicular profile contains nearby puncta, diffuse background, or a second
structure close to the cable. This version therefore uses a stricter default width measurement:

    Starting near the centerline/central peak, walk outward in both perpendicular directions
    until the profile has dropped below a local threshold for N consecutive samples.

The long cross-section lines in the overlay are only the sampling windows. The measured width is
drawn as a short bold segment centered on the cable.

Main outputs
------------
  - centerline_overlay_measured_widths.png   image + traced cable + measured width segments
  - sample_cross_section_profiles.png        step-wise profiles with threshold and boundaries
  - width_curvature_intensity.png            width, curvature, intensity along cable
  - width_histogram.png                      width distribution
  - cross_section_measurements.csv           one row per measured cross-section
  - summary.csv                              image-level summary statistics
  - centerline.csv                           traced centerline coordinates

Install
-------
  pip install numpy pandas scipy scikit-image matplotlib tifffile

Example
-------
  python actin_cable_width_analyzer_stepwise.py image.tif \
      --pixel-size-nm 100 (for simplicity, realistically is about 30nm and needs to be changed) \
      --output-dir cable_results \
      --seed-x 185 \
      --x-min 50 \
      --x-max 290

Important notes
---------------
1. Use the raw grayscale TIFF for final thesis measurements. A rendered/colorized PNG is okay for
   testing the pipeline, but the raw TIFF is much better for quantitative width.
2. The default width is "walk": profile falls below baseline + 0.60*(peak-baseline) for 2 consecutive
   samples. This is intentionally stricter than a broad Gaussian fit. For a more conventional FWHM-like
   result, use --walk-threshold-frac 0.50.
3. If the cable is very dim or broken, increase --walk-off-samples to 3 only if gaps are causing
   premature stops; decrease to 1 if the result is still too wide.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from skimage import color, exposure, filters, io


# -----------------------------
# Image loading / preprocessing
# -----------------------------

def load_image(path: str, channel: str = "auto", z_projection: str = "max") -> np.ndarray:
    """Load a TIFF/PNG/JPEG and return a 2D float image."""
    arr = io.imread(path)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]

    if arr.ndim == 3 and arr.shape[-1] == 3:
        if channel.lower() in ["red", "r", "0"]:
            gray = arr[..., 0]
        elif channel.lower() in ["green", "g", "1"]:
            gray = arr[..., 1]
        elif channel.lower() in ["blue", "b", "2"]:
            gray = arr[..., 2]
        elif channel.lower() == "max":
            gray = np.max(arr[..., :3], axis=-1)
        else:
            # For RGB display images only. For raw quantitative work, use the raw grayscale TIFF.
            gray = color.rgb2gray(arr[..., :3])
        return gray.astype(np.float64)

    if arr.ndim == 3:
        if z_projection == "max":
            gray = np.max(arr, axis=0)
        elif z_projection == "mean":
            gray = np.mean(arr, axis=0)
        elif z_projection == "sum":
            gray = np.sum(arr, axis=0)
        elif z_projection == "slice0":
            gray = arr[0]
        else:
            raise ValueError("For 3D non-RGB images, z_projection must be max, mean, sum, or slice0.")
        return gray.astype(np.float64)

    if arr.ndim != 2:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    return arr.astype(np.float64)


def robust_normalize(image: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.8) -> np.ndarray:
    """Percentile normalize image to 0-1."""
    image = image.astype(np.float64)
    finite = image[np.isfinite(image)]
    lo, hi = np.percentile(finite, [low_pct, high_pct])
    if hi <= lo:
        lo, hi = float(np.nanmin(image)), float(np.nanmax(image))
    if hi <= lo:
        return np.zeros_like(image, dtype=np.float64)
    return exposure.rescale_intensity(image, in_range=(float(lo), float(hi)), out_range=(0.0, 1.0))


def preprocess_for_tracing(
    image: np.ndarray,
    bg_sigma_px: float = 15.0,
    denoise_sigma_px: float = 1.2,
    vesselness_weight: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized image, background-corrected image, and a score image for path tracing."""
    norm = robust_normalize(image)

    bg = filters.gaussian(norm, sigma=bg_sigma_px, preserve_range=True)
    corr = np.clip(norm - bg, 0, None)
    corr = robust_normalize(corr, low_pct=0.0, high_pct=99.8)
    smooth = filters.gaussian(corr, sigma=denoise_sigma_px, preserve_range=True)

    if vesselness_weight > 0:
        try:
            vessel = filters.frangi(smooth, sigmas=np.arange(1.0, 4.1, 0.5), black_ridges=False)
            vessel = robust_normalize(vessel, low_pct=0.0, high_pct=99.9)
            score = (1.0 - vesselness_weight) * smooth + vesselness_weight * vessel
        except Exception:
            score = smooth
    else:
        score = smooth

    score = robust_normalize(score, low_pct=0.0, high_pct=99.8)
    return norm, corr, score


# -----------------------------
# Centerline tracing
# -----------------------------

def trace_vertical_centerline_dp(
    score: np.ndarray,
    x_min: Optional[int] = None,
    x_max: Optional[int] = None,
    seed_x: Optional[float] = None,
    max_step_px: int = 4,
    smooth_penalty: float = 0.10,
    center_bias: float = 2e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trace a bright, continuous vertical cable using dynamic programming."""
    h, w = score.shape
    if x_min is None:
        x_min = int(0.05 * w)
    if x_max is None:
        x_max = int(0.95 * w)
    x_min = int(max(0, x_min))
    x_max = int(min(w, x_max))
    if x_max <= x_min + 5:
        raise ValueError("x_max must be larger than x_min. Check --x-min and --x-max.")

    xs = np.arange(x_min, x_max)
    if seed_x is None:
        seed_x = 0.5 * (x_min + x_max - 1)

    S = score[:, x_min:x_max].astype(np.float64).copy()
    S -= center_bias * (xs[None, :] - seed_x) ** 2

    n_x = S.shape[1]
    dp = np.empty_like(S, dtype=np.float64)
    back = np.zeros_like(S, dtype=np.int16)
    dp[0, :] = S[0, :] - 10.0 * center_bias * (xs - seed_x) ** 2

    max_step_px = int(max(1, max_step_px))
    for y in range(1, h):
        prev = dp[y - 1]
        for j in range(n_x):
            j0 = max(0, j - max_step_px)
            j1 = min(n_x, j + max_step_px + 1)
            candidates = prev[j0:j1] - smooth_penalty * (np.arange(j0, j1) - j) ** 2
            k_local = int(np.argmax(candidates))
            dp[y, j] = S[y, j] + candidates[k_local]
            back[y, j] = j0 + k_local

    j = int(np.argmax(dp[-1]))
    x_path = np.empty(h, dtype=np.float64)
    for yy in range(h - 1, -1, -1):
        x_path[yy] = j + x_min
        if yy > 0:
            j = int(back[yy, j])

    y_path = np.arange(h, dtype=np.float64)
    return y_path, x_path


def smooth_centerline(y: np.ndarray, x: np.ndarray, window: int = 61, polyorder: int = 3) -> np.ndarray:
    """Smooth the x-coordinate of a vertical centerline."""
    window = int(window)
    if window % 2 == 0:
        window += 1
    max_allowed = len(x) - 1 if (len(x) - 1) % 2 == 1 else len(x) - 2
    window = min(window, max_allowed)
    if window < polyorder + 2:
        return x.astype(np.float64)
    return savgol_filter(x.astype(np.float64), window_length=window, polyorder=polyorder, mode="interp")


def centerline_derivatives(y: np.ndarray, x_smooth: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return dx/dy, curvature in px^-1, arclength in px, and tangent angle in degrees."""
    dx_dy = np.gradient(x_smooth, y)
    d2x_dy2 = np.gradient(dx_dy, y)
    curvature = np.abs(d2x_dy2) / np.power(1.0 + dx_dy**2, 1.5)

    ds = np.sqrt(1.0 + dx_dy**2)
    arclength = np.zeros_like(y, dtype=np.float64)
    arclength[1:] = np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(y))
    angle_deg = np.degrees(np.arctan2(1.0, dx_dy))
    return dx_dy, curvature, arclength, angle_deg


# -----------------------------
# Cross-section measurement
# -----------------------------

def sample_perpendicular_profile(
    image: np.ndarray,
    x0: float,
    y0: float,
    dx_dy: float,
    half_width_px: float = 35.0,
    step_px: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample an intensity profile perpendicular to the centerline.

    For a centerline parameterized as r(y)=(x(y), y):
      tangent = (dx/dy, 1)
      normal  = (-1, dx/dy), normalized
    """
    d = np.arange(-half_width_px, half_width_px + step_px, step_px, dtype=np.float64)
    normal = np.array([-1.0, dx_dy], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    xs = x0 + normal[0] * d
    ys = y0 + normal[1] * d
    profile = map_coordinates(image, [ys, xs], order=1, mode="nearest")
    return d, profile, xs, ys, normal


def _interpolate_crossing(d1: float, y1: float, d2: float, y2: float, threshold: float) -> float:
    if abs(y2 - y1) < 1e-12:
        return 0.5 * (d1 + d2)
    return d1 + (threshold - y1) * (d2 - d1) / (y2 - y1)


def walk_out_width(
    d: np.ndarray,
    profile: np.ndarray,
    smooth_sigma: float = 0.75,
    threshold_frac: float = 0.60,
    off_samples: int = 2,
    edge_fraction: float = 0.20,
    center_search_px: float = 5.0,
    start_at_peak: bool = True,
) -> Tuple[float, float, float, float, float, float, int, np.ndarray]:
    """Step-wise width measurement.

    The algorithm:
      1. Smooth the perpendicular profile slightly.
      2. Estimate local background from profile edges.
      3. Find the central peak near the centerline.
      4. threshold = background + threshold_frac * (peak - background)
      5. Walk left/right from the peak until off_samples consecutive points fall below threshold.

    Returns:
      width_px, baseline, peak, threshold, left_crossing, right_crossing, peak_index, smoothed_profile
    """
    p = gaussian_filter1d(profile.astype(np.float64), sigma=smooth_sigma)
    n = len(d)
    off_samples = max(1, int(off_samples))

    edge_n = max(3, int(edge_fraction * n / 2))
    baseline = float(np.median(np.r_[p[:edge_n], p[-edge_n:]]))

    center_mask = np.abs(d) <= center_search_px
    if not np.any(center_mask):
        center_mask[:] = True
    center_indices = np.where(center_mask)[0]

    if start_at_peak:
        peak_idx = int(center_indices[np.argmax(p[center_indices])])
    else:
        peak_idx = int(np.argmin(np.abs(d)))
        if peak_idx not in center_indices:
            peak_idx = int(center_indices[np.argmax(p[center_indices])])

    peak = float(p[peak_idx])
    amplitude = peak - baseline
    if amplitude <= 1e-8:
        return math.nan, baseline, peak, math.nan, math.nan, math.nan, peak_idx, p

    threshold = baseline + threshold_frac * amplitude

    # Left side: move away from the peak until there is a run of below-threshold samples.
    left_cross = math.nan
    run = 0
    for i in range(peak_idx, -1, -1):
        if p[i] < threshold:
            run += 1
            if run >= off_samples:
                # nearest below-threshold point in that run, plus its neighbor toward the peak
                low_i = i + off_samples - 1
                high_i = min(low_i + 1, n - 1)
                left_cross = _interpolate_crossing(float(d[low_i]), float(p[low_i]), float(d[high_i]), float(p[high_i]), threshold)
                break
        else:
            run = 0

    # Right side.
    right_cross = math.nan
    run = 0
    for i in range(peak_idx, n):
        if p[i] < threshold:
            run += 1
            if run >= off_samples:
                low_i = i - off_samples + 1
                high_i = max(low_i - 1, 0)
                right_cross = _interpolate_crossing(float(d[high_i]), float(p[high_i]), float(d[low_i]), float(p[low_i]), threshold)
                break
        else:
            run = 0

    if not np.isfinite(left_cross) or not np.isfinite(right_cross) or right_cross <= left_cross:
        return math.nan, baseline, peak, threshold, left_cross, right_cross, peak_idx, p

    return float(right_cross - left_cross), baseline, peak, threshold, float(left_cross), float(right_cross), peak_idx, p


def direct_fwhm_width(
    d: np.ndarray,
    profile: np.ndarray,
    smooth_sigma: float = 1.0,
    edge_fraction: float = 0.20,
    center_search_px: float = 8.0,
) -> Tuple[float, float, float, float, float]:
    """Direct FWHM by finding half-maximum crossings around the central peak."""
    p = gaussian_filter1d(profile.astype(np.float64), sigma=smooth_sigma)
    n = len(d)
    edge_n = max(3, int(edge_fraction * n / 2))
    baseline = float(np.median(np.r_[p[:edge_n], p[-edge_n:]]))

    center_mask = np.abs(d) <= center_search_px
    if not np.any(center_mask):
        center_mask[:] = True
    center_indices = np.where(center_mask)[0]
    peak_idx = int(center_indices[np.argmax(p[center_indices])])
    peak = float(p[peak_idx])
    amplitude = peak - baseline
    if amplitude <= 1e-8:
        return math.nan, baseline, peak, math.nan, math.nan

    half = baseline + 0.5 * amplitude

    left_pair = None
    for i in range(peak_idx, 0, -1):
        if p[i - 1] <= half <= p[i]:
            left_pair = (i - 1, i)
            break

    right_pair = None
    for i in range(peak_idx, n - 1):
        if p[i] >= half >= p[i + 1]:
            right_pair = (i, i + 1)
            break

    if left_pair is None or right_pair is None:
        return math.nan, baseline, peak, math.nan, math.nan

    left = _interpolate_crossing(float(d[left_pair[0]]), float(p[left_pair[0]]), float(d[left_pair[1]]), float(p[left_pair[1]]), half)
    right = _interpolate_crossing(float(d[right_pair[0]]), float(p[right_pair[0]]), float(d[right_pair[1]]), float(p[right_pair[1]]), half)
    return float(abs(right - left)), baseline, peak, float(left), float(right)


def gaussian_model(d: np.ndarray, baseline: float, amplitude: float, mu: float, sigma: float) -> np.ndarray:
    return baseline + amplitude * np.exp(-0.5 * ((d - mu) / sigma) ** 2)


def gaussian_fwhm_width(
    d: np.ndarray,
    profile: np.ndarray,
    center_search_px: float = 8.0,
    max_sigma_px: float = 30.0,
) -> Tuple[float, Optional[np.ndarray]]:
    """Fit baseline + Gaussian and return Gaussian FWHM in pixels."""
    p = profile.astype(np.float64)
    n = len(d)
    edge_n = max(3, int(0.10 * n))
    baseline0 = float(np.median(np.r_[p[:edge_n], p[-edge_n:]]))

    center_mask = np.abs(d) <= center_search_px
    if not np.any(center_mask):
        center_mask[:] = True
    center_indices = np.where(center_mask)[0]
    peak_idx = int(center_indices[np.argmax(p[center_indices])])
    mu0 = float(d[peak_idx])
    amplitude0 = max(float(p[peak_idx] - baseline0), 1e-4)

    direct_width, _, _, _, _ = direct_fwhm_width(d, p, center_search_px=center_search_px)
    sigma0 = direct_width / 2.354820045 if np.isfinite(direct_width) else 4.0
    sigma0 = float(np.clip(sigma0, 0.75, max_sigma_px / 2.0))

    lower = [max(-0.2, baseline0 - 0.3), 0.0, mu0 - center_search_px, 0.5]
    upper = [max(2.0, baseline0 + 1.0), 3.0, mu0 + center_search_px, max_sigma_px]

    try:
        popt, _ = curve_fit(
            gaussian_model,
            d,
            p,
            p0=[baseline0, amplitude0, mu0, sigma0],
            bounds=(lower, upper),
            maxfev=3000,
        )
        width = 2.354820045 * abs(float(popt[3]))
        return width, popt
    except Exception:
        return math.nan, None


def endpoints_from_d(x0: float, y0: float, normal: np.ndarray, d_left: float, d_right: float) -> Tuple[float, float, float, float]:
    """Convert perpendicular distances d_left/d_right to image endpoints."""
    x_left = x0 + normal[0] * d_left
    y_left = y0 + normal[1] * d_left
    x_right = x0 + normal[0] * d_right
    y_right = y0 + normal[1] * d_right
    return float(x_left), float(y_left), float(x_right), float(y_right)


def measure_cross_sections(
    intensity_image: np.ndarray,
    y: np.ndarray,
    x_smooth: np.ndarray,
    dx_dy: np.ndarray,
    curvature_px_inv: np.ndarray,
    arclength_px: np.ndarray,
    pixel_size_nm: float,
    spacing_px: int = 15,
    edge_exclusion_px: int = 30,
    half_width_px: float = 35.0,
    step_px: float = 0.5,
    width_method: str = "walk",
    walk_threshold_frac: float = 0.60,
    walk_smooth_sigma: float = 0.75,
    walk_off_samples: int = 2,
    walk_center_search_px: float = 5.0,
    min_width_px: float = 0.5,
    max_width_px: float = 15.0,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """Measure width at regularly spaced points along the cable."""
    rows: List[Dict] = []
    profile_records: List[Dict] = []

    h, w = intensity_image.shape
    sample_y_values = np.arange(edge_exclusion_px, h - edge_exclusion_px, int(spacing_px), dtype=int)

    for section_id, yy in enumerate(sample_y_values):
        x0 = float(x_smooth[yy])
        y0 = float(y[yy])
        if x0 < half_width_px or x0 > (w - half_width_px - 1):
            continue

        d, profile, xs, ys, normal = sample_perpendicular_profile(
            intensity_image, x0, y0, float(dx_dy[yy]), half_width_px=half_width_px, step_px=step_px
        )

        walk_width, baseline, peak, walk_threshold, walk_left, walk_right, peak_idx, smooth_profile = walk_out_width(
            d,
            profile,
            smooth_sigma=walk_smooth_sigma,
            threshold_frac=walk_threshold_frac,
            off_samples=walk_off_samples,
            center_search_px=walk_center_search_px,
        )
        direct_width, direct_baseline, direct_peak, direct_left, direct_right = direct_fwhm_width(d, profile)
        gauss_width, gauss_params = gaussian_fwhm_width(d, profile)

        if width_method == "direct":
            chosen_width, chosen_left, chosen_right = direct_width, direct_left, direct_right
        elif width_method == "gaussian":
            # Gaussian has no hard edges, so use direct crossings for plotting when available.
            chosen_width = gauss_width if np.isfinite(gauss_width) else direct_width
            chosen_left, chosen_right = direct_left, direct_right
        else:
            chosen_width, chosen_left, chosen_right = walk_width, walk_left, walk_right

        if np.isfinite(chosen_left) and np.isfinite(chosen_right):
            x_left, y_left, x_right, y_right = endpoints_from_d(x0, y0, normal, chosen_left, chosen_right)
        else:
            x_left = y_left = x_right = y_right = math.nan

        corrected = np.clip(profile - baseline, 0, None)
        integrated_intensity = float(np.trapezoid(corrected, d))
        mean_intensity = float(np.mean(profile))
        peak_minus_bg = float(peak - baseline)
        contrast_ratio = float((peak + 1e-9) / (baseline + 1e-9))

        valid = bool(
            np.isfinite(chosen_width)
            and chosen_width >= min_width_px
            and chosen_width <= max_width_px
            and peak_minus_bg > 0
        )

        rows.append(
            dict(
                section_id=section_id,
                x_px=x0,
                y_px=y0,
                arclength_px=float(arclength_px[yy]),
                arclength_um=float(arclength_px[yy] * pixel_size_nm / 1000.0),
                width_method=width_method,
                width_px=float(chosen_width),
                width_nm=float(chosen_width * pixel_size_nm) if np.isfinite(chosen_width) else math.nan,
                width_um=float(chosen_width * pixel_size_nm / 1000.0) if np.isfinite(chosen_width) else math.nan,
                walk_width_px=float(walk_width),
                walk_width_nm=float(walk_width * pixel_size_nm) if np.isfinite(walk_width) else math.nan,
                direct_fwhm_px=float(direct_width),
                direct_fwhm_nm=float(direct_width * pixel_size_nm) if np.isfinite(direct_width) else math.nan,
                gaussian_fwhm_px=float(gauss_width),
                gaussian_fwhm_nm=float(gauss_width * pixel_size_nm) if np.isfinite(gauss_width) else math.nan,
                baseline=float(baseline),
                peak=float(peak),
                walk_threshold=float(walk_threshold),
                peak_minus_background=peak_minus_bg,
                contrast_ratio=contrast_ratio,
                mean_profile_intensity=mean_intensity,
                integrated_intensity=integrated_intensity,
                curvature_px_inv=float(curvature_px_inv[yy]),
                curvature_um_inv=float(curvature_px_inv[yy] * 1000.0 / pixel_size_nm),
                walk_left_cross_px=float(walk_left),
                walk_right_cross_px=float(walk_right),
                direct_left_cross_px=float(direct_left),
                direct_right_cross_px=float(direct_right),
                measured_left_x_px=x_left,
                measured_left_y_px=y_left,
                measured_right_x_px=x_right,
                measured_right_y_px=y_right,
                valid=valid,
            )
        )
        profile_records.append(
            dict(
                section_id=section_id,
                x0=x0,
                y0=y0,
                d=d,
                profile=profile,
                smooth_profile=smooth_profile,
                xs=xs,
                ys=ys,
                normal=normal,
                gauss_params=gauss_params,
                walk_threshold=walk_threshold,
                walk_left=walk_left,
                walk_right=walk_right,
                direct_left=direct_left,
                direct_right=direct_right,
                chosen_left=chosen_left,
                chosen_right=chosen_right,
                measured_left_x=x_left,
                measured_left_y=y_left,
                measured_right_x=x_right,
                measured_right_y=y_right,
            )
        )

    df = pd.DataFrame(rows)
    return df, profile_records


# -----------------------------
# Summary and plotting
# -----------------------------

def make_summary(df: pd.DataFrame, pixel_size_nm: float) -> pd.DataFrame:
    valid = df[df["valid"]].copy()
    if len(valid) == 0:
        return pd.DataFrame([dict(error="No valid cross-sections measured.")])

    summary = dict(
        n_cross_sections=int(len(valid)),
        pixel_size_nm=float(pixel_size_nm),
        width_method=str(valid["width_method"].iloc[0]),
        cable_length_px=float(valid["arclength_px"].max() - valid["arclength_px"].min()),
        cable_length_um=float(valid["arclength_um"].max() - valid["arclength_um"].min()),
        mean_width_px=float(valid["width_px"].mean()),
        median_width_px=float(valid["width_px"].median()),
        std_width_px=float(valid["width_px"].std(ddof=1)),
        min_width_px=float(valid["width_px"].min()),
        max_width_px=float(valid["width_px"].max()),
        mean_width_nm=float(valid["width_nm"].mean()),
        median_width_nm=float(valid["width_nm"].median()),
        std_width_nm=float(valid["width_nm"].std(ddof=1)),
        min_width_nm=float(valid["width_nm"].min()),
        max_width_nm=float(valid["width_nm"].max()),
        mean_walk_width_nm=float(valid["walk_width_nm"].mean()),
        median_walk_width_nm=float(valid["walk_width_nm"].median()),
        mean_direct_fwhm_nm=float(valid["direct_fwhm_nm"].mean()),
        median_direct_fwhm_nm=float(valid["direct_fwhm_nm"].median()),
        mean_gaussian_fwhm_nm=float(valid["gaussian_fwhm_nm"].mean()),
        median_gaussian_fwhm_nm=float(valid["gaussian_fwhm_nm"].median()),
        mean_curvature_um_inv=float(valid["curvature_um_inv"].mean()),
        median_curvature_um_inv=float(valid["curvature_um_inv"].median()),
        max_curvature_um_inv=float(valid["curvature_um_inv"].max()),
        mean_integrated_intensity=float(valid["integrated_intensity"].mean()),
        cv_integrated_intensity=float(valid["integrated_intensity"].std(ddof=1) / valid["integrated_intensity"].mean())
        if valid["integrated_intensity"].mean() != 0
        else math.nan,
        cv_width=float(valid["width_px"].std(ddof=1) / valid["width_px"].mean()) if valid["width_px"].mean() != 0 else math.nan,
    )
    return pd.DataFrame([summary])


def plot_centerline_overlay(
    image: np.ndarray,
    y: np.ndarray,
    x_smooth: np.ndarray,
    profiles: List[Dict],
    df: pd.DataFrame,
    out_path: Path,
    n_normals_to_draw: int = 30,
    draw_full_sampling_window: bool = True,
) -> None:
    """Plot centerline. Bold short segments are measured widths; faint long lines are sampling windows."""
    fig, ax = plt.subplots(figsize=(6, 9))
    ax.imshow(image, cmap="gray")
    ax.plot(x_smooth, y, linewidth=1.5, label="traced centerline")

    valid_df = df[df["valid"]].copy()
    valid_ids = set(valid_df["section_id"].astype(int).tolist())

    if len(profiles) > 0:
        idx = np.linspace(0, len(profiles) - 1, min(n_normals_to_draw, len(profiles))).astype(int)
        for i in idx:
            rec = profiles[i]
            sid = int(rec["section_id"])
            if sid not in valid_ids:
                continue

            if draw_full_sampling_window:
                ax.plot(rec["xs"], rec["ys"], linewidth=0.45, alpha=0.18, color="white")

            if np.isfinite(rec["measured_left_x"]) and np.isfinite(rec["measured_right_x"]):
                ax.plot(
                    [rec["measured_left_x"], rec["measured_right_x"]],
                    [rec["measured_left_y"], rec["measured_right_y"]],
                    linewidth=2.0,
                    alpha=0.95,
                )

    ax.set_title("Cable centerline and measured width segments")
    ax.set_xlim(0, image.shape[1])
    ax.set_ylim(image.shape[0], 0)
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_sample_profiles(profiles: List[Dict], df: pd.DataFrame, out_path: Path, n_profiles: int = 8) -> None:
    valid_ids = df[df["valid"]]["section_id"].to_numpy(dtype=int)
    if len(valid_ids) == 0:
        return
    chosen = np.linspace(0, len(valid_ids) - 1, min(n_profiles, len(valid_ids))).astype(int)
    chosen_ids = set(valid_ids[chosen].tolist())

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    for rec in profiles:
        if int(rec["section_id"]) not in chosen_ids:
            continue
        sid = int(rec["section_id"])
        row = df[df["section_id"] == sid].iloc[0]
        d = rec["d"]

        ax.plot(d, rec["profile"], linewidth=0.8, alpha=0.35)
        ax.plot(d, rec["smooth_profile"], linewidth=1.4, alpha=0.8, label=f"sec {sid}, width={row['width_px']:.2f}px")

        if np.isfinite(rec["walk_threshold"]):
            ax.hlines(rec["walk_threshold"], rec["walk_left"], rec["walk_right"], linestyle="--", linewidth=1.0, alpha=0.9)
        if np.isfinite(rec["chosen_left"]):
            ax.axvline(rec["chosen_left"], linestyle=":", linewidth=0.9, alpha=0.8)
        if np.isfinite(rec["chosen_right"]):
            ax.axvline(rec["chosen_right"], linestyle=":", linewidth=0.9, alpha=0.8)

    ax.axvline(0, linestyle="-", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Distance perpendicular to cable centerline (pixels)")
    ax.set_ylabel("Normalized / background-corrected intensity")
    ax.set_title("Sample cross-section profiles: step-wise threshold boundaries")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)



def plot_sample_profile_panels(profiles: List[Dict], df: pd.DataFrame, out_path: Path, n_profiles: int = 6) -> None:
    """Cleaner cross-section examples: one profile per panel."""
    valid_ids = df[df["valid"]]["section_id"].to_numpy(dtype=int)
    if len(valid_ids) == 0:
        return

    chosen = np.linspace(0, len(valid_ids) - 1, min(n_profiles, len(valid_ids))).astype(int)
    chosen_ids = [int(valid_ids[i]) for i in chosen]
    recs = [rec for rec in profiles if int(rec["section_id"]) in set(chosen_ids)]
    recs = sorted(recs, key=lambda r: chosen_ids.index(int(r["section_id"])))

    n = len(recs)
    ncols = 2
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(9, 3.0 * nrows), squeeze=False)
    axes_flat = axes.ravel()

    for ax, rec in zip(axes_flat, recs):
        sid = int(rec["section_id"])
        row = df[df["section_id"] == sid].iloc[0]
        d = rec["d"]

        ax.plot(d, rec["profile"], linewidth=0.8, alpha=0.35, label="raw profile")
        ax.plot(d, rec["smooth_profile"], linewidth=1.5, alpha=0.9, label="smoothed profile")
        ax.axvline(0, linestyle="-", linewidth=0.8, alpha=0.5, label="centerline")

        if np.isfinite(rec["walk_threshold"]):
            ax.axhline(rec["walk_threshold"], linestyle="--", linewidth=1.0, alpha=0.8, label="threshold")
        if np.isfinite(rec["chosen_left"]):
            ax.axvline(rec["chosen_left"], linestyle=":", linewidth=1.0, alpha=0.9)
        if np.isfinite(rec["chosen_right"]):
            ax.axvline(rec["chosen_right"], linestyle=":", linewidth=1.0, alpha=0.9)

        ax.set_title(f"section {sid}: width = {row['width_px']:.2f} px ({row['width_nm']:.0f} nm)")
        ax.set_xlabel("distance from centerline (px)")
        ax.set_ylabel("intensity")
        ax.set_xlim(-10, 10)

    for ax in axes_flat[n:]:
        ax.axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8)
    fig.suptitle("Example step-wise cross-section width measurements", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

def plot_along_cable_summary(df: pd.DataFrame, out_path: Path, units: str = "nm") -> None:
    valid = df[df["valid"]].copy()
    if len(valid) == 0:
        return

    x = valid["arclength_um"].to_numpy()
    width_col = "width_nm" if units == "nm" else "width_px"
    width_label = "Width (nm)" if units == "nm" else "Width (pixels)"

    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    axes[0].plot(x, valid[width_col], marker="o", markersize=2, linewidth=1)
    axes[0].set_ylabel(width_label)
    axes[0].set_title("Width, curvature, and intensity variation along the cable")

    axes[1].plot(x, valid["curvature_um_inv"], marker="o", markersize=2, linewidth=1)
    axes[1].set_ylabel("Curvature (µm⁻¹)")

    axes[2].plot(x, valid["integrated_intensity"], marker="o", markersize=2, linewidth=1)
    axes[2].set_ylabel("Integrated cross-section intensity")
    axes[2].set_xlabel("Arclength along cable (µm)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_width_histogram(df: pd.DataFrame, out_path: Path, units: str = "nm") -> None:
    valid = df[df["valid"]].copy()
    if len(valid) == 0:
        return
    col = "width_nm" if units == "nm" else "width_px"
    label = "Width (nm)" if units == "nm" else "Width (pixels)"

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(valid[col], bins="auto", edgecolor="black", alpha=0.75)
    ax.axvline(valid[col].mean(), linestyle="--", linewidth=1.3, label=f"mean={valid[col].mean():.2f}")
    ax.axvline(valid[col].median(), linestyle=":", linewidth=1.3, label=f"median={valid[col].median():.2f}")
    ax.set_xlabel(label)
    ax.set_ylabel("Number of cross-sections")
    ax.set_title("Cable width distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# -----------------------------
# Main run
# -----------------------------

def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_raw = load_image(args.input, channel=args.channel, z_projection=args.z_projection)

    transpose_for_horizontal = args.trace_direction.lower() == "horizontal"
    work_image_raw = image_raw.T if transpose_for_horizontal else image_raw

    norm, corr, score = preprocess_for_tracing(
        work_image_raw,
        bg_sigma_px=args.background_sigma_px,
        denoise_sigma_px=args.denoise_sigma_px,
        vesselness_weight=args.vesselness_weight,
    )

    y, x_path = trace_vertical_centerline_dp(
        score,
        x_min=args.x_min,
        x_max=args.x_max,
        seed_x=args.seed_x,
        max_step_px=args.max_step_px,
        smooth_penalty=args.smooth_penalty,
        center_bias=args.center_bias,
    )
    x_smooth = smooth_centerline(y, x_path, window=args.centerline_smooth_window, polyorder=3)
    dx_dy, curvature_px_inv, arclength_px, angle_deg = centerline_derivatives(y, x_smooth)

    # Use background-corrected image for width by default. This makes the step-wise threshold less
    # sensitive to diffuse background from nearby structures.
    intensity_image = norm if args.measure_raw_normalized else corr

    df, profiles = measure_cross_sections(
        intensity_image,
        y,
        x_smooth,
        dx_dy,
        curvature_px_inv,
        arclength_px,
        pixel_size_nm=args.pixel_size_nm,
        spacing_px=args.cross_section_spacing_px,
        edge_exclusion_px=args.edge_exclusion_px,
        half_width_px=args.profile_half_width_px,
        step_px=args.profile_step_px,
        width_method=args.width_method,
        walk_threshold_frac=args.walk_threshold_frac,
        walk_smooth_sigma=args.walk_smooth_sigma,
        walk_off_samples=args.walk_off_samples,
        walk_center_search_px=args.walk_center_search_px,
        min_width_px=args.min_width_px,
        max_width_px=args.max_width_px,
    )

    if transpose_for_horizontal:
        df = df.rename(columns={"x_px": "x_work_px", "y_px": "y_work_px"})
        df["x_px"] = df["y_work_px"]
        df["y_px"] = df["x_work_px"]

        for rec in profiles:
            xs_work = rec["xs"].copy()
            ys_work = rec["ys"].copy()
            rec["xs"] = ys_work
            rec["ys"] = xs_work
            rec["x0"], rec["y0"] = rec["y0"], rec["x0"]

            # Swap measured endpoints back to original coordinate system.
            lx, ly = rec["measured_left_x"], rec["measured_left_y"]
            rx, ry = rec["measured_right_x"], rec["measured_right_y"]
            rec["measured_left_x"], rec["measured_left_y"] = ly, lx
            rec["measured_right_x"], rec["measured_right_y"] = ry, rx

        plot_image = robust_normalize(image_raw)
        overlay_x = y.copy()
        overlay_y = x_smooth.copy()
    else:
        plot_image = norm
        overlay_x = x_smooth
        overlay_y = y

    df.to_csv(out_dir / "cross_section_measurements.csv", index=False)
    summary_df = make_summary(df, args.pixel_size_nm)
    summary_df.to_csv(out_dir / "summary.csv", index=False)

    centerline_df = pd.DataFrame(
        {
            "x_px": overlay_x,
            "y_px": overlay_y,
            "arclength_px": arclength_px,
            "arclength_um": arclength_px * args.pixel_size_nm / 1000.0,
            "curvature_px_inv": curvature_px_inv,
            "curvature_um_inv": curvature_px_inv * 1000.0 / args.pixel_size_nm,
            "tangent_angle_deg": angle_deg,
        }
    )
    centerline_df.to_csv(out_dir / "centerline.csv", index=False)

    plot_centerline_overlay(
        plot_image,
        overlay_y,
        overlay_x,
        profiles,
        df,
        out_dir / "centerline_overlay_measured_widths.png",
        n_normals_to_draw=args.n_width_segments_to_draw,
        draw_full_sampling_window=not args.hide_sampling_windows,
    )
    plot_sample_profiles(profiles, df, out_dir / "sample_cross_section_profiles.png", n_profiles=args.n_sample_profiles)
    plot_sample_profile_panels(profiles, df, out_dir / "sample_cross_section_panels.png", n_profiles=min(6, args.n_sample_profiles))
    plot_along_cable_summary(df, out_dir / "width_curvature_intensity.png", units="nm")
    plot_width_histogram(df, out_dir / "width_histogram.png", units="nm")

    settings = vars(args).copy()
    settings["input"] = str(Path(args.input).resolve())
    with open(out_dir / "run_settings.json", "w") as f:
        json.dump(settings, f, indent=2)

    print("\nDone. Results written to:", out_dir)
    if "error" not in summary_df.columns:
        s = summary_df.iloc[0]
        print(f"Width method: {s['width_method']}")
        print(f"Measured cross-sections: {int(s['n_cross_sections'])}")
        print(f"Mean width:   {s['mean_width_px']:.3f} px = {s['mean_width_nm']:.1f} nm")
        print(f"Median width: {s['median_width_px']:.3f} px = {s['median_width_nm']:.1f} nm")
        print(f"Width SD:     {s['std_width_px']:.3f} px = {s['std_width_nm']:.1f} nm")
        print(f"Cable length: {s['cable_length_um']:.2f} µm")
    else:
        print(summary_df.iloc[0].to_dict())


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Measure actin/actomyosin cable width from a TIFF image.")
    p.add_argument("input", help="Input image path. TIFF preferred, but PNG/JPG also work.")
    p.add_argument("--output-dir", default="cable_width_results", help="Output folder.")
    p.add_argument("--pixel-size-nm", type=float, default=100.0, help="Pixel size in nm/pixel. Default 100.")
    p.add_argument("--channel", default="auto", help="For RGB images: auto, red, green, blue, max, 0, 1, or 2.")
    p.add_argument("--z-projection", default="max", choices=["max", "mean", "sum", "slice0"], help="For 3D stacks.")
    p.add_argument("--trace-direction", default="vertical", choices=["vertical", "horizontal"], help="Approximate cable orientation.")

    p.add_argument("--x-min", type=int, default=None, help="Minimum x pixel for trace search region.")
    p.add_argument("--x-max", type=int, default=None, help="Maximum x pixel for trace search region.")
    p.add_argument("--seed-x", type=float, default=None, help="Rough x-position of the cable centerline.")
    p.add_argument("--max-step-px", type=int, default=4, help="Largest allowed x jump between adjacent image rows.")
    p.add_argument("--smooth-penalty", type=float, default=0.10, help="Penalty for a wiggly centerline. Increase for smoother trace.")
    p.add_argument("--center-bias", type=float, default=2e-5, help="Weak bias toward seed-x/center of search region.")
    p.add_argument("--centerline-smooth-window", type=int, default=61, help="Odd window length for Savitzky-Golay centerline smoothing.")

    p.add_argument("--background-sigma-px", type=float, default=15.0, help="Gaussian sigma for background subtraction during tracing/measurement.")
    p.add_argument("--denoise-sigma-px", type=float, default=1.2, help="Gaussian sigma for denoising during tracing.")
    p.add_argument("--vesselness-weight", type=float, default=0.15, help="0-1 weight for Frangi line enhancement in trace score.")

    p.add_argument("--cross-section-spacing-px", type=int, default=15, help="Spacing between cross-sections along y in pixels.")
    p.add_argument("--edge-exclusion-px", type=int, default=30, help="Do not measure this many pixels near top/bottom image edges.")
    p.add_argument("--profile-half-width-px", type=float, default=25.0, help="Half-length of each sampling profile. This is not the measured width.")
    p.add_argument("--profile-step-px", type=float, default=0.5, help="Sampling step along perpendicular profile.")

    p.add_argument("--width-method", default="walk", choices=["walk", "direct", "gaussian"], help="Chosen width column.")
    p.add_argument("--walk-threshold-frac", type=float, default=0.60, help="Fraction of local peak above baseline used as the walk-out threshold. 0.50 is FWHM-like; 0.60 is stricter/narrower.")
    p.add_argument("--walk-smooth-sigma", type=float, default=0.75, help="Smoothing sigma for the 1D cross-section before walking.")
    p.add_argument("--walk-off-samples", type=int, default=2, help="Stop only after this many consecutive below-threshold samples.")
    p.add_argument("--walk-center-search-px", type=float, default=5.0, help="Find central peak within +/- this distance from traced centerline.")

    p.add_argument("--min-width-px", type=float, default=0.5, help="Reject widths below this value.")
    p.add_argument("--max-width-px", type=float, default=15.0, help="Reject widths above this value.")
    p.add_argument("--measure-raw-normalized", action="store_true", help="Measure width on normalized raw image instead of background-corrected image.")
    p.add_argument("--n-sample-profiles", type=int, default=8, help="Number of cross-section profiles to show.")
    p.add_argument("--n-width-segments-to-draw", type=int, default=35, help="Number of measured width segments drawn on overlay.")
    p.add_argument("--hide-sampling-windows", action="store_true", help="Hide the faint full sampling windows on the overlay.")
    return p


if __name__ == "__main__":
    parser = build_arg_parser()
    run(parser.parse_args())
