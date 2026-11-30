#!/usr/bin/env python3
"""
Create TPX3 spatial-bin profiles from calibration images.

This script does not process time-resolved HDF5 data. It creates a single
reloadable .npz profile containing:

- the fitted beam geometry;
- a geometric camera mask;
- a per-pixel bin-index lookup image;
- signal/background/S:B images used to create the bins;
- summary counts and plot artifacts for QA.

The companion analyzer script loads this profile and applies bin_index_image
directly to centroided events. That keeps geometry creation and data processing
separate and avoids reinterpreting a saved fit later.

Note that the OD is calculated using only the hits within the bin
region, rather than within the whole mask region.
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import matplotlib
import numpy as np
from PIL import Image

import od_along_beam_compare as od_tools


CONFIG = {
    # Calibration images. These should be 256x256 count images where signal
    # contains signal+background and background is signal beam blocked.
    #"SIGNAL_IMAGE": "/data/LMI/20260821/calibration_images/20h37m06s_signal_probe/cluster_centroid_image.npy",
    "SIGNAL_IMAGE": "/data/LMI/20260918_probe-probe_exp/probe_40mV/signal_and_probe_12h41m13s/cluster_centroid_image.npy",
    #"BACKGROUND_IMAGE": "/data/LMI/20260821/calibration_images/20h35m29s_no_signal_probe/cluster_centroid_image.npy",
    "BACKGROUND_IMAGE": "/data/LMI/20260918_probe-probe_exp/probe_40mV/probe_12h42m06s/cluster_centroid_image.npy",
    # Optional broad/off-resonant MOT image used only for the OD comparison plot.
    # If both are provided and BIN_MODE == "od", the script saves a plot like
    # od_along_beam_compare.py comparing the OD-inferred MOT shape to this image.
    #"OFF_RESONANT_IMAGE": "/data/LMI/20260821/calibration_images/20h31m05s_OP_light/cluster_centroid_image.npy",
    "OFF_RESONANT_IMAGE": "/data/LMI/20260918_probe-probe_exp/probe_40mV/OP_12h43m52s/cluster_centroid_image.npy",
    #"OFF_RESONANT_BACKGROUND_IMAGE": "/data/LMI/20260821/calibration_images/20h34m15s_background/cluster_centroid_image.npy",
    "OFF_RESONANT_BACKGROUND_IMAGE": "/data/LMI/20260918_probe-probe_exp/probe_40mV/bkgnd_12h43m13s/cluster_centroid_image.npy",

    # Output directory. None means save inside a unique profile-named subfolder
    # next to SIGNAL_IMAGE.
    "OUTPUT_DIR": None,
    "PROFILE_NAME_PREFIX": None,
    # Plot files are saved in this format. PDF is the default because it keeps
    # vector text/axes while avoiding browser-specific SVG rendering quirks.
    "PLOT_FORMAT": "pdf",
    "SHOW_PLOTS": True,
    "SAVE_GAUSSIAN_FIT_PLOTS": True,

    # Beam fit. Relative ROI coordinates are x_min, x_max, y_min, y_max.
    # The ROI is only used to get a stable Gaussian fit. Once the fit is found,
    # masks and bins are evaluated on the full 256x256 camera.
    #"TOTAL_OD": 3,
    "TOTAL_OD": 1,
    "PROPAGATION_SIGN": -1,
    "ROUGH_ROI": (80, 180, 90, 245),
    "CLIP_NEGATIVE_COUNTS": True,

    # Independent geometry widths.
    # The mask is saved as a TIFF for camera masking / bookkeeping.
    #"MASK_MAJOR_SIGMA_RADIUS": 5.0,
    "MASK_MAJOR_SIGMA_RADIUS": 4.0,
    #"MASK_MINOR_SIGMA_RADIUS": 12.0,
    "MASK_MINOR_SIGMA_RADIUS": 10.0,
    # The bin region is the finite camera area whose pixels may receive bin IDs.
    # Keeping this independent from the mask width lets you make a broad camera
    # mask while analyzing a narrower high-quality region, or vice versa.
    #"BIN_MAJOR_SIGMA_RADIUS": 2.5,
    "BIN_MAJOR_SIGMA_RADIUS": 4.0,
    #"BIN_MINOR_SIGMA_RADIUS": 4,
    "BIN_MINOR_SIGMA_RADIUS": 10.0,
    # OD-boundary region is used only in OD mode to decide where cumulative OD
    # edges fall along the major axis. The resulting major-axis boundaries are
    # then applied to the full BIN_* region above.
    "OD_BOUNDARY_MAJOR_SIGMA_RADIUS": 3.0,
    "OD_BOUNDARY_MINOR_SIGMA_RADIUS": 1,

    # Spatial binning mode.
    #   "gaussian": equal-width bins along the fitted propagation axis.
    #   "od": cumulative-OD intervals along the fitted propagation axis.
    #"BIN_MODE": "od",
    "BIN_MODE": "gaussian",
    #"N_GAUSSIAN_BINS": 4,
    "N_GAUSSIAN_BINS": 1,
    #"OD_BIN_EDGES": [0, 0.5, 1, 1.5, 2, 2.5, 3],          # Example: [0, 0.5, 1.0, 1.5, 2.0, 2.7]
    "OD_BIN_EDGES": [0, 1],          # Example: [0, 0.5, 1.0, 1.5, 2.0, 2.7]
    "OD_BIN_START": 0.0,
    "OD_BIN_STOP": None,         # None means TOTAL_OD.
    "OD_BIN_WIDTH": 1,
    "OD_COMPARISON_PROFILE_BIN_WIDTH_PIXELS": 1.0,
    "OD_COMPARISON_PROFILE_SMOOTHING_BINS": 3,

    # Per-pixel S:B threshold applied to bins only. Values <= 0 disable this.
    # The geometric mask TIFF is not S:B-filtered unless MASK_USES_SBR_THRESHOLD
    # is set to True.
    "PIXEL_SBR_THRESHOLD": 5,
    "SBR_DEFINITION": "net_over_background",
    "MASK_USES_SBR_THRESHOLD": False,

    # Bad pixels are always removed from selected analysis bins. They are also
    # removed from the TIFF mask because those pixels should not be allowed by
    # the camera-side mask.
    "BAD_PIXELS": [
        [51, 91], [130, 79], [148, 122], [152, 131],
        [61, 211], [93, 187], [175, 244], [176, 244],
    ],
}

N_PIXELS = 256
# The profile stores this value for pixels that are outside every usable bin.
# The analyzer treats NO_BIN pixels as rejected events.
NO_BIN = -1


def resolve_path(path_string: str) -> Path:
    """Resolve either absolute, cwd-relative, or script-relative paths."""
    path = Path(path_string).expanduser()
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return SCRIPT_DIR / path


def load_count_image(path_string: str, label: str) -> np.ndarray:
    """Load a calibration count image and enforce the TPX3 camera shape."""
    path = resolve_path(path_string)
    image = np.load(path)
    if image.ndim != 2:
        raise ValueError(f"{label} image must be 2D, got {image.shape}: {path}")
    if image.shape != (N_PIXELS, N_PIXELS):
        raise ValueError(f"{label} image must be 256x256, got {image.shape}: {path}")
    return image.astype(float, copy=False)


def sanitize_number(value: float) -> str:
    """Make numbers safe for filenames while keeping them readable."""
    return f"{value:g}".replace(".", "p").replace("-", "m")


def plot_format() -> str:
    """Return the configured Matplotlib output format without a leading dot."""
    return str(CONFIG["PLOT_FORMAT"]).lower().lstrip(".")


def output_directory(prefix: str) -> Path:
    """Profile artifacts default to a unique subfolder beside the signal image."""
    if CONFIG["OUTPUT_DIR"] is not None:
        return resolve_path(CONFIG["OUTPUT_DIR"])
    return resolve_path(CONFIG["SIGNAL_IMAGE"]).parent / prefix


def calculate_sbr_image(
    signal_counts: np.ndarray,
    background_counts: np.ndarray,
    definition: str,
) -> np.ndarray:
    """Calculate per-pixel S:B from calibration images."""
    # The signal image contains signal + background. The default definition
    # therefore subtracts the blocked-beam background before dividing by
    # background. The alternate definition is kept for direct ratio comparisons.
    if definition == "net_over_background":
        numerator = signal_counts - background_counts
    elif definition == "signal_plus_background_over_background":
        numerator = signal_counts
    else:
        raise ValueError(
            "SBR_DEFINITION must be 'net_over_background' or "
            "'signal_plus_background_over_background'."
        )

    sbr = np.zeros(signal_counts.shape, dtype=float)
    nonzero_background = background_counts > 0
    sbr[nonzero_background] = numerator[nonzero_background] / background_counts[nonzero_background]
    # If no background was observed but positive signal was observed, the
    # measured S:B is formally infinite. This is useful for thresholding, but
    # plots later replace infinities with a finite colorbar value.
    sbr[(~nonzero_background) & (numerator > 0)] = np.inf
    sbr[numerator <= 0] = 0.0
    return sbr


def sbr_acceptance_mask(sbr_image: np.ndarray, threshold: float) -> np.ndarray:
    """Return the pixels accepted by the S:B threshold."""
    # Thresholds <= 0 intentionally mean "do not filter by S:B". This makes
    # comparison runs possible without accidentally requiring S:B > 0.
    if float(threshold) <= 0:
        return np.ones(sbr_image.shape, dtype=bool)
    return sbr_image > float(threshold)


def bad_pixel_mask(bad_pixels: list[list[int]]) -> np.ndarray:
    """Return a boolean image where True means a deliberately excluded pixel."""
    mask = np.zeros((N_PIXELS, N_PIXELS), dtype=bool)
    if not bad_pixels:
        return mask
    pixels = np.asarray(bad_pixels, dtype=int)
    valid = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] < N_PIXELS)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < N_PIXELS)
    )
    pixels = pixels[valid]
    mask[pixels[:, 1], pixels[:, 0]] = True
    return mask


def fit_beam(signal_counts: np.ndarray, background_counts: np.ndarray) -> dict:
    """Fit the scattered-light beam and compute beam-aligned coordinates."""
    # The OD helper owns the 2D Gaussian fit. Reusing it here keeps the
    # standalone OD-comparison script and this profile creator consistent.
    focused_image = od_tools.background_subtracted_image(
        signal_counts,
        background_counts,
        bool(CONFIG["CLIP_NEGATIVE_COUNTS"]),
    )
    rough_roi = od_tools.clean_roi(CONFIG["ROUGH_ROI"], focused_image.shape)
    roi_image, roi_x_grid, roi_y_grid = od_tools.roi_arrays(focused_image, rough_roi)
    center, direction, sigma_major, sigma_minor, angle_deg = od_tools.fit_gaussian_beam(
        roi_image,
        roi_x_grid,
        roi_y_grid,
        int(CONFIG["PROPAGATION_SIGN"]),
    )
    full_x_grid, full_y_grid = od_tools.full_image_grids(focused_image.shape)
    normal = np.array([-direction[1], direction[0]], dtype=float)
    # major_coord and minor_coord are the central coordinate system for this
    # script. Every mask and bin is built from these two full-camera images.
    major_coord = (full_x_grid - center[0]) * direction[0] + (full_y_grid - center[1]) * direction[1]
    minor_coord = (full_x_grid - center[0]) * normal[0] + (full_y_grid - center[1]) * normal[1]

    return {
        "focused_image": focused_image,
        "rough_roi": np.asarray(rough_roi, dtype=int),
        "center": center,
        "direction": direction,
        "normal": normal,
        "sigma_major": float(sigma_major),
        "sigma_minor": float(sigma_minor),
        "angle_deg": float(angle_deg),
        "major_coord": major_coord,
        "minor_coord": minor_coord,
    }


def region_mask(fit: dict, major_radius: float, minor_radius: float) -> np.ndarray:
    """Return a finite Gaussian-aligned rectangular region."""
    return (
        (np.abs(fit["major_coord"]) <= float(major_radius) * fit["sigma_major"])
        & (np.abs(fit["minor_coord"]) <= float(minor_radius) * fit["sigma_minor"])
    )


def roi_corners(fit: dict, major_radius: float, minor_radius: float) -> np.ndarray:
    """Return the camera-frame vertices of a Gaussian-aligned rectangle."""
    half_major = float(major_radius) * fit["sigma_major"]
    half_minor = float(minor_radius) * fit["sigma_minor"]
    center = fit["center"]
    direction = fit["direction"]
    normal = fit["normal"]
    return np.array([
        center - half_major * direction - half_minor * normal,
        center + half_major * direction - half_minor * normal,
        center + half_major * direction + half_minor * normal,
        center - half_major * direction + half_minor * normal,
    ])


def od_bin_edges() -> np.ndarray:
    """Return explicit or evenly spaced cumulative-OD bin edges."""
    if len(CONFIG["OD_BIN_EDGES"]) > 0:
        edges = np.asarray(CONFIG["OD_BIN_EDGES"], dtype=float)
    else:
        start = float(CONFIG["OD_BIN_START"])
        stop = CONFIG["TOTAL_OD"] if CONFIG["OD_BIN_STOP"] is None else CONFIG["OD_BIN_STOP"]
        stop = float(stop)
        width = float(CONFIG["OD_BIN_WIDTH"])
        if width <= 0:
            raise ValueError("OD_BIN_WIDTH must be positive.")
        edges = np.arange(start, stop + 0.5 * width, width)
        if edges[-1] < stop:
            edges = np.append(edges, stop)
        edges[-1] = stop
    if len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("OD bin edges must be strictly increasing.")
    return edges


def make_gaussian_bins(fit: dict, bin_region: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign equal-width propagation-axis bins inside the finite bin region."""
    n_bins = int(CONFIG["N_GAUSSIAN_BINS"])
    if n_bins < 1:
        raise ValueError("N_GAUSSIAN_BINS must be at least 1.")
    half_major = float(CONFIG["BIN_MAJOR_SIGMA_RADIUS"]) * fit["sigma_major"]
    edges = np.linspace(-half_major, half_major, n_bins + 1)
    bin_index = np.full((N_PIXELS, N_PIXELS), NO_BIN, dtype=np.int16)
    raw_index = np.digitize(fit["major_coord"], edges, right=False).astype(np.int16) - 1
    # np.digitize puts the exact final edge one bin too high; include it in the
    # last bin so a boundary pixel is not dropped due to convention.
    raw_index[fit["major_coord"] == edges[-1]] = n_bins - 1
    in_bins = bin_region & (raw_index >= 0) & (raw_index < n_bins)
    bin_index[in_bins] = raw_index[in_bins]
    return bin_index, edges


def make_od_bins(
    fit: dict,
    bin_region: np.ndarray,
    od_boundary_region: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assign OD bins using boundaries from a dedicated integration region."""
    # The cumulative OD profile is computed in od_boundary_region, which can be
    # narrower in the minor direction than the post-selection bin region. This
    # lets the OD boundaries follow the cleanest scattered-light profile while
    # still applying those major-axis boundaries to a wider analysis region.
    positions, fractions, cumulative_od = od_tools.cumulative_od_profile(
        fit["focused_image"],
        *od_tools.full_image_grids(fit["focused_image"].shape),
        od_boundary_region,
        fit["center"],
        fit["direction"],
        float(CONFIG["TOTAL_OD"]),
    )
    od_image = np.full((N_PIXELS, N_PIXELS), np.nan, dtype=float)
    # Convert each pixel's position along the beam into a cumulative OD by
    # interpolation through the monotonic cumulative profile.
    od_image[bin_region] = np.interp(
        fit["major_coord"][bin_region],
        positions,
        cumulative_od,
        left=np.nan,
        right=np.nan,
    )
    edges = od_bin_edges()
    boundary_positions = np.interp(
        edges,
        cumulative_od,
        positions,
        left=positions[0],
        right=positions[-1],
    )
    bin_index = np.full((N_PIXELS, N_PIXELS), NO_BIN, dtype=np.int16)
    for i in range(len(boundary_positions) - 1):
        # Half-open bins avoid double-counting boundary pixels. The final bin is
        # closed on the right so pixels at the configured final OD are included.
        upper = (
            fit["major_coord"] <= boundary_positions[i + 1]
            if i == len(boundary_positions) - 2
            else fit["major_coord"] < boundary_positions[i + 1]
        )
        in_bin = bin_region & (fit["major_coord"] >= boundary_positions[i]) & upper
        bin_index[in_bin] = i
    return bin_index, edges, od_image, positions, fractions, cumulative_od, boundary_positions


def aggregate_sbr(signal_count: float, background_count: float) -> float:
    """Aggregate S:B for a bin from summed signal/background counts."""
    if background_count <= 0:
        return float("inf") if signal_count > 0 else 0.0
    if CONFIG["SBR_DEFINITION"] == "net_over_background":
        return max((signal_count - background_count) / background_count, 0.0)
    return signal_count / background_count


def summarize_bins(profile: dict) -> list[dict]:
    """Summarize both geometric bins and S:B-selected bins."""
    # "geometric" means every pixel assigned to that bin before S:B filtering.
    # "selected" means pixels that survive S:B and bad-pixel filtering.
    summaries = []
    for bin_index in range(int(profile["n_bins"])):
        geometric = profile["geometric_bin_index_image"] == bin_index
        selected = profile["bin_index_image"] == bin_index
        signal_geo = float(np.sum(profile["signal_counts"][geometric]))
        background_geo = float(np.sum(profile["background_counts"][geometric]))
        signal_sel = float(np.sum(profile["signal_counts"][selected]))
        background_sel = float(np.sum(profile["background_counts"][selected]))
        summaries.append({
            "bin_index": bin_index,
            "geometric_pixels": int(np.sum(geometric)),
            "selected_pixels": int(np.sum(selected)),
            "geometric_signal_cluster_events": int(round(signal_geo)),
            "geometric_background_cluster_events": int(round(background_geo)),
            "selected_signal_cluster_events": int(round(signal_sel)),
            "selected_background_cluster_events": int(round(background_sel)),
            "geometric_sbr": aggregate_sbr(signal_geo, background_geo),
            "selected_sbr": aggregate_sbr(signal_sel, background_sel),
        })
    return summaries


def print_summary(profile: dict) -> None:
    """Print a compact QA summary after profile creation."""
    print("Bin summary from calibration images:")
    labels = profile["bin_labels"].tolist()
    for summary in summarize_bins(profile):
        label = labels[summary["bin_index"]]
        print(
            f"  {label}: all pixels={summary['geometric_pixels']}, "
            f"all signal clusters={summary['geometric_signal_cluster_events']}, "
            f"all background clusters={summary['geometric_background_cluster_events']}, "
            f"all-pixel S:B={summary['geometric_sbr']:.3g}; "
            f"selected pixels={summary['selected_pixels']}, "
            f"selected signal clusters={summary['selected_signal_cluster_events']}, "
            f"selected background clusters={summary['selected_background_cluster_events']}, "
            f"selected S:B={summary['selected_sbr']:.3g}"
        )


def build_profile(signal_counts: np.ndarray, background_counts: np.ndarray) -> dict:
    """Build the complete saved profile dictionary."""
    if signal_counts.shape != background_counts.shape:
        raise ValueError("Signal and background images must have matching shapes.")
    fit = fit_beam(signal_counts, background_counts)
    bad_mask = bad_pixel_mask(CONFIG["BAD_PIXELS"])
    sbr_image = calculate_sbr_image(signal_counts, background_counts, CONFIG["SBR_DEFINITION"])

    mask_region = region_mask(
        fit,
        CONFIG["MASK_MAJOR_SIGMA_RADIUS"],
        CONFIG["MASK_MINOR_SIGMA_RADIUS"],
    )
    bin_region = region_mask(
        fit,
        CONFIG["BIN_MAJOR_SIGMA_RADIUS"],
        CONFIG["BIN_MINOR_SIGMA_RADIUS"],
    )
    od_boundary_region = region_mask(
        fit,
        CONFIG["OD_BOUNDARY_MAJOR_SIGMA_RADIUS"],
        CONFIG["OD_BOUNDARY_MINOR_SIGMA_RADIUS"],
    )
    mask_image = mask_region & ~bad_mask
    if CONFIG["MASK_USES_SBR_THRESHOLD"]:
        # Usually the camera mask should reflect geometry + bad pixels only.
        # Enable this only when the physical camera mask should also exclude
        # low-S:B pixels.
        mask_image &= sbr_acceptance_mask(sbr_image, CONFIG["PIXEL_SBR_THRESHOLD"])

    mode = CONFIG["BIN_MODE"]
    od_image = np.full((N_PIXELS, N_PIXELS), np.nan, dtype=float)
    od_positions = np.array([], dtype=float)
    od_fractions = np.array([], dtype=float)
    od_cumulative = np.array([], dtype=float)
    od_boundary_positions = np.array([], dtype=float)
    if mode == "gaussian":
        geometric_bin_index, bin_edges = make_gaussian_bins(fit, bin_region)
        bin_labels = np.asarray([f"x {bin_edges[i]:.3g} to {bin_edges[i + 1]:.3g}" for i in range(len(bin_edges) - 1)])
    elif mode == "od":
        (
            geometric_bin_index,
            bin_edges,
            od_image,
            od_positions,
            od_fractions,
            od_cumulative,
            od_boundary_positions,
        ) = make_od_bins(fit, bin_region, od_boundary_region)
        bin_labels = np.asarray([f"OD {bin_edges[i]:g}-{bin_edges[i + 1]:g}" for i in range(len(bin_edges) - 1)])
    else:
        raise ValueError("BIN_MODE must be 'gaussian' or 'od'.")

    selected = (
        (geometric_bin_index != NO_BIN)
        & sbr_acceptance_mask(sbr_image, CONFIG["PIXEL_SBR_THRESHOLD"])
        & ~bad_mask
    )
    bin_index_image = np.full((N_PIXELS, N_PIXELS), NO_BIN, dtype=np.int16)
    # bin_index_image is the only spatial object the analyzer needs. If a
    # centroid rounds to a pixel with NO_BIN, that event is rejected.
    bin_index_image[selected] = geometric_bin_index[selected]

    # Keep this profile self-contained. The analyzer should not need to know
    # anything about Gaussian fits, OD models, or config choices to process data.
    profile = {
        "schema_version": np.asarray("TPX3_BIN_PROFILE_V1"),
        "created_at": np.asarray(datetime.today().isoformat(timespec="seconds")),
        "bin_mode": np.asarray(mode),
        "signal_image_path": np.asarray(str(resolve_path(CONFIG["SIGNAL_IMAGE"]))),
        "background_image_path": np.asarray(str(resolve_path(CONFIG["BACKGROUND_IMAGE"]))),
        "signal_counts": signal_counts,
        "background_counts": background_counts,
        "background_subtracted_counts": fit["focused_image"],
        "sbr_image": sbr_image,
        "mask_image": mask_image,
        "bin_index_image": bin_index_image,
        "geometric_bin_index_image": geometric_bin_index,
        "selected_bin_mask": selected,
        "geometric_bin_mask": geometric_bin_index != NO_BIN,
        "bad_pixel_mask": bad_mask,
        "fit_center": fit["center"],
        "fit_direction": fit["direction"],
        "fit_normal": fit["normal"],
        "fit_sigma_major": np.asarray(fit["sigma_major"]),
        "fit_sigma_minor": np.asarray(fit["sigma_minor"]),
        "fit_angle_deg": np.asarray(fit["angle_deg"]),
        "fit_rough_roi": fit["rough_roi"],
        "mask_vertices": roi_corners(fit, CONFIG["MASK_MAJOR_SIGMA_RADIUS"], CONFIG["MASK_MINOR_SIGMA_RADIUS"]),
        "bin_region_vertices": roi_corners(fit, CONFIG["BIN_MAJOR_SIGMA_RADIUS"], CONFIG["BIN_MINOR_SIGMA_RADIUS"]),
        "od_boundary_region_mask": od_boundary_region,
        "od_boundary_region_vertices": roi_corners(
            fit,
            CONFIG["OD_BOUNDARY_MAJOR_SIGMA_RADIUS"],
            CONFIG["OD_BOUNDARY_MINOR_SIGMA_RADIUS"],
        ),
        "bin_edges": bin_edges,
        "bin_labels": bin_labels,
        "n_bins": np.asarray(len(bin_edges) - 1, dtype=np.int64),
        "od_image": od_image,
        "od_positions": od_positions,
        "od_cumulative_fraction": od_fractions,
        "od_cumulative": od_cumulative,
        "od_boundary_positions": od_boundary_positions,
        "config_json": np.asarray(json.dumps(CONFIG, indent=2, default=str)),
    }
    return profile


def profile_prefix(profile: dict) -> str:
    """Build a descriptive filename prefix from the important bin settings."""
    if CONFIG["PROFILE_NAME_PREFIX"]:
        return str(CONFIG["PROFILE_NAME_PREFIX"])
    timestamp = datetime.today().strftime("%Y-%m-%d_%H-%M")
    mode = str(profile["bin_mode"])
    if mode == "gaussian":
        bin_part = f"{int(profile['n_bins'])}gaussBins"
    else:
        edge_part = "_".join(sanitize_number(float(edge)) for edge in profile["bin_edges"])
        bin_part = f"ODbins_{edge_part}"
    region_part = (
        f"binRegion_{sanitize_number(CONFIG['BIN_MAJOR_SIGMA_RADIUS'])}x"
        f"{sanitize_number(CONFIG['BIN_MINOR_SIGMA_RADIUS'])}sigma_"
        f"mask_{sanitize_number(CONFIG['MASK_MAJOR_SIGMA_RADIUS'])}x"
        f"{sanitize_number(CONFIG['MASK_MINOR_SIGMA_RADIUS'])}sigma"
    )
    if mode == "od":
        region_part += (
            f"_odBoundary_{sanitize_number(CONFIG['OD_BOUNDARY_MAJOR_SIGMA_RADIUS'])}x"
            f"{sanitize_number(CONFIG['OD_BOUNDARY_MINOR_SIGMA_RADIUS'])}sigma"
        )
    sbr_part = f"{sanitize_number(CONFIG['PIXEL_SBR_THRESHOLD'])}SBR"
    return f"{bin_part}_{region_part}_{sbr_part}_{timestamp}"


def save_tiff_mask(mask_image: np.ndarray, output_path: Path) -> None:
    # TIFF convention from older code: 0 means allowed, 255 means masked.
    grid = np.full(mask_image.shape, 255, dtype=np.uint8)
    grid[mask_image] = 0
    Image.fromarray(np.flipud(grid)).save(output_path)
    print(f"Saved TIFF mask: {output_path}")


def finite_for_plot(image: np.ndarray) -> np.ndarray:
    """Replace NaN/inf with finite values for imshow color scaling."""
    out = np.array(image, dtype=float, copy=True)
    finite = out[np.isfinite(out)]
    fill = float(np.max(finite)) if finite.size else 0.0
    out[~np.isfinite(out)] = fill
    return out


def load_off_resonant_comparison_image() -> np.ndarray | None:
    """Load optional broad-beam MOT comparison image with its background."""
    signal_path = CONFIG["OFF_RESONANT_IMAGE"]
    background_path = CONFIG["OFF_RESONANT_BACKGROUND_IMAGE"]
    if signal_path is None and background_path is None:
        return None
    if signal_path is None or background_path is None:
        raise ValueError(
            "OFF_RESONANT_IMAGE and OFF_RESONANT_BACKGROUND_IMAGE must either "
            "both be provided or both be None."
        )
    signal = load_count_image(signal_path, "off-resonant signal")
    background = load_count_image(background_path, "off-resonant background")
    comparison = signal - background
    if CONFIG["CLIP_NEGATIVE_COUNTS"]:
        comparison = np.clip(comparison, 0.0, None)
    return comparison


def save_od_comparison_plot(profile: dict, output_path: Path) -> bool:
    """Save the od_along_beam_compare-style plot when comparison images exist."""
    comparison_image = load_off_resonant_comparison_image()
    if comparison_image is None:
        return False
    if str(profile["bin_mode"]) != "od":
        return False

    center = profile["fit_center"]
    direction = profile["fit_direction"]
    sigma_major = float(profile["fit_sigma_major"])
    sigma_minor = float(profile["fit_sigma_minor"])
    full_x, full_y = od_tools.full_image_grids(profile["background_subtracted_counts"].shape)
    integration_mask = profile["od_boundary_region_mask"]
    profile_bin_width = float(CONFIG["OD_COMPARISON_PROFILE_BIN_WIDTH_PIXELS"])
    smoothing_bins = int(CONFIG["OD_COMPARISON_PROFILE_SMOOTHING_BINS"])

    (
        profile_positions,
        scattered_profile,
        scattered_profile_normalized,
        od_density_profile,
        od_density_profile_normalized,
    ) = od_tools.binned_shape_profiles(
        profile["background_subtracted_counts"],
        full_x,
        full_y,
        integration_mask,
        center,
        direction,
        float(CONFIG["TOTAL_OD"]),
        profile_bin_width,
        smoothing_bins,
    )
    comparison_profile, comparison_profile_normalized = od_tools.binned_intensity_profile(
        comparison_image,
        full_x,
        full_y,
        integration_mask,
        center,
        direction,
        np.r_[profile_positions[0] - 0.5 * profile_bin_width, profile_positions + 0.5 * profile_bin_width],
        smoothing_bins,
    )

    # Use the OD bin edges as target positions so the same vertical lines show
    # where the actual analysis bins begin/end relative to the MOT-shape proxy.
    targets = od_tools.positions_for_target_ods(
        profile["od_positions"],
        profile["od_cumulative"],
        tuple(float(edge) for edge in profile["bin_edges"]),
    )
    config = od_tools.Config(
        signal_path=str(resolve_path(CONFIG["SIGNAL_IMAGE"])),
        background_path=str(resolve_path(CONFIG["BACKGROUND_IMAGE"])),
        comparison_image_path=str(resolve_path(CONFIG["OFF_RESONANT_IMAGE"])),
        total_od=float(CONFIG["TOTAL_OD"]),
        target_ods=tuple(float(edge) for edge in profile["bin_edges"]),
        propagation_sign=int(CONFIG["PROPAGATION_SIGN"]),
        interactive_roi=False,
        rough_roi=tuple(int(v) for v in profile["fit_rough_roi"]),
        major_sigma_radius=float(CONFIG["OD_BOUNDARY_MAJOR_SIGMA_RADIUS"]),
        minor_sigma_radius=float(CONFIG["OD_BOUNDARY_MINOR_SIGMA_RADIUS"]),
        clip_negative_counts=bool(CONFIG["CLIP_NEGATIVE_COUNTS"]),
        profile_bin_width_pixels=profile_bin_width,
        profile_smoothing_bins=smoothing_bins,
        plot_path=str(output_path),
        csv_path=str(output_path.with_suffix(".csv")),
        background_subtracted_path=str(output_path.with_name(output_path.stem + "_background_subtracted.npy")),
        integration_mask_path=str(output_path.with_name(output_path.stem + "_integration_mask.npy")),
        colormap="magma",
        figure_size=(13.0, 8.0),
        dpi=200,
        show_plot=bool(CONFIG["SHOW_PLOTS"]),
    )
    od_tools.make_plot(
        profile["background_subtracted_counts"],
        tuple(int(v) for v in profile["fit_rough_roi"]),
        integration_mask,
        profile["od_boundary_region_vertices"],
        center,
        direction,
        sigma_major,
        sigma_minor,
        profile["od_positions"],
        profile["od_cumulative_fraction"],
        profile["od_cumulative"],
        profile_positions,
        scattered_profile_normalized,
        od_density_profile_normalized,
        comparison_profile_normalized,
        targets,
        float(profile["fit_angle_deg"]),
        config,
    )
    np.save(config.integration_mask_path, integration_mask)
    np.save(config.background_subtracted_path, profile["background_subtracted_counts"])
    print(f"Saved OD comparison plot: {output_path}")
    return True


def save_profile_plot(profile: dict, output_path: Path) -> None:
    """Save the QA figure used to inspect the generated profile."""
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(13, 11), constrained_layout=True)
    layout = fig.add_gridspec(3, 2)
    ax_signal = fig.add_subplot(layout[0, 0])
    ax_sbr = fig.add_subplot(layout[0, 1])
    ax_bins = fig.add_subplot(layout[1, 0])
    ax_counts = fig.add_subplot(layout[1, 1])
    ax_profile = fig.add_subplot(layout[2, :])

    image_kwargs = {
        "origin": "lower",
        "interpolation": "nearest",
        "extent": (-0.5, N_PIXELS - 0.5, -0.5, N_PIXELS - 0.5),
    }
    im_signal = ax_signal.imshow(profile["background_subtracted_counts"], cmap="magma", **image_kwargs)
    fig.colorbar(im_signal, ax=ax_signal, label="signal-background counts")
    ax_signal.plot(
        np.r_[profile["mask_vertices"][:, 0], profile["mask_vertices"][0, 0]],
        np.r_[profile["mask_vertices"][:, 1], profile["mask_vertices"][0, 1]],
        color="cyan",
        linewidth=1.0,
        label="mask",
    )
    ax_signal.plot(
        np.r_[profile["bin_region_vertices"][:, 0], profile["bin_region_vertices"][0, 0]],
        np.r_[profile["bin_region_vertices"][:, 1], profile["bin_region_vertices"][0, 1]],
        color="white",
        linewidth=1.0,
        label="bin region",
    )
    if str(profile["bin_mode"]) == "od":
        ax_signal.plot(
            np.r_[profile["od_boundary_region_vertices"][:, 0], profile["od_boundary_region_vertices"][0, 0]],
            np.r_[profile["od_boundary_region_vertices"][:, 1], profile["od_boundary_region_vertices"][0, 1]],
            color="yellow",
            linewidth=1.0,
            label="OD boundary region",
        )
    ax_signal.set_title("Calibration image and regions")
    ax_signal.legend(loc="lower left")

    im_sbr = ax_sbr.imshow(finite_for_plot(profile["sbr_image"]), cmap="viridis", **image_kwargs)
    fig.colorbar(im_sbr, ax=ax_sbr, label="pixel S:B")
    ax_sbr.contour(profile["selected_bin_mask"], levels=[0.5], colors="white", linewidths=0.4, origin="lower")
    ax_sbr.set_title("S:B image; selected-bin outline")

    selected_bins = np.ma.masked_where(profile["bin_index_image"] == NO_BIN, profile["bin_index_image"])
    im_bins = ax_bins.imshow(selected_bins, cmap="tab20", **image_kwargs)
    fig.colorbar(im_bins, ax=ax_bins, label="bin index")
    ax_bins.contour(profile["mask_image"], levels=[0.5], colors="cyan", linewidths=0.5, origin="lower")
    ax_bins.set_title("Selected pixels by bin; mask outline")

    summaries = summarize_bins(profile)
    labels = profile["bin_labels"].tolist()
    x = np.arange(len(labels))
    width = 0.42
    all_counts = [s["geometric_signal_cluster_events"] for s in summaries]
    selected_counts = [s["selected_signal_cluster_events"] for s in summaries]
    ax_counts.bar(x - width / 2, all_counts, width=width, label="all bin pixels")
    ax_counts.bar(x + width / 2, selected_counts, width=width, label="selected pixels")
    ax_counts.set_xticks(x, labels, rotation=35, ha="right")
    ax_counts.set_ylabel("signal cluster events")
    ax_counts.set_title("Calibration counts per bin")
    ax_counts.grid(axis="y", alpha=0.25)
    ax_counts.legend()

    fit_center = profile["fit_center"]
    fit_direction = profile["fit_direction"]
    full_x, full_y = od_tools.full_image_grids(profile["background_subtracted_counts"].shape)
    positions = (full_x - fit_center[0]) * fit_direction[0] + (full_y - fit_center[1]) * fit_direction[1]
    mask = profile["od_boundary_region_mask"] if str(profile["bin_mode"]) == "od" else profile["geometric_bin_mask"]
    # The bottom panel reduces the 2D calibration image to the same 1D
    # propagation coordinate used to define Gaussian/OD bin boundaries.
    masked_positions = positions[mask].ravel()
    masked_counts = profile["background_subtracted_counts"][mask].ravel()
    edges = np.arange(float(np.min(masked_positions)), float(np.max(masked_positions)) + 1.0, 1.0)
    if len(edges) < 2:
        edges = np.array([float(np.min(masked_positions)), float(np.min(masked_positions)) + 1.0])
    counts, edges = np.histogram(masked_positions, bins=edges, weights=masked_counts)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax_profile.plot(centers, od_tools.normalized_profile(counts), color="tab:orange", label="scattered signal")
    gaussian = np.exp(-0.5 * (centers / float(profile["fit_sigma_major"])) ** 2)
    ax_profile.plot(centers, od_tools.normalized_profile(gaussian), "--", color="tab:blue", label="Gaussian fit")
    if str(profile["bin_mode"]) == "od" and len(profile["od_positions"]) > 0:
        # Convert OD bin edges back into propagation-axis positions so the user
        # can see where OD boundaries fall on the scattered-light profile.
        boundary_positions = profile["od_boundary_positions"]
        for edge, boundary in zip(profile["bin_edges"], boundary_positions):
            if np.isfinite(boundary):
                ax_profile.axvline(boundary, color="0.35", linestyle=":", linewidth=0.9)
                ax_profile.text(boundary, 1.02, f"OD {edge:g}", rotation=90, va="bottom", ha="center", fontsize=8)
    elif str(profile["bin_mode"]) == "gaussian":
        for edge in profile["bin_edges"]:
            ax_profile.axvline(edge, color="0.35", linestyle=":", linewidth=0.9)
    ax_profile.set_ylim(-0.04, 1.15)
    ax_profile.set_xlabel("distance along fitted propagation direction [pixels]")
    ax_profile.set_ylabel("normalized counts")
    ax_profile.set_title("Scattered-light profile and bin boundaries")
    ax_profile.grid(alpha=0.25)
    ax_profile.legend()

    for ax in (ax_signal, ax_sbr, ax_bins):
        ax.set_xlim(-0.5, N_PIXELS - 0.5)
        ax.set_ylim(-0.5, N_PIXELS - 0.5)
        ax.set_xlabel("x [pixels]")
        ax.set_ylabel("y [pixels]")
        ax.set_aspect("equal")

    fig.savefig(output_path, format=plot_format(), dpi=300)
    if CONFIG["SHOW_PLOTS"]:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved profile plot: {output_path}")


def axis_profile(
    image: np.ndarray,
    coordinate: np.ndarray,
    selection: np.ndarray,
    bin_width: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a 1D weighted profile along one fitted coordinate."""
    selected_coordinate = coordinate[selection].ravel()
    selected_counts = image[selection].ravel()
    if selected_coordinate.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    edges = np.arange(
        float(np.min(selected_coordinate)),
        float(np.max(selected_coordinate)) + bin_width,
        bin_width,
    )
    if len(edges) < 2:
        edges = np.array([float(np.min(selected_coordinate)), float(np.min(selected_coordinate)) + bin_width])
    counts, edges = np.histogram(selected_coordinate, bins=edges, weights=selected_counts)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, counts.astype(float)


def save_gaussian_fit_plot(profile: dict, output_path: Path) -> None:
    """Save plots that show the fitted Gaussian beam shape."""
    from matplotlib import pyplot as plt

    image = profile["background_subtracted_counts"]
    center = profile["fit_center"]
    direction = profile["fit_direction"]
    normal = profile["fit_normal"]
    sigma_major = float(profile["fit_sigma_major"])
    sigma_minor = float(profile["fit_sigma_minor"])
    full_x, full_y = od_tools.full_image_grids(image.shape)
    major_coord = (full_x - center[0]) * direction[0] + (full_y - center[1]) * direction[1]
    minor_coord = (full_x - center[0]) * normal[0] + (full_y - center[1]) * normal[1]

    # Use narrow slices through the fitted center for the 1D profiles. These are
    # not used for fitting; they are a visual sanity check on the 2D Gaussian fit.
    major_slice = np.abs(minor_coord) <= max(1.0, sigma_minor)
    minor_slice = np.abs(major_coord) <= max(1.0, sigma_major)
    major_x, major_counts = axis_profile(image, major_coord, major_slice)
    minor_x, minor_counts = axis_profile(image, minor_coord, minor_slice)
    major_gaussian = od_tools.normalized_profile(np.exp(-0.5 * (major_x / sigma_major) ** 2))
    minor_gaussian = od_tools.normalized_profile(np.exp(-0.5 * (minor_x / sigma_minor) ** 2))

    fig = plt.figure(figsize=(12, 8), constrained_layout=True)
    layout = fig.add_gridspec(2, 2)
    ax_image = fig.add_subplot(layout[:, 0])
    ax_major = fig.add_subplot(layout[0, 1])
    ax_minor = fig.add_subplot(layout[1, 1])

    image_kwargs = {
        "origin": "lower",
        "interpolation": "nearest",
        "extent": (-0.5, N_PIXELS - 0.5, -0.5, N_PIXELS - 0.5),
    }
    im = ax_image.imshow(image, cmap="magma", **image_kwargs)
    fig.colorbar(im, ax=ax_image, label="signal-background counts")
    ax_image.plot(center[0], center[1], "cx", markersize=7, markeredgewidth=1.5)

    half_major = CONFIG["MASK_MAJOR_SIGMA_RADIUS"] * sigma_major
    half_minor = CONFIG["MASK_MINOR_SIGMA_RADIUS"] * sigma_minor
    major_line = np.array([center - half_major * direction, center + half_major * direction])
    minor_line = np.array([center - half_minor * normal, center + half_minor * normal])
    ax_image.plot(major_line[:, 0], major_line[:, 1], color="cyan", linewidth=1.2, label="major axis")
    ax_image.plot(minor_line[:, 0], minor_line[:, 1], color="white", linewidth=1.2, label="minor axis")
    ax_image.plot(
        np.r_[profile["mask_vertices"][:, 0], profile["mask_vertices"][0, 0]],
        np.r_[profile["mask_vertices"][:, 1], profile["mask_vertices"][0, 1]],
        color="cyan",
        linewidth=0.8,
        linestyle="--",
        label="mask region",
    )
    ax_image.plot(
        np.r_[profile["bin_region_vertices"][:, 0], profile["bin_region_vertices"][0, 0]],
        np.r_[profile["bin_region_vertices"][:, 1], profile["bin_region_vertices"][0, 1]],
        color="white",
        linewidth=0.8,
        linestyle="--",
        label="bin region",
    )
    if str(profile["bin_mode"]) == "od":
        ax_image.plot(
            np.r_[profile["od_boundary_region_vertices"][:, 0], profile["od_boundary_region_vertices"][0, 0]],
            np.r_[profile["od_boundary_region_vertices"][:, 1], profile["od_boundary_region_vertices"][0, 1]],
            color="yellow",
            linewidth=0.8,
            linestyle="--",
            label="OD boundary region",
        )
    ax_image.set_title(
        f"Gaussian beam fit: angle={float(profile['fit_angle_deg']):.2f} deg, "
        f"sigma={sigma_major:.2f} x {sigma_minor:.2f} px"
    )
    ax_image.set_xlabel("x [pixels]")
    ax_image.set_ylabel("y [pixels]")
    ax_image.set_aspect("equal")
    ax_image.legend(loc="lower left")

    ax_major.plot(major_x, od_tools.normalized_profile(major_counts), color="tab:orange", label="data slice")
    ax_major.plot(major_x, major_gaussian, "--", color="tab:blue", label="Gaussian")
    ax_major.set_title("Profile along propagation axis")
    ax_major.set_xlabel("major-coordinate pixels")
    ax_major.set_ylabel("normalized counts")
    ax_major.grid(alpha=0.25)
    ax_major.legend()

    ax_minor.plot(minor_x, od_tools.normalized_profile(minor_counts), color="tab:orange", label="data slice")
    ax_minor.plot(minor_x, minor_gaussian, "--", color="tab:blue", label="Gaussian")
    ax_minor.set_xlim(-50,50)
    ax_minor.set_title("Profile transverse to propagation")
    ax_minor.set_xlabel("minor-coordinate pixels")
    ax_minor.set_ylabel("normalized counts")
    ax_minor.grid(alpha=0.25)
    ax_minor.legend()

    fig.savefig(output_path, format=plot_format(), dpi=300)
    if CONFIG["SHOW_PLOTS"]:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved Gaussian fit plot: {output_path}")


def save_profile(profile: dict) -> tuple[Path, Path, Path, Path]:
    """Write profile, QA plot, TIFF mask, and JSON summary together."""
    prefix = profile_prefix(profile)
    out_dir = output_directory(prefix)
    out_dir.mkdir(parents=True, exist_ok=True)
    profile_path = out_dir / f"{prefix}_pixel_bin_profile.npz"
    plot_path = out_dir / f"{prefix}_profile_QA.{plot_format()}"
    fit_plot_path = out_dir / f"{prefix}_gaussian_fit_QA.{plot_format()}"
    od_comparison_plot_path = out_dir / f"{prefix}_od_comparison_QA.{plot_format()}"
    mask_path = out_dir / f"{prefix}_pixel_mask.tiff"
    metadata_path = out_dir / f"{prefix}_profile_summary.json"

    np.savez_compressed(profile_path, **profile)
    save_profile_plot(profile, plot_path)
    if CONFIG["SAVE_GAUSSIAN_FIT_PLOTS"]:
        save_gaussian_fit_plot(profile, fit_plot_path)
    od_comparison_saved = save_od_comparison_plot(profile, od_comparison_plot_path)
    save_tiff_mask(profile["mask_image"], mask_path)
    metadata = {
        "profile_path": str(profile_path),
        "plot_path": str(plot_path),
        "gaussian_fit_plot_path": (
            str(fit_plot_path) if CONFIG["SAVE_GAUSSIAN_FIT_PLOTS"] else None
        ),
        "od_comparison_plot_path": (
            str(od_comparison_plot_path) if od_comparison_saved else None
        ),
        "mask_path": str(mask_path),
        "bin_mode": str(profile["bin_mode"]),
        "n_bins": int(profile["n_bins"]),
        "bin_labels": profile["bin_labels"].tolist(),
        "fit_center": profile["fit_center"].tolist(),
        "fit_direction": profile["fit_direction"].tolist(),
        "fit_sigma_major": float(profile["fit_sigma_major"]),
        "fit_sigma_minor": float(profile["fit_sigma_minor"]),
        "fit_angle_deg": float(profile["fit_angle_deg"]),
        "mask_pixels": int(np.sum(profile["mask_image"])),
        "geometric_bin_pixels": int(np.sum(profile["geometric_bin_mask"])),
        "selected_bin_pixels": int(np.sum(profile["selected_bin_mask"])),
        "od_boundary_region_pixels": int(np.sum(profile["od_boundary_region_mask"])),
        "od_boundary_positions": profile["od_boundary_positions"].tolist(),
        "bin_summaries": summarize_bins(profile),
        "config": CONFIG,
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"Saved profile: {profile_path}")
    print(f"Saved summary: {metadata_path}")
    return profile_path, plot_path, mask_path, metadata_path


def main() -> None:
    """Entry point for one calibration/profile-generation run."""
    if not CONFIG["SHOW_PLOTS"]:
        matplotlib.use("Agg")

    signal_counts = load_count_image(CONFIG["SIGNAL_IMAGE"], "signal")
    background_counts = load_count_image(CONFIG["BACKGROUND_IMAGE"], "background")
    profile = build_profile(signal_counts, background_counts)
    print_summary(profile)
    save_profile(profile)


if __name__ == "__main__":
    main()
