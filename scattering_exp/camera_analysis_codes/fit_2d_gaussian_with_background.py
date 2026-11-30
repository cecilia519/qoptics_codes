"""Fit a single-photon camera image to a rotated 2D Gaussian.

This version optionally subtracts a background image before fitting. Use this
when you have one image taken with the scattering beam on and another image
taken with the scattering beam blocked.

The configuration block at the top is intended to be the main place you edit.
Run with:

    python3 fitting_cluster_images/fit_2d_gaussian_with_background.py

For a non-interactive run using the configured ROI:

    python3 fitting_cluster_images/fit_2d_gaussian_with_background.py --no-interactive
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import math
import os
import sys

_LOCAL_CACHE = Path(__file__).resolve().parent / ".cache"
os.environ.setdefault("MPLCONFIGDIR", str(_LOCAL_CACHE / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_LOCAL_CACHE))

import matplotlib

if "--no-show" in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import curve_fit


# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True)
class Config:
    # Signal image. Use None to auto-pick the first .npy file in this folder.
    data_path: Path | None = Path("/data/LMI/20261105_focussed_repump/initial_imaging/20261120_secondary_scattering/signal_and_FR2p0_13h12m48s/cluster_centroid_image.npy")

    # Optional image taken with the scattering beam blocked. Set to None to skip
    # background subtraction. The shape must match data_path.
    background_path: Path | None = Path("/data/LMI/20261105_focussed_repump/initial_imaging/20261120_secondary_scattering/bkgnd_13h07m48s/cluster_centroid_image.npy")

    # Scale applied to the background before subtraction. Usually 1.0 unless the
    # signal/background images used different exposure times or frame counts.
    background_scale: float = 1 #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

    # Save the background-subtracted image. Use None to save as
    # "<input_file_stem>_background_subtracted.npy" when background_path is set.
    save_subtracted_data_path: Path | None = None

    # Clip negative pixels to zero after background subtraction. This is usually
    # helpful for photon counts, but can be set False if you want signed residuals.
    clip_negative_after_subtraction: bool = True

    # If interactive_roi is True, click-drag an ROI on the image and close the
    # ROI window to continue. If False, roi is used directly.
    interactive_roi: bool = True

    # ROI is (x_min, x_max, y_min, y_max), using Python-style exclusive max.
    # Set to None to fit the full image when interactive_roi is False.
    roi: tuple[int, int, int, int] | None = (0, 256, 0, 256)

    # Robust background estimate inside the ROI.
    background_percentile: float = 10.0

    # Line profiles are sampled along the fitted Gaussian's major/minor axes.
    profile_samples: int = 240

    # Average a narrow strip around each axis to make the data profile less
    # sensitive to single-pixel shot noise. Use 0 for a one-pixel-thin slice.
    profile_half_width_pixels: float = 1.5

    # Output file. Use None to save as "<input_file_stem>_gaussian_fit.png".
    save_plot_path: Path | None = None

    # Show figures at the end. Saving still happens when this is False.
    show_plots: bool = True


CONFIG = Config()


# =============================================================================
# Model and helpers
# =============================================================================


def rotated_gaussian(
    xy: tuple[np.ndarray, np.ndarray],
    amplitude: float,
    x0: float,
    y0: float,
    sigma_major: float,
    sigma_minor: float,
    theta: float,
    offset: float,
) -> np.ndarray:
    """Rotated elliptical Gaussian with theta measured from +x toward +y."""
    x, y = xy
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    x_shift = x - x0
    y_shift = y - y0
    x_rot = cos_t * x_shift + sin_t * y_shift
    y_rot = -sin_t * x_shift + cos_t * y_shift

    z = offset + amplitude * np.exp(
        -0.5 * ((x_rot / sigma_major) ** 2 + (y_rot / sigma_minor) ** 2)
    )
    return z.ravel()


def find_default_npy(script_dir: Path) -> Path:
    npy_files = sorted(script_dir.glob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {script_dir}")
    return npy_files[0]


def default_plot_path(data_path: Path) -> Path:
    return data_path.with_name(f"{data_path.stem}_gaussian_fit.png")


def default_subtracted_data_path(data_path: Path) -> Path:
    return data_path.with_name(f"{data_path.stem}_background_subtracted.npy")


def load_fit_image(
    data_path: Path,
    background_path: Path | None,
    background_scale: float,
    clip_negative: bool,
    save_subtracted_path: Path | None,
) -> np.ndarray:
    signal_image = np.load(data_path)
    if signal_image.ndim != 2:
        raise ValueError(f"Expected a 2D signal image array, got shape {signal_image.shape}")

    if background_path is None:
        return signal_image

    background_image = np.load(background_path)
    if background_image.ndim != 2:
        raise ValueError(f"Expected a 2D background image array, got shape {background_image.shape}")
    if background_image.shape != signal_image.shape:
        raise ValueError(
            "Signal and background images must have the same shape: "
            f"{signal_image.shape} != {background_image.shape}"
        )

    subtracted_image = signal_image.astype(float) - float(background_scale) * background_image.astype(float)
    if clip_negative:
        subtracted_image = np.clip(subtracted_image, 0, None)

    if save_subtracted_path is not None:
        save_subtracted_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_subtracted_path, subtracted_image)
        print(f"Saved background-subtracted image: {save_subtracted_path}")

    return subtracted_image


def clean_roi(
    roi: tuple[int, int, int, int] | None, image_shape: tuple[int, int]
) -> tuple[int, int, int, int]:
    height, width = image_shape
    if roi is None:
        return 0, width, 0, height

    x0, x1, y0, y1 = roi
    x0, x1 = sorted((int(round(x0)), int(round(x1))))
    y0, y1 = sorted((int(round(y0)), int(round(y1))))
    x0 = max(0, min(width - 1, x0))
    x1 = max(x0 + 1, min(width, x1))
    y0 = max(0, min(height - 1, y0))
    y1 = max(y0 + 1, min(height, y1))
    return x0, x1, y0, y1


def select_roi(image: np.ndarray, initial_roi: tuple[int, int, int, int] | None) -> tuple[int, int, int, int]:
    roi = clean_roi(initial_roi, image.shape)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(image, origin="lower", cmap="viridis")
    ax.set_title("Click and drag ROI, then close this window")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("y pixel")

    x0, x1, y0, y1 = roi
    patch = Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="white", linewidth=1.5)
    ax.add_patch(patch)

    def on_select(click_event, release_event):
        nonlocal roi
        if click_event.xdata is None or release_event.xdata is None:
            return
        roi = clean_roi(
            (
                int(round(click_event.xdata)),
                int(round(release_event.xdata)),
                int(round(click_event.ydata)),
                int(round(release_event.ydata)),
            ),
            image.shape,
        )
        x_min, x_max, y_min, y_max = roi
        patch.set_xy((x_min, y_min))
        patch.set_width(x_max - x_min)
        patch.set_height(y_max - y_min)
        fig.canvas.draw_idle()

    selector = RectangleSelector(
        ax,
        on_select,
        useblit=True,
        button=[1],
        minspanx=2,
        minspany=2,
        spancoords="data",
        interactive=True,
    )

    # Keep a live reference to the widget; otherwise some backends can garbage
    # collect it and the click-drag interaction silently stops working.
    fig._roi_selector = selector
    plt.show()
    return roi


def estimate_initial_parameters(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z: np.ndarray,
    background_percentile: float,
) -> tuple[float, float, float, float, float, float, float]:
    offset = float(np.percentile(z, background_percentile))
    signal = np.clip(z.astype(float) - offset, 0, None)
    total = float(signal.sum())

    if total <= 0:
        max_y, max_x = np.unravel_index(np.argmax(z), z.shape)
        x0 = float(x_grid[max_y, max_x])
        y0 = float(y_grid[max_y, max_x])
        sigma_major = max(2.0, z.shape[1] / 6.0)
        sigma_minor = max(2.0, z.shape[0] / 6.0)
        return float(z.max() - offset), x0, y0, sigma_major, sigma_minor, 0.0, offset

    x0 = float((x_grid * signal).sum() / total)
    y0 = float((y_grid * signal).sum() / total)
    dx = x_grid - x0
    dy = y_grid - y0
    cov_xx = float((signal * dx * dx).sum() / total)
    cov_yy = float((signal * dy * dy).sum() / total)
    cov_xy = float((signal * dx * dy).sum() / total)

    covariance = np.array([[cov_xx, cov_xy], [cov_xy, cov_yy]])
    eigvals, eigvecs = np.linalg.eigh(covariance)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 1.0)
    eigvecs = eigvecs[:, order]

    sigma_major = float(np.sqrt(eigvals[0]))
    sigma_minor = float(np.sqrt(eigvals[1]))
    theta = float(math.atan2(eigvecs[1, 0], eigvecs[0, 0]))
    amplitude = float(z.max() - offset)
    return amplitude, x0, y0, sigma_major, sigma_minor, theta, offset


def fit_gaussian(
    image: np.ndarray,
    roi: tuple[int, int, int, int],
    background_percentile: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_min, x_max, y_min, y_max = roi
    z = image[y_min:y_max, x_min:x_max].astype(float)
    y_grid, x_grid = np.mgrid[y_min:y_max, x_min:x_max]

    initial = estimate_initial_parameters(x_grid, y_grid, z, background_percentile)
    roi_width = x_max - x_min
    roi_height = y_max - y_min
    max_sigma = float(max(roi_width, roi_height) * 2)

    lower = [0.0, x_min, y_min, 0.5, 0.5, -np.pi, 0.0]
    upper = [np.inf, x_max, y_max, max_sigma, max_sigma, np.pi, np.inf]

    params, covariance = curve_fit(
        rotated_gaussian,
        (x_grid, y_grid),
        z.ravel(),
        p0=initial,
        bounds=(lower, upper),
        maxfev=50000,
    )

    # Label the larger fitted sigma as sigma_major for consistent reporting.
    if params[4] > params[3]:
        params = params.copy()
        params[3], params[4] = params[4], params[3]
        params[5] += np.pi / 2

    params[5] = ((params[5] + np.pi / 2) % np.pi) - np.pi / 2
    fitted = rotated_gaussian((x_grid, y_grid), *params).reshape(z.shape)
    return params, covariance, z, fitted


def sensor_axis_widths(sigma_major: float, sigma_minor: float, theta: float) -> tuple[float, float]:
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    sigma_x = math.sqrt((sigma_major * cos_t) ** 2 + (sigma_minor * sin_t) ** 2)
    sigma_y = math.sqrt((sigma_major * sin_t) ** 2 + (sigma_minor * cos_t) ** 2)
    return sigma_x, sigma_y


def t_bounds_for_axis(
    center: tuple[float, float],
    direction: tuple[float, float],
    roi: tuple[int, int, int, int],
) -> tuple[float, float]:
    x0, y0 = center
    ux, uy = direction
    x_min, x_max, y_min, y_max = roi
    bounds: list[tuple[float, float]] = []

    if abs(ux) > 1e-12:
        bounds.append(((x_min - x0) / ux, ((x_max - 1) - x0) / ux))
    else:
        bounds.append((-np.inf, np.inf))

    if abs(uy) > 1e-12:
        bounds.append(((y_min - y0) / uy, ((y_max - 1) - y0) / uy))
    else:
        bounds.append((-np.inf, np.inf))

    t_min = max(min(pair) for pair in bounds)
    t_max = min(max(pair) for pair in bounds)
    return float(t_min), float(t_max)


def profile_along_axis(
    image: np.ndarray,
    params: np.ndarray,
    roi: tuple[int, int, int, int],
    direction: tuple[float, float],
    half_width_pixels: float,
    samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, x0, y0, _, _, _, _ = params
    ux, uy = direction
    px, py = -uy, ux
    t_min, t_max = t_bounds_for_axis((x0, y0), direction, roi)
    t = np.linspace(t_min, t_max, int(samples))

    half_width_pixels = max(0.0, float(half_width_pixels))
    if half_width_pixels == 0:
        offsets = np.array([0.0])
    else:
        offset_count = max(3, int(math.ceil(2 * half_width_pixels)) + 1)
        offsets = np.linspace(-half_width_pixels, half_width_pixels, offset_count)

    xs = x0 + t[:, None] * ux + offsets[None, :] * px
    ys = y0 + t[:, None] * uy + offsets[None, :] * py
    data_samples = map_coordinates(
        image.astype(float),
        [ys.ravel(), xs.ravel()],
        order=1,
        mode="constant",
        cval=np.nan,
    ).reshape(t.size, offsets.size)

    fit_samples = rotated_gaussian((xs, ys), *params).reshape(t.size, offsets.size)
    return t, np.nanmean(data_samples, axis=1), np.nanmean(fit_samples, axis=1)


def make_plots(
    image: np.ndarray,
    roi: tuple[int, int, int, int],
    params: np.ndarray,
    roi_data: np.ndarray,
    fitted: np.ndarray,
    profile_samples: int,
    profile_half_width_pixels: float,
    fit_summary_text: str,
    save_path: Path | None,
    show: bool,
) -> None:
    x_min, x_max, y_min, y_max = roi
    _, x0, y0, sigma_major, sigma_minor, theta, _ = params
    major_direction = (math.cos(theta), math.sin(theta))
    minor_direction = (-math.sin(theta), math.cos(theta))

    t_major, data_major, fit_major = profile_along_axis(
        image, params, roi, major_direction, profile_half_width_pixels, profile_samples
    )
    t_minor, data_minor, fit_minor = profile_along_axis(
        image, params, roi, minor_direction, profile_half_width_pixels, profile_samples
    )

    fig = plt.figure(figsize=(13, 7), constrained_layout=True)
    layout = fig.add_gridspec(2, 2, width_ratios=(1.05, 1.0))
    ax0 = fig.add_subplot(layout[:, 0])
    ax0.imshow(image, origin="lower", cmap="viridis")
    ax0.add_patch(
        Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, fill=False, color="white", linewidth=1.5)
    )
    ax0.plot(x0, y0, "rx", markersize=9, markeredgewidth=2)

    for direction, color, label in (
        (major_direction, "white", "major axis"),
        (minor_direction, "tab:orange", "minor axis"),
    ):
        t_min, t_max = t_bounds_for_axis((x0, y0), direction, roi)
        ux, uy = direction
        ax0.plot(
            [x0 + t_min * ux, x0 + t_max * ux],
            [y0 + t_min * uy, y0 + t_max * uy],
            color=color,
            linewidth=1.6,
            label=label,
        )

    ax0.set_title("Camera image, ROI, and fitted axes")
    ax0.set_xlabel("x pixel")
    ax0.set_ylabel("y pixel")
    ax0.legend(loc="upper right")
    ax0.text(
        0.02,
        0.02,
        fit_summary_text,
        transform=ax0.transAxes,
        va="bottom",
        ha="left",
        fontsize=10,
        color="white",
        family="monospace",
        bbox={"facecolor": "black", "alpha": 0.62, "edgecolor": "white", "linewidth": 0.8},
    )

    ax1 = fig.add_subplot(layout[0, 1])
    ax1.plot(t_major, data_major, ".", color="tab:blue", markersize=4, label="data")
    ax1.plot(t_major, fit_major, "-", color="black", linewidth=2, label="fit")
    ax1.axvline(-sigma_major, color="0.55", linestyle="--", linewidth=1)
    ax1.axvline(sigma_major, color="0.55", linestyle="--", linewidth=1)
    ax1.set_title("Major-axis profile")
    ax1.set_xlabel("distance from center (pixels)")
    ax1.set_ylabel("counts")
    ax1.legend()

    ax2 = fig.add_subplot(layout[1, 1])
    ax2.plot(t_minor, data_minor, ".", color="tab:blue", markersize=4, label="data")
    ax2.plot(t_minor, fit_minor, "-", color="black", linewidth=2, label="fit")
    ax2.axvline(-sigma_minor, color="0.55", linestyle="--", linewidth=1)
    ax2.axvline(sigma_minor, color="0.55", linestyle="--", linewidth=1)
    ax2.set_title("Minor-axis profile")
    ax2.set_xlabel("distance from center (pixels)")
    ax2.set_ylabel("counts")
    ax2.legend()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
        print(f"Saved plot: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-interactive", action="store_true", help="Use CONFIG.roi without click-drag selection.")
    parser.add_argument("--no-show", action="store_true", help="Save plots without opening Matplotlib windows.")
    return parser.parse_args()


def format_fit_summary(
    roi: tuple[int, int, int, int],
    params: np.ndarray,
    sigma_x: float,
    sigma_y: float,
    background_path: Path | None,
) -> str:
    amplitude, x0, y0, sigma_major, sigma_minor, theta, offset = params
    fwhm_major = 2 * math.sqrt(2 * math.log(2)) * sigma_major
    fwhm_minor = 2 * math.sqrt(2 * math.log(2)) * sigma_minor
    aspect_ratio = sigma_major / sigma_minor
    lines = [
        f"center x,y: {x0:.3f}, {y0:.3f} px",
        f"sigma maj/min: {sigma_major:.3f}, {sigma_minor:.3f} px",
        f"FWHM maj/min: {fwhm_major:.3f}, {fwhm_minor:.3f} px",
        f"aspect ratio: {aspect_ratio:.3f}",
        f"angle: {math.degrees(theta):.3f} deg",
        f"sensor sigma x/y: {sigma_x:.3f}, {sigma_y:.3f} px",
        f"amp/offset: {amplitude:.1f}, {offset:.1f} counts",
        f"ROI: x=[{roi[0]}, {roi[1]}), y=[{roi[2]}, {roi[3]})",
    ]
    if background_path is not None:
        lines.append("background subtracted")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    config = CONFIG
    script_dir = Path(__file__).resolve().parent
    data_path = config.data_path or find_default_npy(script_dir)
    data_path = data_path.resolve()
    background_path = config.background_path.resolve() if config.background_path is not None else None
    save_subtracted_path = (
        config.save_subtracted_data_path
        if config.save_subtracted_data_path is not None
        else default_subtracted_data_path(data_path)
    )
    if background_path is None:
        save_subtracted_path = None
    else:
        save_subtracted_path = save_subtracted_path.resolve()

    image = load_fit_image(
        data_path=data_path,
        background_path=background_path,
        background_scale=config.background_scale,
        clip_negative=config.clip_negative_after_subtraction,
        save_subtracted_path=save_subtracted_path,
    )

    interactive_roi = config.interactive_roi and not args.no_interactive
    roi = select_roi(image, config.roi) if interactive_roi else clean_roi(config.roi, image.shape)

    params, covariance, roi_data, fitted = fit_gaussian(image, roi, config.background_percentile)
    amplitude, x0, y0, sigma_major, sigma_minor, theta, offset = params
    sigma_x, sigma_y = sensor_axis_widths(sigma_major, sigma_minor, theta)
    fwhm_major = 2 * math.sqrt(2 * math.log(2)) * sigma_major
    fwhm_minor = 2 * math.sqrt(2 * math.log(2)) * sigma_minor
    aspect_ratio = sigma_major / sigma_minor
    save_plot_path = config.save_plot_path or default_plot_path(data_path)
    fit_summary_text = format_fit_summary(roi, params, sigma_x, sigma_y, background_path)

    print("\n2D Gaussian fit")
    print("===============")
    print(f"Data file:          {data_path}")
    if background_path is not None:
        print(f"Background file:    {background_path}")
        print(f"Background scale:   {config.background_scale:.6g}")
        print(f"Clip negative:      {config.clip_negative_after_subtraction}")
        print(f"Subtracted file:    {save_subtracted_path}")
    print(f"ROI x/y:            x=[{roi[0]}, {roi[1]}), y=[{roi[2]}, {roi[3]})")
    print(f"Center x, y:        {x0:.3f}, {y0:.3f} pixels")
    print(f"Sigma major/minor:  {sigma_major:.3f}, {sigma_minor:.3f} pixels")
    print(f"FWHM major/minor:   {fwhm_major:.3f}, {fwhm_minor:.3f} pixels")
    print(f"Aspect ratio:       {aspect_ratio:.3f}")
    print(f"Angle:              {math.degrees(theta):.3f} deg from +x toward +y")
    print(f"Sensor sigma x/y:   {sigma_x:.3f}, {sigma_y:.3f} pixels")
    print(f"Amplitude/offset:   {amplitude:.3f}, {offset:.3f} counts")

    if np.all(np.isfinite(covariance)):
        errors = np.sqrt(np.diag(covariance))
        print(f"Center stderr x/y:  {errors[1]:.3f}, {errors[2]:.3f} pixels")
        print(f"Sigma stderr maj/min: {errors[3]:.3f}, {errors[4]:.3f} pixels")

    make_plots(
        image=image,
        roi=roi,
        params=params,
        roi_data=roi_data,
        fitted=fitted,
        profile_samples=config.profile_samples,
        profile_half_width_pixels=config.profile_half_width_pixels,
        fit_summary_text=fit_summary_text,
        save_path=save_plot_path,
        show=config.show_plots and not args.no_show,
    )


if __name__ == "__main__":
    main()
