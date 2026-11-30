#!/usr/bin/env python3

"""
TPX3 cluster-centroid image reconstruction.

This script processes a folder of converted TPX3/Timepix3 HDF5 files. For each
cluster, it calculates a ToT-weighted centroid from the member pixel hits,
saves the centroid positions, and builds two integrated images over all files:

    1. Raw hit image:
       Each individual pixel hit increments its native pixel bin.

    2. Centroid image:
       Each cluster contributes one count to the original-pixel-sized bin into
       which the ToT-weighted centroid falls.

Only one figure is produced, containing the raw and centroid images side by side.

Expected HDF5 structure:
    - A dataset named "PixelHits"
    - PixelHits must contain x, y, ToT, and cluster-id-like columns.

The exact column names produced by different converters can vary, so this script
tries several common column-name variants. If it cannot identify the columns, it
prints the available columns and stops with a clear error.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm


# =============================================================================
# CONFIG
# =============================================================================

CONFIG = {
    # Main data folder
    "working_dir": "/data/LMI/20261105_focussed_repump/initial_imaging/20261120_secondary_scattering",

    # Subfolder for this measurement/run
    "fine_dir": "signal_and_FR2p0_13h12m48s",

    # Folder containing converted .h5 files, relative to working_dir/fine_dir
    "converted_subdir": "",

    # File pattern to load from converted/
    "h5_pattern": "*.h5",

    # Output folder. If None, outputs are saved in working_dir/fine_dir.
    "output_dir": None,

    # Output filenames
    "centroids_csv_filename": "cluster_tot_weighted_centroids.csv",
    "per_file_summary_csv_filename": "cluster_centroid_image_per_file_summary.csv",
    "raw_image_npy_filename": "raw_pixel_hit_image.npy",
    "centroid_image_npy_filename": "cluster_centroid_image.npy",
    "comparison_png_filename": "raw_vs_cluster_centroid_image.png",

    # Dataset name inside each .h5 file.
    "pixel_hits_dataset_name": "PixelHits",

    # Detector/image size as (height, width).
    # For a single-chip TPX3 this is usually (256, 256). For a quad system, this
    # may be (512, 512). Set to None to infer from the largest x/y values found.
    # Inference requires a quick first pass through all files.
    "image_shape_yx": (256, 256),

    # If True, automatically enlarge the image arrays if hits outside
    # image_shape_yx are encountered. This is useful if you accidentally set
    # (256, 256) but the data are actually (512, 512).
    "auto_expand_image_shape": True,

    # How to assign a floating-point centroid to an integer pixel bin.
    #   "nearest_pixel": pixel i has bin edges [i - 0.5, i + 0.5)
    #   "floor":         pixel i has bin edges [i, i + 1)
    "centroid_binning_mode": "nearest_pixel",

    # Minimum allowed sum of ToT for a cluster. Clusters with total ToT less than
    # or equal to this are skipped unless use_equal_weights_if_tot_sum_nonpositive
    # is True and the total ToT is non-positive.
    "minimum_cluster_tot_sum": 0.0,

    # If a cluster's ToT weights sum to zero or less, use equal weights instead
    # of skipping that cluster. This should normally not matter for real ToT data,
    # but it makes the script more robust to odd converter outputs.
    "use_equal_weights_if_tot_sum_nonpositive": True,

    # Save outputs?
    "save_centroids_csv": False,
    "save_per_file_summary_csv": True,
    "save_image_arrays_npy": True,
    "save_comparison_png": True,

    # Plot display
    "show_plot": True,

    # Plot settings
    "use_log_color_scale": False,
    "cmap": "viridis",
    "figure_dpi": 200,

    # Print controls
    "print_summary": True,
    "print_file_list": False,
    "print_progress_per_file": False,
    "print_hdf5_keys": False,
    "print_column_names_first_file": True,
    "progress_every_n_files": 100,
}


# Candidate column names. The script will use the first matching name in each list.
X_COLUMN_CANDIDATES = ["x", "X", "col", "Col", "column", "Column", "pixel_x", "PixelX"]
Y_COLUMN_CANDIDATES = ["y", "Y", "row", "Row", "pixel_y", "PixelY"]
TOT_COLUMN_CANDIDATES = ["tot", "ToT", "TOT", "time_over_threshold", "TimeOverThreshold"]
CLUSTER_ID_COLUMN_CANDIDATES = [
    "cid",
    "cluster",
    "Cluster",
    "cluster_id",
    "ClusterID",
    "clusterID",
    "cluster_id_",
    "clusterIndex",
    "ClusterIndex",
    "cluster_index",
    "cluster_number",
    "ClusterNumber",
    "event",
    "event_id",
    "EventID",
]


# =============================================================================
# Utility functions
# =============================================================================


def find_first_existing_column(columns: Sequence[str], candidates: Sequence[str], label: str) -> str:
    """Return the first candidate column that exists, or raise a helpful error."""

    columns_set = set(columns)
    for candidate in candidates:
        if candidate in columns_set:
            return candidate

    raise KeyError(
        f"Could not identify the {label} column.\n"
        f"Tried: {list(candidates)}\n"
        f"Available columns: {list(columns)}"
    )



def load_pixel_hits(hdf5_filepath: Path, dataset_name: str, print_hdf5_keys: bool = False) -> pd.DataFrame:
    """Load the PixelHits dataset from one HDF5 file as a pandas DataFrame."""

    with h5py.File(hdf5_filepath, "r") as hdf5_file:
        if print_hdf5_keys:
            print(f"HDF5 keys for {hdf5_filepath.name}: {list(hdf5_file.keys())}")

        if dataset_name not in hdf5_file:
            raise KeyError(
                f"Dataset '{dataset_name}' was not found in {hdf5_filepath}.\n"
                f"Available datasets: {list(hdf5_file.keys())}"
            )

        return pd.DataFrame(hdf5_file[dataset_name][:])



def get_pixel_hit_columns(pixel_hits: pd.DataFrame) -> Tuple[str, str, str, str]:
    """Identify x, y, ToT, and cluster-id columns in the PixelHits table."""

    columns = list(pixel_hits.columns)
    x_col = find_first_existing_column(columns, X_COLUMN_CANDIDATES, "x-position")
    y_col = find_first_existing_column(columns, Y_COLUMN_CANDIDATES, "y-position")
    tot_col = find_first_existing_column(columns, TOT_COLUMN_CANDIDATES, "ToT")
    cluster_col = find_first_existing_column(columns, CLUSTER_ID_COLUMN_CANDIDATES, "cluster ID")
    return x_col, y_col, tot_col, cluster_col



def discover_h5_files(converted_dir: Path, h5_pattern: str) -> list[Path]:
    """Return sorted HDF5 files matching the configured pattern."""

    if not converted_dir.exists():
        raise FileNotFoundError(f"Converted folder does not exist: {converted_dir}")

    if not converted_dir.is_dir():
        raise NotADirectoryError(f"Converted path is not a folder: {converted_dir}")

    h5_files = sorted(converted_dir.glob(h5_pattern))

    if len(h5_files) == 0:
        raise FileNotFoundError(
            f"No files matching pattern '{h5_pattern}' found in {converted_dir}"
        )

    return h5_files



def expand_image_if_needed(image: np.ndarray, required_height: int, required_width: int) -> np.ndarray:
    """Return image, enlarged with zeros if required."""

    current_height, current_width = image.shape

    new_height = max(current_height, required_height)
    new_width = max(current_width, required_width)

    if new_height == current_height and new_width == current_width:
        return image

    expanded = np.zeros((new_height, new_width), dtype=image.dtype)
    expanded[:current_height, :current_width] = image
    return expanded



def infer_image_shape(
    h5_files: Sequence[Path],
    dataset_name: str,
    print_hdf5_keys: bool = False,
    progress_every_n_files: Optional[int] = 100,
) -> Tuple[int, int]:
    """Infer image shape as (height, width) from max y and max x in all files."""

    max_x = -1
    max_y = -1

    for file_index, h5_file in enumerate(h5_files):
        if (
            progress_every_n_files is not None
            and progress_every_n_files > 0
            and (
                file_index == 0
                or (file_index + 1) % progress_every_n_files == 0
                or file_index == len(h5_files) - 1
            )
        ):
            print(f"Inferring image shape: file {file_index + 1}/{len(h5_files)}...")

        pixel_hits = load_pixel_hits(h5_file, dataset_name, print_hdf5_keys=print_hdf5_keys)
        if len(pixel_hits) == 0:
            continue

        x_col, y_col, _, _ = get_pixel_hit_columns(pixel_hits)
        max_x = max(max_x, int(np.nanmax(pixel_hits[x_col].to_numpy())))
        max_y = max(max_y, int(np.nanmax(pixel_hits[y_col].to_numpy())))

    if max_x < 0 or max_y < 0:
        raise ValueError("Could not infer image shape because no pixel hits were found.")

    return max_y + 1, max_x + 1



def bin_centroids_to_pixels(x_centroid: np.ndarray, y_centroid: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Convert floating-point centroids to integer pixel-bin indices."""

    if mode == "nearest_pixel":
        x_bin = np.floor(x_centroid + 0.5).astype(np.int64)
        y_bin = np.floor(y_centroid + 0.5).astype(np.int64)
    elif mode == "floor":
        x_bin = np.floor(x_centroid).astype(np.int64)
        y_bin = np.floor(y_centroid).astype(np.int64)
    else:
        raise ValueError(
            f"Unknown centroid_binning_mode: {mode!r}. "
            "Use 'nearest_pixel' or 'floor'."
        )

    return x_bin, y_bin



def add_raw_hits_to_image(
    raw_image: np.ndarray,
    pixel_hits: pd.DataFrame,
    x_col: str,
    y_col: str,
    auto_expand: bool,
) -> np.ndarray:
    """Increment raw_image once for every pixel hit."""

    x = pixel_hits[x_col].to_numpy(dtype=np.int64)
    y = pixel_hits[y_col].to_numpy(dtype=np.int64)

    finite_and_nonnegative = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0)
    x = x[finite_and_nonnegative]
    y = y[finite_and_nonnegative]

    if len(x) == 0:
        return raw_image

    required_height = int(y.max()) + 1
    required_width = int(x.max()) + 1

    if required_height > raw_image.shape[0] or required_width > raw_image.shape[1]:
        if auto_expand:
            raw_image = expand_image_if_needed(raw_image, required_height, required_width)
        else:
            in_bounds = (y < raw_image.shape[0]) & (x < raw_image.shape[1])
            x = x[in_bounds]
            y = y[in_bounds]

    np.add.at(raw_image, (y, x), 1)
    return raw_image



def calculate_cluster_centroids(
    pixel_hits: pd.DataFrame,
    x_col: str,
    y_col: str,
    tot_col: str,
    cluster_col: str,
    minimum_cluster_tot_sum: float,
    use_equal_weights_if_tot_sum_nonpositive: bool,
) -> pd.DataFrame:
    """
    Calculate one ToT-weighted centroid per cluster.

    Returns a DataFrame with one row per cluster:
        cluster_id, x_centroid, y_centroid, total_tot, n_pixels,
        x_min, x_max, y_min, y_max
    """

    if len(pixel_hits) == 0:
        return pd.DataFrame()

    needed = pixel_hits[[cluster_col, x_col, y_col, tot_col]].copy()
    needed = needed.rename(
        columns={
            cluster_col: "cluster_id",
            x_col: "x",
            y_col: "y",
            tot_col: "tot",
        }
    )

    needed = needed.replace([np.inf, -np.inf], np.nan).dropna(subset=["cluster_id", "x", "y", "tot"])

    if len(needed) == 0:
        return pd.DataFrame()

    # These products are used for the weighted centroid sums.
    needed["x_times_tot"] = needed["x"] * needed["tot"]
    needed["y_times_tot"] = needed["y"] * needed["tot"]

    grouped = needed.groupby("cluster_id", sort=False)

    summary = grouped.agg(
        n_pixels=("x", "size"),
        total_tot=("tot", "sum"),
        x_weighted_sum=("x_times_tot", "sum"),
        y_weighted_sum=("y_times_tot", "sum"),
        x_mean_unweighted=("x", "mean"),
        y_mean_unweighted=("y", "mean"),
        x_min=("x", "min"),
        x_max=("x", "max"),
        y_min=("y", "min"),
        y_max=("y", "max"),
    ).reset_index()

    positive_weight = summary["total_tot"] > minimum_cluster_tot_sum

    summary["x_centroid"] = np.nan
    summary["y_centroid"] = np.nan
    summary.loc[positive_weight, "x_centroid"] = (
        summary.loc[positive_weight, "x_weighted_sum"] / summary.loc[positive_weight, "total_tot"]
    )
    summary.loc[positive_weight, "y_centroid"] = (
        summary.loc[positive_weight, "y_weighted_sum"] / summary.loc[positive_weight, "total_tot"]
    )

    nonpositive_weight = summary["total_tot"] <= minimum_cluster_tot_sum
    if use_equal_weights_if_tot_sum_nonpositive:
        summary.loc[nonpositive_weight, "x_centroid"] = summary.loc[nonpositive_weight, "x_mean_unweighted"]
        summary.loc[nonpositive_weight, "y_centroid"] = summary.loc[nonpositive_weight, "y_mean_unweighted"]

    valid = np.isfinite(summary["x_centroid"]) & np.isfinite(summary["y_centroid"])
    summary = summary.loc[valid].copy()

    return summary[
        [
            "cluster_id",
            "x_centroid",
            "y_centroid",
            "total_tot",
            "n_pixels",
            "x_min",
            "x_max",
            "y_min",
            "y_max",
        ]
    ]



def add_centroids_to_image(
    centroid_image: np.ndarray,
    centroids: pd.DataFrame,
    binning_mode: str,
    auto_expand: bool,
) -> Tuple[np.ndarray, int, int]:
    """
    Increment centroid_image once for every centroid.

    Returns
    -------
    centroid_image:
        Updated image.
    n_binned:
        Number of centroids added to the image.
    n_out_of_bounds:
        Number of centroids skipped because they were outside the image and
        auto_expand=False.
    """

    if len(centroids) == 0:
        return centroid_image, 0, 0

    x_centroid = centroids["x_centroid"].to_numpy(dtype=float)
    y_centroid = centroids["y_centroid"].to_numpy(dtype=float)
    x_bin, y_bin = bin_centroids_to_pixels(x_centroid, y_centroid, binning_mode)

    finite_and_nonnegative = (
        np.isfinite(x_bin) & np.isfinite(y_bin) & (x_bin >= 0) & (y_bin >= 0)
    )
    x_bin = x_bin[finite_and_nonnegative]
    y_bin = y_bin[finite_and_nonnegative]

    if len(x_bin) == 0:
        return centroid_image, 0, len(centroids)

    required_height = int(y_bin.max()) + 1
    required_width = int(x_bin.max()) + 1

    n_out_of_bounds = 0
    if required_height > centroid_image.shape[0] or required_width > centroid_image.shape[1]:
        if auto_expand:
            centroid_image = expand_image_if_needed(centroid_image, required_height, required_width)
        else:
            in_bounds = (y_bin < centroid_image.shape[0]) & (x_bin < centroid_image.shape[1])
            n_out_of_bounds = int(np.sum(~in_bounds))
            x_bin = x_bin[in_bounds]
            y_bin = y_bin[in_bounds]

    np.add.at(centroid_image, (y_bin, x_bin), 1)
    return centroid_image, len(x_bin), n_out_of_bounds



def write_centroid_rows(
    writer: csv.DictWriter,
    file_index: int,
    filename: str,
    centroids: pd.DataFrame,
    binning_mode: str,
) -> None:
    """Write centroid rows to an already-open CSV file."""

    if len(centroids) == 0:
        return

    x_bin, y_bin = bin_centroids_to_pixels(
        centroids["x_centroid"].to_numpy(dtype=float),
        centroids["y_centroid"].to_numpy(dtype=float),
        binning_mode,
    )

    for row_index, row in centroids.reset_index(drop=True).iterrows():
        writer.writerow(
            {
                "file_index": file_index,
                "filename": filename,
                "cluster_id": row["cluster_id"],
                "x_centroid": row["x_centroid"],
                "y_centroid": row["y_centroid"],
                "x_bin": int(x_bin[row_index]),
                "y_bin": int(y_bin[row_index]),
                "total_tot": row["total_tot"],
                "n_pixels": int(row["n_pixels"]),
                "x_min": row["x_min"],
                "x_max": row["x_max"],
                "y_min": row["y_min"],
                "y_max": row["y_max"],
            }
        )



def make_comparison_plot(
    raw_image: np.ndarray,
    centroid_image: np.ndarray,
    output_path: Optional[Path],
    use_log_color_scale: bool,
    cmap: str,
    figure_dpi: int,
    show_plot: bool,
) -> None:
    """Make one figure comparing the raw hit image and centroid image."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    panels = [
        (axes[0], raw_image, "Raw image: every pixel hit"),
        (axes[1], centroid_image, "Centroid image: one count per cluster"),
    ]

    for ax, image, title in panels:
        finite_positive = image[np.isfinite(image) & (image > 0)]

        if use_log_color_scale and len(finite_positive) > 0:
            norm = LogNorm(vmin=max(1, finite_positive.min()), vmax=finite_positive.max())
        else:
            norm = None

        im = ax.imshow(image, origin="lower", interpolation="nearest", cmap=cmap, norm=norm)
        ax.set_title(title)
        ax.set_xlabel("x pixel")
        ax.set_ylabel("y pixel")
        fig.colorbar(im, ax=ax, label="counts")

    if output_path is not None:
        fig.savefig(output_path, dpi=figure_dpi)
        print("\nSaved comparison PNG to:")
        print(output_path)

    if show_plot:
        plt.show()


# =============================================================================
# Main analysis
# =============================================================================


def main() -> None:
    working_dir = Path(CONFIG["working_dir"])
    fine_dir = CONFIG["fine_dir"]
    converted_subdir = CONFIG["converted_subdir"]

    measurement_dir = working_dir / fine_dir
    converted_dir = measurement_dir / converted_subdir

    output_dir = CONFIG["output_dir"]
    if output_dir is None:
        output_dir = measurement_dir
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nMeasurement folder:")
    print(measurement_dir)

    print("\nConverted folder:")
    print(converted_dir)

    print("\nOutput folder:")
    print(output_dir)

    h5_files = discover_h5_files(converted_dir, CONFIG["h5_pattern"])

    if CONFIG["print_file_list"]:
        print("\nDiscovered .h5 files:")
        for file_index, h5_file in enumerate(h5_files):
            print(f"  [{file_index}] {h5_file}")

    if CONFIG["image_shape_yx"] is None:
        image_shape_yx = infer_image_shape(
            h5_files=h5_files,
            dataset_name=CONFIG["pixel_hits_dataset_name"],
            print_hdf5_keys=CONFIG["print_hdf5_keys"],
            progress_every_n_files=CONFIG["progress_every_n_files"],
        )
    else:
        image_shape_yx = tuple(CONFIG["image_shape_yx"])

    raw_image = np.zeros(image_shape_yx, dtype=np.uint64)
    centroid_image = np.zeros(image_shape_yx, dtype=np.uint64)

    centroids_csv_path = output_dir / CONFIG["centroids_csv_filename"]
    per_file_summary_csv_path = output_dir / CONFIG["per_file_summary_csv_filename"]

    centroid_fieldnames = [
        "file_index",
        "filename",
        "cluster_id",
        "x_centroid",
        "y_centroid",
        "x_bin",
        "y_bin",
        "total_tot",
        "n_pixels",
        "x_min",
        "x_max",
        "y_min",
        "y_max",
    ]

    centroid_csv_file = None
    centroid_writer = None
    if CONFIG["save_centroids_csv"]:
        centroid_csv_file = open(centroids_csv_path, "w", newline="")
        centroid_writer = csv.DictWriter(centroid_csv_file, fieldnames=centroid_fieldnames)
        centroid_writer.writeheader()

    per_file_rows = []

    total_pixel_hits = 0
    total_clusters_found = 0
    total_centroids_binned = 0
    total_centroids_out_of_bounds = 0
    total_files_with_errors = 0

    try:
        for file_index, h5_file in enumerate(h5_files):
            filename = h5_file.name

            should_print_progress = False
            if CONFIG["print_progress_per_file"]:
                should_print_progress = True
            elif (
                CONFIG["progress_every_n_files"] is not None
                and CONFIG["progress_every_n_files"] > 0
                and (
                    file_index == 0
                    or (file_index + 1) % CONFIG["progress_every_n_files"] == 0
                    or file_index == len(h5_files) - 1
                )
            ):
                should_print_progress = True

            if should_print_progress:
                print(f"Processing file {file_index + 1}/{len(h5_files)}: {filename}")

            try:
                pixel_hits = load_pixel_hits(
                    hdf5_filepath=h5_file,
                    dataset_name=CONFIG["pixel_hits_dataset_name"],
                    print_hdf5_keys=CONFIG["print_hdf5_keys"],
                )

                if file_index == 0 and CONFIG["print_column_names_first_file"]:
                    print("\nPixelHits columns in first file:")
                    print(list(pixel_hits.columns))

                x_col, y_col, tot_col, cluster_col = get_pixel_hit_columns(pixel_hits)

                n_pixel_hits = len(pixel_hits)
                total_pixel_hits += n_pixel_hits

                raw_image = add_raw_hits_to_image(
                    raw_image=raw_image,
                    pixel_hits=pixel_hits,
                    x_col=x_col,
                    y_col=y_col,
                    auto_expand=CONFIG["auto_expand_image_shape"],
                )

                # If the raw image expanded, keep the centroid image the same size.
                centroid_image = expand_image_if_needed(
                    centroid_image,
                    raw_image.shape[0],
                    raw_image.shape[1],
                )

                centroids = calculate_cluster_centroids(
                    pixel_hits=pixel_hits,
                    x_col=x_col,
                    y_col=y_col,
                    tot_col=tot_col,
                    cluster_col=cluster_col,
                    minimum_cluster_tot_sum=CONFIG["minimum_cluster_tot_sum"],
                    use_equal_weights_if_tot_sum_nonpositive=CONFIG[
                        "use_equal_weights_if_tot_sum_nonpositive"
                    ],
                )

                n_clusters = len(centroids)
                total_clusters_found += n_clusters

                centroid_image, n_binned, n_out_of_bounds = add_centroids_to_image(
                    centroid_image=centroid_image,
                    centroids=centroids,
                    binning_mode=CONFIG["centroid_binning_mode"],
                    auto_expand=CONFIG["auto_expand_image_shape"],
                )

                # If the centroid image expanded, keep raw image the same size.
                raw_image = expand_image_if_needed(
                    raw_image,
                    centroid_image.shape[0],
                    centroid_image.shape[1],
                )

                total_centroids_binned += n_binned
                total_centroids_out_of_bounds += n_out_of_bounds

                if centroid_writer is not None:
                    write_centroid_rows(
                        writer=centroid_writer,
                        file_index=file_index,
                        filename=filename,
                        centroids=centroids,
                        binning_mode=CONFIG["centroid_binning_mode"],
                    )

                status = "ok"
                error_message = ""

            except Exception as exc:
                total_files_with_errors += 1
                n_pixel_hits = np.nan
                n_clusters = np.nan
                n_binned = 0
                n_out_of_bounds = 0
                status = "error"
                error_message = repr(exc)
                print(f"ERROR while processing {filename}: {error_message}")

            per_file_rows.append(
                {
                    "file_index": file_index,
                    "filename": filename,
                    "n_pixel_hits": n_pixel_hits,
                    "n_clusters_found": n_clusters,
                    "n_centroids_binned": n_binned,
                    "n_centroids_out_of_bounds": n_out_of_bounds,
                    "status": status,
                    "error_message": error_message,
                }
            )

    finally:
        if centroid_csv_file is not None:
            centroid_csv_file.close()

    per_file_summary_df = pd.DataFrame(per_file_rows)

    if CONFIG["save_per_file_summary_csv"]:
        per_file_summary_df.to_csv(per_file_summary_csv_path, index=False)
        print("\nSaved per-file summary CSV to:")
        print(per_file_summary_csv_path)

    if CONFIG["save_centroids_csv"]:
        print("\nSaved centroid CSV to:")
        print(centroids_csv_path)

    if CONFIG["save_image_arrays_npy"]:
        raw_image_npy_path = output_dir / CONFIG["raw_image_npy_filename"]
        centroid_image_npy_path = output_dir / CONFIG["centroid_image_npy_filename"]
        np.save(raw_image_npy_path, raw_image)
        np.save(centroid_image_npy_path, centroid_image)

        print("\nSaved raw image array to:")
        print(raw_image_npy_path)

        print("\nSaved centroid image array to:")
        print(centroid_image_npy_path)

    if CONFIG["print_summary"]:
        print("\n" + "=" * 80)
        print("Summary:")
        print(f"Total number of files discovered: {len(h5_files)}")
        print(f"Total number of files with errors: {total_files_with_errors}")
        print(f"Total number of pixel hits found: {total_pixel_hits}")
        print(f"Total number of clusters/centroids found: {total_clusters_found}")
        print(f"Total number of centroids binned into image: {total_centroids_binned}")
        print(f"Total number of centroids out of bounds: {total_centroids_out_of_bounds}")
        print(f"Final image shape, y by x: {raw_image.shape}")
        print(f"Total raw image counts: {int(raw_image.sum())}")
        print(f"Total centroid image counts: {int(centroid_image.sum())}")

    comparison_png_path = None
    if CONFIG["save_comparison_png"]:
        comparison_png_path = output_dir / CONFIG["comparison_png_filename"]

    make_comparison_plot(
        raw_image=raw_image,
        centroid_image=centroid_image,
        output_path=comparison_png_path,
        use_log_color_scale=CONFIG["use_log_color_scale"],
        cmap=CONFIG["cmap"],
        figure_dpi=CONFIG["figure_dpi"],
        show_plot=CONFIG["show_plot"],
    )


if __name__ == "__main__":
    main()
