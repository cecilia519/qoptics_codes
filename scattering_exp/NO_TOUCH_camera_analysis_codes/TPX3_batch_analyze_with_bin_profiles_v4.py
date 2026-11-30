#!/usr/bin/env python3
"""
Batch-run TPX3 profile-based analysis over one or more run folders.

This is v4 of the batch analyzer. It keeps the config-first style of v3, but
also lets a shell script pass run folders on the command line, for example:

    python3 TPX3_batch_analyze_with_bin_profiles_v4.py /data/LMI/.../run_206_00h40m38s

If no run folders are given on the command line, the script falls back to the
RUN_DIRS list in CONFIG below.
"""

from __future__ import annotations

import re
import sys
import time
import traceback
import argparse
from contextlib import redirect_stderr, redirect_stdout
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from TPX3_analyze_with_bin_profile_v3 import analyze_with_bin_profile, profile_label


CONFIG = {
    # Explicit run folders to analyze. Folder names must contain run_X, where X
    # is the run number used to create the sibling run_X_npz_files folder. These
    # are used only when no run folder is passed on the command line.
    #"RUN_DIRS": [
    #    "/data/LMI/20260821/phiS/run_1_22h54m54s"
    #],
    "RUN_DIRS": [
        "/data/LMI/20260918_probe-probe_exp/probe_80mV/run_0_probe_13h05m33s",
    ],

    # Explicit saved bin-profile paths. These should point to
    # *_pixel_bin_profile.npz files created by TPX3_create_bin_profile.py.
    #"BIN_PROFILE_PATHS": [
    #    "/data/LMI/20260821/calibration_images/20h37m06s_signal_probe/ODbins_0_0p5_1_1p5_2_2p5_3_binRegion_2p5x1sigma_mask_4x7sigma_odBoundary_3x1sigma_1p3SBR_2026-08-21_21-32/signal_narrow_bin_profile.npz",
    #    "/data/LMI/20260821/calibration_images/20h37m06s_signal_probe/ODbins_0_0p5_1_1p5_2_2p5_3_binRegion_2p5x4sigma_mask_4x7sigma_odBoundary_3x1sigma_1p3SBR_2026-08-21_21-34/signal_wide_bin_profile.npz",
    #    "/data/LMI/20260821/calibration_images/20h51m59s_more_signal_probe/ODbins_0_0p5_1_1p5_2_2p5_3_binRegion_2p5x1sigma_mask_4x7sigma_odBoundary_3x1sigma_5SBR_2026-08-21_21-46/run_1_narrow_bin_profile.npz",
    #    "/data/LMI/20260821/calibration_images/20h51m59s_more_signal_probe/ODbins_0_0p5_1_1p5_2_2p5_3_binRegion_2p5x4sigma_mask_4x7sigma_odBoundary_3x1sigma_5SBR_2026-08-21_21-46/run_1_wide_bin_profile.npz"
    #],
    "BIN_PROFILE_PATHS": [
            "/data/LMI/20260918_probe-probe_exp/probe_40mV/signal_and_probe_12h41m13s/1gaussBins_binRegion_2p5x1sigma_mask_4x10sigma_5SBR_2026-09-18_15-55/signal_narrow_bin_profile.npz",
            "/data/LMI/20260918_probe-probe_exp/probe_40mV/signal_and_probe_12h41m13s/1gaussBins_binRegion_4x10sigma_mask_4x10sigma_5SBR_2026-09-18_16-30/signal_wide_bin_profile.npz",
        ],

    # Batch output for /data/path/run_17_foo goes to:
    # /data/path/run_17_npz_files/<profile_label>/
    "MAX_WORKERS": 10,
    "QUIET_ANALYZER_OUTPUT": True,

    # The analyzer settings below override TPX3_analyze_with_bin_profile.CONFIG
    # for batch runs. Leave out any key to use the single-run analyzer default.
    "ANALYSIS_CONFIG_OVERRIDES": {
        "PRINT_DATAFRAME_HEADS": False,
        #"NUMBER_OF_OUTPUT_FILES": 500,
        "NUMBER_OF_OUTPUT_FILES": 10,
        # "ATOM_CYCLES_PER_OUTPUT_FILE": 100,
        # "TIME_BINS_PER_ATOM_CYCLE": 48060 * 2,
        # "TIME_BIN_WIDTH_NS": 8.0,
        # "TDC_DELAY_US": 401.083,
        # "TOA_UNITS": "ns",
        "HDF5_FILENAME": "processed_full_200ns_timewalk_corrected.h5",
        # "INDEXING_ROWS_PER_CHUNK": 2_000_000,
        # "PRINT_EVERY_N_INDEX_CHUNKS": 10,
        # "PLOT_FORMAT": "pdf",
        "MIN_CLUSTER_PIXELS": 2,
    },
}


RUN_NAME_PATTERN = re.compile(r"\brun_(\d+)\b|run_(\d+)_")


def parse_args() -> argparse.Namespace:
    """Read optional command-line run folders supplied by the shell script."""
    parser = argparse.ArgumentParser(
        description=(
            "Run TPX3 bin-profile analysis. Passing run folders here overrides "
            "CONFIG['RUN_DIRS']."
        )
    )
    parser.add_argument(
        "run_dirs",
        nargs="*",
        help=(
            "One or more run_X folders to analyze. If omitted, CONFIG['RUN_DIRS'] "
            "is used."
        ),
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help=(
            "Optional override for CONFIG['MAX_WORKERS']. For the shell driver, "
            "1 is usually best because the shell already runs one folder at a time."
        ),
    )
    return parser.parse_args()


def run_number_from_folder(run_dir: Path) -> str:
    """Extract X from a folder name of the form run_X_... or run_X."""
    match = RUN_NAME_PATTERN.search(run_dir.name)
    if match is None:
        raise ValueError(f"Run folder name does not contain run_X: {run_dir}")
    return next(group for group in match.groups() if group is not None)


def output_root_for_run(run_dir: Path) -> Path:
    """Return the sibling run_X_npz_files directory for this run folder."""
    run_number = run_number_from_folder(run_dir)
    return run_dir.parent / f"run_{run_number}_npz_files"


def analyze_one_run(
    run_dir_string: str,
    profile_path_strings: list[str],
    config_overrides: dict,
    quiet_analyzer_output: bool,
) -> dict:
    """Analyze one run folder with every configured profile."""
    run_dir = Path(run_dir_string).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    run_output_root = output_root_for_run(run_dir)
    results = []
    run_start = time.monotonic()
    print(f"[START] {run_dir.name} -> {run_output_root}", flush=True)

    for profile_index, profile_path_string in enumerate(profile_path_strings, start=1):
        profile_path = Path(profile_path_string).expanduser().resolve()
        label = profile_label(profile_path)
        profile_output_dir = run_output_root / label
        profile_output_dir.mkdir(parents=True, exist_ok=True)
        log_path = profile_output_dir / "analysis_stdout.log"
        profile_start = time.monotonic()
        print(
            f"[{run_dir.name}] profile {profile_index}/{len(profile_path_strings)} START {label}",
            flush=True,
        )
        if quiet_analyzer_output:
            with log_path.open("w", encoding="utf-8") as log_handle:
                with redirect_stdout(log_handle), redirect_stderr(log_handle):
                    metadata = analyze_with_bin_profile(
                        dir_main=run_dir,
                        profile_path=profile_path,
                        output_directory=profile_output_dir,
                        metadata_directory=profile_output_dir,
                        config_overrides=config_overrides,
                    )
        else:
            metadata = analyze_with_bin_profile(
                dir_main=run_dir,
                profile_path=profile_path,
                output_directory=profile_output_dir,
                metadata_directory=profile_output_dir,
                config_overrides=config_overrides,
            )
        metadata["analysis_log_path"] = str(log_path) if quiet_analyzer_output else None
        results.append(metadata)
        elapsed = time.monotonic() - profile_start
        print(
            f"[{run_dir.name}] profile {profile_index}/{len(profile_path_strings)} DONE  "
            f"{label} ({elapsed / 60:.1f} min)",
            flush=True,
        )

    run_elapsed = time.monotonic() - run_start
    print(f"[DONE]  {run_dir.name} ({run_elapsed / 60:.1f} min)", flush=True)
    return {
        "run_dir": str(run_dir),
        "output_root": str(run_output_root),
        "n_profiles": len(results),
        "metadata_paths": [result["metadata_path"] for result in results],
        "log_paths": [
            result["analysis_log_path"]
            for result in results
            if result.get("analysis_log_path") is not None
        ],
    }


def validate_config(
    run_dir_args: list[str] | None = None,
    max_workers_override: int | None = None,
) -> tuple[list[str], list[str], dict, int, bool]:
    """Return normalized config values, failing early for common mistakes."""
    # Command-line folders are used by the parent-folder shell script. The CONFIG
    # list is still useful when running this Python file by itself.
    configured_run_dirs = run_dir_args if run_dir_args else CONFIG["RUN_DIRS"]
    run_dirs = [str(Path(path).expanduser()) for path in configured_run_dirs]
    profile_paths = [str(Path(path).expanduser()) for path in CONFIG["BIN_PROFILE_PATHS"]]
    if len(run_dirs) == 0:
        raise ValueError("No run folders were supplied, and CONFIG['RUN_DIRS'] is empty.")
    if len(profile_paths) == 0:
        raise ValueError("CONFIG['BIN_PROFILE_PATHS'] is empty.")
    max_workers = int(CONFIG["MAX_WORKERS"] if max_workers_override is None else max_workers_override)
    if max_workers < 1:
        raise ValueError("MAX_WORKERS must be at least 1.")
    quiet_analyzer_output = bool(CONFIG["QUIET_ANALYZER_OUTPUT"])
    return run_dirs, profile_paths, dict(CONFIG["ANALYSIS_CONFIG_OVERRIDES"]), max_workers, quiet_analyzer_output


def main() -> None:
    """Run the configured batch analysis."""
    args = parse_args()
    run_dirs, profile_paths, config_overrides, max_workers, quiet_analyzer_output = validate_config(
        run_dir_args=args.run_dirs,
        max_workers_override=args.max_workers,
    )

    print("TPX3 batch profile analysis")
    print("==========================")
    print(f"Run folders: {len(run_dirs)}")
    print(f"Profiles per run: {len(profile_paths)}")
    print(f"Parallel workers over runs: {max_workers}")
    print(f"Detailed analyzer output: {'log files' if quiet_analyzer_output else 'terminal'}")
    sys.stdout.flush()

    completed = []
    failed = []
    if max_workers == 1:
        for run_dir in run_dirs:
            try:
                completed.append(
                    analyze_one_run(run_dir, profile_paths, config_overrides, quiet_analyzer_output)
                )
            except Exception as exc:
                failed.append((run_dir, exc, traceback.format_exc()))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_run_dir = {
                executor.submit(
                    analyze_one_run,
                    run_dir,
                    profile_paths,
                    config_overrides,
                    quiet_analyzer_output,
                ): run_dir
                for run_dir in run_dirs
            }
            for future in as_completed(future_to_run_dir):
                run_dir = future_to_run_dir[future]
                try:
                    completed.append(future.result())
                except Exception as exc:
                    failed.append((run_dir, exc, traceback.format_exc()))

    print("\nBatch summary")
    print("=============")
    print(f"Completed run folders: {len(completed)}")
    for result in completed:
        print(f"  {result['run_dir']} -> {result['output_root']} ({result['n_profiles']} profiles)")
        if quiet_analyzer_output:
            print(f"    logs: {result['output_root']}/<profile_label>/analysis_stdout.log")

    if failed:
        print(f"\nFailed run folders: {len(failed)}")
        for run_dir, exc, tb in failed:
            print(f"\nFAILED: {run_dir}")
            print(f"{type(exc).__name__}: {exc}")
            print(tb)
        raise SystemExit(1)

    print("\nTPX3 batch analysis concluded.")


if __name__ == "__main__":
    main()
