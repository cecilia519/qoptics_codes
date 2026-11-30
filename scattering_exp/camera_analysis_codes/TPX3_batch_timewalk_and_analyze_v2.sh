#!/usr/bin/env bash

###############################################################################
# Batch TPX3 conversion, timewalk correction, and NPZ analysis.
#
# What this script does for each selected run_X_... folder:
#   1. Convert raw TPX3 camera files to an H5 file containing timewalk statistics.
#   2. Apply the timewalk correction to produce a corrected H5 file.
#   3. Run TPX3_batch_analyze_with_bin_profiles_v4.py on the corrected H5 file.
#   4. Delete the two H5 files only after NPZ output has been successfully made.
#
# Typical use on the Linux analysis machine:
#
#   cd /path/to/camera_analysis_code
#   chmod +x TPX3_batch_timewalk_and_analyze_v2.sh
#
#   # Analyze every run_* folder in the parent directory:
#   ./TPX3_batch_timewalk_and_analyze_v2.sh /data/LMI/20260707/phiS_attempt
#
#   # Analyze only one or two folders from that parent directory:
#   ./TPX3_batch_timewalk_and_analyze_v2.sh /data/LMI/20260707/phiS_attempt run_206_00h40m38s run_207_00h45m12s
#
# If no parent folder is supplied on the command line, PARENT_DIR below is used.
# If no run folders are supplied on the command line, RUN_FOLDERS_TO_ANALYZE
# below is used. Leave RUN_FOLDERS_TO_ANALYZE blank to analyze every run_* folder.
###############################################################################

set -euo pipefail

###############################################################################
# CONFIG: adjust these settings at the top, then run the script.
###############################################################################

# Parent folder containing run_X_... directories.
PARENT_DIR="/data/LMI/20260918_probe-probe_exp/probe_80mV"

# Optional list of run folders to analyze.
#
# Leave this blank to analyze every folder matching RUN_FOLDER_GLOB in PARENT_DIR:
#   RUN_FOLDERS_TO_ANALYZE=""
#
# To analyze only selected runs, put folder names between the quotes, separated
# by spaces. Do not use commas or parentheses.
#   RUN_FOLDERS_TO_ANALYZE="run_206_00h40m38s run_207_00h45m12s"
#
# Full paths also work if that is clearer:
#   RUN_FOLDERS_TO_ANALYZE="/data/LMI/20260707/phiS_attempt/run_206_00h40m38s"
RUN_FOLDERS_TO_ANALYZE="/data/LMI/20260918_probe-probe_exp/probe_80mV/run_0_probe_13h05m33s"

# The TPX3/Luna executable used in TPX3_analysis.sh.
TPX3DUMP="/home/asi/Luna/bin/tpx3dump"

# Python command and analysis script. The script path is relative to this shell
# script by default, so it works when launched from another directory.
PYTHON_CMD="python3"
ANALYSIS_SCRIPT_NAME="TPX3_batch_analyze_with_bin_profiles_v4.py"

# H5 filenames. These match TPX3_analysis.sh and the v4 Python config.
TIMEWALK_H5_NAME="processed_full_200ns_timewalk.h5"
CORRECTED_H5_NAME="processed_full_200ns_timewalk_corrected.h5"

# TPX3 conversion/correction settings copied from TPX3_analysis.sh.
EPS_T="200ns"
EPS_S="1"
TOF_TDC_REFERENCE="TDC1Rising"
TIME_BIN_INTERVAL="100ms"
NUM_TIME_BINS="1"
CTOT_CUT="450"

# Folder matching. The script loops over direct children like run_206_00h40m38s.
RUN_FOLDER_GLOB="run_*"

# The shell script processes one run folder at a time, so the Python analyzer
# should not spawn multiple run-level workers for this use case.
PYTHON_MAX_WORKERS="1"

# Set to "false" if you want to keep the H5 files for inspection/debugging.
DELETE_H5_AFTER_SUCCESS="true"

###############################################################################
# END CONFIG
###############################################################################

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANALYSIS_SCRIPT="${SCRIPT_DIR}/${ANALYSIS_SCRIPT_NAME}"

# A command-line parent folder overrides the CONFIG value above.
if [[ $# -ge 1 ]]; then
    PARENT_DIR="$1"
fi

# Optional command-line run folders override RUN_FOLDERS_TO_ANALYZE.
#
# Example:
#   ./TPX3_batch_timewalk_and_analyze_v2.sh /data/LMI/20260707/phiS_attempt run_206_00h40m38s
if [[ $# -ge 2 ]]; then
    RUN_FOLDERS_TO_ANALYZE="${*:2}"
fi

if [[ ! -d "${PARENT_DIR}" ]]; then
    echo "ERROR: parent folder does not exist: ${PARENT_DIR}" >&2
    exit 1
fi

if [[ ! -x "${TPX3DUMP}" ]]; then
    echo "ERROR: tpx3dump is not executable: ${TPX3DUMP}" >&2
    exit 1
fi

if [[ ! -f "${ANALYSIS_SCRIPT}" ]]; then
    echo "ERROR: analysis script not found: ${ANALYSIS_SCRIPT}" >&2
    exit 1
fi

echo "TPX3 batch timewalk + NPZ analysis"
echo "=================================="
echo "Parent folder: ${PARENT_DIR}"
echo "Analysis script: ${ANALYSIS_SCRIPT}"
echo

# Build the list of run directories.
#
# If RUN_FOLDERS_TO_ANALYZE is blank, this is the original behavior: analyze all
# direct children of PARENT_DIR matching RUN_FOLDER_GLOB.
#
# If RUN_FOLDERS_TO_ANALYZE has entries, each entry may be either:
#   - a folder name inside PARENT_DIR, like run_206_00h40m38s
#   - a full path, like /data/LMI/20260707/phiS_attempt/run_206_00h40m38s
run_dirs=()
if [[ -z "${RUN_FOLDERS_TO_ANALYZE}" ]]; then
    echo "Run selection: every folder matching ${RUN_FOLDER_GLOB}"
    shopt -s nullglob
    run_dirs=("${PARENT_DIR}"/${RUN_FOLDER_GLOB})
    shopt -u nullglob
else
    echo "Run selection: selected folder list"
    folder_selection_errors=0

    for requested_run in ${RUN_FOLDERS_TO_ANALYZE}; do
        # Entries containing "/" are treated as paths. Plain folder names are
        # interpreted relative to PARENT_DIR.
        if [[ "${requested_run}" == */* ]]; then
            run_dir="${requested_run}"
        else
            run_dir="${PARENT_DIR}/${requested_run}"
        fi

        if [[ ! -d "${run_dir}" ]]; then
            echo "ERROR: selected run folder does not exist: ${run_dir}" >&2
            folder_selection_errors=$((folder_selection_errors + 1))
            continue
        fi

        run_dirs+=("${run_dir}")
    done

    if [[ "${folder_selection_errors}" -ne 0 ]]; then
        echo "ERROR: fix the selected run folder list above, then re-run." >&2
        exit 1
    fi
fi

if [[ ${#run_dirs[@]} -eq 0 ]]; then
    if [[ -z "${RUN_FOLDERS_TO_ANALYZE}" ]]; then
        echo "ERROR: no folders matching ${PARENT_DIR}/${RUN_FOLDER_GLOB}" >&2
    else
        echo "ERROR: selected run folder list was empty after checking paths." >&2
    fi
    exit 1
fi

echo "Run folders queued: ${#run_dirs[@]}"

completed_count=0
failed_count=0

for run_dir in "${run_dirs[@]}"; do
    if [[ ! -d "${run_dir}" ]]; then
        continue
    fi

    run_name="$(basename "${run_dir}")"
    raw_dir="${run_dir}/raw"
    timewalk_h5="${run_dir}/${TIMEWALK_H5_NAME}"
    corrected_h5="${run_dir}/${CORRECTED_H5_NAME}"
    run_parent_dir="$(dirname "${run_dir}")"

    # Extract X from run_X_... so we can check the expected output folder.
    if [[ "${run_name}" =~ ^run_([0-9]+)(_|$) ]]; then
        run_number="${BASH_REMATCH[1]}"
    else
        echo "SKIP: ${run_name} does not look like run_X_..." >&2
        continue
    fi
    npz_output_root="${run_parent_dir}/run_${run_number}_npz_files"

    echo
    echo "========================================================================"
    echo "START ${run_name}"
    echo "========================================================================"

    if [[ ! -d "${raw_dir}" ]]; then
        echo "ERROR: raw folder not found for ${run_name}: ${raw_dir}" >&2
        failed_count=$((failed_count + 1))
        continue
    fi

    # Step 1: create H5 with timewalk statistics. This is the same processing
    # line used in TPX3_analysis.sh, with the run folder supplied by the loop.
    echo "[1/4] Creating timewalk-statistics H5: ${timewalk_h5}"
    if ! "${TPX3DUMP}" process \
        -i "${raw_dir}" \
        -o "${timewalk_h5}" \
        --eps-t "${EPS_T}" \
        --eps-s "${EPS_S}" \
        --tof-tdc-reference "${TOF_TDC_REFERENCE}" \
        --time-bin-interval "${TIME_BIN_INTERVAL}" \
        --num-time-bins "${NUM_TIME_BINS}" \
        --calculate-timewalk-statistics; then
        echo "ERROR: failed while creating timewalk-statistics H5 for ${run_name}" >&2
        failed_count=$((failed_count + 1))
        continue
    fi

    # Step 2: apply the timewalk correction. This is the same correction line
    # used in TPX3_analysis.sh, with CTOT_CUT kept configurable above.
    echo "[2/4] Applying timewalk correction: ${corrected_h5}"
    if ! "${TPX3DUMP}" apply-timewalk-correction \
        --timewalk-file "${timewalk_h5}" \
        --output-file "${corrected_h5}" \
        --ctot-cut "${CTOT_CUT}"; then
        echo "ERROR: failed while applying timewalk correction for ${run_name}" >&2
        failed_count=$((failed_count + 1))
        continue
    fi

    # Step 3: run the Python bin-profile analysis on this run folder. The v4
    # analyzer's CONFIG chooses the corrected H5 filename.
    echo "[3/4] Running v4 bin-profile analysis"
    if ! "${PYTHON_CMD}" "${ANALYSIS_SCRIPT}" "${run_dir}" --max-workers "${PYTHON_MAX_WORKERS}"; then
        echo "ERROR: v4 bin-profile analysis failed for ${run_name}; keeping H5 files." >&2
        failed_count=$((failed_count + 1))
        continue
    fi

    # Step 4: delete temporary H5 files only after the analyzer has succeeded
    # and the expected NPZ output exists.
    npz_count=0
    if [[ -d "${npz_output_root}" ]]; then
        npz_count="$(find "${npz_output_root}" -type f -name '*.npz' | wc -l)"
        # Trim spaces from wc output.
        npz_count="${npz_count//[[:space:]]/}"
    fi

    if [[ "${npz_count}" -eq 0 ]]; then
        echo "ERROR: no NPZ files found in ${npz_output_root}; keeping H5 files." >&2
        failed_count=$((failed_count + 1))
        continue
    fi

    if [[ "${DELETE_H5_AFTER_SUCCESS}" == "true" ]]; then
        echo "[4/4] NPZ files found (${npz_count}); deleting temporary H5 files"
        rm -f "${timewalk_h5}" "${corrected_h5}"
    else
        echo "[4/4] NPZ files found (${npz_count}); keeping H5 files by config"
    fi

    echo "DONE ${run_name}"
    completed_count=$((completed_count + 1))
done

echo
echo "Batch summary"
echo "============="
echo "Completed run folders: ${completed_count}"
echo "Failed/skipped after start: ${failed_count}"

if [[ "${failed_count}" -ne 0 ]]; then
    exit 1
fi

echo "TPX3 batch timewalk + NPZ analysis concluded."
