"""Stage 3: Assemble dataset-isolated feature/label table from clean features (+ ISA-Tab metadata if present)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"

OSDR_LABEL_MAPPING = {"pre-flight": 0, "post-flight": 1}
OSDR_CLASS_NAMES = {"0": "pre-flight", "1": "post-flight"}
OSDR_METADATA_COLS = [
    "Sample Name",
    "Source Name",
    "Factor Value[Time]",
    "Factor Value[Spaceflight]",
]

SIM_VITALS_CLASS_NAMES = {
    "0": "Nominal",
    "1": "Hypoxia Risk",
    "2": "Thermal Stress",
    "3": "Cardiac/CO2 Strain",
}

PHYSIO_EVENT_CLASS_NAMES = {
    "0": "Baseline",
    "1": "Active Event",
}

VITALS_BASE_COLS = ("hr_bpm", "hrv_rmssd", "resp_rate_bpm", "resp_amp", "gsr_slope", "gsr_std")
VITALS_Z_DELTA_COLS = ("hr_bpm", "hrv_rmssd", "resp_rate_bpm", "gsr_slope")
VITALS_Z_ONLY_COLS = ("resp_amp", "gsr_std")
EEG_BASE_COLS = (
    "eeg_theta_rel",
    "eeg_alpha_rel",
    "eeg_beta_rel",
    "eeg_engagement",
    "eeg_theta_beta",
    "eeg_alpha_asym",
)
CALIBRATION_SCENARIO = "LOFT"
CALIBRATION_EVENT_VALUE = 0
CALIBRATION_WINDOW_SEC = 120
EPS = 1e-6


def natural_sort_key(value: str) -> tuple[int, int | str]:
    """Sort numeric identifiers (e.g., crew '5', '6', '9', '10', '11') numerically."""
    stripped = str(value).strip()
    if stripped.isdigit():
        return (0, int(stripped))
    return (1, stripped.lower())


def matches_dataset(ds: dict, query: str) -> bool:
    """Match a dataset entry by either raw dataset_id or normalized slug (case-insensitive)."""
    q = query.strip().lower()
    return ds["dataset_id"].lower() == q or ds["slug"].lower() == q


def prepare_isatab_dataset(ds_manifest: dict, ds_audit: dict) -> tuple[pd.DataFrame, dict]:
    """Join cleaned omics matrix with ISA-Tab sample metadata (s_*.txt)."""
    clean_path = ROOT / ds_audit["clean_file"]
    meta_path = ROOT / ds_manifest["sample_metadata"][0]["path"]

    feat_df = pd.read_csv(clean_path, encoding="utf-8")
    meta_df = pd.read_csv(meta_path, sep="\t")

    missing_meta_cols = [c for c in OSDR_METADATA_COLS if c not in meta_df.columns]
    if missing_meta_cols:
        raise KeyError(f"Metadata file {meta_path} missing required columns: {missing_meta_cols}")

    meta_subset = meta_df[OSDR_METADATA_COLS].copy()
    for col in OSDR_METADATA_COLS:
        meta_subset[col] = meta_subset[col].astype(str).str.strip()
    feat_df["Sample Name"] = feat_df["Sample Name"].astype(str).str.strip()

    raw_labels = meta_subset["Factor Value[Spaceflight]"]
    unknown_labels = set(raw_labels.unique()) - set(OSDR_LABEL_MAPPING.keys())
    if unknown_labels:
        raise ValueError(f"Unexpected Factor Value[Spaceflight] labels: {unknown_labels}")
    meta_subset["y"] = raw_labels.map(OSDR_LABEL_MAPPING).astype(int)

    merged = meta_subset.merge(
        feat_df,
        on="Sample Name",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(feat_df) or len(merged) != len(meta_subset):
        raise ValueError(
            f"Join mismatch: features={len(feat_df)}, metadata={len(meta_subset)}, merged={len(merged)}"
        )

    feature_names = [c for c in feat_df.columns if c != "Sample Name"]
    ordered_cols = OSDR_METADATA_COLS + ["y"] + feature_names
    merged = merged[ordered_cols]

    class_counts = {str(k): int(v) for k, v in merged["y"].value_counts().sort_index().items()}
    class_label_counts = {
        OSDR_CLASS_NAMES[k]: cnt for k, cnt in class_counts.items()
    }
    group_counts = {str(k): int(v) for k, v in merged["Source Name"].value_counts().sort_index().items()}
    group_class_breakdown = {
        str(group): {
            OSDR_CLASS_NAMES[str(cls_id)]: int(cnt)
            for cls_id, cnt in sub["y"].value_counts().sort_index().items()
        }
        for group, sub in merged.groupby("Source Name")
    }

    meta_info = {
        "schema_type": "isatab_omics",
        "source_sample_metadata": ds_manifest["sample_metadata"][0]["path"],
        "metadata_columns": OSDR_METADATA_COLS,
        "group_column": "Source Name",
        "target_column": "y",
        "class_names": OSDR_CLASS_NAMES,
        "label_mapping": OSDR_LABEL_MAPPING,
        "class_balance_encoded": class_counts,
        "class_balance_labels": class_label_counts,
        "group_counts": group_counts,
        "group_class_breakdown": group_class_breakdown,
        "feature_names": feature_names,
    }
    return merged, meta_info


def prepare_multi_crew_physio_dataset(ds_manifest: dict, ds_audit: dict) -> tuple[pd.DataFrame, dict]:
    """Assemble 1 Hz extracted vitals + 2-ch frontal EEG normalized by per-pilot LOFT resting calibration."""
    clean_path = ROOT / ds_audit["clean_file"]
    df = pd.read_csv(clean_path, encoding="utf-8", dtype={"crew_id": str, "scenario": str})

    required = ["crew_id", "scenario", "sec_bin", "event", *VITALS_BASE_COLS, *EEG_BASE_COLS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Extracted vitals/EEG table {clean_path} missing required columns: {missing}")

    df["crew_id"] = df["crew_id"].astype(str).str.strip()
    df["scenario"] = df["scenario"].astype(str).str.strip()
    df["sec_bin"] = pd.to_numeric(df["sec_bin"], errors="raise").astype(int)
    df["event"] = pd.to_numeric(df["event"], errors="raise").astype(int)
    df["y"] = df["event"]

    all_calibrated_base_cols = (*VITALS_BASE_COLS, *EEG_BASE_COLS)
    z_only_cols = (*VITALS_Z_ONLY_COLS, *EEG_BASE_COLS)

    raw_rows_before_cal = int(len(df))
    calibration_rows_excluded = 0
    crew_frames: list[pd.DataFrame] = []
    per_crew_calibration: dict[str, dict] = {}

    sorted_crew_ids = sorted(df["crew_id"].unique(), key=natural_sort_key)
    for crew_id in sorted_crew_ids:
        crew_df = df.loc[df["crew_id"] == crew_id].copy()

        # Select first 120s of Event == 0 from this pilot's LOFT session as resting calibration
        loft_baseline = (
            crew_df.loc[
                (crew_df["scenario"] == CALIBRATION_SCENARIO)
                & (crew_df["event"] == CALIBRATION_EVENT_VALUE)
            ]
            .sort_values("sec_bin", kind="mergesort")
        )
        if len(loft_baseline) < CALIBRATION_WINDOW_SEC:
            raise ValueError(
                f"Crew '{crew_id}' has only {len(loft_baseline)} {CALIBRATION_SCENARIO} rows with "
                f"event=={CALIBRATION_EVENT_VALUE}; need at least {CALIBRATION_WINDOW_SEC}s for calibration."
            )

        cal_df = loft_baseline.iloc[:CALIBRATION_WINDOW_SEC]
        cal_indices = cal_df.index
        calibration_rows_excluded += int(len(cal_indices))

        cal_means: dict[str, float] = {}
        cal_stds: dict[str, float] = {}
        for col in all_calibrated_base_cols:
            cal_means[col] = float(cal_df[col].mean())
            cal_stds[col] = float(cal_df[col].std(ddof=1))

        # Exclude calibration rows from all downstream training/evaluation (zero leakage)
        rem_df = (
            crew_df.drop(index=cal_indices)
            .sort_values(["scenario", "sec_bin"], kind="mergesort")
            .reset_index(drop=True)
            .copy()
        )

        # Normalize all remaining rows across LOFT, SS, DA, and CA with pilot's resting stats
        for col in VITALS_Z_DELTA_COLS:
            rem_df[f"{col}_z"] = (rem_df[col] - cal_means[col]) / (cal_stds[col] + EPS)
            rem_df[f"{col}_delta"] = rem_df[col] - cal_means[col]

        for col in z_only_cols:
            rem_df[f"{col}_z"] = (rem_df[col] - cal_means[col]) / (cal_stds[col] + EPS)

        per_crew_calibration[str(crew_id)] = {
            "calibration_rows_excluded": int(len(cal_indices)),
            "calibration_sec_bin_range": [
                int(cal_df["sec_bin"].min()),
                int(cal_df["sec_bin"].max()),
            ],
            "resting_mean": {k: round(v, 6) for k, v in cal_means.items()},
            "resting_std": {k: round(v, 6) for k, v in cal_stds.items()},
        }
        crew_frames.append(rem_df)

    norm_df = pd.concat(crew_frames, ignore_index=True)

    feature_names: list[str] = [
        # 14 peripheral vitals (preserved intact for apples-to-apples comparisons)
        "hr_bpm",
        "hr_bpm_z",
        "hr_bpm_delta",
        "hrv_rmssd",
        "hrv_rmssd_z",
        "hrv_rmssd_delta",
        "resp_rate_bpm",
        "resp_rate_bpm_z",
        "resp_rate_bpm_delta",
        "resp_amp_z",
        "gsr_slope",
        "gsr_slope_z",
        "gsr_slope_delta",
        "gsr_std_z",
        # 12 frontal 2-channel EEG features (6 scale-invariant ratios + 6 resting-calibrated _z)
        "eeg_theta_rel",
        "eeg_theta_rel_z",
        "eeg_alpha_rel",
        "eeg_alpha_rel_z",
        "eeg_beta_rel",
        "eeg_beta_rel_z",
        "eeg_engagement",
        "eeg_engagement_z",
        "eeg_theta_beta",
        "eeg_theta_beta_z",
        "eeg_alpha_asym",
        "eeg_alpha_asym_z",
    ]
    raw_gain_dropped = ["resp_amp", "gsr_std"]

    for col in feature_names:
        norm_df[col] = norm_df[col].astype(np.float64)

    arr = norm_df[feature_names].to_numpy(dtype=np.float64)
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    if nan_count > 0 or inf_count > 0:
        raise ValueError(
            f"Normalized vitals+EEG feature matrix contains invalid values after calibration: "
            f"{nan_count} NaNs, {inf_count} Infs."
        )

    meta_cols = ["crew_id", "scenario", "sec_bin", "event"]
    ordered_cols = meta_cols + ["y"] + feature_names
    ready_df = norm_df[ordered_cols].copy()

    unique_classes = sorted(int(v) for v in ready_df["y"].unique())
    class_names = {
        str(c): PHYSIO_EVENT_CLASS_NAMES.get(str(c), f"Class_{c}") for c in unique_classes
    }
    label_mapping = {name: int(cid) for cid, name in class_names.items()}
    class_counts = {str(k): int(v) for k, v in ready_df["y"].value_counts().sort_index().items()}
    class_label_counts = {class_names[k]: cnt for k, cnt in class_counts.items()}

    raw_group_counts = ready_df["crew_id"].value_counts().to_dict()
    sorted_crews = sorted(raw_group_counts.keys(), key=natural_sort_key)
    group_counts = {str(c): int(raw_group_counts[c]) for c in sorted_crews}
    group_class_breakdown = {
        str(crew): {
            class_names[str(cls_id)]: int(cnt)
            for cls_id, cnt in ready_df.loc[ready_df["crew_id"] == crew, "y"]
            .value_counts()
            .sort_index()
            .items()
        }
        for crew in sorted_crews
    }

    scenario_counts = {
        str(k): int(v) for k, v in ready_df["scenario"].value_counts().sort_index().items()
    }
    scenario_class_breakdown = {
        str(sc): {
            class_names[str(cls_id)]: int(cnt)
            for cls_id, cnt in sub["y"].value_counts().sort_index().items()
        }
        for sc, sub in ready_df.groupby("scenario")
    }

    readme_path = ds_manifest["readme_metadata"][0]["path"] if ds_manifest.get("readme_metadata") else None
    meta_info = {
        "schema_type": "multi_crew_physio_1hz",
        "source_sample_metadata": readme_path,
        "metadata_columns": meta_cols,
        "group_column": "crew_id",
        "target_column": "y",
        "class_names": class_names,
        "label_mapping": label_mapping,
        "class_balance_encoded": class_counts,
        "class_balance_labels": class_label_counts,
        "group_counts": group_counts,
        "group_class_breakdown": group_class_breakdown,
        "scenario_counts": scenario_counts,
        "scenario_class_breakdown": scenario_class_breakdown,
        "compaction": ds_audit.get("compaction"),
        "baseline_normalization": {
            "type": "per_pilot_resting_calibration",
            "calibration_scenario": CALIBRATION_SCENARIO,
            "calibration_event_value": CALIBRATION_EVENT_VALUE,
            "calibration_window_seconds": CALIBRATION_WINDOW_SEC,
            "crews_calibrated": len(sorted_crew_ids),
            "rows_before_calibration_exclusion": raw_rows_before_cal,
            "calibration_rows_excluded": calibration_rows_excluded,
            "calibrated_vitals": list(VITALS_BASE_COLS),
            "calibrated_eeg": list(EEG_BASE_COLS),
            "z_and_delta_vitals": list(VITALS_Z_DELTA_COLS),
            "z_only_vitals": list(VITALS_Z_ONLY_COLS),
            "z_only_eeg": list(EEG_BASE_COLS),
            "raw_gain_columns_dropped": raw_gain_dropped,
            "post_norm_nan_count": nan_count,
            "post_norm_inf_count": inf_count,
            "per_crew_calibration": per_crew_calibration,
        },
        "feature_names": feature_names,
    }
    return ready_df, meta_info


def prepare_telemetry_dataset(ds_manifest: dict, ds_audit: dict) -> tuple[pd.DataFrame, dict]:
    """Assemble self-contained physiological sensor telemetry table (e.g., SIMULATED_astronaut_vitals)."""
    clean_path = ROOT / ds_audit["clean_file"]
    df = pd.read_csv(clean_path, encoding="utf-8")

    required = ["sample_id", "crew_id", "status"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Telemetry table {clean_path} missing required columns: {missing}")

    df["sample_id"] = df["sample_id"].astype(str).str.strip()
    df["crew_id"] = df["crew_id"].astype(str).str.strip()
    df["status"] = pd.to_numeric(df["status"], errors="raise").astype(int)
    df["y"] = df["status"]

    feature_names = [c for c in ds_audit["feature_names"] if c in df.columns]
    meta_cols = ["sample_id", "crew_id", "status"]
    ordered_cols = meta_cols + ["y"] + feature_names
    ready_df = df[ordered_cols].copy()

    unique_classes = sorted(int(v) for v in ready_df["y"].unique())
    class_names = {
        str(c): SIM_VITALS_CLASS_NAMES.get(str(c), f"Class_{c}") for c in unique_classes
    }
    label_mapping = {name: int(cid) for cid, name in class_names.items()}
    class_counts = {str(k): int(v) for k, v in ready_df["y"].value_counts().sort_index().items()}
    class_label_counts = {class_names[k]: cnt for k, cnt in class_counts.items()}
    group_counts = {str(k): int(v) for k, v in ready_df["crew_id"].value_counts().sort_index().items()}
    group_class_breakdown = {
        str(group): {
            class_names[str(cls_id)]: int(cnt)
            for cls_id, cnt in sub["y"].value_counts().sort_index().items()
        }
        for group, sub in ready_df.groupby("crew_id")
    }

    readme_path = ds_manifest["readme_metadata"][0]["path"] if ds_manifest.get("readme_metadata") else None
    meta_info = {
        "schema_type": "continuous_telemetry",
        "source_sample_metadata": readme_path,
        "metadata_columns": meta_cols,
        "group_column": "crew_id",
        "target_column": "y",
        "class_names": class_names,
        "label_mapping": label_mapping,
        "class_balance_encoded": class_counts,
        "class_balance_labels": class_label_counts,
        "group_counts": group_counts,
        "group_class_breakdown": group_class_breakdown,
        "feature_names": feature_names,
    }
    return ready_df, meta_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble finalized modeling table for a specific dataset.")
    parser.add_argument(
        "--dataset",
        default="OSD-656-v2",
        help="Dataset ID or slug to prepare (e.g., OSD-656-v2, SIMULATED_astronaut_vitals, or flight crew physio).",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("Stage 03: Feature & Label Assembly")
    print("=" * 72)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError("Missing processed/manifest.json. Run stage 01 first.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ds_manifest = next(
        (d for d in manifest["datasets"] if matches_dataset(d, args.dataset)),
        None,
    )
    if ds_manifest is None:
        raise ValueError(f"Dataset '{args.dataset}' not found in processed/manifest.json.")

    ds_proc_dir = ROOT / ds_manifest["processed_dir"]
    audit_path = ds_proc_dir / "audit_report.json"
    if not audit_path.exists():
        raise FileNotFoundError(
            f"Missing {audit_path.relative_to(ROOT).as_posix()}. Run stage 02 with --dataset {ds_manifest['slug']}."
        )
    ds_audit = json.loads(audit_path.read_text(encoding="utf-8"))

    if ds_manifest.get("dataset_layout") == "multi_crew_timeseries":
        ready_df, meta_info = prepare_multi_crew_physio_dataset(ds_manifest, ds_audit)
    elif ds_manifest.get("sample_metadata"):
        ready_df, meta_info = prepare_isatab_dataset(ds_manifest, ds_audit)
    else:
        ready_df, meta_info = prepare_telemetry_dataset(ds_manifest, ds_audit)

    ds_proc_dir.mkdir(parents=True, exist_ok=True)
    ready_path = ds_proc_dir / "dataset_ready.csv"
    meta_out_path = ds_proc_dir / "dataset_meta.json"

    ready_df.to_csv(ready_path, index=False, encoding="utf-8")

    is_simulated = bool(ds_manifest.get("is_simulated", False))
    dataset_meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": ds_manifest["dataset_id"],
        "slug": ds_manifest["slug"],
        "is_simulated": is_simulated,
        "warning": (
            "WARNING: TRAINED ON SIMULATED TEST DATA — NOT FOR FLIGHT/CLINICAL USE"
            if is_simulated
            else None
        ),
        "output_dir": ds_manifest["output_dir"],
        "source_clean_matrix": ds_audit["clean_file"],
        "dataset_ready_path": ready_path.relative_to(ROOT).as_posix(),
        "sample_count": int(len(ready_df)),
        "feature_count": len(meta_info["feature_names"]),
        "n_classes": len(meta_info["class_names"]),
        **meta_info,
    }
    meta_out_path.write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")

    sim_tag = " [SIMULATED TEST DATA]" if is_simulated else ""
    print(f"Dataset     : {dataset_meta['dataset_id']}{sim_tag}")
    print(f"Schema type : {dataset_meta['schema_type']}")
    print(f"Rows ready  : {dataset_meta['sample_count']:,}")
    print(f"Features    : {dataset_meta['feature_count']} numeric float64 inputs")
    if "baseline_normalization" in dataset_meta:
        bn = dataset_meta["baseline_normalization"]
        print(
            f"Baseline    : per-pilot resting calibration (first {bn['calibration_window_seconds']}s of "
            f"{bn['calibration_scenario']} Event=={bn['calibration_event_value']}) | "
            f"excluded {bn['calibration_rows_excluded']} calibration rows "
            f"({bn['calibration_window_seconds']}s x {bn['crews_calibrated']} crews) | "
            f"{bn['post_norm_nan_count']} NaNs, {bn['post_norm_inf_count']} Infs"
        )
        print(
            f"Calibrated  : peripheral={bn['calibrated_vitals']} | frontal_eeg={bn['calibrated_eeg']}"
        )
    print(f"Classes ({dataset_meta['n_classes']}): {dataset_meta['class_balance_labels']}")
    print(f"Group col   : '{dataset_meta['group_column']}' ({len(dataset_meta['group_counts'])} groups)")
    print(f"Group counts: {dataset_meta['group_counts']}")
    if "scenario_counts" in dataset_meta:
        print(f"Scenarios   : {dataset_meta['scenario_counts']}")
    print(f"Saved table -> {ready_path.relative_to(ROOT).as_posix()}")
    print(f"Saved meta  -> {meta_out_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
