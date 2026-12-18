"""Stage 2: Audit raw datasets, apply deterministic fixes, and write isolated processed/clean/ outputs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, signal

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "processed"
CLEAN_DIR = PROCESSED_DIR / "clean"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"

RESERVED_NON_FEATURE_COLS = {"Sample Name", "sample_id", "crew_id", "scenario", "sec_bin", "status", "event", "y"}

PHYSIO_USECOLS = ["TimeSecs", "EEG_FP1", "EEG_FP2", "ECG", "R", "GSR", "Event"]
PHYSIO_SENSORS = ["EEG_FP1", "EEG_FP2", "ECG", "R", "GSR"]
PHYSIO_ACTIVE_EVENT_CODES = {1, 2, 5}
PHYSIO_BASELINE_EVENT_CODES = {0, 3, 4}

# Causal 256 Hz physiological + 2-channel frontal EEG DSP parameters (STM32-compatible)
PHYSIO_FS = 256.0
WINDOW_SAMPLES = 2560       # 10-second causal sliding window
STEP_SAMPLES = 256          # 1-second step (1 Hz output)
ECG_BANDPASS_HZ = (5.0, 15.0)
ECG_MIN_PEAK_DIST = 90      # ~0.35s minimum RR interval (~171 bpm max)
ECG_RR_MIN_SEC = 0.35
ECG_RR_MAX_SEC = 1.80
RESP_BANDPASS_HZ = (0.08, 1.0)
RESP_MIN_PEAK_DIST = 384    # 1.5s minimum breath interval (40 breaths/min max)
RESP_BR_MIN_SEC = 1.50
RESP_BR_MAX_SEC = 10.00
EEG_BANDPASS_HZ = (1.0, 40.0)
EEG_WELCH_NPERSEG = 512
EEG_WELCH_BATCH = 512
EEG_EPS = 1e-9

PERIPHERAL_FEATURE_COLS = [
    "hr_bpm",
    "hrv_rmssd",
    "resp_rate_bpm",
    "resp_amp",
    "gsr_slope",
    "gsr_std",
]

EEG_FEATURE_COLS = [
    "eeg_theta_rel",
    "eeg_alpha_rel",
    "eeg_beta_rel",
    "eeg_engagement",
    "eeg_theta_beta",
    "eeg_alpha_asym",
]

VITALS_FEATURE_COLS = [*PERIPHERAL_FEATURE_COLS, *EEG_FEATURE_COLS]


def matches_dataset(ds: dict, query: str) -> bool:
    """Match a dataset entry by either raw dataset_id or normalized slug (case-insensitive)."""
    q = query.strip().lower()
    return ds["dataset_id"].lower() == q or ds["slug"].lower() == q


def sanitize_identifier(name: str) -> str:
    """Convert a raw feature column name into a valid Rust/C identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "feature"
    if cleaned[0].isdigit():
        cleaned = f"f_{cleaned}"
    return cleaned


def detect_utf8_bom(path: Path) -> bool:
    """Return True if the file starts with a UTF-8 BOM."""
    with path.open("rb") as fh:
        return fh.read(3) == b"\xef\xbb\xbf"


def load_metadata_sample_names(dataset_entry: dict) -> set[str]:
    """Load Sample Name values from ISA-Tab sample metadata if available."""
    if not dataset_entry.get("sample_metadata"):
        return set()
    meta_path = ROOT / dataset_entry["sample_metadata"][0]["path"]
    meta_df = pd.read_csv(meta_path, sep="\t")
    if "Sample Name" in meta_df.columns:
        return set(meta_df["Sample Name"].astype(str).str.strip())
    return set()


def extract_eeg_band_features(
    fp1_filt: np.ndarray,
    fp2_filt: np.ndarray,
    n_win: int,
) -> dict[str, np.ndarray]:
    """Compute vectorized Welch PSD band powers & cognitive ratios over causal 10s windows."""
    win_fp1 = np.lib.stride_tricks.sliding_window_view(fp1_filt, WINDOW_SAMPLES)[::STEP_SAMPLES]
    win_fp2 = np.lib.stride_tricks.sliding_window_view(fp2_filt, WINDOW_SAMPLES)[::STEP_SAMPLES]
    assert len(win_fp1) == n_win and len(win_fp2) == n_win

    theta_fp1 = np.empty(n_win, dtype=np.float64)
    theta_fp2 = np.empty(n_win, dtype=np.float64)
    alpha_fp1 = np.empty(n_win, dtype=np.float64)
    alpha_fp2 = np.empty(n_win, dtype=np.float64)
    beta_fp1 = np.empty(n_win, dtype=np.float64)
    beta_fp2 = np.empty(n_win, dtype=np.float64)
    total_fp1 = np.empty(n_win, dtype=np.float64)
    total_fp2 = np.empty(n_win, dtype=np.float64)

    for start_idx in range(0, n_win, EEG_WELCH_BATCH):
        end_idx = min(start_idx + EEG_WELCH_BATCH, n_win)
        freqs, p1 = signal.welch(
            win_fp1[start_idx:end_idx], fs=PHYSIO_FS, nperseg=EEG_WELCH_NPERSEG, axis=-1
        )
        _, p2 = signal.welch(
            win_fp2[start_idx:end_idx], fs=PHYSIO_FS, nperseg=EEG_WELCH_NPERSEG, axis=-1
        )

        m_theta = (freqs >= 4.0) & (freqs <= 8.0)
        m_alpha = (freqs >= 8.0) & (freqs <= 13.0)
        m_beta = (freqs >= 13.0) & (freqs <= 30.0)
        m_total = (freqs >= 1.0) & (freqs <= 40.0)

        theta_fp1[start_idx:end_idx] = integrate.trapezoid(p1[:, m_theta], freqs[m_theta], axis=-1)
        theta_fp2[start_idx:end_idx] = integrate.trapezoid(p2[:, m_theta], freqs[m_theta], axis=-1)
        alpha_fp1[start_idx:end_idx] = integrate.trapezoid(p1[:, m_alpha], freqs[m_alpha], axis=-1)
        alpha_fp2[start_idx:end_idx] = integrate.trapezoid(p2[:, m_alpha], freqs[m_alpha], axis=-1)
        beta_fp1[start_idx:end_idx] = integrate.trapezoid(p1[:, m_beta], freqs[m_beta], axis=-1)
        beta_fp2[start_idx:end_idx] = integrate.trapezoid(p2[:, m_beta], freqs[m_beta], axis=-1)
        total_fp1[start_idx:end_idx] = integrate.trapezoid(p1[:, m_total], freqs[m_total], axis=-1)
        total_fp2[start_idx:end_idx] = integrate.trapezoid(p2[:, m_total], freqs[m_total], axis=-1)

    theta = 0.5 * (theta_fp1 + theta_fp2)
    alpha = 0.5 * (alpha_fp1 + alpha_fp2)
    beta = 0.5 * (beta_fp1 + beta_fp2)
    total = 0.5 * (total_fp1 + total_fp2)

    return {
        "eeg_theta_rel": theta / (total + EEG_EPS),
        "eeg_alpha_rel": alpha / (total + EEG_EPS),
        "eeg_beta_rel": beta / (total + EEG_EPS),
        "eeg_engagement": beta / (alpha + theta + EEG_EPS),
        "eeg_theta_beta": theta / (beta + EEG_EPS),
        "eeg_alpha_asym": np.log(alpha_fp2 + EEG_EPS) - np.log(alpha_fp1 + EEG_EPS),
    }


def extract_vitals_10s_causal(
    eeg_fp1: np.ndarray,
    eeg_fp2: np.ndarray,
    ecg: np.ndarray,
    resp: np.ndarray,
    gsr: np.ndarray,
    active_event: np.ndarray,
    time_secs: np.ndarray,
    sos_ecg: np.ndarray,
    sos_resp: np.ndarray,
    sos_eeg: np.ndarray,
    gsr_t_centered: np.ndarray,
    gsr_t_denom: float,
) -> tuple[pd.DataFrame, dict]:
    """Extract physiological vitals + 2-ch frontal EEG features via causal 10s windows (1s step)."""
    n_samples = len(ecg)
    if n_samples < WINDOW_SAMPLES:
        return pd.DataFrame(), {"windows": 0, "hr_fallbacks": 0, "hrv_fallbacks": 0, "resp_fallbacks": 0}

    # Causal Butterworth IIR filtering (subtract initial sample to prevent step transient at t=0)
    ecg_filt = signal.sosfilt(sos_ecg, ecg - ecg[0])
    resp_filt = signal.sosfilt(sos_resp, resp - resp[0])
    fp1_filt = signal.sosfilt(sos_eeg, eeg_fp1 - eeg_fp1[0])
    fp2_filt = signal.sosfilt(sos_eeg, eeg_fp2 - eeg_fp2[0])

    ends = range(WINDOW_SAMPLES, n_samples + 1, STEP_SAMPLES)
    n_win = len(ends)

    sec_bins = np.empty(n_win, dtype=np.int64)
    hr_bpm = np.full(n_win, np.nan, dtype=np.float64)
    hrv_rmssd = np.full(n_win, np.nan, dtype=np.float64)
    resp_rate_bpm = np.full(n_win, np.nan, dtype=np.float64)
    resp_amp = np.empty(n_win, dtype=np.float64)
    gsr_slope = np.empty(n_win, dtype=np.float64)
    gsr_std = np.empty(n_win, dtype=np.float64)
    events = np.empty(n_win, dtype=np.int64)

    for idx, end in enumerate(ends):
        start = end - WINDOW_SAMPLES
        sec_bins[idx] = int(np.floor(time_secs[end - 1]))

        # 1. Heart Rate & HRV RMSSD from 5-15 Hz filtered ECG
        w_ecg = ecg_filt[start:end]
        pos_q = float(np.percentile(w_ecg, 99))
        neg_q = float(-np.percentile(w_ecg, 1))
        sig_e = w_ecg if pos_q >= neg_q else -w_ecg
        med_e = float(np.median(sig_e))
        q98_e = float(np.percentile(sig_e, 98))
        mad_e = float(np.median(np.abs(sig_e - med_e))) + 1e-9
        prom_e = max(4.0 * mad_e, (q98_e - med_e) * 0.55)
        height_e = med_e + (q98_e - med_e) * 0.45

        peaks_e, _ = signal.find_peaks(
            sig_e, distance=ECG_MIN_PEAK_DIST, prominence=prom_e, height=height_e
        )
        if len(peaks_e) >= 2:
            rr = np.diff(peaks_e) / PHYSIO_FS
            plausible = rr[(rr >= ECG_RR_MIN_SEC) & (rr <= ECG_RR_MAX_SEC)]
            if len(plausible) >= 1:
                med_rr = float(np.median(plausible))
                clean_rr = plausible[np.abs(plausible - med_rr) <= 0.35 * med_rr]
                if len(clean_rr) == 0:
                    clean_rr = plausible
                hr_bpm[idx] = 60.0 / float(np.mean(clean_rr))
                if len(clean_rr) >= 2:
                    hrv_rmssd[idx] = float(np.sqrt(np.mean(np.diff(clean_rr) ** 2)) * 1000.0)

        # 2. Respiration Rate & Peak-to-Trough Amplitude from 0.08-1.0 Hz filtered R
        w_resp = resp_filt[start:end]
        resp_amp[idx] = float(np.max(w_resp) - np.min(w_resp))
        prom_r = max(float(np.std(w_resp)) * 0.30, 1e-9)
        peaks_r, _ = signal.find_peaks(w_resp, distance=RESP_MIN_PEAK_DIST, prominence=prom_r)
        if len(peaks_r) >= 2:
            br = np.diff(peaks_r) / PHYSIO_FS
            valid_br = br[(br >= RESP_BR_MIN_SEC) & (br <= RESP_BR_MAX_SEC)]
            if len(valid_br) >= 1:
                resp_rate_bpm[idx] = 60.0 / float(np.mean(valid_br))

        # 3. GSR linear slope (units/sec) & phasic std over 10s window
        w_gsr = gsr[start:end]
        gsr_slope[idx] = float(np.dot(gsr_t_centered, w_gsr) / gsr_t_denom)
        gsr_std[idx] = float(np.std(w_gsr))

        # 4. Event target from the last 1 second (256 samples) of the 10s window
        events[idx] = 1 if float(np.mean(active_event[end - STEP_SAMPLES : end])) >= 0.5 else 0

    # 5. 2-Channel Frontal EEG (FP1, FP2) Welch spectral features across all causal 10s windows
    eeg_feats = extract_eeg_band_features(fp1_filt, fp2_filt, n_win)

    out_df = pd.DataFrame(
        {
            "sec_bin": sec_bins,
            "hr_bpm": hr_bpm,
            "hrv_rmssd": hrv_rmssd,
            "resp_rate_bpm": resp_rate_bpm,
            "resp_amp": resp_amp,
            "gsr_slope": gsr_slope,
            "gsr_std": gsr_std,
            **eeg_feats,
            "event": events,
        }
    )

    # Causal forward-fill holds last valid vital reading during brief motion-artifact dropouts;
    # any leading NaNs before first valid lock fall back to session median
    hr_fb = int(out_df["hr_bpm"].isna().sum())
    hrv_fb = int(out_df["hrv_rmssd"].isna().sum())
    resp_fb = int(out_df["resp_rate_bpm"].isna().sum())

    defaults = {"hr_bpm": 75.0, "hrv_rmssd": 50.0, "resp_rate_bpm": 16.0}
    for col, fallback_val in defaults.items():
        if out_df[col].isna().any():
            out_df[col] = out_df[col].ffill()
            if out_df[col].isna().any():
                med = out_df[col].median()
                out_df[col] = out_df[col].fillna(fallback_val if np.isnan(med) else med)

    stats = {
        "windows": n_win,
        "hr_fallbacks": hr_fb,
        "hrv_fallbacks": hrv_fb,
        "resp_fallbacks": resp_fb,
        "median_hr_bpm": float(out_df["hr_bpm"].median()),
        "median_hrv_rmssd": float(out_df["hrv_rmssd"].median()),
        "median_resp_rate_bpm": float(out_df["resp_rate_bpm"].median()),
        "median_eeg_engagement": float(out_df["eeg_engagement"].median()),
    }
    return out_df, stats


def audit_and_compact_multi_crew_dataset(dataset_entry: dict) -> dict:
    """Memory-efficiently audit 256 Hz multi-crew telemetry CSVs and extract 10s-window 1 Hz vitals + 2-ch EEG."""
    dataset_id = dataset_entry["dataset_id"]
    slug = dataset_entry["slug"]
    is_simulated = bool(dataset_entry.get("is_simulated", False))
    csv_entries = dataset_entry.get("primary_matrices", [])
    if not csv_entries:
        raise ValueError(f"No crew telemetry CSVs found for dataset {dataset_id}")

    # Precompute causal Butterworth SOS filters and OLS time-slope vector once
    sos_ecg = signal.butter(3, ECG_BANDPASS_HZ, btype="bandpass", fs=PHYSIO_FS, output="sos")
    sos_resp = signal.butter(2, RESP_BANDPASS_HZ, btype="bandpass", fs=PHYSIO_FS, output="sos")
    sos_eeg = signal.butter(4, EEG_BANDPASS_HZ, btype="bandpass", fs=PHYSIO_FS, output="sos")
    t_win = np.arange(WINDOW_SAMPLES, dtype=np.float64) / PHYSIO_FS
    gsr_t_centered = t_win - float(np.mean(t_win))
    gsr_t_denom = float(np.dot(gsr_t_centered, gsr_t_centered))

    issues: list[dict] = []
    fixes: list[str] = []
    file_audits: list[dict] = []
    compacted_frames: list[pd.DataFrame] = []

    total_raw_rows = 0
    total_raw_cols_seen: set[int] = set()
    dropped_eeg_or_index_cols: set[str] = set()
    bom_files: list[str] = []
    blank_header_files: list[str] = []
    non_monotonic_files: list[dict] = []
    nan_inf_files: list[dict] = []
    raw_event_code_totals: dict[str, int] = {}
    unexpected_event_codes: set[int] = set()
    multi_code_event_files = 0
    dropped_invalid_rows_total = 0
    total_hr_fallbacks = 0
    total_hrv_fallbacks = 0
    total_resp_fallbacks = 0

    for item in csv_entries:
        raw_rel = item["path"]
        raw_path = ROOT / raw_rel
        crew_id = str(item.get("crew_id", raw_path.parent.name))
        scenario = str(item.get("scenario", "UNKNOWN"))

        has_bom = detect_utf8_bom(raw_path)
        if has_bom:
            bom_files.append(raw_rel)

        # Inspect only the header line (O(1) RAM) before loading selected columns
        with raw_path.open("r", encoding="utf-8-sig", newline="") as fh:
            raw_header = next(csv.reader(fh))

        total_raw_cols_seen.add(len(raw_header))
        blank_indices = [idx for idx, col in enumerate(raw_header) if col.strip() == ""]
        if blank_indices:
            blank_header_files.append(raw_rel)

        missing_cols = [c for c in PHYSIO_USECOLS if c not in raw_header]
        if missing_cols:
            raise KeyError(
                f"Crew telemetry file {raw_rel} is missing required columns: {missing_cols}"
            )

        for col in raw_header:
            if col not in PHYSIO_USECOLS:
                dropped_eeg_or_index_cols.add(col if col.strip() else "<blank_index>")

        # Memory-efficient read: skip the other 18 EEG channels and Unnamed: 0 from RAM
        df = pd.read_csv(
            raw_path,
            encoding="utf-8-sig",
            usecols=PHYSIO_USECOLS,
            dtype={
                "TimeSecs": np.float64,
                "EEG_FP1": np.float64,
                "EEG_FP2": np.float64,
                "ECG": np.float64,
                "R": np.float64,
                "GSR": np.float64,
                "Event": np.float64,
            },
        )
        n_raw = int(len(df))
        total_raw_rows += n_raw

        # Audit NaN / Inf across loaded columns
        arr = df[PHYSIO_USECOLS].to_numpy(dtype=np.float64)
        file_nan = int(np.isnan(arr).sum())
        file_inf = int(np.isinf(arr).sum())
        if file_nan > 0 or file_inf > 0:
            nan_inf_files.append({"file": raw_rel, "nan_count": file_nan, "inf_count": file_inf})
            df[PHYSIO_USECOLS] = df[PHYSIO_USECOLS].replace([np.inf, -np.inf], np.nan)
            before_drop = len(df)
            df = df.dropna(subset=["TimeSecs", "Event"]).copy()
            dropped_invalid_rows_total += int(before_drop - len(df))
            for sensor in PHYSIO_SENSORS:
                if df[sensor].isna().any():
                    df[sensor] = df[sensor].ffill().bfill().fillna(df[sensor].median())

        # Audit timestamp monotonicity
        time_diffs = df["TimeSecs"].diff()
        neg_steps = int((time_diffs < 0).sum())
        is_monotonic = bool(df["TimeSecs"].is_monotonic_increasing)
        if not is_monotonic:
            non_monotonic_files.append({"file": raw_rel, "negative_steps": neg_steps})
            df = df.sort_values("TimeSecs", kind="mergesort").reset_index(drop=True)

        # Audit Event codes and normalize multi-code NASA cognitive states to binary active event
        event_codes = df["Event"].round().astype(np.int64)
        code_counts = {int(k): int(v) for k, v in event_codes.value_counts().sort_index().items()}
        for code, cnt in code_counts.items():
            raw_event_code_totals[str(code)] = raw_event_code_totals.get(str(code), 0) + cnt
            if code not in PHYSIO_ACTIVE_EVENT_CODES and code not in PHYSIO_BASELINE_EVENT_CODES:
                unexpected_event_codes.add(code)

        if any(code in {2, 3, 4, 5} for code in code_counts):
            multi_code_event_files += 1

        active_arr = event_codes.isin(PHYSIO_ACTIVE_EVENT_CODES).to_numpy(dtype=np.float64)

        # Extract peripheral vitals + 2-ch frontal EEG via 10s causal sliding windows (1s step)
        window_df, dsp_stats = extract_vitals_10s_causal(
            eeg_fp1=df["EEG_FP1"].to_numpy(dtype=np.float64),
            eeg_fp2=df["EEG_FP2"].to_numpy(dtype=np.float64),
            ecg=df["ECG"].to_numpy(dtype=np.float64),
            resp=df["R"].to_numpy(dtype=np.float64),
            gsr=df["GSR"].to_numpy(dtype=np.float64),
            active_event=active_arr,
            time_secs=df["TimeSecs"].to_numpy(dtype=np.float64),
            sos_ecg=sos_ecg,
            sos_resp=sos_resp,
            sos_eeg=sos_eeg,
            gsr_t_centered=gsr_t_centered,
            gsr_t_denom=gsr_t_denom,
        )
        total_hr_fallbacks += dsp_stats["hr_fallbacks"]
        total_hrv_fallbacks += dsp_stats["hrv_fallbacks"]
        total_resp_fallbacks += dsp_stats["resp_fallbacks"]

        window_df.insert(0, "scenario", scenario)
        window_df.insert(0, "crew_id", crew_id)
        compacted_frames.append(window_df)

        file_audits.append(
            {
                "file": raw_rel,
                "crew_id": crew_id,
                "scenario": scenario,
                "raw_rows": n_raw,
                "raw_cols": len(raw_header),
                "windows_1hz": int(len(window_df)),
                "active_windows": int(window_df["event"].sum()),
                "time_min_sec": float(df["TimeSecs"].min()),
                "time_max_sec": float(df["TimeSecs"].max()),
                "is_monotonic": is_monotonic,
                "nan_count": file_nan,
                "inf_count": file_inf,
                "dsp_vitals_summary": dsp_stats,
                "raw_event_code_counts": {str(k): v for k, v in code_counts.items()},
            }
        )

    combined = pd.concat(compacted_frames, ignore_index=True)
    feature_cols = list(VITALS_FEATURE_COLS)
    for col in feature_cols:
        combined[col] = combined[col].astype(np.float64)

    # Record structured audit findings & fixes applied
    issues.append(
        {
            "type": "dropped_unused_eeg_and_index_columns_at_read_time",
            "count": len(dropped_eeg_or_index_cols),
            "columns_skipped": sorted(dropped_eeg_or_index_cols),
        }
    )
    fixes.append(
        f"Loaded only {PHYSIO_USECOLS} via pandas usecols across {len(csv_entries)} CSVs "
        f"(kept 2-ch frontal EEG_FP1/EEG_FP2; skipped {len(dropped_eeg_or_index_cols)} remaining EEG/index columns from RAM)."
    )

    if bom_files:
        issues.append({"type": "utf8_bom", "count": len(bom_files), "files": bom_files})
        fixes.append("Loaded CSVs with encoding='utf-8-sig' to strip UTF-8 BOM.")

    if blank_header_files:
        issues.append(
            {
                "type": "blank_index_header_column",
                "count": len(blank_header_files),
                "detail": "Column 0 has an empty header string alongside 'Unnamed: 0' index column.",
            }
        )
        fixes.append("Skipped blank column 0 and 'Unnamed: 0' at read time via usecols.")

    if nan_inf_files:
        issues.append(
            {
                "type": "missing_or_infinite_values",
                "affected_files": nan_inf_files,
                "dropped_invalid_rows": dropped_invalid_rows_total,
            }
        )
        fixes.append(
            f"Cleaned NaN/Inf values in {len(nan_inf_files)} file(s) "
            f"(dropped {dropped_invalid_rows_total} invalid timestamp/event rows; imputed sensor gaps)."
        )

    if non_monotonic_files:
        issues.append({"type": "non_monotonic_timestamps", "affected_files": non_monotonic_files})
        fixes.append(f"Sorted {len(non_monotonic_files)} file(s) by TimeSecs before windowing.")

    if multi_code_event_files > 0:
        issues.append(
            {
                "type": "multicode_event_labels",
                "affected_file_count": multi_code_event_files,
                "raw_event_code_totals": raw_event_code_totals,
                "detail": (
                    "Raw Event column encodes NASA cognitive states (0=No event, 1=SS, 2=CA, "
                    "3/4=treat as 0, 5=DA) rather than strictly 0/1."
                ),
            }
        )
        fixes.append(
            "Normalized raw Event codes per description.txt ({1, 2, 5} -> 1.0 active event; "
            "{0, 3, 4} -> 0.0 baseline) and labeled each 10s window from its trailing 1s (mean >= 0.5)."
        )

    if unexpected_event_codes:
        issues.append({"type": "unexpected_event_codes", "codes": sorted(unexpected_event_codes)})

    if total_hr_fallbacks or total_hrv_fallbacks or total_resp_fallbacks:
        issues.append(
            {
                "type": "dsp_peak_dropout_windows",
                "hr_fallback_windows": total_hr_fallbacks,
                "hrv_fallback_windows": total_hrv_fallbacks,
                "resp_fallback_windows": total_resp_fallbacks,
                "detail": "Windows with <2 clean ECG R-peaks or Respiration peaks during motion artifacts.",
            }
        )
        fixes.append(
            f"Applied causal forward-fill hold for peak-dropout windows "
            f"(HR={total_hr_fallbacks}, HRV={total_hrv_fallbacks}, Resp={total_resp_fallbacks})."
        )

    # Check zero-variance features across compacted windows
    zero_var_cols = [c for c in feature_cols if combined[c].nunique(dropna=False) <= 1]
    if zero_var_cols:
        issues.append(
            {
                "type": "zero_variance_columns",
                "count": len(zero_var_cols),
                "columns": zero_var_cols,
            }
        )
        combined = combined.drop(columns=zero_var_cols)
        feature_cols = [c for c in feature_cols if c not in zero_var_cols]
        fixes.append(f"Dropped {len(zero_var_cols)} zero-variance feature(s): {zero_var_cols}.")

    fixes.append(
        f"Extracted causal 10s sliding-window (2,560 samples, 1s step) peripheral vitals + 2-ch frontal EEG "
        f"(1-40 Hz sosfilt + Welch nperseg={EEG_WELCH_NPERSEG}) from {total_raw_rows:,} rows @ 256 Hz -> "
        f"{len(combined):,} 1 Hz windows with {len(feature_cols)} features ({', '.join(feature_cols)})."
    )

    # Write extracted 1 Hz vitals + EEG CSV and audit report
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = CLEAN_DIR / f"{slug}_vitals_1hz_clean.csv"
    combined.to_csv(clean_path, index=False, encoding="utf-8")

    post_arr = combined[feature_cols].to_numpy(dtype=np.float64)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": dataset_id,
        "slug": slug,
        "dataset_layout": "multi_crew_timeseries",
        "is_simulated": is_simulated,
        "warning": None,
        "raw_file_count": len(csv_entries),
        "crew_ids": dataset_entry.get("crew_ids", []),
        "scenarios": dataset_entry.get("scenarios", []),
        "clean_file": clean_path.relative_to(ROOT).as_posix(),
        "raw_shape": [total_raw_rows, max(total_raw_cols_seen) if total_raw_cols_seen else 0],
        "clean_shape": [int(combined.shape[0]), int(combined.shape[1])],
        "compaction": {
            "mode": "causal_10s_sliding_window_vitals_and_frontal_eeg",
            "source_hz": int(PHYSIO_FS),
            "target_hz": 1,
            "window_samples": WINDOW_SAMPLES,
            "step_samples": STEP_SAMPLES,
            "ecg_bandpass_hz": list(ECG_BANDPASS_HZ),
            "ecg_min_peak_dist_samples": ECG_MIN_PEAK_DIST,
            "resp_bandpass_hz": list(RESP_BANDPASS_HZ),
            "resp_min_peak_dist_samples": RESP_MIN_PEAK_DIST,
            "eeg_channels": ["EEG_FP1", "EEG_FP2"],
            "eeg_bandpass_hz": list(EEG_BANDPASS_HZ),
            "eeg_welch_nperseg": EEG_WELCH_NPERSEG,
            "vitals_extracted": feature_cols,
            "event_rule": "active = 1 if round(Event) in {1, 2, 5} else 0; window_event = 1 if trailing 1s (256 samples) mean >= 0.5 else 0",
            "compression_ratio": round(total_raw_rows / max(1, len(combined)), 2),
        },
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
        "non_feature_columns": [c for c in combined.columns if c not in feature_cols],
        "transposed": False,
        "post_clean_nan_count": int(np.isnan(post_arr).sum()),
        "post_clean_inf_count": int(np.isinf(post_arr).sum()),
        "raw_event_code_totals": raw_event_code_totals,
        "issues_detected": issues,
        "fixes_applied": fixes,
        "per_file_audit": file_audits,
    }

    ds_proc_dir = ROOT / dataset_entry["processed_dir"]
    ds_proc_dir.mkdir(parents=True, exist_ok=True)
    ds_audit_path = ds_proc_dir / "audit_report.json"
    ds_audit_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["audit_report_file"] = ds_audit_path.relative_to(ROOT).as_posix()
    return report


def audit_and_clean_dataset(dataset_entry: dict) -> dict:
    """Audit and clean a single-matrix dataset without modifying content/."""
    if dataset_entry.get("dataset_layout") == "multi_crew_timeseries":
        return audit_and_compact_multi_crew_dataset(dataset_entry)

    dataset_id = dataset_entry["dataset_id"]
    is_simulated = bool(dataset_entry.get("is_simulated", dataset_id.upper().startswith("SIMULATED_")))
    if not dataset_entry["primary_matrices"]:
        raise ValueError(f"No primary CSV matrix found for dataset {dataset_id}")

    raw_rel = dataset_entry["primary_matrices"][0]["path"]
    raw_path = ROOT / raw_rel

    issues: list[dict] = []
    fixes: list[str] = []

    # 1. Check UTF-8 BOM
    has_bom = detect_utf8_bom(raw_path)
    if has_bom:
        issues.append(
            {
                "type": "utf8_bom",
                "detail": "File starts with UTF-8 BOM (\\ufeff), which corrupts column 0 header under default utf-8 reading.",
            }
        )
        fixes.append("Loaded CSV using encoding='utf-8-sig' to strip UTF-8 BOM.")

    # Inspect raw CSV header before pandas auto-renaming
    with raw_path.open("r", encoding="utf-8-sig", newline="") as fh:
        raw_header = next(csv.reader(fh))

    blank_header_indices = [
        {
            "index": idx,
            "prev_col": raw_header[idx - 1] if idx > 0 else None,
            "next_col": raw_header[idx + 1] if idx + 1 < len(raw_header) else None,
        }
        for idx, col in enumerate(raw_header)
        if col.strip() == ""
    ]
    if blank_header_indices:
        issues.append(
            {
                "type": "blank_headers",
                "count": len(blank_header_indices),
                "locations": blank_header_indices,
            }
        )

    df = pd.read_csv(raw_path, encoding="utf-8-sig")
    raw_shape = [int(df.shape[0]), int(df.shape[1])]

    # 2. Verify orientation (samples as rows vs transposed)
    meta_samples = load_metadata_sample_names(dataset_entry)
    first_col = df.columns[0]
    row_matches = len(set(df[first_col].astype(str).str.strip()) & meta_samples) if meta_samples else 0
    col_matches = len(set(str(c).strip() for c in df.columns[1:]) & meta_samples) if meta_samples else 0

    transposed = False
    if meta_samples and col_matches > row_matches:
        transposed = True
        issues.append(
            {
                "type": "transposed_matrix",
                "detail": f"Detected {col_matches} sample IDs in columns vs {row_matches} in rows.",
            }
        )
        df = df.set_index(first_col).T.reset_index().rename(columns={"index": "Sample Name"})
        fixes.append("Transposed matrix so samples are rows and features are columns.")
    elif meta_samples and first_col != "Sample Name":
        df = df.rename(columns={first_col: "Sample Name"})
        fixes.append(f"Standardized ID column '{first_col}' -> 'Sample Name'.")

    # 3. Detect paired NPQ + percent_normalized_value layout (e.g., OSD-656 NULISAseq)
    odd_cols = list(df.columns[1::2])
    even_cols = list(df.columns[2::2])
    is_paired_npq_pct = (
        len(odd_cols) > 0
        and len(odd_cols) == len(even_cols)
        and sum(c.endswith("_concentration_npq") for c in odd_cols) >= max(1, int(0.9 * len(odd_cols)))
        and sum(c.endswith("_percent_normalized_value") for c in even_cols) >= max(1, int(0.9 * len(even_cols)))
    )

    if is_paired_npq_pct:
        pct_df = df[even_cols].apply(pd.to_numeric, errors="coerce")
        pct_nan_count = int(pct_df.isna().sum().sum())
        pct_inf_count = int(np.isinf(pct_df.to_numpy(dtype=np.float64)).sum())
        issues.append(
            {
                "type": "leakage_and_corrupt_percent_normalized_columns",
                "count": len(even_cols),
                "nan_count": pct_nan_count,
                "inf_count": pct_inf_count,
                "detail": (
                    "Even-indexed *_percent_normalized_value columns are normalized by each subject's "
                    "pre-flight mean (causing pre-flight label leakage) and contain NaN/Inf values."
                ),
            }
        )

        mislabeled_npq = []
        rename_map: dict[str, str] = {}
        for pos, col_name in enumerate(odd_cols):
            if not col_name.endswith("_concentration_npq"):
                abs_idx = 1 + 2 * pos
                if col_name.endswith("_percent_normalized_value"):
                    fixed_name = col_name[: -len("_percent_normalized_value")] + "_concentration_npq"
                else:
                    fixed_name = f"{col_name}_concentration_npq"
                mislabeled_npq.append(
                    {
                        "col_index": abs_idx,
                        "raw_name": col_name,
                        "fixed_name": fixed_name,
                    }
                )
                rename_map[col_name] = fixed_name

        if mislabeled_npq:
            issues.append(
                {
                    "type": "mislabeled_npq_columns",
                    "count": len(mislabeled_npq),
                    "columns": mislabeled_npq,
                }
            )
            fixes.append(
                "Fixed mislabeled NPQ column(s): "
                + ", ".join(f"col {m['col_index']} '{m['raw_name']}' -> '{m['fixed_name']}'" for m in mislabeled_npq)
            )

        df = df[["Sample Name"] + odd_cols].copy()
        if rename_map:
            df = df.rename(columns=rename_map)
        fixes.append(
            f"Selected Sample Name + {len(odd_cols)} odd-indexed NPQ columns; "
            f"dropped {len(even_cols)} percent-normalized/blank columns "
            f"(avoided {pct_nan_count} NaNs and {pct_inf_count} Infs)."
        )

    # Identify non-feature metadata/label columns vs numeric feature columns
    non_feature_cols = [c for c in df.columns if c in RESERVED_NON_FEATURE_COLS]
    feature_cols = [c for c in df.columns if c not in RESERVED_NON_FEATURE_COLS]

    # 4. Sanitize feature names for Rust/C identifier compatibility
    sanitized_renames: dict[str, str] = {}
    seen_names: set[str] = set(non_feature_cols)
    for col in feature_cols:
        clean_name = sanitize_identifier(col)
        if clean_name in seen_names:
            suffix_idx = 2
            while f"{clean_name}_{suffix_idx}" in seen_names:
                suffix_idx += 1
            clean_name = f"{clean_name}_{suffix_idx}"
        seen_names.add(clean_name)
        if clean_name != col:
            sanitized_renames[col] = clean_name

    if sanitized_renames:
        issues.append(
            {
                "type": "illegal_identifier_characters",
                "count": len(sanitized_renames),
                "renames": sanitized_renames,
            }
        )
        df = df.rename(columns=sanitized_renames)
        fixes.append(
            "Sanitized feature names to valid Rust/C identifiers: "
            + ", ".join(f"'{k}' -> '{v}'" for k, v in sanitized_renames.items())
        )

    # 5. Cast features to float64 and audit NaN / Inf
    feature_cols = [c for c in df.columns if c not in RESERVED_NON_FEATURE_COLS]
    non_float_before = {c: str(df[c].dtype) for c in feature_cols if df[c].dtype != np.float64}
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(np.float64)
    if non_float_before:
        issues.append(
            {
                "type": "non_float64_feature_dtypes",
                "columns": non_float_before,
            }
        )
        fixes.append(f"Cast all {len(feature_cols)} feature columns to float64.")

    arr = df[feature_cols].to_numpy(dtype=np.float64)
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    if nan_count > 0 or inf_count > 0:
        issues.append(
            {
                "type": "missing_or_infinite_values",
                "nan_count": nan_count,
                "inf_count": inf_count,
            }
        )
        df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
        medians = df[feature_cols].median()
        df[feature_cols] = df[feature_cols].fillna(medians)
        fixes.append(f"Replaced {inf_count} Inf and imputed {nan_count} NaN values with column medians.")

    # 6. Drop zero-variance columns
    zero_var_cols = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]
    if zero_var_cols:
        issues.append(
            {
                "type": "zero_variance_columns",
                "count": len(zero_var_cols),
                "columns": zero_var_cols,
            }
        )
        df = df.drop(columns=zero_var_cols)
        fixes.append(f"Dropped {len(zero_var_cols)} zero-variance column(s): {zero_var_cols}.")

    # Clean whitespace on string ID / group columns
    for col in ("Sample Name", "sample_id", "crew_id"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Save cleaned CSV and dataset-isolated audit report
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    clean_filename = f"{dataset_id}_clean.csv" if is_simulated else f"{dataset_entry['slug']}_clean.csv"
    clean_path = CLEAN_DIR / clean_filename
    df.to_csv(clean_path, index=False, encoding="utf-8")

    final_features = [c for c in df.columns if c not in RESERVED_NON_FEATURE_COLS]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": dataset_id,
        "slug": dataset_entry["slug"],
        "dataset_layout": dataset_entry.get("dataset_layout", "single_matrix"),
        "is_simulated": is_simulated,
        "warning": (
            "WARNING: TRAINED ON SIMULATED TEST DATA — NOT FOR FLIGHT/CLINICAL USE"
            if is_simulated
            else None
        ),
        "raw_file": raw_rel,
        "clean_file": clean_path.relative_to(ROOT).as_posix(),
        "raw_shape": raw_shape,
        "clean_shape": [int(df.shape[0]), int(df.shape[1])],
        "feature_count": len(final_features),
        "feature_names": final_features,
        "non_feature_columns": [c for c in df.columns if c in RESERVED_NON_FEATURE_COLS],
        "transposed": transposed,
        "post_clean_nan_count": int(df[final_features].isna().sum().sum()),
        "post_clean_inf_count": int(np.isinf(df[final_features].to_numpy(dtype=np.float64)).sum()),
        "issues_detected": issues,
        "fixes_applied": fixes,
    }

    ds_proc_dir = ROOT / dataset_entry["processed_dir"]
    ds_proc_dir.mkdir(parents=True, exist_ok=True)
    ds_audit_path = ds_proc_dir / "audit_report.json"
    ds_audit_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["audit_report_file"] = ds_audit_path.relative_to(ROOT).as_posix()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and clean raw datasets without modifying content/.")
    parser.add_argument(
        "--dataset",
        default="OSD-656-v2",
        help="Dataset ID or slug to audit (e.g., OSD-656-v2, SIMULATED_astronaut_vitals, or 'all').",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("Stage 02: Data Auditing, Validation & Cleaning")
    print("=" * 72)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}. Run pipeline/01_discover.py first.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    selected = [
        ds
        for ds in manifest["datasets"]
        if args.dataset.lower() == "all" or matches_dataset(ds, args.dataset)
    ]
    if not selected:
        raise ValueError(f"No matching dataset found for --dataset '{args.dataset}'")

    for ds in selected:
        report = audit_and_clean_dataset(ds)
        sim_banner = " [SIMULATED TEST DATA]" if report["is_simulated"] else ""
        print(f"\nDataset: {report['dataset_id']}{sim_banner}")
        if report.get("dataset_layout") == "multi_crew_timeseries":
            comp = report["compaction"]
            print(
                f"  Raw files   : {report['raw_file_count']} CSVs across {len(report['crew_ids'])} crews "
                f"{report['crew_ids']}"
            )
            print(f"  Raw total   : {report['raw_shape'][0]:,} rows x {report['raw_shape'][1]} cols @ {comp['source_hz']} Hz")
            print(
                f"  Vitals DSP  : {report['clean_shape'][0]:,} windows @ {comp['target_hz']} Hz "
                f"(10s causal window / 1s step -> {report['feature_count']} features, {comp['compression_ratio']}x compaction)"
            )
        else:
            print(f"  Raw shape   : {report['raw_shape'][0]:,} rows x {report['raw_shape'][1]} cols")
            print(
                f"  Clean shape : {report['clean_shape'][0]:,} rows x {report['clean_shape'][1]} cols "
                f"({report['feature_count']} numeric features)"
            )
        print(f"  Transposed  : {report['transposed']}")
        print(f"  Post-clean  : {report['post_clean_nan_count']} NaNs, {report['post_clean_inf_count']} Infs")
        print(f"  Issues found ({len(report['issues_detected'])}):")
        if not report["issues_detected"]:
            print("    - None (schema already clean)")
        for issue in report["issues_detected"]:
            print(f"    - [{issue['type']}]")
        print(f"  Fixes applied ({len(report['fixes_applied'])}):")
        if not report["fixes_applied"]:
            print("    * None required")
        for fix in report["fixes_applied"]:
            print(f"    * {fix}")
        print(f"  Clean CSV   -> {report['clean_file']}")
        print(f"  Audit JSON  -> {report['audit_report_file']}")


if __name__ == "__main__":
    main()
