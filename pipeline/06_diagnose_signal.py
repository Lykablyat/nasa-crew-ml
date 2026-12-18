"""Stage 06 (Read-Only Diagnostic): Peripheral vitals vs. 2-ch frontal EEG separability audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATASET_SLUG = "flight_crew_physiological_data_for_crew_state_monitoring"
PROC_DIR = ROOT / "processed" / DATASET_SLUG
READY_PATH = PROC_DIR / "dataset_ready.csv"
META_PATH = PROC_DIR / "dataset_meta.json"

PERIPHERAL_REL_COLS = [
    "hr_bpm_z",
    "hr_bpm_delta",
    "hrv_rmssd_z",
    "hrv_rmssd_delta",
    "resp_rate_bpm_z",
    "resp_rate_bpm_delta",
    "resp_amp_z",
    "gsr_slope_z",
    "gsr_slope_delta",
    "gsr_std_z",
]

EEG_12_COLS = [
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

BREAKDOWN_SLICES = ["ALL", "SS", "CA", "DA", "LOFT"]
SCENARIO_SLICES = ["ALL", "SS", "DA", "LOFT"]
RANDOM_STATE = 42


def build_models() -> list[tuple[str, callable]]:
    """Return constructors for the single Decision Tree and compact 15-tree Random Forest."""
    return [
        (
            "DT(d4)",
            lambda: DecisionTreeClassifier(
                max_depth=4,
                min_samples_leaf=20,
                class_weight="balanced",
                ccp_alpha=0.001,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "RF(15,d4)",
            lambda: RandomForestClassifier(
                n_estimators=15,
                max_depth=4,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]


def evaluate_logo_slice(
    df_slice: pd.DataFrame,
    features: list[str],
    model_factory: callable,
) -> dict:
    """Run strict Leave-One-Group-Out CV grouped by crew_id and compute OOF metrics."""
    X = df_slice[features].astype(np.float64)
    y = df_slice["y"].to_numpy(dtype=int)
    groups = df_slice["crew_id"].astype(str).to_numpy()

    n = int(len(y))
    pos_rate = float(np.mean(y) * 100.0) if n > 0 else 0.0

    logo = LeaveOneGroupOut()
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    y_prob_all: list[float] = []

    for train_idx, test_idx in logo.split(X, y, groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        clf = model_factory()
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        # Safely extract P(y == 1) even if a training fold contains only one class
        classes = list(clf.classes_)
        if 1 in classes:
            probs = clf.predict_proba(X_test)[:, classes.index(1)]
        else:
            probs = np.zeros(len(X_test), dtype=np.float64)

        y_true_all.extend(int(v) for v in y_test)
        y_pred_all.extend(int(v) for v in y_pred)
        y_prob_all.extend(float(p) for p in probs)

    y_true_arr = np.asarray(y_true_all, dtype=int)
    y_pred_arr = np.asarray(y_pred_all, dtype=int)
    y_prob_arr = np.asarray(y_prob_all, dtype=np.float64)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    roc_auc = (
        float(roc_auc_score(y_true_arr, y_prob_arr))
        if len(np.unique(y_true_arr)) == 2
        else None
    )
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None

    return {
        "n": n,
        "pos_pct": pos_rate,
        "roc_auc": roc_auc,
        "acc": float(accuracy_score(y_true_arr, y_pred_arr)),
        "prec": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "rec": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "fpr": fpr,
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def fmt_opt(val: float | None) -> str:
    return f"{val:7.4f}" if val is not None else "    N/A"


def main() -> None:
    if not READY_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            f"Missing {READY_PATH} or {META_PATH}. Run stages 02-03 first."
        )

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(READY_PATH, encoding="utf-8", dtype={"crew_id": str, "scenario": str})

    available = set(meta["feature_names"])
    set_b = [c for c in PERIPHERAL_REL_COLS if c in available]
    set_c = [c for c in EEG_12_COLS if c in available]
    if len(set_b) != len(PERIPHERAL_REL_COLS) or len(set_c) != len(EEG_12_COLS):
        raise KeyError(
            f"Expected {len(PERIPHERAL_REL_COLS)} peripheral rel and {len(EEG_12_COLS)} EEG features; "
            f"found {len(set_b)} and {len(set_c)}. Re-run stages 02 and 03."
        )
    set_d = [*set_b, *set_c]

    feature_sets = [
        ("B:Rel-10", set_b),
        ("C:EEG-12", set_c),
        ("D:Physio+EEG", set_d),
    ]
    models = build_models()

    print("=" * 114)
    print("Stage 06 (Read-Only Diagnostic): Path A — Peripheral Vitals vs. 2-Channel Frontal EEG (FP1/FP2)")
    print("=" * 114)
    print(f"Source            : {READY_PATH.relative_to(ROOT).as_posix()} ({len(df):,} rows)")
    print(f"Crews (LOGO)      : {sorted(df['crew_id'].unique(), key=lambda x: int(x) if x.isdigit() else 999)}")
    print(f"Set B (Rel-10)    : {len(set_b)} features -> {set_b}")
    print(f"Set C (EEG-12)    : {len(set_c)} features -> {set_c}")
    print(f"Set D (Physio+EEG): {len(set_d)} features (Set B + Set C)")

    print("\n--- Scenario Class Balance Breakdown ---")
    for sc in BREAKDOWN_SLICES:
        sub = df if sc == "ALL" else df.loc[df["scenario"] == sc]
        n_pos = int(sub["y"].sum())
        n_neg = int(len(sub) - n_pos)
        print(
            f"  {sc:<5s} | n={len(sub):6,d} | Baseline(0)={n_neg:6,d} | "
            f"Active(1)={n_pos:5,d} ({(n_pos / len(sub) * 100.0):6.2f}%)"
        )

    print("\n--- 5-Fold Leave-One-Group-Out (LOGO) CV Diagnostic Comparison ---")
    header = (
        f"{'Scenario':<8} {'FeatSet':<14} {'Model':<10} {'N':>7} {'Pos%':>7} "
        f"{'ROC-AUC':>8} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'FPR':>8} {'F1':>8}"
    )
    print(header)
    print("-" * len(header))

    for sc in SCENARIO_SLICES:
        sub = df if sc == "ALL" else df.loc[df["scenario"] == sc]
        for feat_label, feat_cols in feature_sets:
            for model_label, factory in models:
                res = evaluate_logo_slice(sub, feat_cols, factory)
                print(
                    f"{sc:<8} {feat_label:<14} {model_label:<10} "
                    f"{res['n']:>7,d} {res['pos_pct']:>6.2f}% "
                    f"{fmt_opt(res['roc_auc']):>8} {res['acc']:>8.4f} {res['prec']:>8.4f} "
                    f"{res['rec']:>8.4f} {fmt_opt(res['fpr']):>8} {res['f1']:>8.4f}"
                )
        if sc != SCENARIO_SLICES[-1]:
            print("-" * len(header))

    print("=" * 114)


if __name__ == "__main__":
    main()
