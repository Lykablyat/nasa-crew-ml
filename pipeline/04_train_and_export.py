"""Stage 4: Train lightweight Decision Tree via LOGO CV and export zero-dependency Rust/C code via m2cgen."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import m2cgen as m2c
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "processed"
OUTPUTS_DIR = ROOT / "outputs"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"

RANDOM_STATE = 42
SIMULATED_WARNING = "// WARNING: TRAINED ON SIMULATED TEST DATA — NOT FOR FLIGHT/CLINICAL USE"

# High-dimensional omics search space (e.g., OSD-656-v2)
OMICS_CANDIDATE_K = [5, 8, 10]
OMICS_CANDIDATE_MAX_DEPTH = [2, 3]
OMICS_CANDIDATE_MIN_SAMPLES_LEAF = [2, 3]

# Multi-crew 1 Hz physiological vitals search space
PHYSIO_CANDIDATE_MAX_DEPTH = [4, 5]
PHYSIO_CANDIDATE_CCP_ALPHA = [0.002, 0.001]

FLOAT_LITERAL_RE = re.compile(r"-?\d+\.\d+(?:[eE][+-]?\d+)?")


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


def build_pipeline(
    use_feature_selection: bool,
    k: int | None,
    max_depth: int,
    min_samples_leaf: int,
    class_weight: str | None = None,
    ccp_alpha: float = 0.0,
) -> Pipeline:
    """Build a leakage-free scikit-learn Pipeline."""
    steps: list[tuple[str, object]] = [("var", VarianceThreshold(threshold=0.0))]
    if use_feature_selection and k is not None:
        steps.append(("select", SelectKBest(score_func=f_classif, k=k)))
    steps.append(
        (
            "clf",
            DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                class_weight=class_weight,
                ccp_alpha=ccp_alpha,
                random_state=RANDOM_STATE,
            ),
        )
    )
    return Pipeline(steps=steps)


def get_pipeline_selected_features(pipe: Pipeline, feature_names: list[str]) -> list[str]:
    """Trace feature names surviving VarianceThreshold (and optional SelectKBest)."""
    var_mask = pipe.named_steps["var"].get_support()
    after_var = [name for name, keep in zip(feature_names, var_mask) if keep]
    if "select" in pipe.named_steps:
        sel_mask = pipe.named_steps["select"].get_support()
        return [name for name, keep in zip(after_var, sel_mask) if keep]
    return after_var


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    labels: list[int],
) -> dict:
    """Compute binary or multi-class metrics cleanly."""
    is_binary = len(labels) == 2
    avg = "binary" if is_binary else "weighted"
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if not is_binary:
        metrics["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return metrics


def evaluate_config_logo(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    feature_names: list[str],
    labels: list[int],
    use_feature_selection: bool,
    k: int | None,
    max_depth: int,
    min_samples_leaf: int,
    class_weight: str | None = None,
    ccp_alpha: float = 0.0,
) -> dict:
    """Evaluate one configuration using strict Leave-One-Group-Out CV."""
    logo = LeaveOneGroupOut()
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    fold_results: list[dict] = []

    for train_idx, test_idx in logo.split(X, y, groups):
        test_group = str(groups[test_idx[0]])
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipe = build_pipeline(
            use_feature_selection=use_feature_selection,
            k=k,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            ccp_alpha=ccp_alpha,
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        selected_in_fold = get_pipeline_selected_features(pipe, feature_names)
        clf = pipe.named_steps["clf"]
        used_indices = sorted({int(i) for i in clf.tree_.feature if i >= 0})
        used_in_fold = [selected_in_fold[i] for i in used_indices]

        fold_metrics = compute_classification_metrics(y_test, y_pred, labels)
        fold_entry = {
            "held_out_group": test_group,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            **fold_metrics,
            "selected_features_k": selected_in_fold,
            "tree_split_features": used_in_fold,
        }
        # Include raw sample predictions only for small test folds (keeps JSON concise for large datasets)
        if len(y_test) <= 20:
            fold_entry["y_true"] = [int(v) for v in y_test]
            fold_entry["y_pred"] = [int(v) for v in y_pred]
        fold_results.append(fold_entry)

        y_true_all.extend(int(v) for v in y_test)
        y_pred_all.extend(int(v) for v in y_pred)

    fold_results.sort(key=lambda f: natural_sort_key(f["held_out_group"]))
    for fold_idx, entry in enumerate(fold_results, start=1):
        entry["fold"] = fold_idx

    agg = compute_classification_metrics(y_true_all, y_pred_all, labels)
    agg["mean_fold_accuracy"] = float(np.mean([f["accuracy"] for f in fold_results]))
    agg["mean_fold_f1"] = float(np.mean([f["f1"] for f in fold_results]))

    return {
        "config": {
            "use_feature_selection": use_feature_selection,
            "k": k,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "class_weight": class_weight,
            "ccp_alpha": ccp_alpha,
            "random_state": RANDOM_STATE,
        },
        "aggregate": agg,
        "folds": fold_results,
    }


def make_nostd_rust(raw_rust: str, n_classes: int) -> str:
    """Convert m2cgen Rust output into public, zero-allocation, #![no_std]-compatible Rust.

    Replaces `fn score(input: Vec<f64>) -> Vec<f64>` and `vec![...]` heap allocations
    with `pub fn score(input: &[f64]) -> [f64; N]` stack arrays so the generated module
    compiles cleanly in `#![no_std]` STM32 firmware and Aegis-Bio without external deps.
    """
    raw_floats = FLOAT_LITERAL_RE.findall(raw_rust)
    uses_input = "input[" in raw_rust
    allow_attr = (
        "#[allow(clippy::collapsible_else_if)]"
        if uses_input
        else "#[allow(clippy::collapsible_else_if, unused_variables)]"
    )
    out_lines: list[str] = []

    vec_sig_re = re.compile(r"^fn\s+score\s*\(\s*input\s*:\s*Vec<f64>\s*\)\s*->\s*Vec<f64>\s*\{$")
    scalar_sig_re = re.compile(r"^fn\s+score\s*\(\s*input\s*:\s*Vec<f64>\s*\)\s*->\s*f64\s*\{$")
    var_decl_re = re.compile(r"^\s*let\s+var0\s*:\s*(?:Vec<f64>|f64)\s*;\s*$")
    vec_assign_re = re.compile(r"^(\s*)var0\s*=\s*vec!\[([^\]]+)\]\s*;\s*$")
    scalar_assign_re = re.compile(r"^(\s*)var0\s*=\s*([^;]+)\s*;\s*$")
    var_return_re = re.compile(r"^\s*var0\s*$")

    for line in raw_rust.splitlines():
        if vec_sig_re.match(line):
            out_lines.append(allow_attr)
            out_lines.append(f"pub fn score(input: &[f64]) -> [f64; {n_classes}] {{")
            continue
        if scalar_sig_re.match(line):
            out_lines.append(allow_attr)
            out_lines.append("pub fn score(input: &[f64]) -> f64 {")
            continue
        if var_decl_re.match(line) or var_return_re.match(line):
            continue
        m_vec = vec_assign_re.match(line)
        if m_vec:
            indent, values = m_vec.group(1), m_vec.group(2)
            out_lines.append(f"{indent}[{values}]")
            continue
        m_scalar = scalar_assign_re.match(line)
        if m_scalar:
            indent, val = m_scalar.group(1), m_scalar.group(2)
            out_lines.append(f"{indent}{val}")
            continue
        out_lines.append(line)

    transformed = "\n".join(out_lines) + "\n"

    if "Vec<" in transformed or "vec!" in transformed:
        raise RuntimeError("Rust post-processor failed to eliminate heap Vec/vec! dependencies.")
    if FLOAT_LITERAL_RE.findall(transformed) != raw_floats:
        raise RuntimeError("Rust post-processor altered numeric constants during transformation.")
    return transformed


def make_freestanding_c(raw_c: str, n_classes: int) -> str:
    """Convert m2cgen C output into 100% headerless, freestanding ISO C (C89/C99/C11/STM32).

    Eliminates `#include <string.h>`, `memcpy`, `sizeof`, stack temp buffer `var0`, and
    C99 compound literals `(double[]){...}`, replacing each leaf with direct `output[i] = ...;`
    assignments so the file compiles cleanly with zero system headers or libc dependencies.
    """
    raw_floats = FLOAT_LITERAL_RE.findall(raw_c)
    uses_input = "input[" in raw_c
    out_lines: list[str] = []

    include_re = re.compile(r"^\s*#include\s+<[^>]+>\s*$")
    vec_sig_re = re.compile(r"^void\s+score\s*\(\s*double\s*\*\s*input\s*,\s*double\s*\*\s*output\s*\)\s*\{$")
    scalar_sig_re = re.compile(r"^double\s+score\s*\(\s*double\s*\*\s*input\s*\)\s*\{$")
    var_decl_re = re.compile(r"^\s*double\s+var0\[\d+\]\s*;\s*$")
    leaf_memcpy_re = re.compile(
        r"^(\s*)memcpy\s*\(\s*var0\s*,\s*\(double\[\]\)\s*\{([^}]+)\}\s*,\s*\d+\s*\*\s*sizeof\(double\)\s*\)\s*;\s*$"
    )
    out_memcpy_re = re.compile(
        r"^\s*memcpy\s*\(\s*output\s*,\s*var0\s*,\s*\d+\s*\*\s*sizeof\(double\)\s*\)\s*;\s*$"
    )

    for line in raw_c.splitlines():
        if include_re.match(line) or var_decl_re.match(line) or out_memcpy_re.match(line):
            continue
        if vec_sig_re.match(line):
            out_lines.append("void score(const double * input, double * output) {")
            if not uses_input:
                out_lines.append("    (void)input;")
            continue
        if scalar_sig_re.match(line):
            out_lines.append("double score(const double * input) {")
            if not uses_input:
                out_lines.append("    (void)input;")
            continue
        m_leaf = leaf_memcpy_re.match(line)
        if m_leaf:
            indent = m_leaf.group(1)
            vals = [v.strip() for v in m_leaf.group(2).split(",")]
            if len(vals) != n_classes:
                raise RuntimeError(
                    f"C post-processor leaf length mismatch: expected {n_classes}, got {len(vals)}."
                )
            for idx, val in enumerate(vals):
                out_lines.append(f"{indent}output[{idx}] = {val};")
            continue
        out_lines.append(line)

    transformed = "\n".join(out_lines) + "\n"

    for forbidden in ("#include", "memcpy", "sizeof", "(double[])"):
        if forbidden in transformed:
            raise RuntimeError(f"C post-processor failed to eliminate '{forbidden}' dependency.")
    if FLOAT_LITERAL_RE.findall(transformed) != raw_floats:
        raise RuntimeError("C post-processor altered numeric constants during transformation.")
    return transformed


def sync_outputs_rust_crate(outputs_dir: Path) -> Path:
    """Auto-generate outputs/lib.rs wiring all exported .rs models into a #![no_std] Rust crate."""
    model_files = sorted(outputs_dir.glob("*/*.rs"), key=lambda p: p.as_posix().lower())
    lines = [
        "#![no_std]",
        "",
        "// Auto-generated by Aegis-Bio nasaml pipeline (Stage 04).",
        "// Links all exported decision tree models into a zero-dependency #![no_std] crate",
        "// so `cargo check` and `rust-analyzer` validate every model cleanly.",
        "",
    ]
    for rs_path in model_files:
        rel_posix = rs_path.relative_to(outputs_dir).as_posix()
        mod_name = re.sub(r"[^a-z0-9]+", "_", rs_path.parent.name.lower()).strip("_")
        if not mod_name or mod_name[0].isdigit():
            mod_name = f"model_{mod_name}"
        if "simulated" in rel_posix.lower():
            lines.append(SIMULATED_WARNING)
        lines.append(f'#[path = "{rel_posix}"]')
        lines.append(f"pub mod {mod_name};")
        lines.append("")

    lib_path = outputs_dir / "lib.rs"
    lib_path.write_text("\n".join(lines), encoding="utf-8")
    return lib_path


def format_model_params(config: dict) -> str:
    """Format DecisionTreeClassifier hyperparameters for headers and logs."""
    parts = [
        f"max_depth={config['max_depth']}",
        f"min_samples_leaf={config['min_samples_leaf']}",
    ]
    if config.get("class_weight") is not None:
        parts.append(f"class_weight='{config['class_weight']}'")
    if config.get("ccp_alpha", 0.0) > 0.0:
        parts.append(f"ccp_alpha={config['ccp_alpha']}")
    parts.append(f"random_state={config['random_state']}")
    return ", ".join(parts)


def format_rust_header(
    dataset_id: str,
    is_simulated: bool,
    feature_names: list[str],
    class_names: dict[str, str],
    config: dict,
) -> str:
    """Create a zero-dependency #![no_std] Rust header documenting input indices and class outputs."""
    lines: list[str] = []
    if is_simulated:
        lines.append(SIMULATED_WARNING)
        lines.append("// WARNING: SIMULATED DATA — GENERATED FOR PIPELINE VERIFICATION ONLY")
    lines.extend(
        [
            f"// Auto-generated by Aegis-Bio nasaml pipeline (dataset: {dataset_id})",
            f"// Model: DecisionTreeClassifier ({format_model_params(config)})",
            "// Zero-dependency, #![no_std]-compatible, stack-allocated Rust inference",
            "//",
            f"// Input slice &[f64] length: {len(feature_names)}",
        ]
    )
    for idx, feat in enumerate(feature_names):
        lines.append(f"//   input[{idx}] = {feat}")
    class_desc = ", ".join(f"output[{cid}] = {name}" for cid, name in class_names.items())
    lines.extend(
        [
            "//",
            f"// Output array [f64; {len(class_names)}] -> [{class_desc}]",
            "",
        ]
    )
    return "\n".join(lines)


def format_c_header(
    dataset_id: str,
    is_simulated: bool,
    feature_names: list[str],
    class_names: dict[str, str],
    config: dict,
) -> str:
    """Create a headerless freestanding C comment block documenting input indices and class outputs."""
    lines: list[str] = []
    if is_simulated:
        lines.append(SIMULATED_WARNING)
        lines.append("// WARNING: SIMULATED DATA — GENERATED FOR PIPELINE VERIFICATION ONLY")
    lines.extend(
        [
            "/*",
            f" * Auto-generated by Aegis-Bio nasaml pipeline (dataset: {dataset_id})",
            f" * Model: DecisionTreeClassifier ({format_model_params(config)})",
            " * Zero-dependency, headerless freestanding ISO C (STM32 / embedded ready)",
            " *",
            f" * Input double array length: {len(feature_names)}",
        ]
    )
    for idx, feat in enumerate(feature_names):
        lines.append(f" *   input[{idx}] = {feat}")
    class_desc = ", ".join(f"output[{cid}] = {name}" for cid, name in class_names.items())
    lines.extend(
        [
            " *",
            f" * Output double array length: {len(class_names)} -> {class_desc}",
            " */",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Decision Tree with LOGO CV and export Rust/C code.")
    parser.add_argument(
        "--dataset",
        default="OSD-656-v2",
        help="Dataset ID or slug to train (e.g., OSD-656-v2, SIMULATED_astronaut_vitals, or flight crew physio).",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("Stage 04: LOGO CV Training & Rust/C Transpilation")
    print("=" * 72)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError("Missing processed/manifest.json. Run stages 01-03 first.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ds_manifest = next(
        (d for d in manifest["datasets"] if matches_dataset(d, args.dataset)),
        None,
    )
    if ds_manifest is None:
        raise ValueError(f"Dataset '{args.dataset}' not found in processed/manifest.json.")

    ds_proc_dir = ROOT / ds_manifest["processed_dir"]
    ready_path = ds_proc_dir / "dataset_ready.csv"
    meta_path = ds_proc_dir / "dataset_meta.json"
    if not ready_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing prepared dataset in {ds_proc_dir.relative_to(ROOT).as_posix()}. "
            f"Run stage 03 with --dataset {ds_manifest['slug']}."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    group_col: str = meta["group_column"]
    df = pd.read_csv(ready_path, encoding="utf-8", dtype={group_col: str})

    dataset_id: str = meta["dataset_id"]
    is_simulated: bool = bool(meta.get("is_simulated", False))
    schema_type: str = meta.get("schema_type", "isatab_omics")
    feature_names: list[str] = meta["feature_names"]
    target_col: str = meta["target_column"]
    class_names: dict[str, str] = meta["class_names"]
    labels = sorted(int(k) for k in class_names.keys())
    ordered_class_labels = [f"{class_names[str(c)]} ({c})" for c in labels]

    X = df[feature_names].astype(np.float64)
    y = df[target_col].to_numpy(dtype=int)
    groups = df[group_col].astype(str).str.strip().to_numpy()
    ordered_groups = sorted(set(groups), key=natural_sort_key)

    if is_simulated:
        print(SIMULATED_WARNING)
    print(
        f"Dataset : {dataset_id} ({schema_type}) | {len(df):,} samples x {len(feature_names)} features | "
        f"{len(labels)} classes"
    )
    print(f"Groups  : {ordered_groups} ({len(ordered_groups)}-fold Leave-One-Group-Out CV)")

    # 1. Run LOGO CV with dataset-appropriate model complexity
    candidates: list[dict] = []
    if schema_type == "multi_crew_physio_1hz":
        # Imbalanced real 1 Hz physiological vitals: balanced class weights + depth/pruning candidates
        for max_depth in PHYSIO_CANDIDATE_MAX_DEPTH:
            for ccp_alpha in PHYSIO_CANDIDATE_CCP_ALPHA:
                res = evaluate_config_logo(
                    X=X,
                    y=y,
                    groups=groups,
                    feature_names=feature_names,
                    labels=labels,
                    use_feature_selection=False,
                    k=None,
                    max_depth=max_depth,
                    min_samples_leaf=20,
                    class_weight="balanced",
                    ccp_alpha=ccp_alpha,
                )
                candidates.append(res)
    elif schema_type == "continuous_telemetry" or len(feature_names) <= 20:
        # Low-dimensional continuous sensor telemetry: direct shallow tree (max_depth=4, min_samples_leaf=5)
        res = evaluate_config_logo(
            X=X,
            y=y,
            groups=groups,
            feature_names=feature_names,
            labels=labels,
            use_feature_selection=False,
            k=None,
            max_depth=4,
            min_samples_leaf=5,
        )
        candidates.append(res)
    else:
        # High-dimensional small-n omics: SelectKBest strictly inside each LOGO CV fold
        for k in OMICS_CANDIDATE_K:
            for max_depth in OMICS_CANDIDATE_MAX_DEPTH:
                for min_samples_leaf in OMICS_CANDIDATE_MIN_SAMPLES_LEAF:
                    res = evaluate_config_logo(
                        X=X,
                        y=y,
                        groups=groups,
                        feature_names=feature_names,
                        labels=labels,
                        use_feature_selection=True,
                        k=k,
                        max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf,
                    )
                    candidates.append(res)

    candidates_sorted = sorted(
        candidates,
        key=lambda r: (
            -round(r["aggregate"]["f1"], 6),
            -round(r["aggregate"]["accuracy"], 6),
            r["config"]["max_depth"],
            r["config"]["k"] or 0,
            -r["config"]["min_samples_leaf"],
            -r["config"]["ccp_alpha"],
        ),
    )
    best = candidates_sorted[0]
    best_cfg = best["config"]

    if len(candidates_sorted) > 1:
        print(f"\nCandidate LOGO CV Summary (top {min(6, len(candidates_sorted))}):")
        for r in candidates_sorted[:6]:
            c = r["config"]
            a = r["aggregate"]
            k_part = f"k={c['k']:2d}, " if c["k"] is not None else ""
            alpha_part = f", ccp_alpha={c['ccp_alpha']}" if c["ccp_alpha"] > 0.0 else ""
            print(
                f"  {k_part}max_depth={c['max_depth']}, min_leaf={c['min_samples_leaf']}{alpha_part} -> "
                f"acc={a['accuracy']:.4f}, prec={a['precision']:.4f}, rec={a['recall']:.4f}, f1={a['f1']:.4f}"
            )
    else:
        a = best["aggregate"]
        print(
            f"\nLOGO CV Aggregate -> acc={a['accuracy']:.4f}, f1={a['f1']:.4f}, "
            f"mean_fold_acc={a['mean_fold_accuracy']:.4f}, mean_fold_f1={a['mean_fold_f1']:.4f}"
        )

    print(
        f"Selected Config -> feature_selection={best_cfg['use_feature_selection']} "
        f"(k={best_cfg['k']}), {format_model_params(best_cfg)}"
    )

    # 2. Refit winning pipeline on full dataset
    full_pipe = build_pipeline(
        use_feature_selection=best_cfg["use_feature_selection"],
        k=best_cfg["k"],
        max_depth=best_cfg["max_depth"],
        min_samples_leaf=best_cfg["min_samples_leaf"],
        class_weight=best_cfg["class_weight"],
        ccp_alpha=best_cfg["ccp_alpha"],
    )
    full_pipe.fit(X, y)

    selected_features = get_pipeline_selected_features(full_pipe, feature_names)
    full_clf = full_pipe.named_steps["clf"]
    active_indices = sorted({int(i) for i in full_clf.tree_.feature if i >= 0})
    active_tree_features = [selected_features[i] for i in active_indices]

    clf_kwargs = {
        "max_depth": best_cfg["max_depth"],
        "min_samples_leaf": best_cfg["min_samples_leaf"],
        "class_weight": best_cfg["class_weight"],
        "ccp_alpha": best_cfg["ccp_alpha"],
        "random_state": RANDOM_STATE,
    }

    # Refit standalone exportable DecisionTreeClassifier cleanly on selected_features
    # (or strictly active_tree_features when predictions are 100% identical and feature selection was used)
    if best_cfg["use_feature_selection"] and active_tree_features:
        compact_clf = DecisionTreeClassifier(**clf_kwargs).fit(X[active_tree_features], y)
        if np.array_equal(compact_clf.predict(X[active_tree_features]), full_pipe.predict(X)):
            export_model = compact_clf
            export_features = active_tree_features
        else:
            export_model = DecisionTreeClassifier(**clf_kwargs).fit(X[selected_features], y)
            export_features = selected_features
    else:
        export_model = DecisionTreeClassifier(**clf_kwargs).fit(X[selected_features], y)
        export_features = selected_features

    export_active_indices = sorted({int(i) for i in export_model.tree_.feature if i >= 0})
    tree_split_features = [export_features[i] for i in export_active_indices]

    # Extract human-readable decision tree rules
    rules_body = export_text(
        export_model,
        feature_names=export_features,
        class_names=ordered_class_labels,
        decimals=4,
    )
    rules_header_lines: list[str] = []
    if is_simulated:
        rules_header_lines.append(
            "# WARNING: TRAINED ON SIMULATED TEST DATA — NOT FOR FLIGHT/CLINICAL USE"
        )
    rules_header_lines.extend(
        [
            f"# Aegis-Bio Decision Tree Rules — {dataset_id}",
            f"# Config: feature_selection={best_cfg['use_feature_selection']} (k={best_cfg['k']}), "
            f"{format_model_params(best_cfg)}",
            f"# Active tree split features ({len(tree_split_features)}): {', '.join(tree_split_features)}",
            f"# Exported input vector ({len(export_features)}): {', '.join(export_features)}",
            f"# Classes: {', '.join(ordered_class_labels)}",
            "",
        ]
    )
    tree_rules_text = "\n".join(rules_header_lines) + "\n" + rules_body

    # 3. Export zero-dependency #![no_std] Rust and headerless freestanding C via m2cgen
    raw_rust = m2c.export_to_rust(export_model, function_name="score")
    raw_c = m2c.export_to_c(export_model, function_name="score")

    rust_code = format_rust_header(
        dataset_id, is_simulated, export_features, class_names, best_cfg
    ) + make_nostd_rust(raw_rust, n_classes=len(labels))
    c_code = format_c_header(
        dataset_id, is_simulated, export_features, class_names, best_cfg
    ) + make_freestanding_c(raw_c, n_classes=len(labels))

    # 4. Save all artifacts into dataset-specific outputs/ folder
    out_dir = ROOT / meta["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    code_prefix = "SIMULATED_" if is_simulated else ""
    model_path = out_dir / "model.joblib"
    metrics_path = out_dir / "cv_metrics.json"
    rules_path = out_dir / "tree_rules.txt"
    rust_path = out_dir / f"{code_prefix}aegis_model.rs"
    c_path = out_dir / f"{code_prefix}aegis_model.c"

    joblib.dump(export_model, model_path)
    rules_path.write_text(tree_rules_text, encoding="utf-8")
    rust_path.write_text(rust_code, encoding="utf-8")
    c_path.write_text(c_code, encoding="utf-8")

    # Keep outputs/lib.rs crate module index synchronized for rust-analyzer and `cargo check`
    lib_rs_path = sync_outputs_rust_crate(OUTPUTS_DIR)

    # Compute univariate ANOVA F-scores for interpretability
    f_vals, p_vals = f_classif(X[selected_features], y)
    univariate_stats = {
        name: {"f_score": float(fs), "p_value": float(pv)}
        for name, fs, pv in zip(selected_features, f_vals, p_vals)
    }

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": dataset_id,
        "slug": meta["slug"],
        "is_simulated": is_simulated,
        "warning": (
            "WARNING: TRAINED ON SIMULATED TEST DATA — NOT FOR FLIGHT/CLINICAL USE"
            if is_simulated
            else None
        ),
        "schema_type": schema_type,
        "cv_strategy": "LeaveOneGroupOut",
        "group_column": group_col,
        "n_samples": int(len(df)),
        "n_classes": len(labels),
        "class_names": class_names,
        "label_mapping": meta["label_mapping"],
        "winning_config": best_cfg,
        "aggregate_metrics": best["aggregate"],
        "per_fold_metrics": best["folds"],
        "selected_features_k": selected_features,
        "selected_features_univariate_stats": univariate_stats,
        "tree_split_features": tree_split_features,
        "exported_features": export_features,
        "exported_feature_index_map": {str(i): name for i, name in enumerate(export_features)},
        "full_fit_training_accuracy": float(
            accuracy_score(y, export_model.predict(X[export_features]))
        ),
        "tree_depth": int(export_model.get_depth()),
        "tree_n_leaves": int(export_model.get_n_leaves()),
        "candidate_grid_summary": [
            {
                "config": r["config"],
                "accuracy": r["aggregate"]["accuracy"],
                "f1": r["aggregate"]["f1"],
                "confusion_matrix": r["aggregate"]["confusion_matrix"],
            }
            for r in candidates_sorted
        ],
        "artifacts": {
            "model": model_path.relative_to(ROOT).as_posix(),
            "cv_metrics": metrics_path.relative_to(ROOT).as_posix(),
            "tree_rules": rules_path.relative_to(ROOT).as_posix(),
            "rust_code": rust_path.relative_to(ROOT).as_posix(),
            "c_code": c_path.relative_to(ROOT).as_posix(),
        },
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"\nActive tree split features ({len(tree_split_features)}): {tree_split_features}")
    print(f"Exported feature vector    ({len(export_features)}): {export_features}")
    print(
        f"Full-fit train acc={metrics_payload['full_fit_training_accuracy']:.4f} | "
        f"depth={export_model.get_depth()}, leaves={export_model.get_n_leaves()}"
    )
    print(f"\nSaved artifacts in {out_dir.relative_to(ROOT).as_posix()}/:")
    for key, rel in metrics_payload["artifacts"].items():
        print(f"  - {key:10s}: {rel}")
    print(f"Synced Rust crate index: {lib_rs_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
