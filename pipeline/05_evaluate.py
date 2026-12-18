"""Stage 5: Evaluate saved model, print LOGO CV & tree rules, and verify Rust/C exports."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"


def matches_dataset(ds: dict, query: str) -> bool:
    """Match a dataset entry by either raw dataset_id or normalized slug (case-insensitive)."""
    q = query.strip().lower()
    return ds["dataset_id"].lower() == q or ds["slug"].lower() == q


def find_c_compiler() -> tuple[str, list[str]] | None:
    """Locate a C compiler (gcc, clang, or MSVC cl.exe) for zero-header syntax verification."""
    for exe in ("gcc", "clang"):
        found = shutil.which(exe)
        if found:
            return exe, [found, "-fsyntax-only", "-std=c99", "-Wall", "-Wextra", "-Werror"]

    cl_path = shutil.which("cl")
    if cl_path:
        return "cl", [cl_path, "/nologo", "/Zs", "/W4", "/WX"]

    # Locate MSVC cl.exe via Visual Studio installations on Windows even when not on PATH
    vs_roots = [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
        Path(r"C:\Program Files\Microsoft Visual Studio"),
    ]
    for vs_root in vs_roots:
        if not vs_root.exists():
            continue
        candidates = sorted(vs_root.rglob("Hostx64/x64/cl.exe"), reverse=True)
        if candidates:
            return "cl", [str(candidates[0]), "/nologo", "/Zs", "/W4", "/WX"]
    return None


def verify_exported_code(
    path: Path,
    language: str,
    signature_pattern: str,
    forbidden_tokens: list[str],
    expected_n_features: int,
    expected_used_indices: list[int],
    is_simulated: bool,
) -> tuple[bool, list[str]]:
    """Verify exported Rust/C source exists, is zero-dependency, has valid signature & indices."""
    messages: list[str] = []
    if not path.exists():
        return False, [f"FAIL {language:4s} | file missing: {path}"]

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return False, [f"FAIL {language:4s} | file is empty: {path}"]

    if is_simulated and "WARNING: TRAINED ON SIMULATED TEST DATA" not in text:
        return False, [f"FAIL {language:4s} | missing required SIMULATED data warning header in {path.name}"]

    sig_match = re.search(signature_pattern, text)
    if not sig_match:
        return False, [
            f"FAIL {language:4s} | valid function signature not found (expected /{signature_pattern}/)"
        ]

    # Strip header comments before inspecting executable code
    code_lines = [
        line
        for line in text.splitlines()
        if not line.lstrip().startswith(("//", "/*", "*", "*/"))
    ]
    code_body = "\n".join(code_lines)

    found_forbidden = [tok for tok in forbidden_tokens if tok in code_body]
    if found_forbidden:
        return False, [
            f"FAIL {language:4s} | forbidden hosted/stdlib tokens found in {path.name}: {found_forbidden}"
        ]

    referenced_indices = sorted({int(m) for m in re.findall(r"\binput\[(\d+)\]", code_body)})

    max_allowed = expected_n_features - 1
    out_of_bounds = [idx for idx in referenced_indices if idx > max_allowed]
    if out_of_bounds:
        return False, [
            f"FAIL {language:4s} | references out-of-bounds feature indices {out_of_bounds} "
            f"(expected 0..{max_allowed})"
        ]

    if referenced_indices != expected_used_indices:
        return False, [
            f"FAIL {language:4s} | input indices {referenced_indices} != model split indices {expected_used_indices}"
        ]

    sim_note = " | SIMULATED warning verified" if is_simulated else ""
    messages.append(
        f"PASS {language:4s} | {path.name} ({path.stat().st_size:,} bytes) | "
        f"signature='{sig_match.group(0)}' | zero-dep verified | "
        f"active input indices={referenced_indices} (within {expected_n_features} declared inputs){sim_note}"
    )
    return True, messages


def verify_rust_compile() -> tuple[bool, str]:
    """Run `cargo check` with `-D warnings` against the #![no_std] crate if cargo is installed."""
    cargo_exe = shutil.which("cargo")
    cargo_toml = ROOT / "Cargo.toml"
    if not cargo_exe or not cargo_toml.exists():
        return True, "SKIP Rust | cargo or Cargo.toml not available for live compile check"

    env = os.environ.copy()
    env["RUSTFLAGS"] = "-D warnings"
    proc = subprocess.run(
        [cargo_exe, "check", "--quiet"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        return False, f"FAIL Rust | `cargo check` failed:\n{err}"
    return True, "PASS Rust | `cargo check` (#![no_std], -D warnings) passed with 0 errors, 0 warnings"


def verify_c_compile(c_path: Path) -> tuple[bool, str]:
    """Compile-check the exported .c file with ZERO system include paths if a C compiler is found."""
    compiler = find_c_compiler()
    if compiler is None:
        return True, "SKIP C    | no local C compiler found for live compile check"

    name, cmd = compiler
    # Explicitly clear INCLUDE/CPATH so the test proves zero libc/header dependency
    env = os.environ.copy()
    env.pop("INCLUDE", None)
    env.pop("CPATH", None)
    env.pop("C_INCLUDE_PATH", None)
    proc = subprocess.run(
        [*cmd, str(c_path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        return False, f"FAIL C    | `{name}` freestanding syntax check failed:\n{err}"
    return True, f"PASS C    | `{name}` freestanding zero-header check passed with 0 errors, 0 warnings"


def format_model_params(cfg: dict) -> str:
    """Format DecisionTreeClassifier hyperparameters cleanly."""
    parts = [
        f"max_depth={cfg['max_depth']}",
        f"min_samples_leaf={cfg['min_samples_leaf']}",
    ]
    if cfg.get("class_weight") is not None:
        parts.append(f"class_weight='{cfg['class_weight']}'")
    if cfg.get("ccp_alpha", 0.0) > 0.0:
        parts.append(f"ccp_alpha={cfg['ccp_alpha']}")
    parts.append(f"random_state={cfg['random_state']}")
    return ", ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify trained model, LOGO CV metrics, and Rust/C exports.")
    parser.add_argument(
        "--dataset",
        default="OSD-656-v2",
        help="Dataset ID or slug to evaluate (e.g., OSD-656-v2, SIMULATED_astronaut_vitals, or flight crew physio).",
    )
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError("Missing processed/manifest.json. Run stages 01-04 first.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ds_manifest = next(
        (d for d in manifest["datasets"] if matches_dataset(d, args.dataset)),
        None,
    )
    if ds_manifest is None:
        raise ValueError(f"Dataset '{args.dataset}' not found in processed/manifest.json.")

    ds_proc_dir = ROOT / ds_manifest["processed_dir"]
    ready_path = ds_proc_dir / "dataset_ready.csv"
    out_dir = ROOT / ds_manifest["output_dir"]
    metrics_path = out_dir / "cv_metrics.json"

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing {metrics_path.relative_to(ROOT).as_posix()}. Run stage 04 with --dataset {ds_manifest['slug']}."
        )

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    artifacts = metrics["artifacts"]
    model_path = ROOT / artifacts["model"]
    rules_path = ROOT / artifacts["tree_rules"]
    rust_path = ROOT / artifacts["rust_code"]
    c_path = ROOT / artifacts["c_code"]

    for p in (model_path, rules_path, ready_path):
        if not p.exists():
            raise FileNotFoundError(f"Required artifact not found: {p}")

    model = joblib.load(model_path)
    rules_text = rules_path.read_text(encoding="utf-8")
    df = pd.read_csv(ready_path, encoding="utf-8", dtype={metrics["group_column"]: str})

    is_simulated = bool(metrics.get("is_simulated", False))
    exported_features: list[str] = metrics["exported_features"]
    selected_k: list[str] = metrics["selected_features_k"]
    tree_split_features: list[str] = metrics.get("tree_split_features", exported_features)
    class_names: dict[str, str] = metrics.get("class_names", {"0": "pre-flight", "1": "post-flight"})
    labels = sorted(int(k) for k in class_names.keys())
    cfg = metrics["winning_config"]
    agg = metrics["aggregate_metrics"]

    print("=" * 80)
    print(f"Stage 05: Aegis-Bio Model Evaluation & Export Verification ({metrics['dataset_id']})")
    if is_simulated:
        print("*** WARNING: TRAINED ON SIMULATED TEST DATA — NOT FOR FLIGHT/CLINICAL USE ***")
    print("=" * 80)
    sel_desc = f"SelectKBest(k={cfg['k']}) + " if cfg.get("use_feature_selection") else ""
    print(f"Config   : {sel_desc}DecisionTreeClassifier({format_model_params(cfg)})")
    print(
        f"Strategy : {metrics['cv_strategy']} grouped by '{metrics['group_column']}' "
        f"({len(metrics['per_fold_metrics'])} folds, n={len(df):,}, {len(labels)} classes)"
    )

    # 1. Per-Crew / Per-Astronaut LOGO CV Performance
    group_label = "Crew" if metrics["group_column"] == "crew_id" else "Astronaut"
    print(f"\n--- Per-{group_label} LOGO CV Performance ---")
    print(f"{group_label:<12} {'N':>6} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8}  {'Split Features'}")
    print("-" * 80)
    for fold in metrics["per_fold_metrics"]:
        split_str = ", ".join(fold["tree_split_features"])
        print(
            f"{fold['held_out_group']:<12} {fold['n_test']:>6d} "
            f"{fold['accuracy']:>8.4f} {fold['precision']:>8.4f} "
            f"{fold['recall']:>8.4f} {fold['f1']:>8.4f}  {split_str}"
        )

    print(f"\n--- Aggregate LOGO CV Metrics (Out-of-Fold, n={len(df):,}) ---")
    macro_part = f"  |  F1 (macro) : {agg['f1_macro']:.4f}" if "f1_macro" in agg else ""
    f1_label = "F1 (weighted)" if len(labels) > 2 else "F1"
    print(
        f"Accuracy : {agg['accuracy']:.4f}  |  Precision : {agg['precision']:.4f}  |  "
        f"Recall : {agg['recall']:.4f}  |  {f1_label} : {agg['f1']:.4f}{macro_part}"
    )
    print(
        f"Mean Fold Acc : {agg['mean_fold_accuracy']:.4f}  |  "
        f"Mean Fold F1 : {agg['mean_fold_f1']:.4f}"
    )

    # Dynamic N x N Confusion Matrix display
    cm = agg["confusion_matrix"]
    print("\nConfusion Matrix (rows = True class, cols = Predicted class):")
    col_headers = [f"Pred {c}" for c in labels]
    header_line = f"  {'True Class':<24}" + "".join(f"{h:>9}" for h in col_headers)
    print(header_line)
    print("  " + "-" * (len(header_line) - 2))
    for r_idx, cls_id in enumerate(labels):
        row_label = f"{cls_id}: {class_names[str(cls_id)]}"
        row_vals = "".join(f"{cm[r_idx][c_idx]:>9d}" for c_idx in range(len(labels)))
        print(f"  {row_label:<24}{row_vals}")

    # 2. Features & Human-Readable Decision Tree Rules
    print(f"\n--- Feature Importance / Univariate ANOVA F-Scores ({len(selected_k)} inputs) ---")
    univariate = metrics.get("selected_features_univariate_stats", {})
    for feat in selected_k:
        marker = " [USED IN TREE]" if feat in tree_split_features else ""
        stat = univariate.get(feat)
        if stat:
            print(f"  - {feat:<36s} F={stat['f_score']:8.3f}, p={stat['p_value']:.4e}{marker}")
        else:
            print(f"  - {feat}{marker}")

    print(
        f"\n--- Exported Input Vector ({len(exported_features)} inputs; "
        f"{len(tree_split_features)} active in tree) ---"
    )
    for idx, feat in enumerate(exported_features):
        tag = "  <-- active split" if feat in tree_split_features else ""
        print(f"  input[{idx}] -> {feat}{tag}")

    print("\n--- Decision Tree Rules (tree_rules.txt) ---")
    print(rules_text.rstrip())

    # 3. Sanity Checks: Saved Model + Rust/C Exports + Live Compiler Checks
    print("\n--- Artifact & Codegen Sanity Checks ---")
    all_ok = True

    X_eval = df[exported_features].astype(np.float64)
    y_eval = df["y"].to_numpy(dtype=int)
    model_n_feat = int(getattr(model, "n_features_in_", -1))
    model_split_indices = sorted({int(i) for i in model.tree_.feature if i >= 0})

    if model_n_feat != len(exported_features):
        print(
            f"FAIL joblib | model.n_features_in_={model_n_feat} != len(exported_features)={len(exported_features)}"
        )
        all_ok = False
    else:
        train_preds = model.predict(X_eval)
        train_acc = accuracy_score(y_eval, train_preds)
        print(
            f"PASS joblib | {model_path.name} loaded | n_features_in_={model_n_feat} | "
            f"full-fit train acc={train_acc:.4f} (depth={model.get_depth()}, leaves={model.get_n_leaves()})"
        )

    rust_ok, rust_msgs = verify_exported_code(
        path=rust_path,
        language="Rust",
        signature_pattern=rf"pub\s+fn\s+score\s*\(\s*input\s*:\s*&\[f64\]\s*\)\s*->\s*\[f64;\s*{len(labels)}\]",
        forbidden_tokens=["Vec<", "vec!"],
        expected_n_features=len(exported_features),
        expected_used_indices=model_split_indices,
        is_simulated=is_simulated,
    )
    for m in rust_msgs:
        print(m)
    all_ok = all_ok and rust_ok

    c_ok, c_msgs = verify_exported_code(
        path=c_path,
        language="C",
        signature_pattern=r"void\s+score\s*\(\s*const\s+double\s*\*\s*input\s*,\s*double\s*\*\s*output\s*\)",
        forbidden_tokens=["#include", "memcpy", "sizeof", "(double[])"],
        expected_n_features=len(exported_features),
        expected_used_indices=model_split_indices,
        is_simulated=is_simulated,
    )
    for m in c_msgs:
        print(m)
    all_ok = all_ok and c_ok

    rust_comp_ok, rust_comp_msg = verify_rust_compile()
    print(rust_comp_msg)
    all_ok = all_ok and rust_comp_ok

    c_comp_ok, c_comp_msg = verify_c_compile(c_path)
    print(c_comp_msg)
    all_ok = all_ok and c_comp_ok

    print("=" * 80)
    if not all_ok:
        print("VERIFICATION FAILED — see errors above.")
        sys.exit(1)
    print("ALL PIPELINE CHECKS PASSED.")


if __name__ == "__main__":
    main()
