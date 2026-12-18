"""Stage 00: Generate a realistic SIMULATED astronaut vitals telemetry dataset for pipeline stress-testing.

WARNING: Generates 100% SYNTHETIC test data — NOT real NASA telemetry and NOT for flight/clinical use.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASET_ID = "SIMULATED_astronaut_vitals"
OUT_DIR = ROOT / "content" / DATASET_ID
META_DIR = OUT_DIR / "metadata"
CSV_PATH = OUT_DIR / "SIMULATED_vitals_telemetry.csv"
README_PATH = META_DIR / "SIMULATED_README.txt"

RANDOM_SEED = 42
CREW_IDS = [f"SIM_C0{i}" for i in range(1, 9)]  # SIM_C01 .. SIM_C08
ROWS_PER_CREW = 250  # 8 * 250 = 2,000 rows total
LABEL_NOISE_RATE = 0.04  # 4% realistic label/sensor ambiguity

STATUS_LABELS = {
    0: "Nominal",
    1: "Hypoxia Risk",
    2: "Thermal Stress",
    3: "Cardiac/CO2 Strain",
}


def generate_simulated_vitals() -> tuple[pd.DataFrame, int]:
    """Generate 2,000 rows of realistic noisy astronaut vitals across 8 crew members."""
    rng = np.random.default_rng(RANDOM_SEED)

    # Exact per-crew class counts summing to 250 (total: 1000, 336, 336, 328 = 2000)
    per_crew_counts = {0: 125, 1: 42, 2: 42, 3: 41}
    assert sum(per_crew_counts.values()) == ROWS_PER_CREW

    rows: list[dict] = []
    flipped_labels = 0

    for crew_id in CREW_IDS:
        # Per-astronaut resting physiological baseline offsets
        base_hr = float(rng.uniform(60.0, 80.0))        # resting HR (bpm)
        base_spo2 = float(rng.uniform(97.3, 98.9))      # resting SpO2 (%)
        base_temp = float(rng.uniform(36.65, 37.10))    # resting core temp (C)
        base_co2 = float(rng.uniform(0.9, 1.9))         # resting cabin CO2 (mmHg)

        # Build shuffled sequence of states for this astronaut
        true_states = np.concatenate(
            [np.full(count, cls, dtype=int) for cls, count in per_crew_counts.items()]
        )
        rng.shuffle(true_states)

        for step_idx, true_cls in enumerate(true_states, start=1):
            if true_cls == 0:  # Nominal
                hr = base_hr + rng.normal(4.0, 8.0)
                spo2 = base_spo2 + rng.normal(0.0, 0.95)
                temp = base_temp + rng.normal(0.0, 0.28)
                co2 = base_co2 + rng.normal(0.1, 0.65)
            elif true_cls == 1:  # Hypoxia Risk
                hr = base_hr + rng.normal(20.0, 9.5)
                spo2 = rng.normal(90.5, 2.0)  # overlaps near 93-95%
                temp = base_temp + rng.normal(0.05, 0.30)
                co2 = base_co2 + rng.normal(0.5, 0.80)
            elif true_cls == 2:  # Thermal Stress
                hr = base_hr + rng.normal(24.0, 9.5)
                spo2 = base_spo2 + rng.normal(-1.0, 1.1)
                temp = base_temp + rng.normal(1.35, 0.42)  # overlaps near 37.5-37.9 C
                co2 = base_co2 + rng.normal(0.25, 0.70)
            else:  # 3: Cardiac/CO2 Strain
                hr = base_hr + rng.normal(34.0, 11.0)
                spo2 = base_spo2 + rng.normal(-1.8, 1.25)
                temp = base_temp + rng.normal(0.30, 0.32)
                co2 = rng.normal(5.3, 1.15)  # overlaps near 3.0-4.2 mmHg

            # Add realistic physiological bounds
            hr = float(np.clip(hr, 45.0, 185.0))
            spo2 = float(np.clip(spo2, 78.0, 100.0))
            temp = float(np.clip(temp, 35.8, 40.5))
            co2 = float(np.clip(co2, 0.2, 10.0))

            # Inject ~4% label noise for realistic edge-case ambiguity
            observed_cls = int(true_cls)
            if rng.random() < LABEL_NOISE_RATE:
                alt_classes = [c for c in STATUS_LABELS if c != true_cls]
                observed_cls = int(rng.choice(alt_classes))
                flipped_labels += 1

            rows.append(
                {
                    "sample_id": f"{crew_id}_T{step_idx:04d}",
                    "crew_id": crew_id,
                    "heart_rate_bpm": round(hr, 3),
                    "spo2_pct": round(spo2, 3),
                    "core_temp_c": round(temp, 3),
                    "cabin_co2_mmhg": round(co2, 3),
                    "status": observed_cls,
                }
            )

    df = pd.DataFrame(rows)
    return df, flipped_labels


def build_readme(df: pd.DataFrame, flipped_labels: int) -> str:
    """Build SIMULATED_README.txt documenting synthetic provenance and schema."""
    counts = df["status"].value_counts().sort_index().to_dict()
    lines = [
        "========================================================================",
        "WARNING: 100% SIMULATED / SYNTHETIC DATASET — NOT FOR FLIGHT/CLINICAL USE",
        "========================================================================",
        "",
        f"Dataset ID     : {DATASET_ID}",
        f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"Generator      : pipeline/00_generate_sim_data.py (seed={RANDOM_SEED})",
        "",
        "Purpose:",
        "  This dataset is 100% synthetically generated solely to stress-test the",
        "  Aegis-Bio (nasaml) 5-stage ML pipeline, Leave-One-Group-Out (LOGO) CV,",
        "  and m2cgen Rust/C transpilation on continuous physiological sensor streams",
        "  matching the planned STM32 embedded hardware target.",
        "",
        "Dataset Summary:",
        f"  Total rows        : {len(df)}",
        f"  Simulated crew    : {', '.join(CREW_IDS)} ({ROWS_PER_CREW} rows each)",
        f"  Injected noise    : per-crew baseline shifts + Gaussian sensor noise + "
        f"{flipped_labels} noisy labels ({flipped_labels / len(df) * 100:.2f}%)",
        "",
        "Features (4 continuous sensor inputs):",
        "  - heart_rate_bpm  : Heart rate in beats per minute (nominal ~55-95 bpm)",
        "  - spo2_pct        : Peripheral oxygen saturation % (nominal ~95-100%)",
        "  - core_temp_c     : Core body temperature in Celsius (nominal ~36.4-37.6 C)",
        "  - cabin_co2_mmhg  : Cabin CO2 partial pressure in mmHg (nominal ~0.3-3.0 mmHg)",
        "",
        "Target Column ('status' — 4-class classification):",
    ]
    for cls_id, label in STATUS_LABELS.items():
        lines.append(f"  - {cls_id} = {label:<20s} ({counts.get(cls_id, 0)} rows)")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    print("=" * 72)
    print("Stage 00: Synthetic Astronaut Vitals Telemetry Generator (SIMULATED)")
    print("=" * 72)
    print("WARNING: Generating 100% SIMULATED test data — NOT for flight/clinical use.")

    df, flipped_labels = generate_simulated_vitals()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(CSV_PATH, index=False, encoding="utf-8")
    README_PATH.write_text(build_readme(df, flipped_labels), encoding="utf-8")

    print(f"\nGenerated {len(df):,} rows across {df['crew_id'].nunique()} simulated crew members.")
    print(f"Label noise injected: {flipped_labels} rows ({flipped_labels / len(df) * 100:.2f}%)")
    print("Class distribution:")
    for cls_id, count in df["status"].value_counts().sort_index().items():
        print(f"  status={cls_id} ({STATUS_LABELS[int(cls_id)]:<18s}): {count:4d} ({count / len(df) * 100:5.1f}%)")
    print("\nFeature summary (min / mean / max):")
    for col in ["heart_rate_bpm", "spo2_pct", "core_temp_c", "cabin_co2_mmhg"]:
        print(
            f"  {col:<16s}: min={df[col].min():6.2f} | mean={df[col].mean():6.2f} | max={df[col].max():6.2f}"
        )

    print(f"\nSaved CSV    -> {CSV_PATH.relative_to(ROOT).as_posix()}")
    print(f"Saved README -> {README_PATH.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
