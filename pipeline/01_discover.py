"""Stage 1: Discover datasets under content/ and write processed/manifest.json."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTENT_DIR = ROOT / "content"
PROCESSED_DIR = ROOT / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"

KNOWN_SCENARIOS = ("LOFT", "CA", "DA", "SS")


def natural_sort_key(value: str) -> tuple[int, int | str]:
    """Sort numeric identifiers (e.g., crew '5', '6', '9', '10', '11') numerically."""
    stripped = value.strip()
    if stripped.isdigit():
        return (0, int(stripped))
    return (1, stripped.lower())


def make_slug(dataset_id: str) -> str:
    """Create a filesystem- and CLI-friendly lowercase slug while keeping existing slugs intact."""
    slug = re.sub(r"[^a-z0-9_-]+", "_", dataset_id.lower())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "dataset"


def extract_scenario(filename: str) -> str | None:
    """Extract flight/benchmark scenario token (CA, DA, SS, LOFT) from a crew telemetry filename."""
    stem = Path(filename).stem
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", stem) if p]
    for token in reversed(parts):
        upper = token.upper()
        if upper in KNOWN_SCENARIOS:
            return upper
    return parts[-1].upper() if len(parts) >= 2 else None


def categorize_file(path: Path, dataset_dir: Path) -> str:
    """Assign a pipeline role to a file inside a dataset directory."""
    rel = path.relative_to(dataset_dir)
    rel_parts = [p.lower() for p in rel.parts]
    name_lower = path.name.lower()
    suffix = path.suffix.lower()

    if suffix in {".xlsx", ".xls"}:
        return "ignored"

    if "metadata" in rel_parts and suffix in {".txt", ".md"}:
        if name_lower.startswith("s_"):
            return "sample_metadata"
        if name_lower.startswith("a_"):
            return "assay_metadata"
        if name_lower.startswith("i_"):
            return "investigation_metadata"
        if "readme" in name_lower or "description" in name_lower:
            return "readme_metadata"
        return "other_metadata"

    # Root-level description / README text files (e.g., NASA flight crew description.txt)
    if len(rel.parts) == 1 and suffix in {".txt", ".md"}:
        if "description" in name_lower or "readme" in name_lower:
            return "readme_metadata"
        return "other_metadata"

    if suffix == ".csv":
        if "target" in name_lower and "info" in name_lower:
            return "target_dictionary"
        # Nested CSV inside a crew/subject subfolder (excluding metadata/)
        if len(rel.parts) >= 2 and rel_parts[0] != "metadata":
            return "crew_telemetry"
        return "primary_matrix"

    return "ignored"


def discover_datasets(content_dir: Path) -> dict:
    """Scan content/ recursively and build a structured multi-dataset manifest."""
    if not content_dir.exists():
        raise FileNotFoundError(f"Raw content directory not found: {content_dir}")

    datasets = []
    for dataset_dir in sorted(p for p in content_dir.iterdir() if p.is_dir()):
        dataset_id = dataset_dir.name
        slug = make_slug(dataset_id)
        is_simulated = dataset_id.upper().startswith("SIMULATED_")

        # Keep existing folder naming intact; use clean slug when dataset_id contains spaces
        has_spaces = " " in dataset_id
        processed_folder_name = slug if has_spaces else dataset_id
        output_folder_name = dataset_id if is_simulated else slug

        entry: dict = {
            "dataset_id": dataset_id,
            "slug": slug,
            "is_simulated": is_simulated,
            "dataset_layout": "single_matrix",
            "root_dir": dataset_dir.relative_to(ROOT).as_posix(),
            "processed_dir": f"processed/{processed_folder_name}",
            "output_dir": f"outputs/{output_folder_name}",
            "crew_ids": [],
            "scenarios": [],
            "primary_matrices": [],
            "sample_metadata": [],
            "assay_metadata": [],
            "investigation_metadata": [],
            "readme_metadata": [],
            "target_dictionaries": [],
            "ignored_files": [],
        }

        role_to_bucket = {
            "primary_matrix": "primary_matrices",
            "crew_telemetry": "primary_matrices",
            "sample_metadata": "sample_metadata",
            "assay_metadata": "assay_metadata",
            "investigation_metadata": "investigation_metadata",
            "readme_metadata": "readme_metadata",
            "target_dictionary": "target_dictionaries",
            "other_metadata": "ignored_files",
            "ignored": "ignored_files",
        }

        crew_ids_seen: set[str] = set()
        scenarios_seen: set[str] = set()
        has_crew_telemetry = False

        for file_path in sorted(p for p in dataset_dir.rglob("*") if p.is_file()):
            role = categorize_file(file_path, dataset_dir)
            bucket = role_to_bucket[role]
            item: dict = {
                "path": file_path.relative_to(ROOT).as_posix(),
                "filename": file_path.name,
                "size_bytes": file_path.stat().st_size,
                "role": role,
            }
            if role == "crew_telemetry":
                has_crew_telemetry = True
                rel_parts = file_path.relative_to(dataset_dir).parts
                crew_id = rel_parts[0]
                scenario = extract_scenario(file_path.name) or "UNKNOWN"
                item["crew_id"] = crew_id
                item["scenario"] = scenario
                crew_ids_seen.add(crew_id)
                scenarios_seen.add(scenario)
            entry[bucket].append(item)

        if has_crew_telemetry:
            entry["dataset_layout"] = "multi_crew_timeseries"
            entry["crew_ids"] = sorted(crew_ids_seen, key=natural_sort_key)
            entry["scenarios"] = sorted(scenarios_seen)
            entry["primary_matrices"].sort(
                key=lambda x: (natural_sort_key(str(x.get("crew_id", ""))), str(x.get("scenario", "")), x["filename"])
            )

        datasets.append(entry)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "workspace_root": str(ROOT),
        "dataset_count": len(datasets),
        "datasets": datasets,
    }


def matches_dataset(ds: dict, query: str) -> bool:
    """Match a dataset entry by either raw dataset_id or normalized slug (case-insensitive)."""
    q = query.strip().lower()
    return ds["dataset_id"].lower() == q or ds["slug"].lower() == q


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover raw datasets under content/ and generate manifest.")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional dataset_id or slug to highlight in console output (manifest always indexes all datasets).",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("Stage 01: Dataset Discovery & Manifest Generation")
    print("=" * 72)

    manifest = discover_datasets(CONTENT_DIR)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    to_show = [
        ds
        for ds in manifest["datasets"]
        if args.dataset is None or matches_dataset(ds, args.dataset)
    ]
    if args.dataset and not to_show:
        raise ValueError(f"Dataset '{args.dataset}' not found under content/.")

    print(f"Indexed {manifest['dataset_count']} dataset(s) under content/ (showing {len(to_show)}):")
    for ds in to_show:
        sim_tag = " [SIMULATED TEST DATA]" if ds["is_simulated"] else " [NASA REAL DATA]"
        print(f"\n  Dataset: {ds['dataset_id']}{sim_tag}")
        print(f"    Slug                  : {ds['slug']}")
        print(f"    Layout                : {ds['dataset_layout']}")
        print(f"    Root directory        : {ds['root_dir']}")
        print(f"    Processed directory   : {ds['processed_dir']}")
        print(f"    Output directory      : {ds['output_dir']}")
        if ds["dataset_layout"] == "multi_crew_timeseries":
            total_bytes = sum(item["size_bytes"] for item in ds["primary_matrices"])
            print(
                f"    Crew folders ({len(ds['crew_ids'])})      : {ds['crew_ids']} | "
                f"Scenarios: {ds['scenarios']}"
            )
            print(
                f"    Telemetry CSVs        : {len(ds['primary_matrices'])} files "
                f"({total_bytes / (1024 ** 3):.2f} GiB total)"
            )
            for item in ds["primary_matrices"]:
                print(
                    f"      - crew={item['crew_id']:>2s} scenario={item['scenario']:<4s} | "
                    f"{item['filename']} ({item['size_bytes'] / (1024 ** 2):6.1f} MiB)"
                )
        else:
            print(f"    Primary matrices      : {len(ds['primary_matrices'])}")
            for item in ds["primary_matrices"]:
                print(f"      - {item['path']} ({item['size_bytes']:,} bytes)")
        if ds["sample_metadata"]:
            print(f"    Sample metadata       : {len(ds['sample_metadata'])}")
            for item in ds["sample_metadata"]:
                print(f"      - {item['path']}")
        if ds["readme_metadata"]:
            print(f"    README/Description    : {len(ds['readme_metadata'])}")
            for item in ds["readme_metadata"]:
                print(f"      - {item['path']}")
        if ds["assay_metadata"]:
            print(f"    Assay metadata        : {len(ds['assay_metadata'])}")
            for item in ds["assay_metadata"]:
                print(f"      - {item['path']}")
        if ds["investigation_metadata"]:
            print(f"    Investigation metadata: {len(ds['investigation_metadata'])}")
            for item in ds["investigation_metadata"]:
                print(f"      - {item['path']}")
        if ds["target_dictionaries"]:
            print(f"    Target dictionaries   : {len(ds['target_dictionaries'])}")
            for item in ds["target_dictionaries"]:
                print(f"      - {item['path']}")
        if ds["ignored_files"]:
            print(f"    Ignored files         : {len(ds['ignored_files'])}")
            for item in ds["ignored_files"]:
                print(f"      - {item['path']} (role={item['role']})")

    print(f"\nSaved manifest -> {MANIFEST_PATH.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
