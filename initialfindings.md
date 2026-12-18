# Initial Findings — Aegis-Bio (`nasaml`) Workspace & OSD-656-v2 Inspection

## 1. Environment Setup

- **Virtual Environment:** `.venv/` created in workspace root (`nasaml/`) using **Python 3.14.2**.
- **Installed Packages (verified inside `.venv`):**
  - `pandas` `3.1.1`
  - `scikit-learn` `1.9.1`
  - `m2cgen` `0.10.0`
  - Transitive scientific dependencies: `numpy` `2.5.5`, `scipy` `1.18.1`
- **Git Exclusions:** `.gitignore` created excluding `.venv/`, `__pycache__/`, `*.py[cod]`, and `content/`.

---

## 2. Data & Schema Inspection (`content/OSD-656-v2/`)

### Exact File Structure

| File | Role |
|---|---|
| `content/OSD-656-v2/LSDS-64_Multiplex_urine.immune.AlamarPanel_TRANSFORMED.csv` | **Primary normalized NPQ abundance matrix** (log2 IPC-normalized NULISAseq counts + precomputed percent-normalized columns). |
| `content/OSD-656-v2/LSDS-64_Multiplex_200plex v1-Target Information.csv` | 203-row target dictionary (`Target`, `AlamarTargetID`, `UniProtID`, `ProteinName`, `GeneName`). |
| `content/OSD-656-v2/LSDS-64_Multiplex_urine.immune.AlamarPanel_SUBMITTED.xlsx` | Single sheet (`SpaceX_urine`, 4,466 long-format rows = 203 targets × 22 samples) with the same NPQ and percent-normalized data. |
| `content/OSD-656-v2/metadata/s_OSD-656.txt` | ISA-Tab study sample metadata (crew IDs, sex, timepoints, spaceflight phase). |
| `content/OSD-656-v2/metadata/a_OSD-656_immunoassay_multiplex_alamar biosciences.txt` | Assay metadata (Alamar NULISA-seq 200plex v1 Inflammation Panel, 203 targets; confirms `Raw Data File = Not Available`). |
| `content/OSD-656-v2/metadata/i_Investigation.txt` | Investigation overview and NULISAseq NPQ normalization protocol description. |

> **Note:** No raw sequencing counts or QC tables are present in `OSD-656-v2/`.

### Primary Matrix Inspection (`LSDS-64_Multiplex_urine.immune.AlamarPanel_TRANSFORMED.csv`)

- **Shape & Orientation:** **22 rows × 407 columns** — **samples are already rows** and protein metrics are columns (**no transpose needed**).
  - Column `0`: `Sample Name`
  - Odd columns (`1, 3, ..., 405`): **203 NPQ concentration columns** (log2 scale, range `0.0`–`22.38`)
  - Even columns (`2, 4, ..., 406`): **203 percent-normalized columns** (`100 × NPQ / subject_preflight_mean(NPQ)`, verified to `< 1e-7`)
- **Data Types & Missing Values:**
  - **NPQ sub-matrix (`22 × 203`):** `202` `float64` + `1` `int64` (`c1qa_concentration_npq`, which is `0` across all 22 samples → zero variance). **0 `NaN`s, 0 `Inf`s.** `133` cells (`2.98%`) are `0.0` (likely below limit of detection).
  - **Percent-normalized sub-matrix (`22 × 203`):** `203` `float64`, **52 `NaN`s and 4 `Inf` values** (`il17c_percent_normalized_value` for `C002`/`C004` at `R+45`/`R+82` where pre-flight mean was `0`).
- **Critical Upstream CSV Header Quirks:**
  1. **UTF-8 BOM:** Column `0` starts with `\ufeffSample Name` — must be loaded with `encoding="utf-8-sig"`.
  2. **Two blank headers:** Column `2` (`activin_a_percent_normalized_value`) and column `214` (`il1rl1_percent_normalized_value`) are unnamed (`""`).
  3. **Mislabeled NPQ column:** Column `213` is erroneously labeled `il1rl1_percent_normalized_value`, even though its values (`1.39`–`5.72`) are **`il1rl1_concentration_npq`** (confirmed via the pre-flight baseline formula against column `214`). Filtering naively by `.endswith("_concentration_npq")` would silently drop `IL1RL1` (yielding 202 instead of 203 targets).
  4. **Special character in column name:** `ifna1;_ifna13_concentration_npq` contains a `;`, which should be sanitized (`ifna1_ifna13_concentration_npq`) before exporting feature names to Rust/C.

### Metadata Inspection (`metadata/s_OSD-656.txt`)

- **Shape:** **22 rows × 27 tab-separated columns**.
- **Exact Columns (27):**
  1. `Source Name`
  2. `Sample Name`
  3. `Characteristics[Organism]`
  4. `Term Source REF`
  5. `Term Accession Number`
  6. `Characteristics[Sex]`
  7. `Term Source REF`
  8. `Term Accession Number`
  9. `Factor Value[Time]`
  10. `Unit`
  11. `Term Source REF`
  12. `Term Accession Number`
  13. `Factor Value[Spaceflight]`
  14. `Term Source REF`
  15. `Term Accession Number`
  16. `Characteristics[Material Type]`
  17. `Term Source REF`
  18. `Term Accession Number`
  19. `Protocol REF`
  20. `Protocol REF`
  21. `Parameter Value[Sample Preservation Method]`
  22. `Term Source REF`
  23. `Term Accession Number`
  24. `Parameter Value[Sample Storage Temperature]`
  25. `Unit`
  26. `Term Source REF`
  27. `Term Accession Number`

  *(Note: repeated ISA-Tab ontology columns auto-suffix when read with `pandas`.)*

- **Sample ID Format:** `{CrewID}_urine_{TimeCode}` (e.g., `C001_urine_L-92`, `C004_urine_R+82`). **Exact 22/22 1:1 match** (and identical row order) with `TRANSFORMED.csv`.
- **Crew / Subjects (`Source Name`):** 4 astronauts — `C001` (Male, 4 samples), `C002` (Female, 6 samples), `C003` (Female, 6 samples), `C004` (Male, 6 samples).
- **Timepoints (`Factor Value[Time]`) & Flight Phase (`Factor Value[Spaceflight]`):**
  - `Launch minus 92` (`pre-flight`): 4 samples
  - `Launch minus 44` (`pre-flight`): 4 samples
  - `Launch minus 3` (`pre-flight`): 3 samples (`C001` missing)
  - `Return plus 1` (`post-flight`): 3 samples (`C001` missing)
  - `Return plus 45` (`post-flight`): 4 samples
  - `Return plus 82` (`post-flight`): 4 samples

| Subject | Sex | `L-92` (pre) | `L-44` (pre) | `L-3` (pre) | `R+1` (post) | `R+45` (post) | `R+82` (post) | Pre / Post |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `C001` | Male | 1 | 1 | 0 | 0 | 1 | 1 | 2 / 2 |
| `C002` | Female | 1 | 1 | 1 | 1 | 1 | 1 | 3 / 3 |
| `C003` | Female | 1 | 1 | 1 | 1 | 1 | 1 | 3 / 3 |
| `C004` | Male | 1 | 1 | 1 | 1 | 1 | 1 | 3 / 3 |
| **Total** | | **4** | **4** | **3** | **3** | **4** | **4** | **11 / 11** |

---

## 3. Proposed Data Join & Modeling Setup

### 1. Extract Clean Feature Matrix (`X`) — No Transpose Needed
- Load `LSDS-64_Multiplex_urine.immune.AlamarPanel_TRANSFORMED.csv` with `encoding="utf-8-sig"`.
- Select `Sample Name` + the **203 odd-indexed NPQ columns** (`iloc[:, 1::2]`), explicitly fixing column `213` (`il1rl1_percent_normalized_value` → `il1rl1_concentration_npq`) and sanitizing `;` in `ifna1;_ifna13_concentration_npq`.
- **Exclude all `*_percent_normalized_value` columns:** they are divided by each subject's pre-flight mean (leaking the `pre-flight` label into features) and contain `NaN`/`Inf`.
- Cast `X` to `float64` and drop zero-variance columns (`c1qa_concentration_npq`), yielding a clean **`22 × 202`** matrix with zero missing values.

### 2. Join with Metadata on `Sample Name`
- Load `metadata/s_OSD-656.txt` with `sep="\t"`, retaining `["Sample Name", "Source Name", "Characteristics[Sex]", "Factor Value[Time]", "Factor Value[Spaceflight]"]`.
- Perform an inner merge on `"Sample Name"` with `validate="one_to_one"`.

### 3. Target Label (`y`) & Small-Sample Strategy (`n = 22, p = 202`)
- **Recommended Target:** Binary `y` from `Factor Value[Spaceflight]` (`pre-flight` = `0`, `post-flight` = `1`), giving a balanced **11 vs. 11** split. *(A 3-class split separating acute `R+1` [n=3] from recovery `R+45`/`R+82` [n=8] is biologically interesting, but `n=3` is too small for reliable decision-tree splits.)*
- **Validation:** Use **Leave-One-Group-Out (LOGO) CV grouped by `Source Name`** (4 folds, holding out one astronaut at a time) so the model is tested on an unseen crew member rather than memorizing individual baseline signatures across repeated samples.
- **Overfitting & STM32 Footprint Control:** Run feature selection (e.g., `SelectKBest` / Mann–Whitney or univariate F-score / top-`k` with `k = 5–15`) **strictly inside each CV fold** via a scikit-learn `Pipeline`, followed by a shallow `DecisionTreeClassifier(max_depth=2..3, min_samples_leaf=2..3)`. Once validated, refit on the selected minimal biomarker subset so `m2cgen` emits a compact, zero-dependency Rust/C function suitable for STM32.
