# Dataset documentation

This document describes the FedMed-AI data lanes. The default generated records are
**synthetic** and follow the UCI Cleveland heart-disease schema. Phase 9 also supports an
explicitly supplied local Pima CSV for research runs; no dataset is downloaded automatically.
Nothing here is clinically validated or diagnostic.

## Scope and dependencies

The data lane lives in `backend/app/data/**` and uses only the Python standard library plus the
shared Pydantic schemas in `backend/app/schemas/**`. It deliberately does not depend on pandas,
NumPy or scikit-learn, so it runs in the current scaffold virtual environment. Downstream model
lanes may use the scientific dependencies declared in `pyproject.toml`.

## Phase 9 research datasets

`backend/app/research/datasets.py` provides an explicit research loader that is separate from the
API dataset registry:

- `synthetic`: deterministic rows generated from the configured seed and row count.
- `pima`: a local CSV supplied through `--pima-csv` or `load_pima_csv(path)`.

The Pima loader maps standard eight-feature/outcome headers to `pregnancies`, `glucose`,
`blood_pressure`, `skin_thickness`, `insulin`, `bmi`, `diabetes_pedigree`, `age` and `target`.
Zeros in glucose, blood pressure, skin thickness, insulin and BMI are treated as missing
sentinels. The raw CSV SHA-256 hash is stored as dataset version/hash metadata, and the file is
never downloaded or modified.

`prepare_research_dataset()` creates the holdout before partitioning, fits median imputation on
training rows only, rejects exact train/test and cross-client duplicates, and produces IID or
label-skew client partitions with sample counts and class distributions. Pima data is not
registered as an API dataset and no row content is sent to agents or the tracker.

## Feature contract

The canonical feature order is the UCI Cleveland order:

| Column | Type | Range | Role | Description |
| --- | --- | --- | --- | --- |
| `age` | `int64` | 29–77 | numerical | Simulated age in years. |
| `sex` | `int64` | 0–1 | categorical | Simulated binary sex code. |
| `cp` | `int64` | 0–3 | categorical | Simulated chest-pain category code. |
| `trestbps` | `int64` | 94–200 | numerical | Simulated resting blood pressure. |
| `chol` | `int64` | 126–564 | numerical | Simulated serum cholesterol. |
| `fbs` | `int64` | 0–1 | categorical | Simulated fasting blood sugar code. |
| `restecg` | `int64` | 0–2 | categorical | Simulated resting ECG category. |
| `thalach` | `int64` | 71–202 | numerical | Simulated maximum heart rate. |
| `exang` | `int64` | 0–1 | categorical | Simulated exercise-induced angina code. |
| `oldpeak` | `float64` | 0.0–6.2 | numerical | Simulated ST depression, one decimal place. |
| `slope` | `int64` | 0–2 | categorical | Simulated slope category. |
| `ca` | `int64` | 0–4 | categorical | Simulated vessel-count code. |
| `thal` | `int64` | 1–3 | categorical | Simulated thalassemia category code. |
| `target` | `int64` | 0–1 | target | Simulated binary label. |

These definitions are instantiated as shared `FeatureSchema` objects in
`backend/app/data/schema.py`. Their canonical JSON is hashed into `SCHEMA_HASH`, which is stored
in `DatasetMetadata.schema_hash`. `row_id` is a metadata column used for stable split tracking;
it is not a feature and is excluded from validation counts.

## Deterministic generation

`generate_synthetic_dataset(row_count=3000, seed=42)` produces rows with a local
`random.Random(seed)` generator. Each call with the same arguments returns byte-for-byte equal
Python data. Categorical codes are drawn from fixed probability tables; continuous values are
drawn from clipped normal or gamma distributions. A deterministic latent log-odds score combines
the features, is centered, and is converted to a probability with an intercept targeting roughly
46% positive labels. The label is then drawn with the same seeded generator. This creates a
learnable but noisy signal for experiments; it is not a clinical risk model.

Duplicate feature rows are rejected at generation time. The default dataset therefore has no
exact duplicates, no missing cells and no invalid values.

## Quality checks

`build_data_quality_report(rows, dataset_id)` returns the shared `DataQualityReport` model:

- **Schema validation**: required columns, observed dtypes, integer-valued checks, declared
  ranges, finite numeric values, and unique integer `row_id` values. Missing cells are recorded
  per column and are invalid because every feature has `missing_allowed=False`.
- **Missing values**: reported as `missing_values_total` and a `Finding` with per-column counts.
- **Invalid values**: recorded in `invalid_values_total` and `ColumnProfile.invalid_count`.
- **Duplicates**: exact feature/label duplicates are counted and reported as a medium finding.
- **Outliers**: `detect_outliers` applies the 1.5×IQR rule only to continuous features
  (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`). Categorical codes are excluded because a rare
  code is not an outlier. Outliers are reported but do not by themselves invalidate the schema.
- **Class balance**: a medium finding is emitted if the minority class is below 20%.
- **Timestamps**: `created_at` is fixed to `SYNTHETIC_EPOCH` so reports are reproducible.

For strict callers, `validate_dataset(rows, raise_on_error=True)` raises `DataQualityError` with
structured details. Agents receive only these reports and metadata, never patient rows.

## Split, partitions and leakage checks

`split_train_test(rows, test_size=0.2, seed=42)` creates a deterministic stratified holdout.
The test set is held out before any partition or preprocessing decision.

`partition_dataset(rows, strategy, seed=42, test_size=0.2)` splits first, then partitions **only**
the training rows into `ClientId.HOSPITAL_A`, `HOSPITAL_B` and `HOSPITAL_C`:

- `PartitionStrategy.IID`: within each class, row ids are shuffled and assigned round-robin to
  the three hospitals. Client sizes differ by at most two rows and class rates stay similar.
- `PartitionStrategy.NON_IID`: a label-skew quota allocates approximately
  `global_positive_rate ± 0.22` to Hospital A and C respectively, with Hospital B left near the
  global rate. Rates are clipped to 0.10–0.90 and largest-remainder allocation guarantees every
  training row is assigned exactly once. The skew is deterministic for a fixed seed.

`assert_no_split_leakage` verifies:

1. train and test `row_id` sets are disjoint;
2. client partitions are pairwise disjoint and exactly cover the training rows;
3. no exact feature-value tuple appears in both train and test;
4. no exact feature-value tuple appears in two different clients.

`fit_feature_standardizer(train_rows)` fits means/scales from training rows only;
`feature_matrix(rows, standardizer)` transforms rows without fitting. Model lanes should fit any
other preprocessor on training rows only and evaluate on the holdout only at the end.

## Artifacts

`generate_dataset_artifacts()` writes the following layout under `backend/datasets/`, which is
gitignored:

```
backend/datasets/
  heart_disease_synthetic.csv
  heart_disease_synthetic_train.csv
  heart_disease_synthetic_test.csv
  data_quality_report.json
  dataset_metadata.json
  feature_schema.json
  partitions/
    iid/
      hospital_a.csv
      hospital_b.csv
      hospital_c.csv
      partition_metadata.json
    non_iid/
      hospital_a.csv
      hospital_b.csv
      hospital_c.csv
      partition_metadata.json
```

Every CSV has `row_id` as its first column. `read_rows_csv()` restores declared integer/float
dtypes and converts empty cells to `None`. `ensure_dataset_artifacts()` reuses existing files
only when the dataset id, seed, test size and strategy metadata match; otherwise it regenerates
them deterministically.

`PartitionMetadata` contains per-client sample counts, class distributions and feature means,
which are safe structured summaries for later reporting. It never contains patient rows.

## Typical use

```python
from backend.app.data import (
    PartitionStrategy,
    build_data_quality_report,
    dataset_id_for,
    ensure_dataset_artifacts,
    feature_matrix,
    fit_feature_standardizer,
    load_partition_artifacts,
    load_quality_report,
    partition_dataset,
)

paths = ensure_dataset_artifacts()
quality = load_quality_report()
result = load_partition_artifacts(strategy=PartitionStrategy.NON_IID)

train_rows = result.train_rows()
scaler = fit_feature_standardizer(train_rows)
x_train, y_train = feature_matrix(train_rows, scaler)
x_test, y_test = feature_matrix(result.test, scaler)
```

`partition_dataset()` can also be called directly on in-memory generated rows. Do not pass test
rows to `partition_train()` or to any preprocessor fitting function.

## Verification

From the repository root:

```bash
.venv/bin/pytest -q
.venv/bin/ruff check backend
```

Phase 2 tests cover deterministic generation, schema/range checks, quality findings, stratified
splitting, IID/non-IID coverage, skew, duplicate/index leakage rejection, artifact round trips and
train-only scaling.

## Limitations

- The default dataset is simulated on one local machine; it is not real hospital data.
- The optional Pima CSV is supplied by the caller and is not a clinical validation cohort.
- Non-IID behavior is deterministic label skew, not a clinical or temporal distribution shift.
- FL clients are simulated partitions, not privacy-preserving integrations.
- No performance metric is claimed here; all later metrics must be computed from real runs.
