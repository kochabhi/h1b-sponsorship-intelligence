# H-1B Platform Notebooks

## Run Order

You can run notebooks from any directory - they auto-detect the project root via `_paths.py`.

| # | Notebook                                        | When to run                                    |
|---|-------------------------------------------------|-----------------------------------------------|
| 01 | `01_data_inventory_and_preview.ipynb`          | One-time EDA on the raw XLSX folder            |
| 02 | `02_schema_drift_and_mapping.ipynb`            | One-time - produces canonical-mapping CSVs     |
| 03 | `03_etl_staging_xlsx_to_parquet.ipynb`         | One-time ingest - XLSX -> per-file parquet     |
| 04 | `04_canonicalization_and_core_features.ipynb`  | **Every refresh** - builds clean parquet       |
| 05 | `05_normalization_and_standardization.ipynb`   | **Every refresh** - normalized employer/SOC    |
| 06 | `06_final_artifact_and_stored_embeddings.ipynb`| **Every refresh** - clusters + embeddings      |
| 07 | `07_analytics_marts_and_validation.ipynb`      | **Every refresh** - app marts + validation     |

Notebooks 01-03 only need to be rerun when a new fiscal year's XLSX is downloaded.
Notebooks 04-07 are the actual refresh pipeline.

## Paths

All paths come from `notebooks/_paths.py`.  Override defaults with env vars:

```powershell
$env:H1B_PROJECT_DIR = "D:\github\H1B_Platform"
$env:H1B_STAGED_PARQUET = "D:\H1B_data_stage\parquet"
```

Defaults:

- `PROJECT_DIR`        - auto-detected (walks up from notebook CWD for `app.py`).
- `STAGED_PARQUET_DIR` - `D:\H1B_data_stage\parquet`
- All outputs land in `<PROJECT_DIR>/artifacts/`.

## Core Outputs

- `artifacts/h1b_master_clean.parquet`          (notebook 04)
- `artifacts/h1b_master_normalized.parquet`     (notebook 05)
- `artifacts/final_h1b_data_normalized.parquet` (notebook 06 - main app file)
- `artifacts/role_embedding_lookup.parquet`     (notebook 06 - MiniLM embeddings)
- `artifacts/marts/*.parquet`                   (notebook 07)

## Important Notes

- **No `h1b_master_raw.parquet` anymore** - notebook 04 reads the staged per-file parquets directly with DuckDB's `union_by_name=True`, saving several GB and one full materialization pass.
- **Notebook 06 streams embeddings** - it never loads all embeddings into RAM; a `pyarrow.ParquetWriter` appends one chunk at a time using a `fixed_size_list<float32, 384>` schema.
- **When inspecting parquets** always use DuckDB with `LIMIT` or `USING SAMPLE N ROWS`.  The clean parquet has >10M rows - do not call `pd.read_parquet(...)` without filters.
