# H-1B Platform Notebooks

Run notebooks in this order for a full refresh:

1. `01_data_inventory_and_preview.ipynb`
2. `02_schema_drift_and_mapping.ipynb`
3. `03_etl_staging_xlsx_to_parquet.ipynb`
4. `04_canonicalization_and_core_features.ipynb`
5. `05_normalization_and_standardization.ipynb`
6. `06_final_artifact_and_stored_embeddings.ipynb`
7. `07_analytics_marts_and_validation.ipynb`

## Pipeline Design

This notebook chain is now structured as a real refresh pipeline:

- `01`: raw file inventory and safe preview
- `02`: schema profiling and canonical field mapping
- `03`: raw staging from XLSX to parquet
- `04`: filing-level canonical clean dataset
- `05`: normalization of employer names, SOC codes, and role labels
- `06`: final production artifact plus stored role-embedding lookup
- `07`: marts refresh and end-to-end validation

## Core Outputs

- `artifacts/h1b_master_raw.parquet`
- `artifacts/h1b_master_clean.parquet`
- `artifacts/h1b_master_normalized.parquet`
- `artifacts/final_h1b_data_normalized.parquet`
- `artifacts/role_embedding_lookup.parquet`
- `artifacts/marts/*.parquet`

## Important Notes

- Notebook 05 intentionally runs before notebook 06 so embeddings are generated from normalized data.
- Notebook 06 is the production artifact build and stored-embedding generation step.
- Notebook 07 is the final validation and marts refresh step.
- If the raw data folder moves, update the `DATA_DIR` cell in notebooks 01 to 03.
