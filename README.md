# H-1B Talent Market Intelligence Platform

Production-ready Streamlit application for H-1B sponsorship benchmarking, market intelligence, employer clustering, and AI-assisted resume matching.

This repository follows the architecture described in `Project_Plan.docx`:

- offline ETL and normalization
- precomputed production parquet artifacts
- Streamlit application for local use or Docker deployment

## Production Files

The root of this repository is the production app.

- `app.py`: Streamlit application
- `requirements.txt`: runtime dependencies
- `Dockerfile`: Docker deployment entrypoint
- `.dockerignore`: Docker build exclusions
- `artifacts/final_h1b_data_normalized.parquet`: compact normalized employer-role dataset with cluster labels
- `artifacts/role_embedding_lookup.parquet`: stored semantic vectors keyed by normalized role text
- `artifacts/h1b_master_clean.parquet`: richer cleaned filing-level dataset used for market-intelligence views

## Local Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Docker Run

```powershell
docker build -t h1b-platform .
docker run -p 8501:8501 h1b-platform
```

Then open `http://localhost:8501`.

## What The App Does

- ranks sponsoring employers and historical H-1B role patterns from an uploaded resume
- shows employer sponsorship benchmarks and wage signals
- surfaces worksite, year, case-status, and wage-premium market views
- explains employer clusters so users can target sponsor segments strategically

## Data Notes

- The production app reads only local repository artifacts and no external drive paths.
- The normalized final parquet is the primary application dataset.
- Resume matching uses stored embeddings from `role_embedding_lookup.parquet` when present.
- If the lookup file is missing, the app falls back to runtime sentence-transformer scoring, then TF-IDF similarity if needed.

## Repository Scope

Kept in the repository:

- the production app
- the notebook pipeline used to create the datasets
- the final production artifacts used by the app
- the project plan document

Removed or excluded from production:

- temporary notebook junk files
- local virtual environments and editor settings
- staging outputs used only during ETL
- duplicate deployment bundles
- stale legacy artifact references
