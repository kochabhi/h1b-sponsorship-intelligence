# H-1B Talent Market Intelligence Platform

A data product that helps international job seekers find employers that actually sponsor H-1B visas for their
kind of role. It turns the U.S. Department of Labor's raw LCA disclosure files into a clean employer × role
dataset, clusters employers into sponsorship segments, and matches an uploaded resume to the employers and roles
with the strongest filing history.

MS capstone project (MKT 7970, MS in Marketing Analytics & Insights). The full proposal is in `Project_Plan.docx`.

## At a glance

| | |
|---|---|
| Source data | DOL OFLC LCA disclosure files: 28 quarterly Excel files, fiscal years 2021–2025 |
| Final dataset | 2,134,582 employer × occupation × job-title rows · 255,099 employers · 57 states and territories |
| Semantic index | 1,043,046 distinct role texts embedded with `all-MiniLM-L6-v2` (384-dim) |
| Segmentation | K-Means: employers clustered into 5 sponsorship segments |
| Engine | DuckDB over Parquet (no database server), Streamlit + Plotly front end, Docker |

## The app

Three tabs, with sidebar filters for worksite state, role family, cluster, minimum filings, wage range and result count:

- **Resume Match:** upload a PDF/DOCX/TXT resume. The app extracts the text and ranks employers and historical
  H-1B roles by semantic similarity using the stored embeddings, falling back to live sentence-transformer
  scoring and then TF-IDF if needed. Results show filings, wages and the employer's sponsorship segment.
- **Market Intel:** employer leaderboard, wage benchmarks by occupation (SOC), wage premium, worksite geography,
  filings by year and case-status mix.
- **Cluster View:** what defines each employer segment (scale, wages, breadth) with its top employers,
  occupations and states.

## Pipeline

The notebooks in `notebooks/` build everything the app reads (see `notebooks/README.md` for the run order):

| # | Notebook | Purpose |
|---|---|---|
| 01 | data inventory and preview | inspect the very large OFLC Excel files without loading them fully into memory |
| 02 | schema drift and mapping | reconcile column changes across fiscal years into one canonical schema |
| 03 | ETL staging | convert each Excel file to Parquet |
| 04 | canonicalization and core features | clean, typed master dataset |
| 05 | normalization and standardization | normalized employer names, SOC codes and wage units |
| 06 | final artifact and stored embeddings | employer × role aggregates, K-Means clusters, dominant state, role embeddings |
| 07 | analytics marts and validation | small app-facing marts plus end-to-end checks |

## Run it

The production Parquet files (several hundred MB) are **not committed**. To rebuild them, download the LCA
disclosure files from the [DOL OFLC performance data page](https://www.dol.gov/agencies/eta/foreign-labor/performance),
set `H1B_STAGED_PARQUET` to a working folder, and run notebooks 01–07. They write to `artifacts/`.

```bash
pip install -r requirements.txt
streamlit run app.py            # http://localhost:8501

# or with Docker
docker build -t h1b-platform .
docker run -p 8501:8501 h1b-platform
```

## Repository layout

```
app.py              Streamlit application
notebooks/          ETL, normalization, clustering, embeddings, marts (01-07) + shared path helper
artifacts/          generated Parquet outputs (git-ignored)
Dockerfile          container entrypoint
Project_Plan.docx   capstone proposal and architecture
```
