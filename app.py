"""H-1B Talent Market Intelligence - Streamlit app (v2).

Improvements over v1:
- Sidebar filters: worksite state, role family, cluster, min filings, wage range, result count.
- Plotly charts with a consistent palette instead of plain st.bar_chart / st.line_chart.
- Uses `dominant_state`, `avg_wage_premium`, `first_filing_year`, `last_filing_year` columns
  produced by notebook 06.
- Match-percent coloring in results table via pandas Styler.
- Handles the new fixed_size_list<float32, 384> embedding parquet format.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import math
import re
import zipfile

import duckdb
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
except Exception:  # pragma: no cover
    px = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer = None
    cosine_similarity = None

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    import matplotlib  # noqa: F401 - required for pandas Styler.background_gradient
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
FINAL_PARQUET_PATH = ARTIFACTS_DIR / "final_h1b_data_normalized.parquet"
CLEAN_PARQUET_PATH = ARTIFACTS_DIR / "h1b_master_clean.parquet"
EMBEDDING_LOOKUP_PATH = ARTIFACTS_DIR / "role_embedding_lookup.parquet"
MARTS_DIR = ARTIFACTS_DIR / "marts"

# Consistent palette across all plots
PALETTE = [
    "#0f766e",  # teal
    "#f59e0b",  # amber
    "#082f49",  # navy
    "#b91c1c",  # crimson
    "#7c3aed",  # violet
    "#0284c7",  # sky
    "#65a30d",  # lime
    "#c2410c",  # orange
]

STOPWORDS = {
    "the", "and", "with", "for", "from", "that", "this", "have", "has", "you",
    "your", "will", "into", "using", "use", "used", "our", "their", "they",
    "them", "job", "jobs", "role", "roles", "work", "worked", "resume", "cv",
    "experience", "professional", "summary", "responsible", "including",
    "skills", "skill", "years", "year", "team", "strong", "good", "ability",
}

EMPLOYER_SUFFIXES = {
    "inc", "inc.", "llc", "l.l.c", "corp", "corp.", "corporation", "company",
    "co", "co.", "limited", "ltd", "ltd.", "pllc", "lp", "llp", "holdings",
}

ROLE_FAMILY_PATTERNS = [
    ("data_engineering", ["data engineer", "etl", "databricks", "snowflake", "pipeline", "warehouse", "spark"]),
    ("analytics", ["analytics", "analyst", "bi ", "business intelligence", "reporting", "tableau", "power bi"]),
    ("data_science", ["data scientist", "machine learning", "ml ", "ai ", "artificial intelligence", "model"]),
    ("software_engineering", ["software engineer", "developer", "backend", "frontend", "full stack", "api"]),
    ("cloud_platform", ["cloud", "azure", "aws", "gcp", "devops", "platform"]),
]

ROLE_FAMILY_LABELS = {
    "data_engineering": "Data Engineering / Warehousing",
    "analytics": "Analytics / BI",
    "data_science": "Data Science / Machine Learning",
    "software_engineering": "Software Engineering",
    "cloud_platform": "Cloud / Platform Engineering",
    "other": "General Technical Roles",
}


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(251, 191, 36, 0.18), transparent 32%),
                radial-gradient(circle at top right, rgba(14, 116, 144, 0.20), transparent 28%),
                linear-gradient(180deg, #f8fafc 0%, #ecfeff 45%, #fefce8 100%);
        }
        html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
        h1, h2, h3 {
            font-family: 'Space Grotesk', sans-serif;
            letter-spacing: -0.02em;
            color: #082f49;
        }
        .hero-card {
            padding: 1.5rem 1.6rem;
            border-radius: 20px;
            background: linear-gradient(135deg, #082f49 0%, #0f766e 58%, #f59e0b 100%);
            color: #f8fafc;
            box-shadow: 0 18px 50px rgba(8, 47, 73, 0.20);
            margin-bottom: 1rem;
        }
        .metric-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(255,255,255,0.90);
            border: 1px solid rgba(8,47,73,0.08);
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
            height: 100%;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f0fdfa 0%, #fef3c7 100%);
        }
        .pill {
            display: inline-block;
            padding: 0.15rem 0.65rem;
            margin: 0.1rem 0.2rem 0.1rem 0;
            border-radius: 999px;
            background: rgba(15, 118, 110, 0.12);
            color: #0f766e;
            font-size: 0.78rem;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, accent: str = "#082f49") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div style="font-size:0.78rem;color:#475569;text-transform:uppercase;letter-spacing:0.08em;">{label}</div>
            <div style="font-size:1.6rem;font-weight:700;color:{accent};margin-top:0.35rem;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Cached data loaders
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_model():
    if SentenceTransformer is None:
        return None
    try:
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def get_final_columns() -> set[str]:
    con = duckdb.connect()
    try:
        return set(
            con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(FINAL_PARQUET_PATH)])
            .df()["column_name"]
            .tolist()
        )
    finally:
        con.close()


@st.cache_resource(show_spinner=False)
def get_embedding_lookup() -> dict[str, np.ndarray]:
    """Role-text -> 384-dim embedding.  Cached as a resource (shared across
    sessions/reruns) to avoid re-materializing ~1.5 GB of float32 every time
    the resume form re-runs.  Returns a dict for O(1) keyed lookup and to
    skip the expensive np.vstack of the whole 1M-row matrix on every query."""
    if not EMBEDDING_LOOKUP_PATH.exists():
        return {}
    df = pd.read_parquet(EMBEDDING_LOOKUP_PATH, columns=["role_text", "role_embedding"])
    if df.empty:
        return {}
    # Materialize once, into a dict of float32 arrays.
    out: dict[str, np.ndarray] = {}
    texts = df["role_text"].to_numpy()
    embeds = df["role_embedding"].to_numpy()
    for t, e in zip(texts, embeds):
        if t and t not in out:
            out[t] = np.asarray(e, dtype=np.float32)
    return out


@st.cache_data(show_spinner=False)
def get_dataset_stats() -> pd.DataFrame:
    con = duckdb.connect()
    try:
        return con.execute(
            """
            SELECT
                COUNT(*)                             AS rows,
                COUNT(DISTINCT employer_name_clean)  AS employers,
                COUNT(DISTINCT soc_code)             AS soc_codes,
                COUNT(DISTINCT employer_cluster)     AS clusters,
                AVG(avg_wage_annualized)             AS avg_wage
            FROM read_parquet(?)
            """,
            [str(FINAL_PARQUET_PATH)],
        ).df()
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def get_filter_domains() -> dict:
    """Distinct values for sidebar filters (states, clusters, role families)."""
    cols = get_final_columns()
    has_state = "dominant_state" in cols
    has_cluster = "employer_cluster" in cols

    con = duckdb.connect()
    try:
        states = (
            con.execute(
                "SELECT DISTINCT dominant_state FROM read_parquet(?) "
                "WHERE dominant_state IS NOT NULL AND dominant_state <> '' "
                "ORDER BY dominant_state",
                [str(FINAL_PARQUET_PATH)],
            )
            .df()["dominant_state"]
            .tolist()
            if has_state
            else []
        )
        clusters = (
            sorted(
                con.execute(
                    "SELECT DISTINCT employer_cluster FROM read_parquet(?) "
                    "WHERE employer_cluster IS NOT NULL",
                    [str(FINAL_PARQUET_PATH)],
                )
                .df()["employer_cluster"]
                .tolist()
            )
            if has_cluster
            else []
        )
        filings_max = int(
            con.execute(
                "SELECT MAX(filings) AS m FROM read_parquet(?)",
                [str(FINAL_PARQUET_PATH)],
            ).df()["m"].iloc[0]
            or 100
        )
        # Year range (from last_filing_year on the final parquet, or fall back to clean parquet).
        yr_row = con.execute(
            "SELECT MIN(first_filing_year) AS lo, MAX(last_filing_year) AS hi "
            "FROM read_parquet(?) "
            "WHERE first_filing_year IS NOT NULL AND last_filing_year IS NOT NULL",
            [str(FINAL_PARQUET_PATH)],
        ).df()
        lo = int(yr_row["lo"].iloc[0]) if not yr_row["lo"].isna().all() else 2016
        hi = int(yr_row["hi"].iloc[0]) if not yr_row["hi"].isna().all() else 2025
    finally:
        con.close()
    return {
        "states": states,
        "clusters": [int(c) for c in clusters],
        "role_families": list(ROLE_FAMILY_LABELS.values()),
        "filings_max": filings_max,
        "year_min": lo,
        "year_max": hi,
    }


@st.cache_data(show_spinner=False)
def get_overview_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect()
    try:
        employers = con.execute(
            """
            SELECT
                employer_name_clean AS employer,
                COUNT(*)                            AS role_entries,
                COUNT(DISTINCT soc_code)            AS unique_roles,
                ROUND(AVG(avg_wage_annualized), 0)  AS avg_wage,
                ROUND(AVG(avg_wage_annualized - avg_prevailing_wage_annualized), 0) AS avg_wage_premium
            FROM read_parquet(?)
            GROUP BY employer_name_clean
            ORDER BY role_entries DESC
            LIMIT 100
            """,
            [str(FINAL_PARQUET_PATH)],
        ).df()
        roles = con.execute(
            """
            SELECT
                soc_code,
                COALESCE(soc_title, 'Unmapped SOC') AS soc_title,
                COUNT(*)                           AS entries,
                COUNT(DISTINCT employer_name_clean) AS employers,
                ROUND(AVG(avg_wage_annualized), 0) AS avg_wage
            FROM read_parquet(?)
            WHERE soc_code IS NOT NULL
            GROUP BY soc_code, COALESCE(soc_title, 'Unmapped SOC')
            ORDER BY entries DESC
            LIMIT 40
            """,
            [str(FINAL_PARQUET_PATH)],
        ).df()
        clusters = con.execute(
            """
            SELECT
                employer_cluster AS cluster,
                COUNT(*)                           AS role_entries,
                COUNT(DISTINCT employer_name_clean) AS employers,
                ROUND(AVG(avg_wage_annualized), 0) AS avg_wage
            FROM read_parquet(?)
            GROUP BY employer_cluster
            ORDER BY employer_cluster
            """,
            [str(FINAL_PARQUET_PATH)],
        ).df()
        return employers, roles, clusters
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def get_market_intel_tables(
    year_range: tuple[int, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not CLEAN_PARQUET_PATH.exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    year_clause = ""
    if year_range:
        y_lo, y_hi = int(year_range[0]), int(year_range[1])
        year_clause = f" AND filing_year BETWEEN {y_lo} AND {y_hi} "
    con = duckdb.connect()
    try:
        states = con.execute(
            f"""
            SELECT worksite_state,
                   COUNT(*)                           AS filings,
                   COUNT(DISTINCT employer_name_clean) AS employers,
                   ROUND(AVG(wage_annualized), 0)     AS avg_wage
            FROM read_parquet(?)
            WHERE worksite_state IS NOT NULL {year_clause}
            GROUP BY worksite_state
            ORDER BY filings DESC
            LIMIT 25
            """,
            [str(CLEAN_PARQUET_PATH)],
        ).df()
        years = con.execute(
            f"""
            SELECT filing_year                            AS received_year,
                   COUNT(*)                               AS filings,
                   ROUND(AVG(wage_annualized), 0)         AS avg_wage
            FROM read_parquet(?)
            WHERE filing_year IS NOT NULL {year_clause}
            GROUP BY filing_year
            ORDER BY received_year
            """,
            [str(CLEAN_PARQUET_PATH)],
        ).df()
        premium_roles = con.execute(
            f"""
            SELECT soc_code,
                   COALESCE(soc_title, 'Unmapped SOC')  AS soc_title,
                   COUNT(*)                              AS filings,
                   ROUND(AVG(wage_annualized), 0)        AS avg_wage,
                   ROUND(AVG(prevailing_wage_annualized), 0) AS avg_prevailing_wage,
                   ROUND(AVG(wage_annualized - prevailing_wage_annualized), 0) AS avg_wage_premium
            FROM read_parquet(?)
            WHERE soc_code IS NOT NULL
              AND wage_annualized IS NOT NULL
              AND prevailing_wage_annualized IS NOT NULL {year_clause}
            GROUP BY soc_code, COALESCE(soc_title, 'Unmapped SOC')
            HAVING COUNT(*) >= 25
            ORDER BY avg_wage_premium DESC
            LIMIT 25
            """,
            [str(CLEAN_PARQUET_PATH)],
        ).df()
        statuses = con.execute(
            f"""
            SELECT case_status, COUNT(*) AS filings
            FROM read_parquet(?)
            WHERE case_status IS NOT NULL {year_clause}
            GROUP BY case_status
            ORDER BY filings DESC
            LIMIT 15
            """,
            [str(CLEAN_PARQUET_PATH)],
        ).df()
        return states, years, premium_roles, statuses
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def get_soc_title_map() -> dict[str, str]:
    if not CLEAN_PARQUET_PATH.exists():
        return {}
    con = duckdb.connect()
    try:
        df = con.execute(
            """
            WITH ranked AS (
                SELECT soc_code, soc_title,
                       ROW_NUMBER() OVER (PARTITION BY soc_code
                                          ORDER BY COUNT(*) DESC, soc_title) AS rn
                FROM read_parquet(?)
                WHERE soc_code IS NOT NULL AND soc_title IS NOT NULL
                GROUP BY soc_code, soc_title
            )
            SELECT soc_code, soc_title FROM ranked WHERE rn = 1
            """,
            [str(CLEAN_PARQUET_PATH)],
        ).df()
    finally:
        con.close()
    return dict(zip(df["soc_code"], df["soc_title"]))


# ----------------------------------------------------------------------------
# Styler helper (graceful fallback if matplotlib is absent)
# ----------------------------------------------------------------------------
def safe_styler(
    df: pd.DataFrame,
    gradient_cols: list[tuple[str, str]] | None = None,
    fmt: dict | None = None,
):
    """Return a pandas Styler with background_gradient applied, OR the raw df
    if matplotlib is not installed (background_gradient hard-requires it).
    gradient_cols is a list of (column, cmap) tuples, e.g. [('match_percent', 'YlGn')]."""
    if df is None or df.empty:
        return df
    if not HAS_MATPLOTLIB:
        # Return a plain df; Streamlit will still render numeric formats via column_config
        # but format dict via pandas styler is not available without matplotlib.
        return df
    styler = df.style
    for col, cmap in (gradient_cols or []):
        if col in df.columns:
            if col == "match_percent" or col == "best_match":
                styler = styler.background_gradient(subset=[col], cmap=cmap, vmin=0, vmax=100)
            else:
                styler = styler.background_gradient(subset=[col], cmap=cmap)
    if fmt:
        styler = styler.format({k: v for k, v in fmt.items() if k in df.columns})
    return styler


# ----------------------------------------------------------------------------
# Cluster detail loader
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_cluster_detail(cluster_id: int) -> dict[str, pd.DataFrame]:
    """For a given employer cluster, return top employers / SOC codes / states."""
    con = duckdb.connect()
    try:
        employers = con.execute(
            """
            SELECT employer_name_clean AS employer,
                   SUM(filings)                      AS total_filings,
                   COUNT(DISTINCT soc_code)          AS distinct_socs,
                   ROUND(AVG(avg_wage_annualized),0) AS avg_wage,
                   ROUND(AVG(avg_wage_annualized - avg_prevailing_wage_annualized),0) AS avg_wage_premium
            FROM read_parquet(?)
            WHERE employer_cluster = ?
            GROUP BY employer_name_clean
            ORDER BY total_filings DESC
            LIMIT 25
            """,
            [str(FINAL_PARQUET_PATH), int(cluster_id)],
        ).df()
        socs = con.execute(
            """
            SELECT soc_code,
                   COALESCE(soc_title, 'Unmapped SOC')  AS soc_title,
                   SUM(filings)                         AS total_filings,
                   COUNT(DISTINCT employer_name_clean)  AS employers,
                   ROUND(AVG(avg_wage_annualized),0)    AS avg_wage
            FROM read_parquet(?)
            WHERE employer_cluster = ? AND soc_code IS NOT NULL
            GROUP BY soc_code, COALESCE(soc_title, 'Unmapped SOC')
            ORDER BY total_filings DESC
            LIMIT 20
            """,
            [str(FINAL_PARQUET_PATH), int(cluster_id)],
        ).df()
        states = con.execute(
            """
            SELECT dominant_state AS state,
                   SUM(filings)                        AS total_filings,
                   COUNT(DISTINCT employer_name_clean) AS employers
            FROM read_parquet(?)
            WHERE employer_cluster = ? AND dominant_state IS NOT NULL
            GROUP BY dominant_state
            ORDER BY total_filings DESC
            LIMIT 15
            """,
            [str(FINAL_PARQUET_PATH), int(cluster_id)],
        ).df()
        return {"employers": employers, "socs": socs, "states": states}
    finally:
        con.close()


# ----------------------------------------------------------------------------
# Cluster description
# ----------------------------------------------------------------------------
def describe_cluster(row: pd.Series, cluster_summary: pd.DataFrame) -> tuple[str, str]:
    filings_rank = row["role_entries"] >= cluster_summary["role_entries"].quantile(0.75)
    wage_rank = row["avg_wage"] >= cluster_summary["avg_wage"].quantile(0.75)
    employer_rank = row["employers"] >= cluster_summary["employers"].quantile(0.75)
    if filings_rank and wage_rank:
        return "Power Sponsors", "Large-volume employers with strong compensation signals."
    if filings_rank:
        return "Scaled Sponsors", "High-activity employers that repeatedly sponsor across many roles."
    if wage_rank:
        return "Premium Sponsors", "Smaller but higher-paying employers that can be attractive targets."
    if employer_rank:
        return "Broad Market", "Clusters with many employers and wider variety in opportunity quality."
    return "Selective Sponsors", "Niche employers with narrower role concentration."


# ----------------------------------------------------------------------------
# Resume helpers
# ----------------------------------------------------------------------------
def extract_resume_text(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    suffix = Path(uploaded_file.name).suffix.lower()
    raw = uploaded_file.read()
    uploaded_file.seek(0)
    if suffix == ".txt":
        return raw.decode("utf-8", errors="ignore")
    if suffix == ".pdf" and PdfReader is not None:
        reader = PdfReader(BytesIO(raw))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        with zipfile.ZipFile(BytesIO(raw)) as zf:
            xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        text = re.sub(r"</w:p>", "\n", xml)
        text = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", text)
    return raw.decode("utf-8", errors="ignore")


def extract_keywords(text: str, limit: int = 12) -> list[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\+\#\.\-]{1,}", text.lower())
    counts: dict[str, int] = {}
    for token in tokens:
        if token in STOPWORDS or len(token) < 3:
            continue
        counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [token for token, _ in ranked[:limit]]


def normalize_employer_name(name: str) -> str:
    if not name:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", name.upper())
    parts = [p for p in cleaned.split() if p.lower() not in EMPLOYER_SUFFIXES]
    return " ".join(parts).strip()


def infer_role_family(text: str) -> str:
    lowered = f" {text.lower()} "
    for family, patterns in ROLE_FAMILY_PATTERNS:
        if any(p in lowered for p in patterns):
            return family
    return "other"


def get_display_soc_title(job_title: str, soc_title: str) -> str:
    combined = f"{job_title or ''} | {soc_title or ''}"
    family = infer_role_family(combined)
    family_label = ROLE_FAMILY_LABELS.get(family, "General Technical Roles")
    suspicious = {
        ("data_engineering", "statisticians"),
        ("data_engineering", "database administrators"),
        ("data_engineering", "database architects"),
        ("analytics", "statisticians"),
    }
    soc_lower = (soc_title or "").strip().lower()
    if (family, soc_lower) in suspicious or not soc_title or soc_title == "Unmapped SOC":
        return family_label
    return soc_title


# ----------------------------------------------------------------------------
# Candidate pool loader (with filters)
# ----------------------------------------------------------------------------
def load_candidate_pool(
    cluster_filter: list[int],
    state_filter: list[str],
    min_filings: int,
    min_avg_wage: int,
    limit: int,
    year_range: tuple[int, int] | None = None,
) -> pd.DataFrame:
    final_cols = get_final_columns()
    has_role_text = "role_text" in final_cols
    has_state = "dominant_state" in final_cols
    has_premium = "avg_wage_premium" in final_cols
    has_years = "first_filing_year" in final_cols and "last_filing_year" in final_cols

    conditions = [f"filings >= {min_filings}"]
    if cluster_filter:
        conditions.append(
            "employer_cluster IN (" + ", ".join(str(int(c)) for c in cluster_filter) + ")"
        )
    if state_filter and has_state:
        quoted = ", ".join("'" + s.replace("'", "''") + "'" for s in state_filter)
        conditions.append(f"dominant_state IN ({quoted})")
    if min_avg_wage > 0:
        conditions.append(f"avg_wage_annualized >= {min_avg_wage}")
    # A role is "active" in [year_min, year_max] if its first..last span overlaps it.
    if year_range and has_years:
        y_lo, y_hi = int(year_range[0]), int(year_range[1])
        conditions.append(f"first_filing_year <= {y_hi} AND last_filing_year >= {y_lo}")
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    per_soc_limit = max(6, math.ceil(limit / 250))
    role_text_select = "role_text," if has_role_text else ""
    state_select = "dominant_state," if has_state else "CAST(NULL AS VARCHAR) AS dominant_state,"
    premium_select = (
        "avg_wage_premium,"
        if has_premium
        else "(avg_wage_annualized - avg_prevailing_wage_annualized) AS avg_wage_premium,"
    )

    query = f"""
        SELECT
            employer_name_clean,
            soc_code,
            COALESCE(soc_title, 'Unmapped SOC') AS soc_title,
            COALESCE(job_title, 'Unknown Title') AS job_title,
            {role_text_select}
            {state_select}
            filings,
            avg_wage_annualized,
            avg_prevailing_wage_annualized,
            {premium_select}
            employer_cluster
        FROM (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY COALESCE(soc_code, 'UNKNOWN')
                    ORDER BY filings DESC, avg_wage_annualized DESC
                ) AS soc_rank
            FROM read_parquet(?)
            WHERE {where_clause}
        )
        WHERE soc_rank <= {per_soc_limit}
        ORDER BY filings DESC, avg_wage_annualized DESC
        LIMIT {limit}
    """
    con = duckdb.connect()
    try:
        df = con.execute(query, [str(FINAL_PARQUET_PATH)]).df()
    finally:
        con.close()

    if df.empty:
        return df

    soc_map = get_soc_title_map()
    df["soc_title"] = df.apply(
        lambda row: soc_map.get(row["soc_code"], row["soc_title"])
        if pd.isna(row["soc_title"]) or row["soc_title"] in ("", "Unmapped SOC", None)
        else row["soc_title"],
        axis=1,
    )
    df["normalized_employer"] = df["employer_name_clean"].fillna("").apply(normalize_employer_name)
    if "role_text" not in df.columns:
        df["role_text"] = (
            df["job_title"].fillna("") + " | "
            + df["soc_title"].fillna("") + " | "
            + df["soc_code"].fillna("")
        )
    df["role_family"] = df["role_text"].apply(infer_role_family)
    df["display_soc_title"] = df.apply(
        lambda row: get_display_soc_title(row["job_title"], row["soc_title"]), axis=1
    )
    df["role_text"] = (
        df["job_title"].fillna("") + " | "
        + df["display_soc_title"].fillna("") + " | "
        + df["soc_code"].fillna("")
    )
    return df


# ----------------------------------------------------------------------------
# Matching
# ----------------------------------------------------------------------------
def keyword_overlap_scores(resume_text: str, role_texts: list[str]) -> pd.Series:
    resume_terms = set(extract_keywords(resume_text, limit=40))
    if not resume_terms:
        return pd.Series([0.0] * len(role_texts), dtype=float)
    scores = []
    for text in role_texts:
        role_terms = set(extract_keywords(text, limit=20))
        if not role_terms:
            scores.append(0.0)
            continue
        overlap = len(resume_terms & role_terms)
        scores.append(overlap / max(len(role_terms), 1))
    return pd.Series(scores, dtype=float)


def keyword_presence_scores(keywords: list[str], role_texts: list[str]) -> pd.Series:
    if not keywords:
        return pd.Series([0.0] * len(role_texts), dtype=float)
    lowered = [t.lower() for t in role_texts]
    scores = []
    for text in lowered:
        hits = sum(1 for k in keywords if k.lower() in text)
        scores.append(hits / max(len(keywords), 1))
    return pd.Series(scores, dtype=float)


def build_match_reason(row: pd.Series) -> str:
    reasons = []
    if row.get("family_boost", 0) >= 1:
        reasons.append("strong role-family fit")
    if row.get("semantic_score", 0) >= 0.45:
        reasons.append("high semantic similarity")
    if row.get("keyword_score", 0) >= 0.18:
        reasons.append("keyword overlap")
    if row.get("wage_premium", 0) > 10000:
        reasons.append("above-prevailing wages")
    if row.get("filings", 0) >= 50:
        reasons.append("repeat sponsor")
    return ", ".join(reasons[:3]) if reasons else "general profile fit"


def compute_similarity_scores(
    resume_text: str, candidates: pd.DataFrame, role_family_filter: list[str] | None = None
) -> tuple[pd.DataFrame, str]:
    if candidates.empty or not resume_text.strip():
        return candidates, "none"

    backend = "tfidf"
    model = get_model()
    role_texts = candidates["role_text"].fillna("").tolist()
    keywords = extract_keywords(resume_text, limit=16)
    preferred_families = {infer_role_family(resume_text)}
    preferred_families.update(infer_role_family(k) for k in keywords)
    preferred_families.discard("other")

    if model is not None and cosine_similarity is not None:
        try:
            resume_embedding = model.encode([resume_text], show_progress_bar=False)
            lookup = get_embedding_lookup()
            if lookup:
                # PERF: only stack embeddings for role_texts actually in the
                # candidate pool (typically 5-25k rows) instead of the full
                # ~1M-row lookup.  Prevents OOM/crash on low-RAM machines.
                unique_texts = list({t for t in role_texts if t})
                hit_texts = [t for t in unique_texts if t in lookup]
                if hit_texts:
                    matrix = np.vstack([lookup[t] for t in hit_texts])
                    sims = cosine_similarity(resume_embedding, matrix).flatten()
                    score_map = dict(zip(hit_texts, sims.astype(float)))
                else:
                    score_map = {}
                similarity = (
                    candidates["role_text"].map(score_map).fillna(0.0).to_numpy()
                )
                backend = "stored-embeddings"
            else:
                role_embeddings = model.encode(role_texts, show_progress_bar=False)
                similarity = cosine_similarity(resume_embedding, role_embeddings).flatten()
                backend = "sentence-transformer"
        except Exception:
            if TfidfVectorizer is not None and cosine_similarity is not None:
                vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
                matrix = vec.fit_transform([resume_text] + role_texts)
                similarity = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
            else:
                similarity = keyword_overlap_scores(resume_text, role_texts)
                backend = "keyword-overlap"
    elif TfidfVectorizer is not None and cosine_similarity is not None:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
        matrix = vec.fit_transform([resume_text] + role_texts)
        similarity = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    else:
        similarity = keyword_overlap_scores(resume_text, role_texts)
        backend = "keyword-overlap"

    scored = candidates.copy()
    scored["semantic_score"] = similarity
    scored["keyword_score"] = keyword_presence_scores(keywords, role_texts)
    scored["family_boost"] = scored["role_family"].apply(
        lambda f: 1.0 if f in preferred_families else 0.0
    )

    max_filings = max(float(scored["filings"].max()), 1.0)
    wage_delta = (scored["avg_wage_annualized"] - scored["avg_prevailing_wage_annualized"]).fillna(0)
    wage_span = max(float(wage_delta.max() - wage_delta.min()), 1.0)
    scored["wage_premium"] = wage_delta
    scored["opportunity_score"] = (
        scored["semantic_score"] * 0.68
        + scored["keyword_score"] * 0.12
        + scored["family_boost"] * 0.10
        + (scored["filings"] / max_filings) * 0.06
        + ((wage_delta - wage_delta.min()) / wage_span) * 0.04
    )
    scored["match_percent"] = (scored["opportunity_score"] * 100).round(1)
    scored = scored.sort_values(["opportunity_score", "filings"], ascending=[False, False])

    # Role-family filter from the sidebar (applied after scoring so the pool stays diverse).
    if role_family_filter:
        scored = scored[scored["display_soc_title"].isin(role_family_filter)]

    # Dedup by (employer, job_title, soc_code) to avoid repeats.
    deduped = (
        scored.groupby(["normalized_employer", "job_title", "soc_code"], as_index=False)
        .agg(
            employer_name_clean=("employer_name_clean", "first"),
            soc_title=("soc_title", "first"),
            display_soc_title=("display_soc_title", "first"),
            dominant_state=("dominant_state", "first"),
            filings=("filings", "max"),
            avg_wage_annualized=("avg_wage_annualized", "mean"),
            avg_prevailing_wage_annualized=("avg_prevailing_wage_annualized", "mean"),
            employer_cluster=("employer_cluster", "first"),
            semantic_score=("semantic_score", "max"),
            keyword_score=("keyword_score", "max"),
            family_boost=("family_boost", "max"),
            wage_premium=("wage_premium", "mean"),
            opportunity_score=("opportunity_score", "max"),
        )
        .sort_values(["opportunity_score", "filings"], ascending=[False, False])
        .reset_index(drop=True)
    )
    deduped["match_percent"] = (deduped["opportunity_score"] * 100).round(1)
    deduped["match_reason"] = deduped.apply(build_match_reason, axis=1)
    return deduped, backend


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------
def plot_bar(df: pd.DataFrame, x: str, y: str, title: str, color: str = PALETTE[0]):
    if px is None or df.empty:
        st.bar_chart(df.set_index(x)[y] if not df.empty else df)
        return
    fig = px.bar(df, x=x, y=y, title=title, color_discrete_sequence=[color])
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_title=None,
        yaxis_title=None,
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_line(df: pd.DataFrame, x: str, y_cols: list[str], title: str):
    if px is None or df.empty:
        st.line_chart(df.set_index(x)[y_cols] if not df.empty else df)
        return
    long = df.melt(id_vars=[x], value_vars=y_cols, var_name="metric", value_name="value")
    fig = px.line(
        long, x=x, y="value", color="metric", markers=True, title=title,
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------
st.set_page_config(page_title="H-1B Talent Market Intelligence", layout="wide")
inject_styles()

st.markdown(
    """
    <div class="hero-card">
        <div style="font-size:0.9rem; text-transform:uppercase; letter-spacing:0.12em; opacity:0.82;">AI-first H-1B discovery</div>
        <h1 style="margin:0.35rem 0 0.6rem 0; color:#f8fafc;">Match a resume to sponsoring employers, roles, and wage opportunities</h1>
        <div style="max-width:920px; font-size:1.02rem; line-height:1.55;">
            Upload a resume, turn it into a semantic profile, and rank likely H-1B opportunities by role similarity,
            sponsorship volume, employer clusters, and wage competitiveness.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not FINAL_PARQUET_PATH.exists():
    st.error(
        f"Missing final parquet: {FINAL_PARQUET_PATH}\n\n"
        "Run notebooks 04 -> 05 -> 06 -> 07 first."
    )
    st.stop()

stats = get_dataset_stats()
if stats.empty:
    st.error("Unable to read the final parquet.")
    st.stop()

domains = get_filter_domains()

# --------------------- Sidebar filters ---------------------
with st.sidebar:
    st.markdown("### Filters")
    selected_clusters = st.multiselect(
        "Employer clusters", domains["clusters"], default=domains["clusters"]
    )
    selected_states = st.multiselect(
        "Worksite state (dominant)", domains["states"], default=[]
    )
    selected_role_families = st.multiselect(
        "Role family", domains["role_families"], default=[]
    )
    min_filings = st.slider(
        "Minimum historic filings per role",
        min_value=1, max_value=max(500, min(domains["filings_max"], 5000)),
        value=1, step=1,
    )
    min_avg_wage = st.slider(
        "Minimum avg annual wage ($)",
        min_value=0, max_value=400_000, value=0, step=5_000,
    )
    year_lo = int(domains.get("year_min", 2016))
    year_hi = int(domains.get("year_max", 2025))
    if year_lo >= year_hi:
        year_hi = year_lo + 1
    selected_years = st.slider(
        "Filing year range",
        min_value=year_lo, max_value=year_hi,
        value=(year_lo, year_hi), step=1,
    )
    top_matches = st.slider("Match rows to show", 10, 500, 100, 10)
    candidate_limit = st.slider(
        "Candidate pool size (larger = slower, broader)",
        min_value=2_000, max_value=25_000, value=10_000, step=1_000,
    )
    st.markdown("---")
    st.caption("Tip: clear a filter to widen results. State/role-family filters apply to the matches table.")

# --------------------- KPIs ---------------------
metric_cols = st.columns(4)
with metric_cols[0]:
    render_metric_card("Employer-role rows", f"{int(stats['rows'].iloc[0]):,}", "#0f766e")
with metric_cols[1]:
    render_metric_card("Unique employers", f"{int(stats['employers'].iloc[0]):,}", "#082f49")
with metric_cols[2]:
    render_metric_card("SOC codes", f"{int(stats['soc_codes'].iloc[0]):,}", "#f59e0b")
with metric_cols[3]:
    render_metric_card("Avg annual wage", f"${stats['avg_wage'].iloc[0]:,.0f}", "#7c3aed")

resume_tab, market_tab, cluster_tab = st.tabs(["Resume Match", "Market Intel", "Cluster View"])

# --------------------- Resume tab ---------------------
with resume_tab:
    left, right = st.columns([1.1, 1.6], gap="large")
    with left:
        st.subheader("Upload Resume")
        uploaded_file = st.file_uploader(
            "Supported formats: PDF, DOCX, TXT", type=["pdf", "docx", "txt"]
        )
        manual_resume = st.text_area(
            "Or paste resume text", height=240,
            placeholder="Paste resume text here if you do not want to upload a file.",
        )
        resume_text = manual_resume.strip()
        if uploaded_file is not None:
            extracted = extract_resume_text(uploaded_file).strip()
            if extracted:
                resume_text = extracted
                st.success(f"Loaded text from {uploaded_file.name}")

        if resume_text:
            kw = extract_keywords(resume_text)
            st.caption("Detected skill and role cues")
            if kw:
                st.markdown(
                    " ".join(f"<span class='pill'>{k}</span>" for k in kw),
                    unsafe_allow_html=True,
                )
            else:
                st.write("No strong keywords detected yet.")
        else:
            st.info("Upload a resume or paste text to generate AI matches.")

    with right:
        st.subheader("Best Matches")
        if resume_text:
            with st.spinner("Ranking employers and roles for this resume..."):
                candidates = load_candidate_pool(
                    cluster_filter=selected_clusters,
                    state_filter=selected_states,
                    min_filings=min_filings,
                    min_avg_wage=min_avg_wage,
                    limit=candidate_limit,
                    year_range=selected_years,
                )
                results, backend = compute_similarity_scores(
                    resume_text, candidates, role_family_filter=selected_role_families
                )

            if results.empty:
                st.warning(
                    "No matches with the current filters. Clear state/role-family filters "
                    "or reduce the minimum filings."
                )
            else:
                st.caption(
                    f"Semantic backend: **{backend}**  |  pool of up to "
                    f"{candidate_limit:,} rows  |  showing top {min(len(results), top_matches):,}"
                )
                if backend == "keyword-overlap":
                    st.warning(
                        "Using the lightweight fallback matcher. "
                        "Install `scikit-learn` and `sentence-transformers` for stronger matching."
                    )
                display_cols = [
                    "match_percent", "employer_name_clean", "job_title", "soc_code",
                    "display_soc_title", "dominant_state", "filings",
                    "avg_wage_annualized", "wage_premium", "employer_cluster",
                    "match_reason",
                ]
                renamed = results[display_cols].head(top_matches).rename(
                    columns={
                        "employer_name_clean": "employer",
                        "display_soc_title": "role_family",
                        "dominant_state": "state",
                        "avg_wage_annualized": "avg_wage",
                        "employer_cluster": "cluster",
                        "match_reason": "why_matched",
                    }
                )
                st.dataframe(
                    safe_styler(
                        renamed,
                        gradient_cols=[("match_percent", "YlGn"), ("wage_premium", "RdYlGn")],
                        fmt={
                            "match_percent": "{:.1f}",
                            "avg_wage": "${:,.0f}",
                            "wage_premium": "${:,.0f}",
                            "filings": "{:,}",
                        },
                    ),
                    use_container_width=True, hide_index=True, height=620,
                )

                top_employers = (
                    results.head(500)
                    .groupby("employer_name_clean", as_index=False)
                    .agg(
                        best_match=("match_percent", "max"),
                        roles=("job_title", "count"),
                        avg_wage=("avg_wage_annualized", "mean"),
                        top_state=("dominant_state", lambda s: s.dropna().mode().iat[0] if not s.dropna().empty else None),
                    )
                    .sort_values(["best_match", "roles"], ascending=[False, False])
                    .head(40)
                )
                st.subheader("Employer Shortlist")
                st.dataframe(
                    safe_styler(
                        top_employers,
                        gradient_cols=[("best_match", "YlGn")],
                        fmt={"best_match": "{:.1f}", "avg_wage": "${:,.0f}"},
                    ),
                    use_container_width=True, hide_index=True, height=440,
                )
        else:
            st.markdown(
                """
                ### How this works
                1. Upload or paste your resume.
                2. The app extracts skills, turns the resume into a 384-dim embedding, and
                   compares it to pre-computed embeddings of every historical (employer, role) combination.
                3. The ranked result is your personalized list of H-1B-sponsoring employers
                   whose hiring profile matches your background.

                Use the **sidebar** to narrow by cluster, worksite state, role family, minimum filings,
                or minimum wage.
                """
            )

# --------------------- Market tab ---------------------
with market_tab:
    st.subheader("Market Intelligence")
    st.caption(f"Year filter applied: **{selected_years[0]} \u2013 {selected_years[1]}**")
    top_employers_df, top_roles_df, cluster_summary = get_overview_tables()
    states_df, years_df, premium_roles_df, statuses_df = get_market_intel_tables(
        year_range=selected_years
    )

    col_a, col_b = st.columns([1.15, 1.0], gap="large")
    with col_a:
        st.markdown("**Top sponsoring employers**")
        st.dataframe(top_employers_df, use_container_width=True, hide_index=True, height=420)
    with col_b:
        st.markdown("**Most active role families**")
        plot_bar(
            top_roles_df.head(15), x="soc_code", y="entries",
            title="Top role families (by filings)", color=PALETTE[0],
        )
        st.dataframe(top_roles_df, use_container_width=True, hide_index=True, height=260)

    st.divider()
    col_c, col_d = st.columns(2, gap="large")
    with col_c:
        st.markdown("**Top worksite states**")
        if not states_df.empty:
            plot_bar(states_df.head(15), x="worksite_state", y="filings",
                     title="Filings by worksite state", color=PALETTE[1])
            st.dataframe(states_df, use_container_width=True, hide_index=True, height=300)
        else:
            st.info("State-level market intel needs `h1b_master_clean.parquet`.")
    with col_d:
        st.markdown("**Year-over-year filing trend**")
        if not years_df.empty:
            plot_line(years_df, x="received_year", y_cols=["filings", "avg_wage"],
                      title="Filings and avg wage by year")
            st.dataframe(years_df, use_container_width=True, hide_index=True, height=300)
        else:
            st.info("Year trend data needs `h1b_master_clean.parquet`.")

    st.divider()
    col_e, col_f = st.columns([1.05, 0.95], gap="large")
    with col_e:
        st.markdown("**Highest wage-premium role families**")
        if not premium_roles_df.empty:
            st.dataframe(
                safe_styler(
                    premium_roles_df,
                    gradient_cols=[("avg_wage_premium", "RdYlGn")],
                    fmt={
                        "avg_wage": "${:,.0f}",
                        "avg_prevailing_wage": "${:,.0f}",
                        "avg_wage_premium": "${:,.0f}",
                    },
                ),
                use_container_width=True, hide_index=True, height=420,
            )
        else:
            st.info("Wage premium detail is not available in the compact file alone.")
    with col_f:
        st.markdown("**Case status mix**")
        if not statuses_df.empty:
            plot_bar(statuses_df, x="case_status", y="filings",
                     title="Case status distribution", color=PALETTE[4])
            st.dataframe(statuses_df, use_container_width=True, hide_index=True, height=220)
        else:
            st.info("Case-status detail is not available in the compact file alone.")

# --------------------- Cluster tab ---------------------
with cluster_tab:
    st.subheader("Employer Cluster Signals")
    _, _, cluster_summary = get_overview_tables()
    st.markdown(
        """
        Clusters turn a huge employer list into strategy. Employers are grouped by scale, role
        diversity, and compensation so you can target: high-volume sponsors, premium-wage sponsors,
        or more selective niche employers.
        """
    )
    plot_bar(cluster_summary, x="cluster", y="employers",
             title="Employers per cluster", color=PALETTE[2])

    cluster_profiles = cluster_summary.copy()
    cluster_profiles[["cluster_label", "cluster_help"]] = cluster_profiles.apply(
        lambda row: pd.Series(describe_cluster(row, cluster_summary)), axis=1
    )
    st.dataframe(cluster_profiles, use_container_width=True, hide_index=True)

    selected_cluster = st.selectbox("Explore cluster", cluster_profiles["cluster"].tolist())
    chosen = cluster_profiles.loc[cluster_profiles["cluster"] == selected_cluster].iloc[0]
    info_col1, info_col2 = st.columns([0.9, 1.3], gap="large")
    with info_col1:
        render_metric_card("Cluster label", chosen["cluster_label"], "#0f766e")
        render_metric_card("Employers", f"{int(chosen['employers']):,}", "#082f49")
        render_metric_card("Avg wage", f"${chosen['avg_wage']:,.0f}", "#f59e0b")
    with info_col2:
        st.markdown(f"**How this cluster helps**  \n{chosen['cluster_help']}")
        st.markdown(
            f"""
            **What it means in practice**

            Cluster `{int(chosen['cluster'])}` contains about `{int(chosen['employers']):,}` employers
            and `{int(chosen['role_entries']):,}` employer-role observations. Use it to focus on a segment
            that matches your strategy: broad sponsor coverage, stronger pay, or a more selective shortlist.
            """
        )

    # --- Per-cluster drill-down: top employers / SOCs / states ------------
    st.divider()
    detail = get_cluster_detail(int(chosen["cluster"]))
    st.markdown(f"### Inside cluster `{int(chosen['cluster'])}`")
    d1, d2 = st.columns([1.2, 1.0], gap="large")
    with d1:
        st.markdown("**Top employers in this cluster**")
        if not detail["employers"].empty:
            st.dataframe(
                safe_styler(
                    detail["employers"],
                    gradient_cols=[("total_filings", "YlGn"), ("avg_wage_premium", "RdYlGn")],
                    fmt={
                        "total_filings": "{:,}",
                        "avg_wage": "${:,.0f}",
                        "avg_wage_premium": "${:,.0f}",
                    },
                ),
                use_container_width=True, hide_index=True, height=420,
            )
        else:
            st.info("No employers found for this cluster.")
    with d2:
        st.markdown("**Top SOC codes in this cluster**")
        if not detail["socs"].empty:
            plot_bar(
                detail["socs"].head(10), x="soc_code", y="total_filings",
                title="Top SOC codes (by filings)", color=PALETTE[3],
            )
            st.dataframe(
                safe_styler(
                    detail["socs"],
                    gradient_cols=[("total_filings", "YlGn")],
                    fmt={"total_filings": "{:,}", "avg_wage": "${:,.0f}"},
                ),
                use_container_width=True, hide_index=True, height=260,
            )
        else:
            st.info("No SOC codes found for this cluster.")
    st.markdown("**Top worksite states in this cluster**")
    if not detail["states"].empty:
        plot_bar(
            detail["states"], x="state", y="total_filings",
            title="Filings by state", color=PALETTE[5],
        )
        st.dataframe(
            safe_styler(
                detail["states"],
                gradient_cols=[("total_filings", "YlGn")],
                fmt={"total_filings": "{:,}"},
            ),
            use_container_width=True, hide_index=True, height=260,
        )
    else:
        st.info("No state data for this cluster.")

    st.caption(f"Parquet source: {FINAL_PARQUET_PATH}")
