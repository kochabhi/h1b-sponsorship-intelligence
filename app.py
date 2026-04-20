from io import BytesIO
from pathlib import Path
import math
import re
import zipfile

import duckdb
import pandas as pd
import streamlit as st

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


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
FINAL_PARQUET_PATH = ARTIFACTS_DIR / "final_h1b_data_normalized.parquet"
CLEAN_PARQUET_PATH = ARTIFACTS_DIR / "h1b_master_clean.parquet"
EMBEDDING_LOOKUP_PATH = ARTIFACTS_DIR / "role_embedding_lookup.parquet"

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
        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', sans-serif;
        }
        h1, h2, h3 {
            font-family: 'Space Grotesk', sans-serif;
            letter-spacing: -0.02em;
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
            background: rgba(255,255,255,0.84);
            border: 1px solid rgba(8,47,73,0.08);
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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
        cols = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(FINAL_PARQUET_PATH)]).df()["column_name"].tolist()
    finally:
        con.close()
    return set(cols)


@st.cache_data(show_spinner=False)
def get_embedding_lookup() -> pd.DataFrame:
    if not EMBEDDING_LOOKUP_PATH.exists():
        return pd.DataFrame(columns=["role_text", "role_embedding"])
    return pd.read_parquet(EMBEDDING_LOOKUP_PATH, columns=["role_text", "role_embedding"])


@st.cache_data(show_spinner=False)
def get_dataset_stats() -> pd.DataFrame:
    con = duckdb.connect()
    try:
        return con.execute(
            """
            SELECT
                COUNT(*) AS rows,
                COUNT(DISTINCT employer_name_clean) AS employers,
                COUNT(DISTINCT soc_code) AS soc_codes,
                COUNT(DISTINCT employer_cluster) AS clusters,
                AVG(avg_wage_annualized) AS avg_wage
            FROM read_parquet(?)
            """,
            [str(FINAL_PARQUET_PATH)],
        ).df()
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def get_overview_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect()
    try:
        employers = con.execute(
            """
            SELECT
                employer_name_clean AS employer,
                COUNT(*) AS role_entries,
                COUNT(DISTINCT soc_code) AS unique_roles,
                ROUND(AVG(avg_wage_annualized), 0) AS avg_wage,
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
                COUNT(*) AS entries,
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
                COUNT(*) AS role_entries,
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
def get_market_intel_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not CLEAN_PARQUET_PATH.exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    con = duckdb.connect()
    try:
        states = con.execute(
            """
            SELECT
                worksite_state,
                COUNT(*) AS filings,
                COUNT(DISTINCT employer_name_clean) AS employers,
                ROUND(AVG(wage_annualized), 0) AS avg_wage
            FROM read_parquet(?)
            WHERE worksite_state IS NOT NULL
            GROUP BY worksite_state
            ORDER BY filings DESC
            LIMIT 20
            """,
            [str(CLEAN_PARQUET_PATH)],
        ).df()

        years = con.execute(
            """
            SELECT
                EXTRACT(YEAR FROM TRY_CAST(received_date AS DATE)) AS received_year,
                COUNT(*) AS filings,
                ROUND(AVG(wage_annualized), 0) AS avg_wage
            FROM read_parquet(?)
            WHERE TRY_CAST(received_date AS DATE) IS NOT NULL
            GROUP BY EXTRACT(YEAR FROM TRY_CAST(received_date AS DATE))
            ORDER BY received_year
            """,
            [str(CLEAN_PARQUET_PATH)],
        ).df()

        premium_roles = con.execute(
            """
            SELECT
                soc_code,
                COALESCE(soc_title, 'Unmapped SOC') AS soc_title,
                COUNT(*) AS filings,
                ROUND(AVG(wage_annualized), 0) AS avg_wage,
                ROUND(AVG(prevailing_wage_annualized), 0) AS avg_prevailing_wage,
                ROUND(AVG(wage_annualized - prevailing_wage_annualized), 0) AS avg_wage_premium
            FROM read_parquet(?)
            WHERE soc_code IS NOT NULL
              AND wage_annualized IS NOT NULL
              AND prevailing_wage_annualized IS NOT NULL
            GROUP BY soc_code, COALESCE(soc_title, 'Unmapped SOC')
            HAVING COUNT(*) >= 25
            ORDER BY avg_wage_premium DESC
            LIMIT 25
            """,
            [str(CLEAN_PARQUET_PATH)],
        ).df()

        statuses = con.execute(
            """
            SELECT
                case_status,
                COUNT(*) AS filings
            FROM read_parquet(?)
            WHERE case_status IS NOT NULL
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
            WITH ranked_titles AS (
                SELECT
                    soc_code,
                    soc_title,
                    COUNT(*) AS title_count,
                    ROW_NUMBER() OVER (
                        PARTITION BY soc_code
                        ORDER BY COUNT(*) DESC, soc_title
                    ) AS rn
                FROM read_parquet(?)
                WHERE soc_code IS NOT NULL
                  AND soc_title IS NOT NULL
                GROUP BY soc_code, soc_title
            )
            SELECT soc_code, soc_title
            FROM ranked_titles
            WHERE rn = 1
            """,
            [str(CLEAN_PARQUET_PATH)],
        ).df()
    finally:
        con.close()
    return dict(zip(df["soc_code"], df["soc_title"]))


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
    return "Selective Sponsors", "Niche employers with narrower role concentration and lower observed volume."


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
    counts = {}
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
    parts = [part for part in cleaned.split() if part.lower() not in EMPLOYER_SUFFIXES]
    return " ".join(parts).strip()


def infer_role_family(text: str) -> str:
    lowered = f" {text.lower()} "
    for family, patterns in ROLE_FAMILY_PATTERNS:
        if any(pattern in lowered for pattern in patterns):
            return family
    return "other"


def get_display_soc_title(job_title: str, soc_title: str) -> str:
    combined = f"{job_title or ''} | {soc_title or ''}"
    family = infer_role_family(combined)
    family_label = ROLE_FAMILY_LABELS.get(family, "General Technical Roles")

    suspicious_pairs = {
        ("data_engineering", "statisticians"),
        ("data_engineering", "database administrators"),
        ("data_engineering", "database architects"),
        ("analytics", "statisticians"),
    }
    soc_lower = (soc_title or "").strip().lower()
    if (family, soc_lower) in suspicious_pairs or not soc_title or soc_title in ("Unmapped SOC",):
        return family_label
    return soc_title


def escape_sql_like(value: str) -> str:
    return value.replace("'", "''")


def load_candidate_pool(keywords: list[str], cluster_filter: list[int], min_filings: int, limit: int) -> pd.DataFrame:
    final_columns = get_final_columns()
    has_role_text = "role_text" in final_columns
    conditions = [f"filings >= {min_filings}"]
    if cluster_filter:
        cluster_values = ", ".join(str(int(c)) for c in cluster_filter)
        conditions.append(f"employer_cluster IN ({cluster_values})")
    where_clause = " AND ".join(conditions) if conditions else "1=1"
    per_soc_limit = max(6, math.ceil(limit / 250))
    role_text_select = "role_text," if has_role_text else ""
    query = f"""
        SELECT
            employer_name_clean,
            soc_code,
            COALESCE(soc_title, 'Unmapped SOC') AS soc_title,
            COALESCE(job_title, 'Unknown Title') AS job_title,
            {role_text_select}
            filings,
            avg_wage_annualized,
            avg_prevailing_wage_annualized,
            employer_cluster
        FROM (
            SELECT
                employer_name_clean,
                soc_code,
                soc_title,
                job_title,
                filings,
                avg_wage_annualized,
                avg_prevailing_wage_annualized,
                employer_cluster,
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
    if not df.empty:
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
                df["job_title"].fillna("")
                + " | "
                + df["soc_title"].fillna("")
                + " | "
                + df["soc_code"].fillna("")
            )
        df["role_family"] = df["role_text"].apply(infer_role_family)
        df["display_soc_title"] = df.apply(
            lambda row: get_display_soc_title(row["job_title"], row["soc_title"]),
            axis=1,
        )
        df["role_text"] = (
            df["job_title"].fillna("")
            + " | "
            + df["display_soc_title"].fillna("")
            + " | "
            + df["soc_code"].fillna("")
        )
    return df


def compute_similarity_scores(resume_text: str, candidates: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    if candidates.empty or not resume_text.strip():
        return candidates, "none"

    backend = "tfidf"
    model = get_model()
    role_texts = candidates["role_text"].fillna("").tolist()
    keywords = extract_keywords(resume_text, limit=16)
    preferred_families = {infer_role_family(resume_text)}
    preferred_families.update(infer_role_family(keyword) for keyword in keywords)
    preferred_families.discard("other")

    if model is not None and cosine_similarity is not None:
        try:
            resume_embedding = model.encode([resume_text], show_progress_bar=False)
            lookup_df = get_embedding_lookup()
            if not lookup_df.empty:
                unique_lookup = lookup_df.drop_duplicates(subset=["role_text"]).copy()
                unique_lookup["semantic_score"] = cosine_similarity(
                    resume_embedding,
                    unique_lookup["role_embedding"].tolist(),
                ).flatten()
                lookup_scores = unique_lookup.set_index("role_text")["semantic_score"]
                similarity = candidates["role_text"].map(lookup_scores).fillna(0.0).to_numpy()
                backend = "stored-embeddings"
            else:
                role_embeddings = model.encode(role_texts, show_progress_bar=False)
                similarity = cosine_similarity(resume_embedding, role_embeddings).flatten()
                backend = "sentence-transformer"
        except Exception:
            if TfidfVectorizer is not None and cosine_similarity is not None:
                vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
                matrix = vectorizer.fit_transform([resume_text] + role_texts)
                similarity = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
            else:
                similarity = keyword_overlap_scores(resume_text, role_texts)
                backend = "keyword-overlap"
    elif TfidfVectorizer is not None and cosine_similarity is not None:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
        matrix = vectorizer.fit_transform([resume_text] + role_texts)
        similarity = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    else:
        similarity = keyword_overlap_scores(resume_text, role_texts)
        backend = "keyword-overlap"

    scored = candidates.copy()
    scored["semantic_score"] = similarity
    scored["keyword_score"] = keyword_presence_scores(keywords, role_texts)
    scored["family_boost"] = scored["role_family"].apply(lambda family: 1.0 if family in preferred_families else 0.0)

    max_filings = max(float(scored["filings"].max()), 1.0)
    wage_delta = (scored["avg_wage_annualized"] - scored["avg_prevailing_wage_annualized"]).fillna(0)
    wage_span = max(float(wage_delta.max() - wage_delta.min()), 1.0)
    scored["opportunity_score"] = (
        scored["semantic_score"] * 0.68
        + scored["keyword_score"] * 0.12
        + scored["family_boost"] * 0.10
        + (scored["filings"] / max_filings) * 0.06
        + ((wage_delta - wage_delta.min()) / wage_span) * 0.04
    )
    scored["wage_premium"] = wage_delta
    scored["match_percent"] = (scored["opportunity_score"] * 100).round(1)
    scored = scored.sort_values(["opportunity_score", "filings"], ascending=[False, False]).reset_index(drop=True)

    deduped = (
        scored.groupby(["normalized_employer", "job_title", "soc_code"], as_index=False)
        .agg(
            employer_name_clean=("employer_name_clean", "first"),
            soc_title=("soc_title", "first"),
            display_soc_title=("display_soc_title", "first"),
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
    scored = deduped
    return scored, backend


def render_metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div style="font-size:0.82rem;color:#475569;text-transform:uppercase;letter-spacing:0.08em;">{label}</div>
            <div style="font-size:1.7rem;font-weight:700;color:#082f49;margin-top:0.35rem;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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

    lowered = [text.lower() for text in role_texts]
    scores = []
    for text in lowered:
        hits = sum(1 for keyword in keywords if keyword.lower() in text)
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


st.set_page_config(page_title="H-1B Talent Market Intelligence", layout="wide")
inject_styles()

st.markdown(
    """
    <div class="hero-card">
        <div style="font-size:0.9rem; text-transform:uppercase; letter-spacing:0.12em; opacity:0.82;">AI-first H-1B discovery</div>
        <h1 style="margin:0.35rem 0 0.6rem 0;">Match a resume to sponsoring employers, roles, and wage opportunities</h1>
        <div style="max-width:920px; font-size:1.02rem; line-height:1.55;">
            Upload a resume, turn it into a semantic profile, and rank likely H-1B opportunities using role similarity,
            sponsorship volume, employer clusters, and wage competitiveness.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not FINAL_PARQUET_PATH.exists():
    st.error(f"Missing final parquet: {FINAL_PARQUET_PATH}")
    st.stop()

stats = get_dataset_stats()
if stats.empty:
    st.error("Unable to read the final parquet.")
    st.stop()

cluster_count = max(int(stats["clusters"].iloc[0]), 1)
cluster_options = [int(x) for x in range(cluster_count)]
selected_clusters = cluster_options
min_filings = 1
candidate_limit = 10000
top_matches = 250

metric_cols = st.columns(4)
with metric_cols[0]:
    render_metric_card("Employer-role rows", f"{int(stats['rows'].iloc[0]):,}")
with metric_cols[1]:
    render_metric_card("Unique employers", f"{int(stats['employers'].iloc[0]):,}")
with metric_cols[2]:
    render_metric_card("SOC codes", f"{int(stats['soc_codes'].iloc[0]):,}")
with metric_cols[3]:
    render_metric_card("Avg annual wage", f"${stats['avg_wage'].iloc[0]:,.0f}")

resume_tab, market_tab, cluster_tab = st.tabs(["Resume Match", "Market Intel", "Cluster View"])

with resume_tab:
    left, right = st.columns([1.1, 1.3], gap="large")
    with left:
        st.subheader("Upload Resume")
        uploaded_file = st.file_uploader("Supported formats: PDF, DOCX, TXT", type=["pdf", "docx", "txt"])
        manual_resume = st.text_area(
            "Or paste resume text",
            height=260,
            placeholder="Paste resume text here if you do not want to upload a file.",
        )

        resume_text = manual_resume.strip()
        if uploaded_file is not None:
            extracted_text = extract_resume_text(uploaded_file).strip()
            if extracted_text:
                resume_text = extracted_text
                st.success(f"Loaded text from {uploaded_file.name}")

        if resume_text:
            keywords = extract_keywords(resume_text)
            st.caption("Detected skill and role cues")
            if keywords:
                st.write(", ".join(keywords))
            else:
                st.write("No strong keywords detected yet.")
        else:
            keywords = []
            st.info("Upload a resume or paste text to generate AI matches.")

    with right:
        st.subheader("Best Matches")
        if resume_text:
            with st.spinner("Ranking employers and roles for this resume..."):
                candidates = load_candidate_pool(keywords, selected_clusters, min_filings, candidate_limit)
                results, backend = compute_similarity_scores(resume_text, candidates)

            if results.empty:
                st.warning("No matching candidates were found with the current filters.")
            else:
                st.caption(f"Semantic backend: {backend}")
                if backend == "keyword-overlap":
                    st.warning("The app is using a lightweight fallback matcher. Install `scikit-learn` and `sentence-transformers` for stronger semantic matching.")
                display_cols = [
                    "match_percent",
                    "employer_name_clean",
                    "job_title",
                    "soc_code",
                    "display_soc_title",
                    "filings",
                    "avg_wage_annualized",
                    "wage_premium",
                    "employer_cluster",
                    "match_reason",
                ]
                renamed = results[display_cols].head(top_matches).rename(
                    columns={
                        "match_percent": "match_percent",
                        "employer_name_clean": "employer",
                        "job_title": "job_title",
                        "soc_code": "soc_code",
                        "display_soc_title": "role_family",
                        "filings": "filings",
                        "avg_wage_annualized": "avg_wage",
                        "wage_premium": "wage_premium",
                        "employer_cluster": "cluster",
                        "match_reason": "why_matched",
                    }
                )
                st.caption(f"Showing top {min(len(renamed), top_matches):,} matches from a candidate pool of up to {candidate_limit:,} rows.")
                st.dataframe(renamed, use_container_width=True, hide_index=True, height=700)

                top_employers = (
                    results.head(500)
                    .groupby("employer_name_clean", as_index=False)
                    .agg(
                        best_match=("match_percent", "max"),
                        total_roles=("job_title", "count"),
                        avg_wage=("avg_wage_annualized", "mean"),
                    )
                    .sort_values(["best_match", "total_roles"], ascending=[False, False])
                    .head(50)
                )
                st.subheader("Employer Shortlist")
                st.dataframe(top_employers, use_container_width=True, hide_index=True, height=500)
        else:
            st.markdown(
                """
                Use this space to surface the core product promise:
                the resume becomes the query, and the app ranks sponsoring employers by fit and opportunity.
                """
            )

with market_tab:
    st.subheader("Market Intelligence")
    top_employers, top_roles, cluster_summary = get_overview_tables()
    states, years, premium_roles, statuses = get_market_intel_tables()
    col_a, col_b = st.columns([1.15, 1.0], gap="large")
    with col_a:
        st.markdown("**Top sponsoring employers**")
        st.dataframe(top_employers, use_container_width=True, hide_index=True)
    with col_b:
        st.markdown("**Most active role families**")
        st.bar_chart(top_roles.head(15).set_index("soc_code")["entries"])
        st.dataframe(top_roles, use_container_width=True, hide_index=True)

    st.divider()
    col_c, col_d = st.columns([1.0, 1.0], gap="large")
    with col_c:
        st.markdown("**Top worksite states**")
        if not states.empty:
            st.bar_chart(states.head(12).set_index("worksite_state")["filings"])
            st.dataframe(states, use_container_width=True, hide_index=True)
        else:
            st.info("State-level market intel needs `h1b_master_clean.parquet`.")
    with col_d:
        st.markdown("**Year-over-year filing trend**")
        if not years.empty:
            st.line_chart(years.set_index("received_year")[["filings", "avg_wage"]])
            st.dataframe(years, use_container_width=True, hide_index=True)
        else:
            st.info("Year trend data needs `h1b_master_clean.parquet`.")

    st.divider()
    col_e, col_f = st.columns([1.05, 0.95], gap="large")
    with col_e:
        st.markdown("**Highest wage-premium role families**")
        if not premium_roles.empty:
            st.dataframe(premium_roles, use_container_width=True, hide_index=True)
        else:
            st.info("Wage premium detail is not available in the compact file alone.")
    with col_f:
        st.markdown("**Case status mix**")
        if not statuses.empty:
            st.bar_chart(statuses.set_index("case_status")["filings"])
            st.dataframe(statuses, use_container_width=True, hide_index=True)
        else:
            st.info("Case-status detail is not available in the compact file alone.")

with cluster_tab:
    st.subheader("Employer Cluster Signals")
    _, _, cluster_summary = get_overview_tables()
    st.markdown(
        """
        Clusters help turn a huge employer list into strategy. Instead of treating every sponsor the same,
        we group employers by scale, role diversity, and compensation behavior so a candidate can target:
        high-volume sponsors, premium-wage sponsors, or more selective niche employers.
        """
    )
    st.bar_chart(cluster_summary.set_index("cluster")["employers"])

    cluster_profiles = cluster_summary.copy()
    cluster_profiles[["cluster_label", "cluster_help"]] = cluster_profiles.apply(
        lambda row: pd.Series(describe_cluster(row, cluster_summary)),
        axis=1,
    )
    st.dataframe(cluster_profiles, use_container_width=True, hide_index=True)

    selected_cluster = st.selectbox("Explore cluster", cluster_profiles["cluster"].tolist())
    chosen = cluster_profiles.loc[cluster_profiles["cluster"] == selected_cluster].iloc[0]
    info_col1, info_col2 = st.columns([0.9, 1.3], gap="large")
    with info_col1:
        render_metric_card("Cluster label", chosen["cluster_label"])
        render_metric_card("Employers", f"{int(chosen['employers']):,}")
        render_metric_card("Avg wage", f"${chosen['avg_wage']:,.0f}")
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
    st.caption(f"Parquet source: {FINAL_PARQUET_PATH}")
