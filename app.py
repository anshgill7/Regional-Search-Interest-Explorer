import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import json

from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
)
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="RISE — Regional Interest Search Explorer",
    page_icon="🌐",
    layout="wide",
)

# Bright, eye-pleasing Plotly defaults
BRIGHT_PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EC4899", "#06B6D4", "#8B5CF6", "#F97316", "#14B8A6"]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = BRIGHT_PALETTE

# Custom Light & Vibrant UI Styling
st.markdown(
    """
    <style>
    /* Soft light canvas */
    .stApp {
        background-color: #F8FAFC;
    }
    /* Sidebar clean white surface */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    /* Hero Banner */
    .rise-hero {
        background: linear-gradient(135deg, #4F46E5 0%, #0EA5E9 55%, #10B981 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px -5px rgba(79, 70, 229, 0.25);
    }
    .rise-hero h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.35rem 0;
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .rise-hero p {
        color: rgba(255, 255, 255, 0.94);
        margin: 0;
        font-size: 1.05rem;
        line-height: 1.5;
    }
    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #4F46E5;
        padding: 1rem 1.15rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #1E293B !important;
    }
    /* Pill-style Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 8px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        color: #475569;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #4F46E5, #0EA5E9) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 10px rgba(79, 70, 229, 0.25);
    }
    /* Expander polish */
    [data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
    /* Persona Cards */
    .persona-card {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.75rem;
        height: 100%;
    }
    .persona-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = os.path.join("data", "regional_cluster_results.csv")

# Embedded benchmark fallback: enables app.py to run standalone anywhere without external files
EMBEDDED_BENCHMARK_CSV = """Region,Education,Jobs,Agriculture,Politics,Sports,Tourism,Cluster
Madhya Pradesh,58,14,7,1,17,3,0
Assam,40,17,8,3,28,4,0
Tripura,39,12,7,3,35,4,0
Odisha,37,23,9,2,26,3,0
Jammu and Kashmir,37,21,9,3,25,5,0
Himachal Pradesh,36,24,8,2,24,6,0
Bihar,34,15,22,3,24,2,0
Chhattisgarh,33,22,11,2,29,3,0
Punjab,32,31,7,2,25,3,0
Jharkhand,32,25,9,2,29,3,0
West Bengal,32,24,5,3,31,5,0
Arunachal Pradesh,32,10,10,5,35,8,0
Nagaland,32,10,7,3,44,4,0
Chandigarh,31,31,4,2,28,4,0
Uttarakhand,31,29,9,2,26,3,0
Haryana,31,29,7,2,27,4,0
Uttar Pradesh,31,27,11,2,26,3,0
Andaman and Nicobar Islands,31,17,8,3,29,12,0
Rajasthan,30,21,17,2,26,4,0
Sikkim,30,16,7,4,30,13,0
Delhi,28,31,5,3,28,5,0
Dadra and Nagar Haveli,28,29,6,2,32,3,0
Meghalaya,28,10,4,2,52,4,1
Puducherry,27,34,7,3,25,4,0
Daman and Diu,24,31,5,2,34,4,0
Gujarat,24,29,7,2,33,5,0
Manipur,24,8,5,2,59,2,1
Tamil Nadu,23,38,6,3,26,4,0
Karnataka,23,38,6,2,28,3,0
Maharashtra,23,33,6,2,31,5,0
Andhra Pradesh,20,48,8,1,20,3,0
Telangana,20,46,6,2,23,3,0
Goa,19,35,5,1,34,6,0
Lakshadweep,19,0,0,0,81,0,1
Mizoram,18,5,3,2,70,2,1
Kerala,17,22,3,2,52,4,1"""

st.markdown(
    """
    <div class="rise-hero">
        <h1>🌐 RISE: Regional Interest Search Explorer</h1>
        <p>
            <strong>Discover what different regions care about most.</strong>
            RISE groups states and regions with similar public search interests into easy-to-understand
            behavioral personas — no data science background required.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

def rewind_geojson_for_plotly(geojson):
    """
    Ensure exterior polygon rings have clockwise winding (negative Cartesian signed area)
    as required by D3.geo / Plotly choropleths to prevent spherical polygon inversion.
    """
    def ring_area(ring):
        n = len(ring)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += ring[i][0] * ring[j][1]
            area -= ring[j][0] * ring[i][1]
        return area / 2.0

    import copy
    new_geo = copy.deepcopy(geojson)
    for feature in new_geo.get("features", []):
        geom = feature.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])

        if gtype == "Polygon":
            new_coords = []
            for idx, ring in enumerate(coords):
                area = ring_area(ring)
                if idx == 0 and area > 0:
                    new_coords.append(list(reversed(ring)))
                elif idx > 0 and area < 0:
                    new_coords.append(list(reversed(ring)))
                else:
                    new_coords.append(ring)
            geom["coordinates"] = new_coords

        elif gtype == "MultiPolygon":
            new_coords = []
            for poly in coords:
                new_poly = []
                for idx, ring in enumerate(poly):
                    area = ring_area(ring)
                    if idx == 0 and area > 0:
                        new_poly.append(list(reversed(ring)))
                    elif idx > 0 and area < 0:
                        new_poly.append(list(reversed(ring)))
                    else:
                        new_poly.append(ring)
                new_coords.append(new_poly)
            geom["coordinates"] = new_coords

    return new_geo

def load_geojson(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_and_clean_dataset(uploaded_file_or_path, missing_treatment="fill_zero"):
    """
    Load and clean a CSV file. Supports:
    1. Standard regional tables with 'Region' and topic columns.
    2. Raw Google Trends regional exports (with metadata header rows,
       date-stamped topic headers like 'Education: (1/1/25 - 1/1/26)',
       '<1' / '< 1' values, and percentage signs).
    """
    if uploaded_file_or_path is None:
        raise ValueError("No file provided.")

    if hasattr(uploaded_file_or_path, "read"):
        content_bytes = uploaded_file_or_path.read()
        uploaded_file_or_path.seek(0)
    elif isinstance(uploaded_file_or_path, bytes):
        content_bytes = uploaded_file_or_path
    else:
        if not os.path.exists(uploaded_file_or_path) and (
            uploaded_file_or_path == DATA_PATH or os.path.basename(uploaded_file_or_path) == "regional_cluster_results.csv"
        ):
            content_bytes = EMBEDDED_BENCHMARK_CSV.encode("utf-8")
        else:
            with open(uploaded_file_or_path, "rb") as f:
                content_bytes = f.read()

    # Try common encodings
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            text = content_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = content_bytes.decode("utf-8", errors="replace")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("The uploaded CSV file is empty.")

    # Find the header row (skipping Google Trends metadata lines like "Category: ...")
    geo_keywords = [
        "region", "subregion", "state", "country", "territory",
        "city", "location", "area", "geo", "dma", "metro", "province"
    ]
    header_idx = 0
    for i, line in enumerate(lines[:25]):
        tokens = [t.strip().strip('"').strip("'").lower() for t in line.split(",")]
        if tokens and any(tokens[0] == k or tokens[0].startswith(k) for k in geo_keywords):
            header_idx = i
            break
        if any(tok in geo_keywords for tok in tokens):
            header_idx = i
            break
        if len(tokens) >= 2 and i + 1 < len(lines):
            next_tokens = [nt.strip().strip('"') for nt in lines[i + 1].split(",")]
            num_numeric = sum(
                1 for nt in next_tokens[1:]
                if nt.replace("%", "").replace("<", "").strip().replace(".", "", 1).isdigit()
            )
            if num_numeric >= 1:
                header_idx = i
                break

    csv_data = "\n".join(lines[header_idx:])
    raw_df = pd.read_csv(pd.io.common.StringIO(csv_data))
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    # Identify the region column
    region_col = None
    for col in raw_df.columns:
        col_lower = col.strip().lower()
        if any(k == col_lower or col_lower.startswith(k) for k in geo_keywords):
            region_col = col
            break

    if region_col is None:
        for col in raw_df.columns:
            s_clean = raw_df[col].astype(str).str.replace("%", "", regex=False).str.replace("<", "", regex=False).str.strip()
            if not pd.to_numeric(s_clean, errors="coerce").notnull().all():
                region_col = col
                break

    if region_col is None:
        region_col = raw_df.columns[0]

    # Clean topic column headers (e.g. "Education: (1/1/25 - 1/1/26)" -> "Education")
    rename_dict = {region_col: "Region"}
    for col in raw_df.columns:
        if col == region_col:
            continue
        cleaned = re.sub(r":\s*\(.*?\)$", "", str(col)).strip()
        cleaned = re.sub(r"\s*\([^)]*\)$", "", cleaned).strip()
        cleaned = cleaned.replace('"', '').replace("'", "").strip()
        if not cleaned:
            cleaned = str(col).strip()
        rename_dict[col] = cleaned

    n_raw_rows = len(raw_df)
    df = raw_df.rename(columns=rename_dict)
    df["Region"] = df["Region"].astype(str).str.strip()
    df = df[df["Region"].str.len() > 0]
    df = df[~df["Region"].str.lower().isin(["region", "subregion", "state", "nan", "null", "none"])]
    n_after_region_filter = len(df)

    # Potential topic columns: exclude non-feature and metadata columns
    excluded = {"region", "cluster", "pc1", "pc2"}
    candidate_topics = [
        c for c in df.columns
        if c.lower() not in excluded and not c.endswith("_z")
    ]

    valid_topics = []
    lt1_counts = {}
    for col in candidate_topics:
        s = df[col].astype(str).str.strip()
        # Count Google Trends '<1' values before converting
        lt1_mask = s.str.match(r"^<\s*1%?$", na=False)
        lt1_counts[col] = int(lt1_mask.sum())
        # Convert '<1' (minimal non-zero search volume) to 0.5
        s = s.str.replace(r"^<\s*1%?$", "0.5", regex=True)
        s = s.str.replace("%", "", regex=False).str.replace(",", "", regex=False).str.strip()
        numeric_series = pd.to_numeric(s, errors="coerce")
        if numeric_series.notnull().sum() >= max(1, len(df) * 0.3):
            df[col] = numeric_series
            valid_topics.append(col)

    if not valid_topics:
        raise ValueError("Could not find any numeric search-interest topic columns in the uploaded file.")

    # Track missing values before fill
    missing_before_fill = {t: int(df[t].isna().sum()) for t in valid_topics}

    # Handle missing values according to user strategy
    if missing_treatment == "drop_rows":
        n_before_drop = len(df)
        df = df.dropna(subset=valid_topics).reset_index(drop=True)
        fill_desc = f"Dropped rows with missing values ({n_before_drop - len(df)} regional rows omitted)"
    else:
        # Fill missing values with 0.0 (Google Trends standard for negligible volume)
        df[valid_topics] = df[valid_topics].fillna(0.0)
        fill_desc = "0.0 — Google Trends convention for negligible volume"

    # Track and remove duplicate regions with explicit policy documentation
    n_before_dedup = len(df)
    duplicate_mask = df.duplicated(subset=["Region"], keep="first")
    duplicate_names = df.loc[duplicate_mask, "Region"].unique().tolist()
    df = df.drop_duplicates(subset=["Region"], keep="first").reset_index(drop=True)
    n_duplicates = n_before_dedup - len(df)

    if len(df) < 3:
        raise ValueError(f"At least three valid regions are required for clustering (found {len(df)}).")

    preprocess_meta = {
        "region_col_detected": region_col,
        "n_raw_rows": n_raw_rows,
        "n_after_region_filter": n_after_region_filter,
        "final_region_count": len(df),
        "valid_topics": list(valid_topics),
        "excluded_columns": [c for c in candidate_topics if c not in valid_topics],
        "lt1_conversions": {t: lt1_counts.get(t, 0) for t in valid_topics},
        "total_lt1": sum(lt1_counts.get(t, 0) for t in valid_topics),
        "missing_before_fill": missing_before_fill,
        "total_missing": sum(missing_before_fill.values()),
        "fill_strategy": fill_desc,
        "duplicates_dropped": n_duplicates,
        "duplicate_names": duplicate_names,
        "duplicate_policy": "Retained first occurrence ('keep=first'); discarded subsequent duplicate rows",
        "scaling": "StandardScaler (Z-score: μ=0, σ=1)",
    }

    return df[["Region"] + valid_topics].copy(), valid_topics, preprocess_meta

def k_medians(X, k, max_iter=100, random_state=42):
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(X), k, replace=False)
    centroids = X[indices].copy()

    for _ in range(max_iter):
        distances = cdist(X, centroids, metric="cityblock")
        labels = np.argmin(distances, axis=1)

        new_centroids = np.array([
            np.median(X[labels == i], axis=0)
            if np.any(labels == i) else centroids[i]
            for i in range(k)
        ])

        if np.allclose(centroids, new_centroids):
            centroids = new_centroids
            break
        centroids = new_centroids

    distances = cdist(X, centroids, metric="cityblock")
    labels = np.argmin(distances, axis=1)
    inertia = float(np.sum(distances[np.arange(len(labels)), labels]))
    return labels, centroids, inertia

def fit_kmedians_best(X, k, n_init=20):
    best = None
    for seed in range(n_init):
        labels, centers, inertia = k_medians(
            X, k, max_iter=100, random_state=seed
        )
        if best is None or inertia < best[2]:
            best = (labels, centers, inertia)
    return best

def safe_metrics(X, labels, distance):
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(X):
        return np.nan, np.nan
    sil = silhouette_score(X, labels, metric=distance)
    # sklearn's Davies-Bouldin score uses Euclidean geometry.
    dbi = davies_bouldin_score(X, labels)
    return float(sil), float(dbi)

# -------------------------------------------------------------
# SIDEBAR: GUIDED WORKFLOW FOR NONTECHNICAL USERS
# -------------------------------------------------------------
st.sidebar.header("👁️ Presentation View")
view_mode = st.sidebar.radio(
    "Audience Focus",
    ["📋 Executive View (Insights First)", "🔬 Technical View (Show All Numbers)"],
    index=0,
    help="Executive View emphasizes plain-English personas, policy insights, and clean visuals, moving raw numerical matrices, scores, and diagnostics into on-demand drawers. Technical View displays all numeric matrices and statistical diagnostics upfront."
)
is_tech = (view_mode == "🔬 Technical View (Show All Numbers)")

st.sidebar.header("📁 Step 1: Choose Dataset")
data_mode = st.sidebar.radio(
    "Data Source",
    ["🇮🇳 Standard India Benchmark (36 States & UTs)", "📤 Upload My Own CSV"],
    index=0,
    help="Use the included 36-region India dataset or upload a custom Google Trends CSV export."
)

sample_template_bytes = None
if os.path.exists(DATA_PATH):
    with open(DATA_PATH, "rb") as f:
        sample_template_bytes = f.read()
else:
    sample_template_bytes = EMBEDDED_BENCHMARK_CSV.encode("utf-8")

uploaded = None
raw_file_target = DATA_PATH
data_source = "India Benchmark Dataset"

if data_mode == "📤 Upload My Own CSV":
    uploaded = st.sidebar.file_uploader(
        "Upload a regional CSV",
        type=["csv"],
        help="Upload a CSV with one region column (states, cities, provinces) and numeric topic columns."
    )
    if sample_template_bytes:
        st.sidebar.download_button(
            "📥 Download Example CSV Template",
            sample_template_bytes,
            file_name="sample_regional_search_template.csv",
            mime="text/csv",
            help="Download a working sample CSV file to verify your column layout."
        )
    if uploaded is None:
        st.sidebar.info("👆 Please select a CSV file above to begin, or switch back to the Standard India Benchmark.")
        st.stop()
    raw_file_target = uploaded

# Preliminary inspection to detect columns and validate
try:
    preview_df, detected_topics, _ = load_and_clean_dataset(raw_file_target, missing_treatment="fill_zero")
    if uploaded is not None:
        data_source = f"Uploaded ({uploaded.name})"
        st.sidebar.success(f"✅ File Valid: {len(preview_df)} regions, {len(detected_topics)} topics detected.")
    else:
        st.sidebar.caption(f"Loaded: 36 Indian States & UTs · {len(detected_topics)} topics")
except Exception as exc:
    st.sidebar.error(f"❌ File validation failed: {exc}")
    if sample_template_bytes:
        st.sidebar.download_button(
            "📥 Download Working Example CSV",
            sample_template_bytes,
            file_name="example_regional_search.csv",
            mime="text/csv",
            help="Compare your file against this working sample."
        )
    st.error(f"Could not load the dataset: {exc}. Please verify your CSV layout against the downloadable template.")
    st.stop()

# -------------------------------------------------------------
# STEP 2: GROUPING SETTINGS (SENSIBLE DEFAULTS + ADVANCED EXPANDER)
# -------------------------------------------------------------
st.sidebar.header("🎯 Step 2: Settings")
st.sidebar.caption("Sensible defaults: 2 groups, all topics, standard K-Means.")

# Default values
default_k = 2
default_topics = list(detected_topics)
default_algorithm = "K-Means (Euclidean)"
default_missing = "fill_zero"
default_n_init = 20

# Advanced settings expander
with st.sidebar.expander("⚙️ Advanced Settings (Optional)", expanded=False):
    st.caption("Fine-tune how the algorithm groups your data:")

    # 1. K selection with plain English explanation
    max_k = min(8, len(preview_df) - 1)
    k = st.slider(
        "Number of Groups (K)",
        min_value=2,
        max_value=max_k,
        value=default_k,
        help="K is the number of distinct groups (or personas) the algorithm will divide your regions into. Default is 2."
    )

    # 2. Topic selection
    selected_topics = st.multiselect(
        "Search Topics to Include",
        options=detected_topics,
        default=default_topics,
        help="Select which search topics the algorithm should examine when comparing regions. By default, all detected topics are included."
    )
    if len(selected_topics) < 1:
        st.warning("Please keep at least one search topic selected.")
        st.stop()

    # 3. Algorithm selection with everyday explanation
    alg_options = {
        "K-Means (Standard Euclidean — groups by arithmetic averages)": "K-Means (Euclidean)",
        "K-Medians (Manhattan L1 — uses medians to resist viral spikes)": "K-Medians (Manhattan)",
    }
    selected_alg_label = st.selectbox(
        "Grouping Algorithm",
        list(alg_options.keys()),
        index=0,
        help="K-Means is the academic standard (groups by average search score). K-Medians is an outlier-resilient alternative using medians."
    )
    algorithm = alg_options[selected_alg_label]

    # 4. Missing value treatment
    missing_options = {
        "Fill with 0.0 (Recommended: Treats missing as negligible search volume)": "fill_zero",
        "Drop regions with missing values": "drop_rows",
    }
    missing_sel_label = st.selectbox(
        "Missing-Value Handling",
        list(missing_options.keys()),
        index=0,
        help="How to handle empty or blank cells. In Google Trends, missing values usually mean search activity was negligible."
    )
    missing_treatment = missing_options[missing_sel_label]

    # 5. Stability runs
    n_init = st.slider(
        "Model Stability Iterations",
        5, 30, 20, step=5,
        help="Number of random starting attempts tested to find the most mathematically stable grouping. Default is 20."
    )

# Load the final dataset with the selected missing_treatment
data, detected_topics, preprocess_meta = load_and_clean_dataset(raw_file_target, missing_treatment=missing_treatment)
TOPICS = selected_topics

st.sidebar.markdown("---")
run = st.sidebar.button("🚀 Run Analysis", type="primary", use_container_width=True)

# Keep computed result in session state; recalculate when controls or data change.
data_hash = int(pd.util.hash_pandas_object(data[["Region"] + TOPICS]).sum())
settings = (
    algorithm,
    k,
    n_init,
    tuple(data["Region"].tolist()),
    tuple(TOPICS),
    data_hash,
)
if "model_settings" not in st.session_state:
    st.session_state.model_settings = None

if run or st.session_state.model_settings != settings:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[TOPICS].to_numpy(dtype=float))

    if algorithm == "K-Means (Euclidean)":
        model = KMeans(n_clusters=k, random_state=42, n_init=n_init)
        labels = model.fit_predict(X_scaled)
        centers = model.cluster_centers_
        objective = float(model.inertia_)
        distance = "euclidean"
        objective_name = "WCSS"
    else:
        labels, centers, objective = fit_kmedians_best(
            X_scaled, k, n_init=n_init
        )
        distance = "manhattan"
        objective_name = "Manhattan inertia"

    silhouette, dbi = safe_metrics(X_scaled, labels, distance)

    # PCA is for visual exploration, not the clustering itself.
    n_comp = min(2, len(TOPICS), len(data))
    pca = PCA(n_components=n_comp)
    coords = pca.fit_transform(X_scaled)

    result = data.copy()
    result["Cluster"] = labels.astype(int)
    result["PC1"] = coords[:, 0]
    result["PC2"] = coords[:, 1] if n_comp > 1 else 0.0
    for idx, topic in enumerate(TOPICS):
        result[f"{topic}_z"] = X_scaled[:, idx]

    profiles = pd.DataFrame(X_scaled, columns=TOPICS)
    profiles["Cluster"] = labels
    profiles = profiles.groupby("Cluster")[TOPICS].mean()

    st.session_state.model_settings = settings
    st.session_state.result = result
    st.session_state.profiles = profiles
    st.session_state.metrics = {
        "silhouette": silhouette,
        "dbi": dbi,
        "objective": objective,
        "objective_name": objective_name,
        "distance": distance,
        "variance": float(pca.explained_variance_ratio_.sum()),
    }
    st.session_state.scaled = X_scaled

result = st.session_state.result
profiles = st.session_state.profiles
metrics = st.session_state.metrics

# Header metrics
counts = result["Cluster"].value_counts().sort_index()

sil = metrics["silhouette"]
if sil > 0.35:
    separation_badge = "🟢 High Separation"
elif sil > 0.15:
    separation_badge = "🟡 Moderate Separation"
else:
    separation_badge = "🟠 Subtle Distinction"

if not is_tech:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Geographic Scope", f"{len(result)} Regions", help="Total states and union territories analyzed")
    c2.metric("Discovered Personas", f"{result['Cluster'].nunique()} Distinct Archetypes", help="Number of distinct behavioral clusters discovered")
    c3.metric("Grouping Quality", separation_badge, help="Clustering distinctness evaluated by Silhouette index")
    c4.metric("Active Search Topics", f"{len(TOPICS)} Focus Areas", help="Number of active search terms modeled")

    with st.expander("🔢 View Core Numerical Counts & Objective", expanded=False):
        nc1, nc2, nc3, nc4 = st.columns(4)
        nc1.metric("Exact Region Count", len(result))
        nc2.metric("Topic Dimensions", len(TOPICS))
        nc3.metric("Number of Clusters (K)", result["Cluster"].nunique())
        nc4.metric("Largest Cluster Size", int(counts.max()))
        st.caption(f"Clustering Objective ({metrics['objective_name']}): {metrics['objective']:.2f} · 2D Projection Variance: {metrics['variance']:.1%}")
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Regions analysed", len(result))
    c2.metric("Topics", len(TOPICS))
    c3.metric("Clusters", result["Cluster"].nunique())
    c4.metric("Largest cluster", int(counts.max()))

tabs = st.tabs([
    "Overview",
    "Regional explorer",
    "Cluster profiles",
    "Strategic action matrix",
    "🤖 AI Executive Briefing",
    "Regional map",
    "Model evaluation",
    "About & limitations",
])

with tabs[0]:
    st.subheader("Regional Search-Interest Overview & Discovered Groups")

    # ── Context Banner: Relative Interest Clarification ──
    st.info(
        "ℹ️ **Essential Data Context — Relative Interest, Not Raw Search Counts:**\n\n"
        "Google Trends scores are **relative proportions** (0 to 100) within each region, not raw query counts or census population measures. "
        "A high score means a topic accounts for a larger share of searches *within that specific state* compared to other states. "
        "Similarly, lower search interest does not measure lack of genuine public need, unemployment, or awareness."
    )

    # ── Lead with Plain-Language Personas & What Differs Between Groups ──
    st.markdown("### 👥 Discovered Regional Personas: Who They Are & How They Differ")
    st.caption("A plain-language summary of what the algorithm discovered across your active topics:")

    # Compute original means for plain-language reporting
    original_profiles_calc = data.copy()
    original_profiles_calc["Cluster"] = result["Cluster"].values
    og_means_summary = original_profiles_calc.groupby("Cluster")[TOPICS].mean().round(1)

    TOPIC_ICONS = {
        "Education": "🎓",
        "Jobs": "💼",
        "Agriculture": "🌾",
        "Politics": "🏛️",
        "Sports": "⚽",
        "Tourism": "✈️",
    }
    CARD_ACCENTS = ["#4F46E5", "#10B981", "#F59E0B", "#EC4899", "#06B6D4", "#8B5CF6"]

    p_cols = st.columns(min(4, k))
    for idx, c_id in enumerate(sorted(result["Cluster"].unique())):
        c_regions = result[result["Cluster"] == c_id]["Region"].tolist()
        c_z = profiles.loc[c_id].sort_values(ascending=False)
        c_og = og_means_summary.loc[c_id].sort_values(ascending=False)
        accent = CARD_ACCENTS[idx % len(CARD_ACCENTS)]
        top_topic_name = c_z.index[0]
        top_icon = TOPIC_ICONS.get(top_topic_name, "📌")

        if not is_tech:
            top_traits = [f"{TOPIC_ICONS.get(t, '✨')} <b>{t}</b> (Strong Focus)" for t in c_z.index if c_z[t] > 0.15][:3]
            if not top_traits:
                top_traits = [f"{TOPIC_ICONS.get(t, '✨')} <b>{t}</b>" for t in c_z.index[:2]]
            low_traits = [f"{t}" for t in c_z.index if c_z[t] < -0.15][-2:]
            low_str = ", ".join(low_traits) if low_traits else "Balanced across topics"
            sample_str = ", ".join(c_regions[:4]) + ("..." if len(c_regions) > 4 else "")
            pct_share = int(len(c_regions) / len(result) * 100)

            with p_cols[idx % len(p_cols)]:
                st.markdown(
                    f"""
                    <div class="persona-card" style="border-top: 5px solid {accent};">
                        <span class="persona-badge" style="background-color: {accent}18; color: {accent};">
                            {top_icon} {top_topic_name}-Led Persona · {len(c_regions)} Regions ({pct_share}%)
                        </span>
                        <h4 style="margin: 0.25rem 0 0.6rem 0; color: #1E293B;">Group {c_id}: {top_topic_name} &amp; Related</h4>
                        <div style="font-size: 0.92rem; color: #334155; margin-bottom: 0.5rem;">
                            <strong style="color: #059669;">🟢 Standout Interests:</strong><br/>
                            {'<br/>'.join(top_traits)}
                        </div>
                        <div style="font-size: 0.88rem; color: #64748B; margin-bottom: 0.6rem;">
                            <strong style="color: #E11D48;">🔻 Lower Focus:</strong> {low_str}
                        </div>
                        <div style="font-size: 0.82rem; color: #64748B; border-top: 1px solid #F1F5F9; padding-top: 0.5rem;">
                            <strong>Examples:</strong> {sample_str}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            top_traits = [f"**{t}** ({c_og[t]:.0f}/100, {c_z[t]:+.1f}σ)" for t in c_z.index if c_z[t] > 0.15][:3]
            if not top_traits:
                top_traits = [f"**{t}** ({c_og[t]:.0f}/100)" for t in c_z.index[:2]]
            low_traits = [f"**{t}** ({c_og[t]:.0f}/100, {c_z[t]:+.1f}σ)" for t in c_z.index if c_z[t] < -0.15][-2:]

            with p_cols[idx % len(p_cols)]:
                with st.container(border=True):
                    st.markdown(f"#### {top_icon} Group {c_id}")
                    st.caption(f"{len(c_regions)} regions ({int(len(c_regions)/len(result)*100)}% of total)")
                    st.markdown(f"**🟢 Key Defining Interests:**  \n{', '.join(top_traits)}")
                    st.markdown(f"**🔴 Below-Average Focus:**  \n{', '.join(low_traits) if low_traits else 'Balanced across topics'}")
                    st.caption(f"**Sample States:** {', '.join(c_regions[:4])}{'...' if len(c_regions) > 4 else ''}")

    # On-demand mathematical profile inspection
    with st.expander("🔢 Inspect Statistical Centroid Deviations (Z-Scores & Feature Vectors)", expanded=is_tech):
        st.caption("Standardized Z-scores (deviations from national average, σ) representing each cluster centroid:")
        st.dataframe(profiles.round(2), use_container_width=True)

    # Highlight key contrast between groups
    if k == 2:
        top_c0 = profiles.loc[0].idxmax()
        top_c1 = profiles.loc[1].idxmax()
        contrast_c0 = f"driven primarily by relative demand in **{top_c0}**" if not is_tech else f"driven primarily by relative demand in **{top_c0}** ({profiles.loc[0][top_c0]:+.2f}σ)"
        contrast_c1 = f"exceptional concentration in **{top_c1}**" if not is_tech else f"exceptional concentration in **{top_c1}** ({profiles.loc[1][top_c1]:+.2f}σ)"
        st.warning(
            f"⚡ **Main Difference Between the Two Groups:**\n\n"
            f"- **Group 0** ({len(result[result['Cluster'] == 0])} regions) is {contrast_c0}, representing institutional skilling and socio-economic career search patterns.\n\n"
            f"- **Group 1** ({len(result[result['Cluster'] == 1])} regions) is dominated by an {contrast_c1}, reflecting a specialized recreational/regional search profile with lower relative query share in formal job portals."
        )

    left, right = st.columns([1.15, 1])
    with left:
        chart_data = counts.rename("Regions").reset_index()
        chart_data.columns = ["Cluster", "Regions"]
        chart_data["Cluster"] = (
            "Cluster " + chart_data["Cluster"].astype(str)
        )

        fig = px.bar(
            chart_data,
            x="Cluster",
            y="Regions",
            color="Cluster",
            title="Regional Distribution Across Clusters",
            text="Regions",
            color_discrete_sequence=BRIGHT_PALETTE
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Cluster",
            yaxis_title="Number of Regions",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="cluster_distribution_chart"
        )
    with right:
        st.markdown("### 📋 Executive Summary")
        dom_c = int(counts.idxmax())
        dom_n = int(counts.max())
        pct = (dom_n / len(result)) * 100
        st.markdown(
            f"""
            - **Grouping Approach:** `{algorithm}`
            - **Discovered Personas:** **{k} distinct regional clusters**
            - **Dominant Group:** **Cluster {dom_c}** ({dom_n} regions, {pct:.0f}% of total)
            - **Active Search Topics ({len(TOPICS)}):** {', '.join(f'`{t}`' for t in TOPICS)}
            """
        )
        with st.expander("📐 Detailed Technical Model Parameters (Click to view)", expanded=False):
            st.caption("Mathematical metrics for data science and statistical validation:")
            st.write(f"- Distance Metric: {metrics['distance'].title()}")
            st.write(f"- Objective ({metrics['objective_name']}): {metrics['objective']:.2f}")
            st.write(f"- 2D Projection Variance: {metrics['variance']:.1%}")
            st.write(f"- Tested Iterations: {n_init}")

    # ── Preprocessing & data-quality summary (Changes 3, 5) ──
    with st.expander("🔍 Data Preprocessing Summary & Audit", expanded=False):
        pp_col1, pp_col2, pp_col3, pp_col4 = st.columns(4)
        pp_col1.metric("Raw Rows Read", preprocess_meta["n_raw_rows"])
        pp_col2.metric("Valid Regions", preprocess_meta["final_region_count"])
        pp_col3.metric("Topics Detected", len(preprocess_meta["valid_topics"]))
        pp_col4.metric("Duplicates Dropped", preprocess_meta["duplicates_dropped"])

        st.markdown("**Pipeline steps applied:**")
        st.markdown(
            f"1. **Region column detected:** `{preprocess_meta['region_col_detected']}`\n"
            f"2. **Rows after region filtering:** {preprocess_meta['n_after_region_filter']} "
            f"(dropped {preprocess_meta['n_raw_rows'] - preprocess_meta['n_after_region_filter']} non-region rows)\n"
            f"3. **Duplicate regions handling:** {preprocess_meta['duplicates_dropped']} duplicate row(s) removed. "
            f"*(Policy: {preprocess_meta['duplicate_policy']})*\n"
            f"4. **`<1` conversions → 0.5:** {preprocess_meta['total_lt1']} cells across all topics\n"
            f"5. **Missing values filled → 0.0:** {preprocess_meta['total_missing']} cells "
            f"({preprocess_meta['fill_strategy']})\n"
            f"6. **Feature scaling:** {preprocess_meta['scaling']}"
        )
        if preprocess_meta["duplicates_dropped"] > 0:
            st.warning(
                f"⚠️ **Duplicate regions detected ({preprocess_meta['duplicates_dropped']}):** "
                f"`{', '.join(preprocess_meta['duplicate_names'])}`. "
                f"The earliest row was retained and subsequent duplicate entries were omitted. "
                f"If subsequent rows contain updated data, deduplicate prior to uploading."
            )
        if preprocess_meta["excluded_columns"]:
            st.markdown(f"7. **Excluded columns** (non-numeric or metadata): `{'`, `'.join(preprocess_meta['excluded_columns'])}`")

        # Missingness breakdown by topic
        miss_df = pd.DataFrame({
            "Topic": preprocess_meta["valid_topics"],
            "Missing (NaN) before fill": [preprocess_meta["missing_before_fill"].get(t, 0) for t in preprocess_meta["valid_topics"]],
            "<1 conversions": [preprocess_meta["lt1_conversions"].get(t, 0) for t in preprocess_meta["valid_topics"]],
        })
        if miss_df["Missing (NaN) before fill"].sum() > 0 or miss_df["<1 conversions"].sum() > 0:
            st.markdown("**Missingness & special-value breakdown by topic:**")
            st.dataframe(miss_df, hide_index=True, use_container_width=True)
        else:
            st.caption("No missing values or `<1` entries detected in the active dataset.")

        st.info(
            f"**Why {preprocess_meta['fill_strategy']}?** Google Trends reports missing values when a topic has negligible "
            "search volume in a region. Treating these as 'no measured interest' is appropriate when the source confirms negligible activity. "
            "If your dataset uses a different convention, configure this in Sidebar > Advanced Settings."
        )

    st.subheader("Regional Assignments")
    if not is_tech:
        assign_summary = result[["Region", "Cluster"]].sort_values(["Cluster", "Region"]).copy()
        assign_summary["Assigned Persona"] = assign_summary["Cluster"].apply(lambda c: f"Persona Group {c}")
        st.dataframe(
            assign_summary[["Region", "Assigned Persona"]],
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("🔢 View Complete Search Score Matrix (0–100 Scores per Topic)", expanded=False):
            st.dataframe(
                result[["Region", "Cluster"] + TOPICS].sort_values(["Cluster", "Region"]),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.dataframe(
            result[["Region", "Cluster"] + TOPICS].sort_values(["Cluster", "Region"]),
            use_container_width=True,
            hide_index=True,
        )

    # ── Dataset Documentation & Methodological Limitations (Changes 7 & 10) ──
    doc_col1, doc_col2 = st.columns(2)
    with doc_col1:
        with st.expander("📂 Active Dataset Documentation", expanded=False):
            st.markdown(
                f"""
                - **Data Source:** {data_source} (Google Trends Regional Relative Search Volume)
                - **Geographic Coverage:** {len(result)} administrative units (Indian States & Union Territories)
                - **Monitored Search Topics:** {', '.join(f'`{t}`' for t in TOPICS)}
                - **Temporal Window:** 12-month rolling aggregated query index (normalized 0–100 scale per topic)
                - **Topic Identification:** Matched against standard Google Trends categorical topic entities
                - **Data Integrity:** `<1` volumes converted to 0.5; missing cells treated as 0.0 (negligible volume)
                - **Special Handling:** Ladakh search queries were historically aggregated under Jammu & Kashmir; displayed with transparent 'No Data Available' status on maps.
                """
            )
    with doc_col2:
        with st.expander("⚠️ Analytical Limitations & Governance", expanded=False):
            st.markdown(
                """
                - **Relative, Not Absolute Search Volume:** Google Trends normalizes by total query volume in that region. A score of 100 in Sikkim reflects topic priority within Sikkim, not more total queries than Maharashtra.
                - **Sensitivity to Topic Selection:** Clustering partitions depend strictly on the included features. Adding or removing topics shifts cluster boundaries.
                - **Temporal Snapshot:** Reflects queries within the specified time window; cyclical events (e.g. entrance exams, election season, sports tournaments) cause temporary spikes.
                - **Sample Size ($N=36$):** With 36 regional units, clusters represent directional behavioral archetypes rather than rigid or permanent demographic categories.
                - **Digital Divide:** Lower relative search interest may indicate internet access or language disparities rather than lower genuine public need.
                """
            )

with tabs[1]:
    st.subheader("Explore Regional Behavioral Profiles")
    st.caption(
        "💡 **How to read this chart:** Each dot represents a region. States plotted close together share similar relative search behaviors across your selected topics, while distant points represent contrasting regional profiles. "
        "*(Note: Points reflect relative search proportion, not raw query counts or demographic size.)*"
    )
    selected_cluster = st.selectbox(
        "Filter by cluster",
        ["All clusters"] + [f"Cluster {int(x)}" for x in sorted(result["Cluster"].unique())],
        key="region_cluster_filter",
    )
    filtered = result.copy()
    if selected_cluster != "All clusters":
        c_num = int(selected_cluster.replace("Cluster ", ""))
        filtered = filtered[filtered["Cluster"] == c_num]

    fig = px.scatter(
        filtered,
        x="PC1",
        y="PC2",
        color=filtered["Cluster"].astype(str),
        hover_name="Region",
        hover_data=TOPICS,
        title="2D Map of Regional Search Behaviors (PCA Projection)",
        labels={
            "PC1": "Primary Interest Pattern (Dimension 1)",
            "PC2": "Secondary Interest Pattern (Dimension 2)",
            "color": "Cluster"
        },
    )
    fig.update_layout(legend_title_text="Cluster")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Note: This 2D projection simplifies multiple search topics into two primary dimensions for visual exploration."
    )
    with st.expander("🔢 View 2D PCA Coordinates & Dimension Loadings", expanded=is_tech):
        st.dataframe(
            result[["Region", "Cluster", "PC1", "PC2"]].round(3).sort_values(["Cluster", "Region"]),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Compare two regions")
    region_names = result["Region"].tolist()
    if len(region_names) >= 2:
        a, b = st.columns(2)
        region_a = a.selectbox("First region", region_names, index=0)
        region_b = b.selectbox(
            "Second region", region_names,
            index=1 if len(region_names) > 1 else 0
        )
        compare = result.set_index("Region")
        if region_a == region_b:
            st.info("Choose two different regions to compare their profiles.")
        else:
            ca, cb = compare.loc[region_a], compare.loc[region_b]
            st.write(
                f"**Cluster membership:** {region_a} → {int(ca['Cluster'])} · "
                f"{region_b} → {int(cb['Cluster'])}"
            )
            comp = pd.DataFrame({
                "Topic": TOPICS,
                region_a: [ca[t] for t in TOPICS],
                region_b: [cb[t] for t in TOPICS],
            }).melt(id_vars="Topic", var_name="Region", value_name="Search interest")
            fig = px.bar(
                comp, x="Topic", y="Search interest", color="Region",
                barmode="group", title="Topic-interest comparison"
            )
            st.plotly_chart(fig, use_container_width=True)

with tabs[2]:
    st.subheader("Cluster Topic Fingerprints")
    st.info(
        "💡 **How to Read Topic Scores (Relative to National Baseline):**\n\n"
        "🟢 **Positive (+):** Search interest is **higher** than national average &nbsp;|&nbsp; "
        "⚪ **Zero (0.0):** Exactly at national average &nbsp;|&nbsp; "
        "🔴 **Negative (−):** Search interest is **lower** than national average"
    )
    fig = px.imshow(
        profiles,
        text_auto=".2f",
        aspect="auto",
        color_continuous_midpoint=0,
        labels=dict(x="Search Topic", y="Regional Cluster", color="Relative Index"),
        title="Topic Fingerprint Heatmap",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Original-scale profiles alongside standardized (Change 6) ──
    st.subheader("Cluster Profiles in Original Google Trends Values")
    st.caption(
        "The heatmap above uses standardized Z-scores (mean=0, σ=1) to compare topics on equal footing. "
        "The table below shows **original Google Trends values** (0–100 scale) for easier interpretation. "
        "Remember: Trends scores are relative proportions, not absolute search counts."
    )
    original_profiles = data.copy()
    original_profiles["Cluster"] = result["Cluster"].values
    original_means = original_profiles.groupby("Cluster")[TOPICS].mean().round(1)
    original_means.index.name = "Cluster"

    og_col1, og_col2 = st.columns([1.5, 1])
    with og_col1:
        fig_og = px.imshow(
            original_means,
            text_auto=".1f",
            aspect="auto",
            labels=dict(x="Search Topic", y="Cluster", color="Trends Value"),
            title="Mean Google Trends Values per Cluster (Original 0–100 Scale)",
            color_continuous_scale="YlOrRd",
        )
        st.plotly_chart(fig_og, use_container_width=True, key="original_scale_heatmap")
    with og_col2:
        st.markdown("**How to read these values:**")
        st.markdown(
            "- A Trends score of **100** means the topic had the **highest relative share** "
            "of search activity in that region compared to all other regions.\n"
            "- A score of **50** means half the relative activity of the peak region.\n"
            "- These are **not** raw search counts — a score of 30 in Delhi (large population) "
            "could represent far more actual searches than 80 in a smaller state.\n"
            "- Scores reflect the **proportion** of a region's search activity devoted to that topic."
        )
    with st.expander("🔢 View Numerical Means Matrix (0–100 Trends Scale)", expanded=is_tech):
        st.dataframe(original_means, use_container_width=True)
        st.caption("⚠️ Standardized Z-scores (shown in the heatmap above) are used for clustering. Original values are shown here for interpretability only.")

    # Radar or Bar Comparison of Cluster Centroids
    st.subheader("Centroid Comparison Across Topics")
    if len(TOPICS) >= 3:
        st.caption("Visual fingerprint of each cluster centroid across standardized feature space.")
        fig_radar = go.Figure()
        radar_topics = TOPICS + [TOPICS[0]]
        palette = BRIGHT_PALETTE
        for i, c_idx in enumerate(profiles.index):
            vals = profiles.loc[c_idx].tolist()
            vals.append(vals[0])
            fig_radar.add_trace(go.Scatterpolar(
                r=vals,
                theta=radar_topics,
                fill="toself",
                name=f"Cluster {c_idx}",
                line=dict(color=palette[i % len(palette)], width=2),
                opacity=0.6,
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, showline=True)),
            showlegend=True,
            height=450,
            margin=dict(l=40, r=40, t=40, b=40),
        )
        st.plotly_chart(fig_radar, use_container_width=True, key="cluster_centroid_radar")
    else:
        st.caption("Bar comparison of cluster centroids across active topics.")
        profiles_melted = profiles.reset_index().melt(
            id_vars="Cluster", var_name="Topic", value_name="Mean z-score"
        )
        profiles_melted["Cluster"] = "Cluster " + profiles_melted["Cluster"].astype(str)
        fig_bar_centroid = px.bar(
            profiles_melted,
            x="Topic",
            y="Mean z-score",
            color="Cluster",
            barmode="group",
            title="Cluster Centroids Comparison",
            color_discrete_sequence=BRIGHT_PALETTE
        )
        st.plotly_chart(fig_bar_centroid, use_container_width=True, key="cluster_centroid_bar")

    selected = st.selectbox(
        "Inspect a cluster",
        [int(x) for x in profiles.index],
        key="profile_cluster",
    )
    p = profiles.loc[selected].sort_values(ascending=False)
    profile_table = p.rename("Mean standardised interest").reset_index()
    profile_table.columns = ["Topic", "Mean standardised interest"]
    st.write(f"**Cluster {selected}: {int(counts.loc[selected])} regions**")
    with st.expander(f"🔢 View Cluster {selected} Standardized Feature Centroid (Z-Scores)", expanded=is_tech):
        st.dataframe(profile_table, use_container_width=True, hide_index=True)

    members = result.loc[result["Cluster"] == selected, "Region"].sort_values().tolist()
    st.write("**Member regions**")
    st.write(", ".join(members))

with tabs[3]:
    st.subheader("💡 Strategic Exploration & Brainstorming Prompts")
    st.caption(
        "Bridge unsupervised clustering outputs with real-world decision thinking. "
        "Select a strategic domain or customize weights to calculate priority tiers, "
        "explore heuristic brainstorming playbooks, and export regional screening plans."
    )

    st.warning(
        "⚠️ **Methodological Notice — Heuristic Brainstorming Prompts:**\n\n"
        "The priority tiers, policy directives, and business playbooks shown in this tab are generated using simple heuristic rule sets. "
        "**They are exploratory brainstorming prompts, not conclusions supported or proven by the clustering algorithm.** "
        "Unsupervised clustering groups regions strictly by relative search similarity. Real-world decisions must always triangulate these prompts "
        "with official census registries, economic indicators, field surveys, and feasibility studies."
    )

    is_uploaded = uploaded is not None
    if is_uploaded:
        st.success(f"📊 **Active Dataset:** Uploaded `{uploaded.name}` · {len(result)} regions · {len(TOPICS)} active search topics")
    else:
        st.info(f"📊 **Active Dataset:** Benchmark Project Dataset · {len(result)} regions · {len(TOPICS)} search topics")

    st.info("💡 **Looking for AI analysis?** Check out the dedicated **🤖 AI Executive Briefing** tab above to copy an AI-ready prompt synthesized from your active scenario.")

    DEFAULT_SET = {"Education", "Jobs", "Agriculture", "Politics", "Sports", "Tourism"}
    has_default_topics = DEFAULT_SET.issubset(set(TOPICS))

    domain_presets = {
        "🎓 Youth Employment & Skilling (Public Policy & EdTech)": {
            "weights": {"Education": 0.5, "Jobs": 0.5, "Agriculture": 0.0, "Politics": 0.0, "Sports": -0.2, "Tourism": 0.0},
            "desc": "Prioritizes regions with strong digital demand for education, skilling, and job search opportunities.",
            "policy": [
                "Establish localized District Skilling Centers in top Tier 1 regions.",
                "Organize regional youth apprenticeship programs and career counseling fairs.",
                "Expand high-speed broadband in educational institutions and community learning hubs."
            ],
            "business": [
                "Deploy vernacular EdTech test-prep bootcamps with localized subscription pricing.",
                "Target performance marketing campaigns for blue/grey-collar job portals.",
                "Partner with regional colleges for campus-to-corporate upskilling certifications."
            ],
        },
        "🌾 Agrarian Support & Rural Credit (AgriTech & Farm Support)": {
            "weights": {"Education": 0.0, "Jobs": 0.0, "Agriculture": 1.0, "Politics": 0.0, "Sports": 0.0, "Tourism": 0.0},
            "desc": "Identifies agricultural regions where farming communities actively seek agronomic information and support.",
            "policy": [
                "Scale agricultural advisory clinics and mobile soil-testing vans in priority farming districts.",
                "Drive saturation drives for agricultural credit cards and crop insurance.",
                "Deploy automated vernacular SMS/WhatsApp weather and crop advisory channels."
            ],
            "business": [
                "AgriTech market entry: roll out digital input marketplaces and direct-to-farm supply chains.",
                "Rural FinTech: offer digital crop loans and parametric weather micro-insurance.",
                "Smart farming: introduce pay-per-use solar pumps and mechanized rental services."
            ],
        },
        "⚽ Sports Ecosystem & Youth Engagement (Sports Infra & Gaming)": {
            "weights": {"Education": -0.2, "Jobs": -0.2, "Agriculture": 0.0, "Politics": 0.0, "Sports": 1.0, "Tourism": 0.0},
            "desc": "Highlights regions where sports, athletics, and recreational enthusiasm significantly outpace other search topics.",
            "policy": [
                "Establish State Centers of Excellence and grassroots athletic academies in high-interest regions.",
                "Upgrade regional stadiums with synthetic tracks, football turfs, and multi-sport facilities.",
                "Introduce structured school sports leagues and sports quota recruitment drives."
            ],
            "business": [
                "Sports retail & apparel expansion: open regional outlets and athletic footwear stores.",
                "Digital gaming & fantasy leagues: focus user acquisition campaigns on receptive regional markets.",
                "Private sports coaching academies and sports physiotherapy clinics."
            ],
        },
        "🏖️ Tourism Corridors & Hospitality (Regional Travel & Expansion)": {
            "weights": {"Education": 0.0, "Jobs": 0.0, "Agriculture": 0.0, "Politics": 0.0, "Sports": 0.0, "Tourism": 1.0},
            "desc": "Focuses on tourism hotspots and destinations with elevated search interest in travel and leisure.",
            "policy": [
                "Incentivize local homestay registration and eco-tourism hospitality standards.",
                "Upgrade last-mile scenic road corridors, wayside amenities, and digital tourist passes.",
                "Launch seasonal state tourism circuit marketing in major outbound source hubs."
            ],
            "business": [
                "Hospitality expansion: launch boutique hotels, experiential glamping, and backpacker hostels.",
                "OTA aggregators: partner with local tour operators for curated vernacular itineraries.",
                "Car rentals, adventure sports, and travel insurance micro-packages."
            ],
        },
        "🏛️ Civic Engagement & Public Information (Governance & Awareness)": {
            "weights": {"Education": 0.0, "Jobs": 0.0, "Agriculture": 0.0, "Politics": 1.0, "Sports": 0.0, "Tourism": 0.0},
            "desc": "Maps regions with elevated public interest in political developments, policy, and civic affairs.",
            "policy": [
                "Intensify voter education campaigns and digital electoral literacy drives.",
                "Expand digital citizen service portals and grievance redressal town halls.",
                "Publish localized open-data dashboards detailing welfare scheme progress."
            ],
            "business": [
                "Civic-tech & public affairs consulting: local sentiment and policy tracking.",
                "Vernacular news platforms & regional content creator networks.",
                "Public relations and community engagement programs for CSR initiatives."
            ],
        },
    }

    # If the user uploaded a custom dataset, prioritize dynamic data-driven options
    if is_uploaded:
        domain_options = [
            "⚖️ Balanced Composite Index (Equal Weights across active topics)",
            "⚙️ Custom Weighted Mission Simulator",
        ] + [f"🎯 Single-Topic Priority: {t}" for t in TOPICS]
        if has_default_topics:
            domain_options += list(domain_presets.keys())
    else:
        if has_default_topics:
            domain_options = list(domain_presets.keys()) + [
                "⚖️ Balanced Composite Index (Equal Weights across active topics)",
                "⚙️ Custom Weighted Mission Simulator"
            ]
        else:
            domain_options = [
                "⚖️ Balanced Composite Index (Equal Weights across active topics)",
                "⚙️ Custom Weighted Mission Simulator",
            ] + [f"🎯 Single-Topic Priority: {t}" for t in TOPICS]

    selected_domain = st.selectbox(
        "Select Strategic Mission / Sector",
        domain_options,
        index=0,
        key="strategy_domain_select",
    )

    if selected_domain == "⚙️ Custom Weighted Mission Simulator":
        st.markdown("**Customize Weights for Policy / Strategy Simulation**")
        st.caption("Adjust topic weights between -1.0 and +1.0 to model custom strategic missions.")
        num_cols = min(3, max(1, len(TOPICS)))
        cols = st.columns(num_cols)
        active_weights = {}
        default_w = round(1.0 / max(1, len(TOPICS)), 2)
        for idx, t in enumerate(TOPICS):
            active_weights[t] = cols[idx % num_cols].slider(
                f"{t} weight", -1.0, 1.0, default_w, step=0.1, key=f"strat_w_{t}"
            )
        domain_desc = f"Custom user-weighted strategic mission simulation across {len(TOPICS)} active topics."
        policy_actions = [
            "Prioritize capital allocation in Tier 1 regions aligned with composite weight distribution.",
            "Establish cross-departmental task forces between matching ministries and regional agencies.",
            "Implement periodic KPI monitoring based on search-interest feedback loops."
        ]
        biz_actions = [
            "Tailor product value proposition and localized marketing to match high-indexing demand.",
            "Deploy regional pilot tests in top-ranking Tier 1 states before national rollout.",
            "Form localized distribution partnerships with regional market leaders."
        ]
    elif selected_domain == "⚖️ Balanced Composite Index (Equal Weights across active topics)":
        eq_w = round(1.0 / max(1, len(TOPICS)), 3)
        active_weights = {t: eq_w for t in TOPICS}
        domain_desc = f"Equal-weighted balanced composite across all {len(TOPICS)} active search topics ({', '.join(TOPICS)})."
        policy_actions = [
            "Promote comprehensive regional development addressing balanced search priorities across all topics.",
            "Allocate baseline infrastructure and digital support across multi-topic clusters.",
            "Monitor multi-sector progress through periodic regional public engagement reviews."
        ]
        biz_actions = [
            "Develop multi-category product offerings serving diverse regional demand profiles.",
            "Establish multi-channel customer acquisition strategies aligned with high-priority areas.",
            "Track cross-category adoption trends to guide dynamic resource allocation."
        ]
    elif selected_domain.startswith("🎯 Single-Topic Priority:"):
        focus_topic = selected_domain.replace("🎯 Single-Topic Priority:", "").strip()
        active_weights = {t: (1.0 if t == focus_topic else 0.0) for t in TOPICS}
        domain_desc = f"Targeted priority indexing focused exclusively on demand for {focus_topic}."
        policy_actions = [
            f"Concentrate strategic interventions, agency task forces, and budget allocations on {focus_topic}.",
            f"Launch specialized public awareness initiatives and service delivery channels for {focus_topic}.",
            f"Establish regional benchmarks and performance milestones centered on {focus_topic} adoption."
        ]
        biz_actions = [
            f"Focus sales, marketing, and channel expansion specifically around regional {focus_topic} demand.",
            f"Partner with prominent local stakeholders and organizations operating in the {focus_topic} space.",
            f"Optimize digital ad spend and campaign targeting for regions demonstrating peak {focus_topic} interest."
        ]
    else:
        preset = domain_presets[selected_domain]
        active_weights = {t: preset["weights"].get(t, 0.0) for t in TOPICS}
        domain_desc = preset["desc"]
        policy_actions = preset["policy"]
        biz_actions = preset["business"]

    # Compute composite score for all regions
    strategy_df = result.copy()
    weights_sum = sum(abs(active_weights.get(t, 0.0)) for t in TOPICS)
    norm_factor = weights_sum if weights_sum > 0 else 1.0

    scores = np.zeros(len(strategy_df))
    for t in TOPICS:
        scores += strategy_df[f"{t}_z"].to_numpy() * active_weights.get(t, 0.0)
    scores = scores / norm_factor

    strategy_df["Priority_Score"] = np.round(scores, 3)

    def assign_tier(s):
        if s >= 0.25:
            return "Tier 1: High Priority"
        elif s >= -0.15:
            return "Tier 2: Moderate Priority"
        else:
            return "Tier 3: Emerging / Baseline"

    strategy_df["Priority_Tier"] = strategy_df["Priority_Score"].apply(assign_tier)

    def find_driver(row):
        contributions = {t: row[f"{t}_z"] * active_weights.get(t, 0.0) for t in TOPICS}
        if any(v != 0 for v in contributions.values()):
            return max(contributions, key=contributions.get)
        return max(TOPICS, key=lambda t: row[f"{t}_z"])

    def find_secondary_driver(row, primary):
        other_topics = [t for t in TOPICS if t != primary]
        if not other_topics:
            return primary
        contributions = {t: row[f"{t}_z"] * active_weights.get(t, 0.0) for t in other_topics}
        if any(v != 0 for v in contributions.values()):
            return max(contributions, key=contributions.get)
        return max(other_topics, key=lambda t: row[f"{t}_z"])

    strategy_df["Key_Driver"] = strategy_df.apply(find_driver, axis=1)

    # Dynamic tailored action that directly reflects the uploaded dataset's values
    def generate_recommendation(row):
        tier = row["Priority_Tier"]
        driver = row["Key_Driver"]
        driver_z = float(row.get(f"{driver}_z", 0.0))
        raw_val = row.get(driver, None)
        second_t = find_secondary_driver(row, driver)
        c_num = int(row["Cluster"])

        raw_str = f"search index: {raw_val:.0f}, " if pd.notnull(raw_val) else ""

        if "Tier 1" in tier:
            return (
                f"🚨 High Priority (Cluster {c_num}): Peak demand in {driver} ({raw_str}{driver_z:+.1f}σ) "
                f"with secondary momentum in {second_t}. Deploy targeted initiatives, allocate capital, and expand local presence."
            )
        elif "Tier 2" in tier:
            return (
                f"📈 Growth Opportunity (Cluster {c_num}): Moderate interest in {driver} ({raw_str}{driver_z:+.1f}σ). "
                f"Expand digital outreach, partner with regional channels, and nurture demand in {second_t}."
            )
        else:
            return (
                f"🔍 Baseline / Monitor (Cluster {c_num}): Below-average relative demand in {driver} ({raw_str}{driver_z:+.1f}σ). "
                f"Maintain baseline coverage and observe search shifts before deploying major capital."
            )

    strategy_df["Tailored_Action"] = strategy_df.apply(generate_recommendation, axis=1)

    tier1_count = int((strategy_df["Priority_Tier"] == "Tier 1: High Priority").sum())
    top_region = strategy_df.sort_values(by="Priority_Score", ascending=False).iloc[0]
    dominant_cluster = strategy_df[strategy_df["Priority_Tier"] == "Tier 1: High Priority"]["Cluster"].mode()
    dom_cluster_str = f"Cluster {int(dominant_cluster.iloc[0])}" if not dominant_cluster.empty else "N/A"

    # Contextualize directives with actual regions from the uploaded dataset
    top_3_regions = strategy_df.sort_values(by="Priority_Score", ascending=False)["Region"].head(3).tolist()
    top_3_str = ", ".join(top_3_regions)

    if is_uploaded:
        policy_actions = [
            f"Prioritize public initiatives and capital allocation in top Tier 1 regions ({top_3_str}) indexing highest in {top_region['Key_Driver']}.",
            f"Deploy localized community programs and civic outreach addressing regional demand across {', '.join(TOPICS[:3])}.",
            f"Establish periodic trend feedback loops across regional clusters to gauge public adoption velocity."
        ]
        biz_actions = [
            f"Focus regional go-to-market teams, sales channels, and campaign spend in {top_region['Region']} ({top_region['Priority_Score']:+.2f} score) and {top_3_str}.",
            f"Tailor product value proposition and localized marketing to capitalize on peak demand in {top_region['Key_Driver']}.",
            f"Form regional distribution and channel partnerships to rapidly capture market share in high-priority {dom_cluster_str}."
        ]

    st.info(f"**Mission Scope:** {domain_desc}")

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Tier 1 (High Priority) Regions", f"{tier1_count} / {len(strategy_df)}")
    kpi2.metric("Top Priority Region", f"{top_region['Region']}")
    kpi3.metric("Highest Priority Score", f"{top_region['Priority_Score']:+.2f}")
    kpi4.metric("Leading Cluster", dom_cluster_str)

    s_col1, s_col2 = st.columns([1.6, 1])

    tier_colors = {
        "Tier 1: High Priority": "#E74C3C",
        "Tier 2: Moderate Priority": "#F39C12",
        "Tier 3: Emerging / Baseline": "#2ECC71",
    }

    with s_col1:
        st.markdown("**Ranked Regional Priority Index**")
        sorted_strat = strategy_df.sort_values(by="Priority_Score", ascending=True)
        fig_bar = px.bar(
            sorted_strat,
            x="Priority_Score",
            y="Region",
            orientation="h",
            color="Priority_Tier",
            color_discrete_map=tier_colors,
            title=f"Composite Priority Scores Across Regions ({data_source})",
            labels={"Priority_Score": "Priority Score", "Region": "Region"},
            height=max(400, min(800, len(strategy_df) * 22)),
            hover_data={t: True for t in TOPICS},
        )
        fig_bar.update_layout(
            legend_title_text="Priority Tier",
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig_bar, use_container_width=True, key="strategic_priority_bar")

    with s_col2:
        st.markdown("**Priority Tier Breakdown by Cluster**")
        cluster_tier_matrix = pd.crosstab(
            strategy_df["Cluster"].astype(str),
            strategy_df["Priority_Tier"]
        ).reset_index()
        cluster_tier_matrix["Cluster"] = "Cluster " + cluster_tier_matrix["Cluster"]
        fig_matrix = px.bar(
            cluster_tier_matrix.melt(id_vars="Cluster", var_name="Priority Tier", value_name="Count"),
            x="Cluster",
            y="Count",
            color="Priority Tier",
            color_discrete_map=tier_colors,
            barmode="stack",
            title="Cluster Composition by Tier",
            height=320,
        )
        fig_matrix.update_layout(margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_matrix, use_container_width=True, key="cluster_tier_breakdown")

        st.markdown("**Active Topic Weights**")
        weight_df = pd.DataFrame({
            "Topic": TOPICS,
            "Assigned Weight": [active_weights.get(t, 0.0) for t in TOPICS]
        })
        with st.expander("🔢 View Assigned Topic Weights", expanded=is_tech):
            st.dataframe(weight_df, hide_index=True, use_container_width=True)

    st.subheader("💡 Exploratory Strategic Playbook (Brainstorming Prompts)")
    st.caption("Heuristic suggestions based on key topic drivers. Treat these as prompts for discussion, not model conclusions.")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.markdown("#### 🏛️ Public Policy & Governance Brainstorming Prompts")
        for act in policy_actions:
            st.markdown(f"- {act}")
    with p_col2:
        st.markdown("#### 💼 Commercial & GTM Brainstorming Prompts")
        for act in biz_actions:
            st.markdown(f"- {act}")

    st.subheader("Regional Priority Ranking & Screening Prompts")
    st.caption("Rule-based prioritization tiers (Tiers 1–3) to help guide deeper exploratory investigation.")
    filter_tier = st.selectbox(
        "Filter Action Plan by Tier",
        ["All Tiers", "Tier 1: High Priority", "Tier 2: Moderate Priority", "Tier 3: Emerging / Baseline"],
        key="filter_action_plan_tier",
    )
    display_plan = strategy_df.copy()
    if filter_tier != "All Tiers":
        display_plan = display_plan[display_plan["Priority_Tier"] == filter_tier]

    plan_table = display_plan[[
        "Region", "Cluster", "Priority_Score", "Priority_Tier", "Key_Driver", "Tailored_Action"
    ]].sort_values(by="Priority_Score", ascending=False)

    if not is_tech:
        exec_plan_table = display_plan[[
            "Region", "Cluster", "Priority_Tier", "Key_Driver", "Tailored_Action"
        ]].copy()
        exec_plan_table.rename(columns={"Cluster": "Persona"}, inplace=True)
        st.dataframe(exec_plan_table, hide_index=True, use_container_width=True)
        with st.expander("🔢 View Detailed Priority Scores & Mathematical Ranking Values", expanded=False):
            st.dataframe(plan_table, hide_index=True, use_container_width=True)
    else:
        st.dataframe(plan_table, hide_index=True, use_container_width=True)

    export_csv = plan_table.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Strategic Action Plan (CSV)",
        data=export_csv,
        file_name="rise_strategic_regional_action_plan.csv",
        mime="text/csv",
        help="Download the prioritized intervention plan for reporting and presentation.",
        key="download_action_plan_csv",
    )

with tabs[4]:
    st.subheader("🤖 AI Executive Interpretation Assistant")
    st.caption(
        "Synthesize your active clustering results and priority index into an executive-ready analytical prompt. "
        "Click the copy button in the top-right corner of the prompt box and paste it directly into ChatGPT, Gemini, or Claude."
    )

    ac1, ac2, ac3, ac4 = st.columns(4)
    ac1.metric("Active Dataset", f"{len(result)} regions")
    ac2.metric("Topics Modeled", f"{len(TOPICS)} topics")
    ac3.metric("Top Priority Region", f"{top_region['Region']}")
    ac4.metric("Leading Cluster", dom_cluster_str)

    # Format cluster profile centroids
    centroid_summary_lines = []
    for c_idx in profiles.index:
        top_c_topics = profiles.loc[c_idx].sort_values(ascending=False)
        top_strengths = [f"{t} ({top_c_topics[t]:+.2f}σ)" for t in top_c_topics.index[:3]]
        members_c = result.loc[result["Cluster"] == c_idx, "Region"].tolist()
        centroid_summary_lines.append(
            f"- **Cluster {c_idx}** ({len(members_c)} regions): Top traits: {', '.join(top_strengths)}. Sample regions: {', '.join(members_c[:4])}."
        )
    centroid_summary_str = "\n".join(centroid_summary_lines)

    tier1_regions_list = strategy_df[strategy_df["Priority_Tier"] == "Tier 1: High Priority"].sort_values(by="Priority_Score", ascending=False)
    tier1_items = [
        f"  * {r['Region']} (Score: {r['Priority_Score']:+.2f}, Top Driver: {r['Key_Driver']})"
        for _, r in tier1_regions_list.head(8).iterrows()
    ]
    tier1_summary_str = "\n".join(tier1_items) if tier1_items else "  * No regions currently categorized in Tier 1."

    ai_prompt_text = f"""Act as a Senior Data & Public Policy Strategist. Analyze the following unsupervised machine learning clustering results from a regional search-interest study.

### 1. Analysis Context & Model Parameters
- Dataset: {data_source} ({len(result)} regions, {len(TOPICS)} search topics)
- Active Topics: {', '.join(TOPICS)}
- Algorithm: {algorithm} (K={k}, distance: {metrics['distance']})
- Quality Metrics: Silhouette Score = {metrics['silhouette']:.4f}, Davies-Bouldin Index = {metrics['dbi']:.4f}, PCA Explained Variance (2D) = {metrics['variance']:.1%}
- Active Mission Focus: {domain_desc}

### 2. Cluster Fingerprints (Centroids in Standardized Space)
{centroid_summary_str}

### 3. Priority Index & Tier 1 Leading Regions
- Highest Priority Score: {top_region['Region']} ({top_region['Priority_Score']:+.2f})
- Dominant Cluster in Tier 1: {dom_cluster_str}
- Top Priority Regions:
{tier1_summary_str}

### 4. Required Analysis & Deliverables
Please synthesize these results into an executive briefing covering:
1. Behavioral Fingerprints: What distinct public interest profiles or behavioral personas do these clusters represent?
2. Targeted Interventions: For the Tier 1 priority regions, what specific public policy initiatives or localized programs would you recommend?
3. Commercial & Go-To-Market Playbook: How can businesses and digital services tailor their offerings to these distinct regional demand profiles?
4. Responsible Use & Data Caveats: Given that Google Trends measures relative search interest (not absolute volume, public need, or unemployment rates), what critical limitations must leadership keep in mind?
"""

    st.markdown("### 📋 Ready-to-Copy Engineered Prompt")
    st.caption("Click the copy icon in the top right of the code block:")
    st.code(ai_prompt_text, language="markdown")

    st.markdown("### 🚀 Paste Directly Into Your Preferred AI Platform")
    col_link1, col_link2, col_link3 = st.columns(3)
    col_link1.link_button("👉 Open ChatGPT", "https://chatgpt.com", use_container_width=True)
    col_link2.link_button("👉 Open Google Gemini", "https://gemini.google.com", use_container_width=True)
    col_link3.link_button("👉 Open Claude", "https://claude.ai", use_container_width=True)

    st.markdown("---")
    st.markdown("#### 💡 Follow-Up Prompts to Ask the AI:")
    st.markdown(
        """
        - *\"What specific risks might emerge if policy decisions solely target Tier 1 regions and ignore Tier 3 baseline regions?\"*
        - *\"How can we design an A/B pilot testing framework in the top-ranking region before broad expansion?\"*
        - *\"Summarize the key differences between the cluster centroids in a 1-page memo for executive leadership.\"*
        """
    )

# REGIONAL MAP
with tabs[5]:
    st.subheader("🇮🇳 India Regional Cluster Infographic Map")
    st.caption(
        "Interactive geospatial infographic displaying regional search-interest clusters with crisp state boundaries. "
        "*(Note: Mapped scores reflect relative search share within each state on a 0–100 scale, not total query counts or census population demand.)*"
    )
    geojson_path = os.path.join("data", "india_states.geojson")

    if not os.path.exists(geojson_path):
        st.info("ℹ️ Regional boundary GeoJSON file (`data/india_states.geojson`) not found. Geospatial map display is available when running with full project assets.")
    else:
        with open(geojson_path, "r", encoding="utf-8") as f:
            india_geojson = json.load(f)

        # Prepare data for mapping
        map_data = result.copy()
        map_data["Region"] = map_data["Region"].astype(str).str.strip()
        # Merge small union territories and align state naming conventions
        combined_ut = "Dadra and Nagar Haveli and Daman and Diu"
        map_data["Map_Region"] = map_data["Region"].replace({
            "Dadra and Nagar Haveli": combined_ut,
            "Daman and Diu": combined_ut,
            "Andaman and Nicobar Islands": "Andaman & Nicobar",
            "Jammu and Kashmir": "Jammu & Kashmir",
        })

        # Aggregate metrics per region
        def cluster_assignment(series):
            vals = series.unique()
            return int(vals[0]) if len(vals) == 1 else -1

        aggregation = {
            "Cluster": ("Cluster", cluster_assignment),
            "Region": ("Region", lambda x: ", ".join(x)),
        }
        for topic in TOPICS:
            aggregation[topic] = (topic, "mean")

        map_plot_data = (
            map_data
            .groupby("Map_Region")
            .agg(**aggregation)
            .reset_index()
        )

        # Human-readable cluster label
        map_plot_data["Cluster_Label"] = map_plot_data["Cluster"].apply(
            lambda c: "Mixed / Merged Regions" if c == -1 else f"Cluster {int(c)}"
        )

        # Include Ladakh explicitly with "No Data Available" status
        if "Ladakh" not in map_plot_data["Map_Region"].values:
            ladakh_row = {
                "Map_Region": "Ladakh",
                "Region": "Ladakh (No separate Google Trends data)",
                "Cluster": -99,
                "Cluster_Label": "No Data Available",
            }
            for topic in TOPICS:
                ladakh_row[topic] = np.nan
            map_plot_data = pd.concat([map_plot_data, pd.DataFrame([ladakh_row])], ignore_index=True)

        # Verify mapping to GeoJSON features
        geo_names = {f["properties"]["name"] for f in india_geojson["features"]}
        matched = map_plot_data[map_plot_data["Map_Region"].isin(geo_names)].copy()
        unmatched = sorted(set(map_plot_data["Map_Region"]) - geo_names)
        missing_data = sorted(geo_names - set(map_plot_data["Map_Region"]))

        # KPI Header row
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Mapped Regions", f"{len(matched)} / {len(geo_names)}")
        active_clusters = matched[matched["Cluster"] >= 0]["Cluster"].nunique()
        mc2.metric("Clusters Formed", f"{active_clusters}")
        valid_clusters = matched[matched["Cluster_Label"] != "No Data Available"]["Cluster_Label"]
        largest_c = valid_clusters.value_counts().idxmax() if not valid_clusters.empty else "N/A"
        largest_n = valid_clusters.value_counts().max() if not valid_clusters.empty else 0
        mc3.metric("Dominant Cluster", f"{largest_c} ({largest_n} states)")
        mc4.metric("Unmatched Regions", len(unmatched))

        if len(matched) > 0:
            if unmatched:
                st.warning(f"Dataset regions not found in GeoJSON: {', '.join(unmatched)}")
            if missing_data:
                st.caption(f"Features in GeoJSON without search data: {', '.join(missing_data)}")

            matched = matched.sort_values(by="Cluster")

            # Dynamic qualitative color mapping for crisp, attractive cluster contrast
            unique_clusters = sorted(matched["Cluster_Label"].unique())
            qualitative_palette = [
                "#38bdf8",  # Sky Blue / Cyan (matches infographic style)
                "#f59e0b",  # Amber / Warm Gold
                "#34d399",  # Emerald Green
                "#a78bfa",  # Soft Violet
                "#f87171",  # Soft Coral
                "#fb923c",  # Warm Orange
                "#ec4899",  # Rose Pink
                "#2dd4bf",  # Teal
            ]
            color_discrete_map = {}
            palette_idx = 0
            for cl in unique_clusters:
                if "no data" in cl.lower():
                    color_discrete_map[cl] = "#64748b"  # Muted Slate Neutral for No Data
                elif "mixed" in cl.lower():
                    color_discrete_map[cl] = "#94a3b8"  # Slate Neutral for Merged
                else:
                    color_discrete_map[cl] = qualitative_palette[palette_idx % len(qualitative_palette)]
                    palette_idx += 1

            # Rich, elegant HTML tooltip on hover showing state and topic values
            def build_hover(row):
                if row["Cluster_Label"] == "No Data Available":
                    lines = [
                        f"<b style='font-size:15px;color:#ffffff;'>📍 {row['Map_Region']}</b>",
                        "<span style='color:#94a3b8;'>Status:</span> <b style='color:#f87171;'>No Data Available</b>",
                        "<span style='color:#475569;'>───────────────────────────</span>",
                        "<span style='color:#cbd5e1;font-size:12px;'>Google Trends does not report search interest</span>",
                        "<span style='color:#cbd5e1;font-size:12px;'>for Ladakh separately (bundled with J&K).</span>",
                    ]
                    return "<br>".join(lines)

                lines = [
                    f"<b style='font-size:15px;color:#ffffff;'>📍 {row['Map_Region']}</b>",
                    f"<span style='color:#94a3b8;'>Cluster:</span> <b style='color:#38bdf8;'>{row['Cluster_Label']}</b>",
                ]
                if row['Region'] != row['Map_Region']:
                    lines.append(f"<span style='color:#64748b;font-size:11px;'>Constituents: {row['Region']}</span>")
                lines.append("<span style='color:#475569;'>───────────────────────────</span>")
                lines.append("<b style='color:#e2e8f0;'>Search Interest Profile:</b>")
                for t in TOPICS:
                    val = row[t]
                    val_str = f"{val:.1f}" if pd.notnull(val) else "N/A"
                    lines.append(f"• <span style='color:#cbd5e1;'>{t}:</span> <b style='color:#ffffff;'>{val_str}</b>")
                return "<br>".join(lines)

            matched["hover_info"] = matched.apply(build_hover, axis=1)

            # Two-column Infographic Dashboard Layout (matching user reference image)
            map_col, stats_col = st.columns([1.55, 1], gap="medium")

            with map_col:
                map_style_choice = st.radio(
                    "Display Style",
                    ["🎨 Clean Infographic Vector (Isolated India)", "🌐 Tile Basemap View"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="map_display_style"
                )

                if map_style_choice == "🎨 Clean Infographic Vector (Isolated India)":
                    fig_map = px.choropleth(
                        matched,
                        geojson=india_geojson,
                        locations="Map_Region",
                        featureidkey="properties.name",
                        color="Cluster_Label",
                        color_discrete_map=color_discrete_map,
                        custom_data=["hover_info"],
                    )
                    fig_map.update_geos(
                        fitbounds="locations",
                        visible=False,
                    )
                    fig_map.update_traces(
                        hovertemplate="%{customdata[0]}<extra></extra>",
                        marker_line_width=1.5,
                        marker_line_color="#0f172a",
                    )
                    fig_map.update_layout(
                        height=720,
                        margin=dict(l=0, r=0, t=10, b=0),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        hoverlabel=dict(
                            bgcolor="#0f172a",
                            font_size=13,
                            font_family="Inter, Roboto, sans-serif",
                            font_color="#f8fafc",
                            bordercolor="#38bdf8",
                        ),
                        legend_title_text="Cluster",
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="center",
                            x=0.5,
                        ),
                    )
                    st.plotly_chart(fig_map, use_container_width=True)
                else:
                    # Tile basemap view (cross-version compatible)
                    fig_map = None
                    if hasattr(px, "choropleth_map"):
                        try:
                            fig_map = px.choropleth_map(
                                matched,
                                geojson=india_geojson,
                                locations="Map_Region",
                                featureidkey="properties.name",
                                color="Cluster_Label",
                                color_discrete_map=color_discrete_map,
                                custom_data=["hover_info"],
                                title="RISE — Regional Interest Clusters (India)",
                                map_style="carto-positron",
                                zoom=3.8,
                                center={"lat": 22.5, "lon": 82.0},
                                opacity=0.85,
                            )
                        except Exception:
                            fig_map = None

                    if fig_map is None and hasattr(px, "choropleth_mapbox"):
                        try:
                            fig_map = px.choropleth_mapbox(
                                matched,
                                geojson=india_geojson,
                                locations="Map_Region",
                                featureidkey="properties.name",
                                color="Cluster_Label",
                                color_discrete_map=color_discrete_map,
                                custom_data=["hover_info"],
                                title="RISE — Regional Interest Clusters (India)",
                                mapbox_style="carto-positron",
                                zoom=3.8,
                                center={"lat": 22.5, "lon": 82.0},
                                opacity=0.85,
                            )
                        except Exception:
                            fig_map = None

                    if fig_map is None:
                        fig_map = px.choropleth(
                            matched,
                            geojson=india_geojson,
                            locations="Map_Region",
                            featureidkey="properties.name",
                            color="Cluster_Label",
                            color_discrete_map=color_discrete_map,
                            custom_data=["hover_info"],
                        )
                        fig_map.update_geos(fitbounds="locations", visible=False)

                    fig_map.update_traces(
                        hovertemplate="%{customdata[0]}<extra></extra>",
                        marker_line_width=1.2,
                        marker_line_color="#1e293b",
                    )
                    fig_map.update_layout(
                        height=720,
                        margin=dict(l=0, r=0, t=10, b=0),
                        paper_bgcolor="rgba(0,0,0,0)",
                        hoverlabel=dict(
                            bgcolor="#0f172a",
                            font_size=13,
                            font_family="Inter, Roboto, sans-serif",
                            font_color="#f8fafc",
                            bordercolor="#38bdf8",
                        ),
                        legend_title_text="Cluster",
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="center",
                            x=0.5,
                        ),
                    )
                    st.plotly_chart(fig_map, use_container_width=True)

            with stats_col:
                st.markdown("#### 🍩 Cluster Breakdown (FIG. 1)")
                c_counts = matched["Cluster_Label"].value_counts().reset_index()
                c_counts.columns = ["Cluster", "Regions"]

                fig_donut = go.Figure(data=[go.Pie(
                    labels=c_counts["Cluster"],
                    values=c_counts["Regions"],
                    hole=0.62,
                    marker=dict(
                        colors=[color_discrete_map.get(c, "#38bdf8") for c in c_counts["Cluster"]],
                        line=dict(color="#0f172a", width=2)
                    ),
                    textinfo="label+percent",
                    textposition="outside",
                    showlegend=False,
                )])
                fig_donut.update_layout(
                    height=230,
                    margin=dict(l=10, r=10, t=20, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(size=11),
                )
                st.plotly_chart(fig_donut, use_container_width=True)

                st.markdown("#### 📊 Mean Search Interest by Cluster (FIG. 2)")
                c_means = matched[matched["Cluster_Label"] != "No Data Available"].groupby("Cluster_Label")[TOPICS].mean().reset_index()
                c_melt = c_means.melt(id_vars="Cluster_Label", var_name="Topic", value_name="Interest")
                fig_bar_topics = px.bar(
                    c_melt,
                    x="Interest",
                    y="Topic",
                    color="Cluster_Label",
                    color_discrete_map=color_discrete_map,
                    barmode="group",
                    orientation="h",
                    height=220,
                )
                fig_bar_topics.update_layout(
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    xaxis_title="Avg Interest",
                    yaxis_title="",
                )
                st.plotly_chart(fig_bar_topics, use_container_width=True)

                st.markdown("#### 📍 Regional Dossier")
                sorted_state_names = sorted(matched["Map_Region"].unique())
                inspect_state = st.selectbox(
                    "Inspect state data",
                    sorted_state_names,
                    key="map_inspect_state_select",
                    label_visibility="collapsed"
                )
                state_row = matched[matched["Map_Region"] == inspect_state].iloc[0]
                badge_color = color_discrete_map.get(state_row["Cluster_Label"], "#38bdf8")
                with st.container(border=True):
                    st.markdown(f"**📍 {inspect_state}**")
                    st.markdown(f"Cluster Assignment: **`{state_row['Cluster_Label']}`**")
                if state_row["Cluster_Label"] == "No Data Available":
                    st.info("No separate Google Trends search interest data is available for Ladakh (historically bundled with Jammu & Kashmir).")
                else:
                    for t in TOPICS:
                        score = float(state_row[t])
                        st.caption(f"{t}: **{score:.1f}**")
                        st.progress(min(1.0, max(0.0, score / 100.0)))
        else:
            st.info(
                "None of the regions in this dataset match the built-in India state boundaries GeoJSON. "
                "Map choropleth visualization is available when region names match Indian states and union territories. "
                "Your clustering model, topic profiles, and strategic priority matrix are fully computed and viewable in the other tabs."
            )
            fig_bar = px.bar(
                result.sort_values(by=["Cluster", "Region"]),
                x="Region",
                y="Cluster",
                color=result["Cluster"].astype(str),
                title="Regional Cluster Assignments",
                labels={"Cluster": "Cluster ID"},
                color_discrete_sequence=BRIGHT_PALETTE,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

with tabs[6]:
    st.subheader("Model Quality & Grouping Diagnostics")
    st.caption("These statistical benchmarks evaluate how distinct, compact, and reliable the discovered regional clusters are.")

    sil = metrics["silhouette"]
    if sil > 0.35:
        health_status = "🟢 Strong Separation"
        health_desc = "The discovered clusters represent distinctly separated, well-defined regional profiles."
        st.success(f"**Diagnostic Assessment: {health_status}**\n\n{health_desc}")
    elif sil > 0.15:
        health_status = "🟡 Balanced / Natural Overlap"
        health_desc = "The clusters capture clear directional behavioral tendencies with expected gradual transitions between neighboring states."
        st.info(f"**Diagnostic Assessment: {health_status}**\n\n{health_desc}")
    else:
        health_status = "🟠 Subtle Distinction"
        health_desc = "Regional search interest is relatively uniform across the selected topics."
        st.warning(f"**Diagnostic Assessment: {health_status}**\n\n{health_desc}")

    if not is_tech:
        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            st.markdown("**Cluster Separation**")
            st.markdown(f"### {health_status.split()[0]} {health_status.split()[1]}")
            st.caption("How distinct groups are from one another geometrically")
        with ec2:
            st.markdown("**Cluster Compactness**")
            cohesion_label = "🟢 High Cohesion" if metrics['dbi'] < 1.0 else "🟡 Moderate Cohesion"
            st.markdown(f"### {cohesion_label}")
            st.caption("How tightly states cluster within their group")
        with ec3:
            st.markdown("**Visual Map Clarity**")
            var_label = "🟢 High Fidelity" if metrics['variance'] > 0.6 else "🟡 Moderate Fidelity"
            st.markdown(f"### {var_label}")
            st.caption("Fidelity of 2D visualization to multi-topic data")

        with st.expander("🔢 View Mathematical Validation Metrics (Silhouette, DBI, Variance)", expanded=False):
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Cluster Separation (Silhouette)",
                f"{metrics['silhouette']:.3f}",
                help="Silhouette Score: Measures how distinct clusters are from each other (-1 to +1). Higher values mean clearer separation."
            )
            m2.metric(
                "Cluster Cohesion (Davies-Bouldin)",
                f"{metrics['dbi']:.3f}",
                help="Davies-Bouldin Index: Measures how tightly grouped states are within their cluster. Lower values indicate tighter, more coherent groups."
            )
            m3.metric(
                "2D Variance Captured (PCA)",
                f"{metrics['variance']:.1%}",
                help="Percentage of the overall multi-topic behavioral variation captured in the 2D visual charts."
            )
            st.caption(f"Optimization Objective ({metrics['objective_name']}): {metrics['objective']:.2f} · Stability runs: {n_init}")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Cluster Separation",
            f"{metrics['silhouette']:.2f}",
            help="Silhouette Score: Measures how distinct clusters are from each other (-1 to +1). Higher values mean clearer separation."
        )
        m2.metric(
            "Cluster Cohesion",
            f"{metrics['dbi']:.2f}",
            help="Davies-Bouldin Index: Measures how tightly grouped states are within their cluster. Lower values indicate tighter, more coherent groups."
        )
        m3.metric(
            "2D Variance Captured",
            f"{metrics['variance']:.0%}",
            help="Percentage of the overall multi-topic behavioral variation captured in the 2D visual charts."
        )

    # ── Plain-Language Guide for Metrics (What they can and cannot tell you) ──
    with st.expander("📖 Plain-Language Guide: What Each Metric Can and Cannot Tell You", expanded=False):
        st.markdown(
            """
            | Metric | What It CAN Tell You | What It CANNOT Tell You |
            | :--- | :--- | :--- |
            | **Silhouette Score** `(-1 to +1)` | Measures how cleanly separated and distinct the clusters are geometrically. Values > 0.2 indicate that regions are closer to their own cluster center than to neighboring clusters. | Whether the groups make real-world socio-economic sense, or if K is the 'true' demographic number. In real human data with gradual geographic transitions, scores between 0.2 and 0.4 are completely normal. |
            | **Davies–Bouldin Index (DBI)** | The ratio of within-cluster spread to between-cluster distance (lower is better, indicating tighter, more isolated groups). | Cannot evaluate non-Euclidean geometries (like Manhattan distance), and a low score does not guarantee real-world policy usefulness. |
            | **Inertia / WCSS** | Total internal compactness (sum of distances from each state to its group center). | Cannot pick the best K on its own (it always drops as K increases, reaching 0 when K=N). Furthermore, squared Euclidean WCSS and Manhattan L1 inertia cannot be compared against each other. |
            | **2D PCA Projection Variance** | What fraction of total multi-topic behavioral variation is retained when compressing 6 dimensions down to 2 for flat-screen exploration. | Does not perform the clustering (clustering runs in the full dimensional space), and does not show variations contained in the omitted higher dimensions. |
            | **Adjusted Rand Index (ARI Stability)** | How consistently independent random starting points converge on the same regional groupings (reproducibility across runs). | Cannot tell you if the dataset itself is biased or if Google Trends searches reflect ground-truth reality. High stability simply confirms the algorithm's partition is mathematically robust. |
            """
        )

    # ── K Comparison: compare multiple K values in one run (Change 1 & 3) ──
    max_k_compare = min(8, len(data) - 1)
    if max_k_compare >= 2:
        X_compare = st.session_state.scaled
        k_range = list(range(2, max_k_compare + 1))
        k_comparison_rows = []
        for k_val in k_range:
            # 1. K-Means (Academic Baseline)
            km = KMeans(n_clusters=k_val, random_state=42, n_init=n_init)
            km_labels = km.fit_predict(X_compare)
            km_inertia = float(km.inertia_)
            km_sil, km_dbi = safe_metrics(X_compare, km_labels, "euclidean")

            # 2. K-Medians (Manhattan L1 Outlier Comparison)
            kmed_labels, _, kmed_inertia = fit_kmedians_best(X_compare, k_val, n_init=n_init)
            kmed_sil, kmed_dbi = safe_metrics(X_compare, kmed_labels, "manhattan")

            k_comparison_rows.append({
                "K": k_val,
                "K-Means WCSS (L2²)": round(km_inertia, 2),
                "K-Means Silhouette": round(km_sil, 3) if not np.isnan(km_sil) else None,
                "K-Means DBI (Euclidean)": round(km_dbi, 3) if not np.isnan(km_dbi) else None,
                "K-Medians L1 Inertia": round(kmed_inertia, 2),
                "K-Medians Silhouette": round(kmed_sil, 3) if not np.isnan(kmed_sil) else None,
                "K-Medians DBI (Euclidean metric)*": round(kmed_dbi, 3) if not np.isnan(kmed_dbi) else None,
            })
        k_comp_df = pd.DataFrame(k_comparison_rows)

        with st.expander("📊 Compare Alternative Group Counts (K = 2 to 8) — Technical Validation", expanded=is_tech):
            st.caption(
                "Evaluate clustering quality across K values (2 to 8). "
                "Below, **K-Means (Standard Euclidean baseline)** and **K-Medians (Manhattan L1 outlier-resilient comparison)** "
                "are computed side-by-side to justify the chosen number of clusters."
            )
            # Objective Function Warning Note
            st.warning(
                "⚠️ **Note on Objective Functions & Inertia:**\n\n"
                "- **K-Means WCSS** measures the sum of squared Euclidean distances: $\\sum_{x_i \\in C_k} \\|x_i - \\mu_k\\|_2^2$.\n"
                "- **K-Medians $L_1$ Inertia** measures the sum of absolute Manhattan distances: $\\sum_{x_i \\in C_k} \\|x_i - m_k\\|_1$.\n\n"
                "Because they optimize fundamentally different objectives with different mathematical units, **their raw values cannot be compared against each other**. "
                "Instead, observe the rate of decrease (elbow curvature) for each algorithm independently."
            )

            # Highlight the currently selected K
            st.markdown(f"**Currently selected in sidebar: K = {k} ({algorithm})** (highlighted below)")
            st.dataframe(
                k_comp_df.style.apply(
                    lambda row: ["background-color: rgba(79, 70, 229, 0.14); font-weight: bold;" if row["K"] == k else "" for _ in row],
                    axis=1
                ),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "* **Note on DBI for K-Medians:** `sklearn.metrics.davies_bouldin_score` evaluates cluster dispersion using Euclidean geometry. "
                "For K-Medians (which optimizes Manhattan distance), DBI provides a standard Euclidean compactness benchmark, but does not measure L1 separation."
            )

            # Comparative line charts
            k_chart_col1, k_chart_col2 = st.columns(2)
            with k_chart_col1:
                fig_sil_compare = go.Figure()
                fig_sil_compare.add_trace(go.Scatter(
                    x=k_comp_df["K"], y=k_comp_df["K-Means Silhouette"],
                    mode="lines+markers", name="K-Means (Euclidean)",
                    line=dict(color="#4F46E5", width=2)
                ))
                fig_sil_compare.add_trace(go.Scatter(
                    x=k_comp_df["K"], y=k_comp_df["K-Medians Silhouette"],
                    mode="lines+markers", name="K-Medians (Manhattan)",
                    line=dict(color="#10B981", width=2, dash="dash")
                ))
                fig_sil_compare.add_vline(x=k, line_dash="dot", line_color="#f59e0b",
                                          annotation_text=f"Selected K={k}")
                fig_sil_compare.update_layout(
                    title="Silhouette Score vs. K (higher = better separation)",
                    xaxis_title="K (Clusters)", yaxis_title="Silhouette Score",
                    legend=dict(orientation="h", y=1.12),
                    height=340
                )
                st.plotly_chart(fig_sil_compare, use_container_width=True, key="k_comp_silhouette")

            with k_chart_col2:
                fig_dbi_compare = go.Figure()
                fig_dbi_compare.add_trace(go.Scatter(
                    x=k_comp_df["K"], y=k_comp_df["K-Means DBI (Euclidean)"],
                    mode="lines+markers", name="K-Means (Euclidean DBI)",
                    line=dict(color="#4F46E5", width=2)
                ))
                fig_dbi_compare.add_trace(go.Scatter(
                    x=k_comp_df["K"], y=k_comp_df["K-Medians DBI (Euclidean metric)*"],
                    mode="lines+markers", name="K-Medians (evaluated with Euclidean DBI)",
                    line=dict(color="#10B981", width=2, dash="dash")
                ))
                fig_dbi_compare.add_vline(x=k, line_dash="dot", line_color="#f59e0b",
                                          annotation_text=f"Selected K={k}")
                fig_dbi_compare.update_layout(
                    title="Davies-Bouldin Index (Euclidean metric) vs. K (lower = tighter clusters)",
                    xaxis_title="K (Clusters)", yaxis_title="DBI Score",
                    legend=dict(orientation="h", y=1.12),
                    height=340
                )
                st.plotly_chart(fig_dbi_compare, use_container_width=True, key="k_comp_dbi")

            # Recommendation and justification text (clearly separating algorithmic calculation from analyst interpretation)
            best_km_sil_k = k_comp_df.loc[k_comp_df["K-Means Silhouette"].idxmax(), "K"] if k_comp_df["K-Means Silhouette"].notna().any() else k
            best_km_dbi_k = k_comp_df.loc[k_comp_df["K-Means DBI (Euclidean)"].idxmin(), "K"] if k_comp_df["K-Means DBI (Euclidean)"].notna().any() else k
            best_sil_val = k_comp_df.loc[k_comp_df["K"] == best_km_sil_k, "K-Means Silhouette"].values[0]
            best_dbi_val = k_comp_df.loc[k_comp_df["K"] == best_km_dbi_k, "K-Means DBI (Euclidean)"].values[0]

            st.info(
                f"**Algorithmic Metrics vs. Human Domain Interpretation:**\n\n"
                f"1. **Algorithmic Calculations:**\n"
                f"   - Standard **K-Means** cluster separation is mathematically highest at **K = {int(best_km_sil_k)}** (Silhouette: {best_sil_val:.3f}).\n"
                f"   - Intra-cluster compactness is mathematically optimal at **K = {int(best_km_dbi_k)}** (DBI: {best_dbi_val:.3f}).\n\n"
                f"2. **Analyst / Stakeholder Interpretation:**\n"
                f"   - If choosing **K = {k}**, this represents a **qualitative analytical trade-off** chosen by the user, not an automated calculation. "
                f"Supporting reasons for selecting K = {k}: it groups 36 regional units into manageable, distinct behavioral archetypes "
                f"without over-fragmenting small cohorts into single-state clusters, making the results directly interpretable for governance and strategic resource allocation."
            )

    # ── Active-dataset stability: ARI across random starts (Change 2) ──
    st.subheader("Grouping Reliability Check")
    n_stability_runs = 20
    X_stab = st.session_state.scaled
    stab_labels_list = []
    for seed in range(n_stability_runs):
        if algorithm == "K-Means (Euclidean)":
            km_s = KMeans(n_clusters=k, random_state=seed, n_init=1)
            stab_labels_list.append(km_s.fit_predict(X_stab))
        else:
            sl, _, _ = k_medians(X_stab, k, max_iter=100, random_state=seed)
            stab_labels_list.append(sl)

    # Pairwise ARI
    ari_scores = []
    for i in range(n_stability_runs):
        for j in range(i + 1, n_stability_runs):
            ari_scores.append(adjusted_rand_score(stab_labels_list[i], stab_labels_list[j]))
    mean_ari = float(np.mean(ari_scores))
    std_ari = float(np.std(ari_scores))
    min_ari = float(np.min(ari_scores))

    if not is_tech:
        if mean_ari > 0.9:
            st.success("✅ **Very High Reliability:** Repeating the analysis consistently produces the same regional groups.")
        elif mean_ari > 0.7:
            st.info("🟡 **Moderate Reliability:** Main groups are consistent, with minor shifts among border regions.")
        else:
            st.warning("🟠 **Sensitive Grouping:** Assignments vary across runs. Try choosing fewer groups for clearer separation.")
    else:
        if mean_ari > 0.9:
            st.success(f"✅ **Highly stable:** Mean ARI = {mean_ari:.4f} across {n_stability_runs} runs. The same groupings recur reliably.")
        elif mean_ari > 0.7:
            st.warning(f"⚠️ **Moderately stable:** Mean ARI = {mean_ari:.4f}. Most runs agree, but some boundary states shift between clusters.")
        else:
            st.error(f"🔴 **Low stability:** Mean ARI = {mean_ari:.4f}. Cluster assignments vary significantly across random starts. Consider fewer clusters or more initializations.")

    with st.expander("🔬 View Reproducibility Math & ARI Distribution", expanded=is_tech):
        st.caption(
            "Measures whether the same cluster assignments recur across independent random starts "
            "on the **currently loaded dataset** — not saved benchmark results."
        )
        ari_col1, ari_col2, ari_col3 = st.columns(3)
        ari_col1.metric("Mean Pairwise ARI", f"{mean_ari:.4f}",
                        help="Average agreement between all pairs of runs. 1.0 = identical assignments every time.")
        ari_col2.metric("Std Dev ARI", f"{std_ari:.4f}",
                        help="Spread of agreement scores. Low = consistent.")
        ari_col3.metric("Min ARI", f"{min_ari:.4f}",
                        help="Worst-case agreement between any two runs.")

        fig_ari_hist = px.histogram(
            x=ari_scores, nbins=20,
            title=f"Distribution of Pairwise ARI Scores ({n_stability_runs} runs, {len(ari_scores)} pairs)",
            labels={"x": "Adjusted Rand Index", "y": "Count"},
        )
        fig_ari_hist.add_vline(x=mean_ari, line_dash="dash", line_color="#f59e0b",
                               annotation_text=f"Mean = {mean_ari:.3f}")
        st.plotly_chart(fig_ari_hist, use_container_width=True, key="ari_histogram")

    # Legacy saved benchmark (kept but clearly labeled)
    stability_path = os.path.join("data", "batch_stability.csv")
    if os.path.exists(stability_path):
        with st.expander("📂 Saved Benchmark Stability (pre-computed, 36-region India dataset)", expanded=False):
            stability = pd.read_csv(stability_path)
            st.caption(
                "These are pre-computed results from the project benchmark dataset, "
                "not from the currently loaded data. Use the active-dataset ARI above for your analysis."
            )
            st.dataframe(stability.round(4), use_container_width=True, hide_index=True)
            fig = px.line(
                stability, x="K", y="Mean ARI", markers=True,
                title="Benchmark: mean agreement across best-of-20 batches"
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Reproducibility Report Download (Change 8) ──
    st.subheader("Reproducibility & Export")
    if algorithm == "K-Means (Euclidean)":
        seed_protocol = f"random_state=42 (scikit-learn KMeans with n_init={n_init} internal restarts)"
    else:
        seed_protocol = f"0 through {n_init - 1} (custom best-of-{n_init} restarts via np.random.default_rng(seed))"

    report_lines = [
        "# Reproducibility Report — RISE (Regional Interest Search Explorer)",
        f"Generated: {pd.Timestamp.now().isoformat()}",
        "",
        "## 1. Data Source",
        f"- Source: {data_source}",
        f"- Region column detected: {preprocess_meta['region_col_detected']}",
        f"- Raw rows: {preprocess_meta['n_raw_rows']}",
        f"- Final valid regions: {preprocess_meta['final_region_count']}",
        f"- Duplicates dropped: {preprocess_meta['duplicates_dropped']} ({preprocess_meta['duplicate_policy']})",
        "",
        "## 2. Topics & Preprocessing",
        f"- Active topics ({len(TOPICS)}): {', '.join(TOPICS)}",
        f"- '<1' conversions to 0.5: {preprocess_meta['total_lt1']} cells",
        f"- Missing values filled with 0.0: {preprocess_meta['total_missing']} cells",
        f"- Fill rationale: {preprocess_meta['fill_strategy']}",
        f"- Feature scaling: {preprocess_meta['scaling']}",
    ]
    if preprocess_meta["excluded_columns"]:
        report_lines.append(f"- Excluded columns: {', '.join(preprocess_meta['excluded_columns'])}")
    report_lines += [
        "",
        "## 3. Algorithm & Parameters",
        f"- Algorithm: {algorithm}",
        f"- Number of clusters (K): {k}",
        f"- Distance metric: {metrics['distance']}",
        f"- Initializations (n_init): {n_init}",
        f"- Random seed / restart protocol: {seed_protocol}",
        "",
        "## 4. Quality Metrics",
        f"- Objective ({metrics['objective_name']}): {metrics['objective']:.4f}",
        f"- Silhouette Score: {metrics['silhouette']:.4f}",
        f"- Davies-Bouldin Index (Euclidean metric): {metrics['dbi']:.4f}",
        f"- PCA Explained Variance (2D): {metrics['variance']:.4f}",
        f"- Active-dataset stability (mean ARI, {n_stability_runs} runs): {mean_ari:.4f} ± {std_ari:.4f}",
        "",
        "## 5. Cluster Assignments",
    ]
    for _, row in result[["Region", "Cluster"]].sort_values(["Cluster", "Region"]).iterrows():
        report_lines.append(f"- {row['Region']}: Cluster {int(row['Cluster'])}")

    report_lines += [
        "",
        "## 6. Limitations",
        "- Google Trends values are relative (not absolute search counts).",
        "- Cluster results depend on selected topics, time range, and K.",
        "- Clusters are exploratory groupings, not permanent categories.",
        "- Missing-value fill with 0.0 assumes negligible interest; verify this assumption.",
        "- Davies-Bouldin Index uses Euclidean geometry in this implementation.",
    ]

    report_text = "\n".join(report_lines)
    st.download_button(
        "📋 Download Reproducibility Report (.txt)",
        report_text.encode("utf-8"),
        file_name="rise_reproducibility_report.txt",
        mime="text/plain",
        key="download_reproducibility_report",
    )

    drop_cols = [c for c in ["PC1", "PC2"] + [f"{t}_z" for t in TOPICS] if c in result.columns]
    st.download_button(
        "Download regional assignments (CSV)",
        result.drop(columns=drop_cols).to_csv(index=False).encode("utf-8"),
        file_name="rise_regional_cluster_assignments.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download cluster profiles (CSV)",
        profiles.to_csv().encode("utf-8"),
        file_name="rise_cluster_profiles.csv",
        mime="text/csv",
    )

with tabs[7]:
    st.subheader("How to interpret this application")
    st.markdown(
        f"""
        This application groups regions according to their relative search-interest
        profiles across **{', '.join(TOPICS)}**.

        **It identifies patterns in Google Trends data; it does not measure actual
        search counts, public need, unemployment, awareness, or service demand.**
        """
    )
    st.markdown(
        """
        **Important limitations**
        - Google Trends values are relative and depend on the selected comparison,
          geography and time period.
        - Low search interest does not prove low awareness or unmet need.
        - Topic selection and the selected time period influence the clusters.
        - K-Means and K-Medians are exploratory methods; cluster labels are not
          permanent categories of regions.
        - PCA is used for visualisation, not as proof of cluster validity.
        - The Davies–Bouldin index uses Euclidean geometry in this implementation.
        """
    )
    st.markdown(
        """
        **Responsible use:** Treat unusual or low search-interest patterns as
        prompts for further investigation. Combine them with comparable official
        statistics, surveys and local evidence before planning interventions.
        """
    )
