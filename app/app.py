"""Streamlit interface for the validated v2 railway delay model.

Run from the repository root with ``streamlit run app/app.py``.
The prediction page intentionally uses a real saved feature row because the
repository has no live feature service capable of reconstructing prior-history
features from only a new train, station, and schedule.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict_arrival_delay_v2 import load_model, predict_arrival_delay  # noqa: E402


FEATURE_PATH = ROOT / "data" / "processed" / "railway_features_v2.csv.gz"
MANIFEST_PATH = ROOT / "reports" / "final_model_v2_manifest.json"
METRICS_PATH = ROOT / "reports" / "tree_v2_model_comparison.csv"
CANONICAL_METRICS_PATH = ROOT / "reports" / "canonical_model_metrics.csv"
CANONICAL_PREDICTIONS_PATH = ROOT / "reports" / "canonical_test_predictions.csv"
NETWORK_STATIONS_PATH = ROOT / "reports" / "network_v2_station_connectivity.csv"
NETWORK_COMPONENTS_PATH = ROOT / "reports" / "network_v2_component_summary.csv"
NETWORK_CORRELATIONS_PATH = ROOT / "reports" / "network_v2_centrality_delay_correlations.csv"
NETWORK_GROUPS_PATH = ROOT / "reports" / "network_v2_delay_by_centrality_group.csv"
NETWORK_TOP_PATH = ROOT / "reports" / "network_v2_top_stations.csv"
RIDGE_COEFFICIENTS_PATH = ROOT / "reports" / "feature_ablation_v2_resumed_ridge_coefficients.csv"
ERROR_BANDS_PATH = ROOT / "reports" / "explainability_v2_error_by_delay_band.csv"
ERROR_CENTRALITY_PATH = ROOT / "reports" / "explainability_v2_error_by_centrality_group.csv"
PLOT_DIR = ROOT / "reports"
DEMO_ROWS = 20_000


st.set_page_config(
    page_title="Railway Delay Intelligence",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        :root { --navy:#071521; --navy2:#0c2435; --panel:#102b3b; --teal:#43ddca; --muted:#9bb2c2; --line:#23485a; }
        .stApp { background: radial-gradient(ellipse at 78% -5%, rgba(32,112,124,.34), transparent 34%), linear-gradient(145deg,#071521 0%,#091b2a 55%,#06111d 100%); color:#eef8fb; }
        [data-testid="stSidebar"] { background:linear-gradient(180deg,#06131f 0%,#0a1e2c 58%,#0b2635 100%); border-right:1px solid #1d4657; }
        [data-testid="stSidebar"] * { color:#d9edf2; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { border:1px solid transparent; border-radius:11px; padding:.48rem .65rem; transition:background .15s ease,border-color .15s ease; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#12384a; border-color:#245568; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:linear-gradient(100deg,rgba(38,125,130,.30),rgba(15,51,67,.66)); border-color:rgba(67,221,202,.44); box-shadow:inset 3px 0 #43ddca; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label p { font-weight:550; }
        .brand-mark { display:flex; align-items:center; gap:.7rem; padding:.55rem .15rem .9rem; }
        .brand-icon { display:grid; place-items:center; width:39px; height:39px; border-radius:12px; color:#08202c; background:linear-gradient(145deg,#73efdc,#29bfae); font-size:1.2rem; box-shadow:0 8px 24px rgba(49,215,196,.18); }
        .brand-name { color:#f1fbfc; font-weight:700; font-size:1rem; line-height:1.2; }
        .brand-sub { color:#96b5c1; font-size:.76rem; margin-top:.15rem; }
        .nav-label { color:#80a2af; font-size:.68rem; font-weight:750; letter-spacing:.15em; text-transform:uppercase; padding:.55rem .15rem .25rem; }
        .sidebar-status { border:1px solid #1e4656; border-radius:13px; padding:.8rem .85rem; background:rgba(8,28,42,.72); color:#b8d0d9; font-size:.8rem; line-height:1.45; }
        .sidebar-status strong { display:block; color:#dcf5f2; margin-bottom:.18rem; }
        h1,h2,h3 { letter-spacing:-0.03em; }
        h1 { font-size:clamp(2.1rem,4vw,3.2rem) !important; line-height:1.05 !important; margin-bottom:.6rem !important; }
        h2 { margin-top:1.6rem !important; }
        h3 { color:#d9edf2; }
        [data-testid="stMainBlockContainer"] { max-width:1420px; padding:2.1rem clamp(1rem,3vw,2.6rem) 3.5rem; }
        [data-testid="stHorizontalBlock"] { gap:1.15rem; }
        .page-meta { color:#9bb2c2; font-size:.9rem; margin-bottom:1.3rem; }
        .eyebrow { color:var(--teal); font-size:.78rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
        .hero { position:relative; overflow:hidden; padding:clamp(1.65rem,4vw,2.9rem); border:1px solid #245568; border-radius:25px; background:linear-gradient(118deg,rgba(15,55,72,.96),rgba(8,24,39,.85) 64%,rgba(11,42,55,.78)); box-shadow:0 24px 70px rgba(0,0,0,.22); }
        .hero:after { content:""; position:absolute; width:270px; height:270px; right:-100px; top:-115px; border:1px solid rgba(67,221,202,.13); border-radius:50%; box-shadow:0 0 0 24px rgba(67,221,202,.025),0 0 0 50px rgba(67,221,202,.02); pointer-events:none; }
        .hero p { color:#b9d1da; max-width:780px; font-size:1.05rem; }
        .notice { padding:1rem 1.15rem; border-radius:14px; background:linear-gradient(110deg,rgba(16,43,58,.96),rgba(12,34,49,.88)); border:1px solid #1b4858; border-left:4px solid var(--teal); color:#c9e4e8; }
        .prediction-heading { margin:.2rem 0 .45rem; font-size:clamp(1.8rem,3vw,2.55rem); font-weight:730; line-height:1.12; letter-spacing:-.04em; color:#effafa; }
        .prediction-subtitle { color:#a9c1ca; margin:0 0 .65rem; max-width:760px; }
        .section-kicker { color:#43ddca; text-transform:uppercase; letter-spacing:.12em; font-size:.71rem; font-weight:750; margin:0 0 .5rem; }
        [data-testid="stVerticalBlockBorderWrapper"] { border-color:rgba(43,88,105,.78); border-radius:17px; background:linear-gradient(145deg,rgba(13,38,53,.72),rgba(8,27,41,.72)); }
        .kpi { padding:1.1rem 1.2rem; border:1px solid #245568; border-radius:17px; background:linear-gradient(145deg,rgba(16,43,59,.95),rgba(9,29,44,.94)); min-height:118px; box-shadow:0 12px 32px rgba(0,0,0,.12); }
        .kpi-label { color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.1em; }
        .kpi-value { color:#f2ffff; font-size:1.75rem; font-weight:700; margin-top:.35rem; }
        .kpi-caption { color:#83b6bf; font-size:.78rem; margin-top:.2rem; }
        div[data-testid="stMetric"] { background:rgba(13,37,56,.86); border:1px solid #245568; padding:1rem; border-radius:16px; }
        div[data-testid="stButton"] > button[kind="primary"] { background:linear-gradient(135deg,#31d7c4,#159eac); border:0; color:#04141e; font-weight:700; }
        div[data-testid="stButton"] > button { border-radius:10px; min-height:2.7rem; }
        div[data-testid="stDataFrame"] { border:1px solid #21485a; border-radius:12px; overflow:hidden; }
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { background:#102b3a; border-color:#245568; }
        .small-muted { color:var(--muted); font-size:.88rem; }
        .rail-route { display:flex; align-items:center; gap:0; margin-top:1.5rem; max-width:650px; color:#c1d8df; font-size:.76rem; letter-spacing:.03em; }
        .rail-stop { display:flex; align-items:center; gap:.45rem; white-space:nowrap; }
        .rail-dot { width:9px; height:9px; border:2px solid var(--teal); border-radius:50%; background:#0c2937; box-shadow:0 0 12px rgba(67,221,202,.35); }
        .rail-track { height:1px; flex:1; min-width:30px; margin:0 .7rem; background:linear-gradient(90deg,#267d82,#43ddca,#267d82); position:relative; }
        .rail-train { position:absolute; left:48%; top:-10px; width:24px; height:13px; border-radius:5px 5px 2px 2px; background:#43ddca; box-shadow:0 0 18px rgba(67,221,202,.32); }
        .rail-train:before { content:""; position:absolute; left:5px; top:3px; width:5px; height:4px; border-radius:1px; background:#0b2937; box-shadow:8px 0 #0b2937; }
        .rail-train:after { content:""; position:absolute; bottom:-3px; left:4px; width:4px; height:4px; border-radius:50%; background:#d4fffa; box-shadow:12px 0 #d4fffa; }
        [data-testid="stPlotlyChart"], [data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { border:1px solid rgba(35,72,90,.75); border-radius:15px; background:rgba(10,30,45,.45); padding:.35rem; }
        @media(max-width:700px) { [data-testid="stMainBlockContainer"] { padding-top:1rem; } .rail-route { font-size:.68rem; } .rail-track { min-width:18px; margin:0 .4rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_artifact() -> dict:
    return load_model()


def _read_csv_or_empty(path: Path, **kwargs) -> pd.DataFrame:
    """Read a saved report without taking the whole page down if it is absent."""
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame()


@st.cache_data(show_spinner="Loading a compact sample of saved v2 feature records…")
def get_demo_records() -> pd.DataFrame:
    manifest = get_artifact()
    usecols = ["row_id", "date", "train", "station", *manifest["feature_names"]]
    chunks: list[pd.DataFrame] = []
    rows = 0
    for chunk in pd.read_csv(FEATURE_PATH, compression="gzip", usecols=usecols, chunksize=10_000):
        chunks.append(chunk)
        rows += len(chunk)
        if rows >= DEMO_ROWS:
            break
    frame = pd.concat(chunks, ignore_index=True).head(DEMO_ROWS)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["train"] = frame["train"].astype(str)
    frame["station"] = frame["station"].astype(str)
    return frame


@st.cache_data(show_spinner=False)
def get_manifest() -> dict:
    import json
    if not MANIFEST_PATH.exists():
        return {}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.cache_data(show_spinner=False)
def get_comparison() -> pd.DataFrame:
    return _read_csv_or_empty(METRICS_PATH)


@st.cache_data(show_spinner=False)
def get_canonical_metrics() -> pd.DataFrame:
    return _read_csv_or_empty(CANONICAL_METRICS_PATH)


@st.cache_data(show_spinner="Loading saved test predictions…")
def get_canonical_predictions() -> pd.DataFrame:
    frame = _read_csv_or_empty(CANONICAL_PREDICTIONS_PATH)
    if frame.empty:
        return frame
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    return frame


@st.cache_data(show_spinner=False)
def get_network_stations() -> pd.DataFrame:
    return _read_csv_or_empty(NETWORK_STATIONS_PATH)


@st.cache_data(show_spinner=False)
def get_network_components() -> pd.DataFrame:
    return _read_csv_or_empty(NETWORK_COMPONENTS_PATH)


@st.cache_data(show_spinner=False)
def get_network_correlations() -> pd.DataFrame:
    return _read_csv_or_empty(NETWORK_CORRELATIONS_PATH)


@st.cache_data(show_spinner=False)
def get_network_groups() -> pd.DataFrame:
    return _read_csv_or_empty(NETWORK_GROUPS_PATH)


@st.cache_data(show_spinner=False)
def get_network_top() -> pd.DataFrame:
    return _read_csv_or_empty(NETWORK_TOP_PATH)


@st.cache_data(show_spinner=False)
def get_ridge_coefficients() -> pd.DataFrame:
    return _read_csv_or_empty(RIDGE_COEFFICIENTS_PATH)


@st.cache_data(show_spinner=False)
def get_error_bands() -> pd.DataFrame:
    return _read_csv_or_empty(ERROR_BANDS_PATH)


@st.cache_data(show_spinner=False)
def get_error_centrality() -> pd.DataFrame:
    return _read_csv_or_empty(ERROR_CENTRALITY_PATH)


def kpi(label: str, value: str, caption: str) -> None:
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-caption">{caption}</div></div>',
        unsafe_allow_html=True,
    )


def render_home() -> None:
    manifest = get_manifest()
    if not manifest or "metrics_reference" not in manifest:
        st.error("The saved model manifest is unavailable. Restore reports/final_model_v2_manifest.json to view verified metrics.")
        return
    metrics = manifest["metrics_reference"]
    st.markdown(
        '<div class="hero"><div class="eyebrow">Railway delay intelligence</div><h1>Make arrival uncertainty visible.</h1><p>A validated Random Forest trained on leakage-safe historical, calendar, identity, and network features from September 2024 railway service data.</p><div class="rail-route"><span class="rail-stop"><i class="rail-dot"></i>Schedule</span><span class="rail-track"><i class="rail-train"></i></span><span class="rail-stop"><i class="rail-dot"></i>Arrival estimate</span></div></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    cols = st.columns(4)
    with cols[0]: kpi("Model", "Random Forest", "v2 complete feature set")
    with cols[1]: kpi("Test MAE", f"{metrics['mae_minutes']:.2f} min", "September 24–30 holdout")
    with cols[2]: kpi("RMSE", f"{metrics['rmse_minutes']:.2f} min", "same saved test rows")
    with cols[3]: kpi("R²", f"{metrics['r2']:.3f}", "chronological evaluation")
    st.write("")
    left, right = st.columns([1.1, .9])
    with left:
        st.subheader("What this model knows")
        st.markdown("""
        - Scheduled time and calendar context
        - Train and station identity
        - Strictly prior station, train, and train-station delay history
        - Static railway connectivity and centrality
        """)
        st.info("The model was selected using September 19–23 validation MAE, then evaluated once on September 24–30. No test result was used for selection.")
    with right:
        st.subheader("Evaluation snapshot")
        comparison = get_comparison()
        if comparison.empty:
            st.warning("The saved model comparison report is unavailable.")
            return
        table = comparison.loc[comparison["source"].eq("v2_tuned_once_on_test"), ["model", "mae_minutes", "rmse_minutes", "r2"]].copy()
        table.columns = ["Model", "MAE (min)", "RMSE (min)", "R²"]
        st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Research artifact: one month of data and one week of holdout testing. See reports/FINAL_PROJECT_REPORT.md for limitations.")


def render_prediction() -> None:
    st.markdown('<div class="eyebrow">Prediction workspace</div><div class="prediction-heading">Estimate an arrival delay</div><p class="prediction-subtitle">Choose a real saved service record, then run the validated model on its existing features.</p>', unsafe_allow_html=True)
    st.markdown('<div class="rail-route" style="margin:.7rem 0 1rem"><span class="rail-stop"><i class="rail-dot"></i>Service</span><span class="rail-track"><i class="rail-train"></i></span><span class="rail-stop"><i class="rail-dot"></i>Estimate</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="notice"><strong>Demonstration mode</strong> | This model requires 64 engineered inputs, including prior delay history and network values. A new service form cannot safely recreate these inputs yet. This demo uses a saved feature record; its actual delay is not shown or used.</div>', unsafe_allow_html=True)

    records = get_demo_records()
    trains = sorted(records["train"].unique().tolist())
    with st.container(border=True):
        st.markdown('<div class="section-kicker">Step 1: Select a saved service</div>', unsafe_allow_html=True)
        train_col, station_col, record_col = st.columns([1, 1, 1.25], gap="medium")
        with train_col:
            train = st.selectbox("Train", trains, help="Train identifiers available in the saved v2 demonstration sample.")
        train_rows = records.loc[records["train"].eq(train)]
        stations = sorted(train_rows["station"].unique().tolist())
        with station_col:
            station = st.selectbox("Station", stations, help="Stations observed for the selected train in the saved v2 sample.")
        candidates = train_rows.loc[train_rows["station"].eq(station)].sort_values(["date", "row_id"])
        labels = [f"{row.date:%Y-%m-%d} | record {int(row.row_id)}" for row in candidates.itertuples()]
        with record_col:
            selected_label = st.selectbox("Service date", labels, help="Choose a real feature record from the saved demonstration sample.")
        selected = candidates.iloc[labels.index(selected_label)]
        st.caption(f"Selected record: {selected['date']:%d %b %Y} | Train {selected['train']} | Station {selected['station']}")
        st.caption("Existing schedule, history, identity, and network features are passed unchanged to the model. The target delay is excluded.")
        run_prediction = st.button("Run arrival estimate", type="primary", width="stretch")

    if run_prediction:
        feature_row = pd.DataFrame([selected[get_artifact()["feature_names"]].to_dict()])
        prediction = float(predict_arrival_delay(feature_row, get_artifact()).iloc[0])
        st.session_state["last_prediction"] = prediction
    if "last_prediction" in st.session_state:
        prediction = st.session_state["last_prediction"]
        hours = abs(prediction) / 60
        st.markdown('<div class="section-kicker" style="margin-top:1.35rem">Step 2: Model estimate</div>', unsafe_allow_html=True)
        st.success("Estimate generated from the selected saved feature record.")
        p1, p2 = st.columns([1.2, 1])
        with p1:
            st.metric("Predicted arrival delay", f"{prediction:.1f} min")
        with p2:
            st.metric("Equivalent duration", f"{hours:.2f} hr")
        if prediction <= 15:
            st.info("The estimate is close to on-time operation.")
        elif prediction <= 60:
            st.warning("The estimate indicates a moderate delay.")
        else:
            st.error("The estimate indicates a substantial delay.")
    with st.expander("Why can I only choose saved services?", expanded=False):
        st.write("A production prediction form needs a feature service that receives a timetable and prediction cutoff, looks up static network attributes, and computes strictly prior history. The current project does not provide that service, so the app avoids inventing missing history.")

def render_performance() -> None:
    st.markdown('<div class="eyebrow">Model performance</div>', unsafe_allow_html=True)
    st.title("Compare the validated experiments")
    st.caption("Saved chronological evaluation outputs are reused as-is. The canonical and v2 experiments have different feature schemas and training conditions, so use the source filter when making direct comparisons.")
    comparison = get_comparison().copy()
    if comparison.empty:
        st.warning("No saved model comparison report is available. Expected reports/tree_v2_model_comparison.csv.")
        return
    sources = sorted(comparison["source"].dropna().unique().tolist())
    selected_sources = st.multiselect("Evaluation source", sources, default=["v2_tuned_once_on_test"] if "v2_tuned_once_on_test" in sources else sources)
    selected_models = st.multiselect("Models", sorted(comparison["model"].unique().tolist()), default=sorted(comparison["model"].unique().tolist()))
    filtered = comparison.loc[comparison["source"].isin(selected_sources) & comparison["model"].isin(selected_models)].copy()
    if filtered.empty:
        st.warning("Select at least one evaluation source and model.")
        return
    best = filtered.loc[filtered["mae_minutes"].idxmin()]
    cols = st.columns(4)
    with cols[0]: kpi("Best MAE", f"{best.mae_minutes:.2f} min", str(best.model))
    with cols[1]: kpi("Best RMSE", f"{filtered.rmse_minutes.min():.2f} min", "selected view")
    with cols[2]: kpi("Best R²", f"{filtered.r2.max():.3f}", "selected view")
    with cols[3]: kpi("Test rows", f"{int(filtered.test_rows.max()):,}", "saved holdout")
    st.subheader("Metric comparison")
    table = filtered[["source", "model", "configuration", "mae_minutes", "rmse_minutes", "r2"]].copy()
    table.columns = ["Source", "Model", "Configuration", "MAE (min)", "RMSE (min)", "R²"]
    st.dataframe(table.sort_values("MAE (min)"), hide_index=True, width="stretch")
    chart_left, chart_right = st.columns(2)
    chart_frame = filtered.copy()
    chart_frame["label"] = chart_frame["model"] + " · " + chart_frame["source"]
    with chart_left:
        st.markdown("**MAE**")
        st.bar_chart(chart_frame.set_index("label")["mae_minutes"], height=300)
    with chart_right:
        st.markdown("**R²**")
        st.bar_chart(chart_frame.set_index("label")["r2"], height=300)
    st.subheader("Saved prediction error profile")
    predictions = get_canonical_predictions()
    if predictions.empty:
        st.warning("Canonical test predictions are unavailable; the model comparison above remains available.")
        return
    error_cols = [c for c in predictions.columns if c.endswith("_prediction_minutes")]
    error_model = st.selectbox("Canonical prediction series", error_cols, format_func=lambda x: x.replace("_prediction_minutes", "").replace("_", " ").title())
    error = predictions["actual_arrival_delay_minutes"] - predictions[error_model]
    error_frame = pd.DataFrame({"absolute_error": error.abs(), "signed_error": error})
    error_frame["error_band"] = pd.cut(error_frame["absolute_error"], [-1, 15, 30, 60, 120, float("inf")], labels=["0–15", "16–30", "31–60", "61–120", "120+"])
    band = error_frame.groupby("error_band", observed=False).agg(records=("absolute_error", "size"), mean_absolute_error=("absolute_error", "mean")).reset_index()
    e1, e2 = st.columns(2)
    with e1: st.dataframe(band, hide_index=True, width="stretch")
    with e2: st.bar_chart(band.set_index("error_band")["mean_absolute_error"], height=260)


def render_network() -> None:
    st.markdown('<div class="eyebrow">Network analysis</div>', unsafe_allow_html=True)
    st.title("Connectivity, centrality, and delay")
    stations = get_network_stations()
    components = get_network_components()
    correlations = get_network_correlations()
    groups = get_network_groups()
    top = get_network_top()
    if stations.empty or components.empty:
        st.warning("Saved network tables are unavailable. Expected the network_v2_* reports in reports/.")
        return
    measure_map = {"Degree": "degree", "Weighted degree": "weighted_degree", "Betweenness": "betweenness", "Closeness": "closeness"}
    measure_label = st.selectbox("Centrality measure", list(measure_map))
    measure = measure_map[measure_label]
    cols = st.columns(4)
    with cols[0]: kpi("Graph stations", f"{len(stations):,}", "saved station table")
    with cols[1]: kpi("Connections", f"{int(components.edge_count.sum()):,}", "all components")
    with cols[2]: kpi("Components", f"{len(components):,}", "connected components")
    with cols[3]: kpi("Stations in largest", f"{int(components.loc[components.is_largest_component, 'station_count'].max()):,}", "component")
    left, right = st.columns([1.1, .9])
    with left:
        st.subheader("Centrality and average delay")
        plot = stations[[measure, "mean_arrival_delay", "observation_count", "station"]].dropna().copy()
        plot = plot.rename(columns={measure: "centrality"}).sort_values("observation_count", ascending=False).head(2500)
        st.scatter_chart(plot, x="centrality", y="mean_arrival_delay", size="observation_count", color="#31d7c4", height=360)
    with right:
        st.subheader("Exploratory correlations")
        corr = correlations.loc[correlations["centrality_measure"].isin([measure, "degree_centrality"])]
        st.dataframe(corr[["centrality_measure", "delay_or_coverage_outcome", "spearman_rho_station_level", "stations_used"]], hide_index=True, width="stretch")
        st.caption("Station-level associations are descriptive and can be confounded by traffic volume and service mix.")
    st.subheader("Most connected stations")
    top_measure = top.loc[top["ranking_measure"].str.contains(measure_label, case=False, na=False)].head(10)
    if top_measure.empty:
        top_measure = stations.sort_values(measure, ascending=False).head(10)[["station", measure, "weighted_degree", "betweenness", "closeness"]]
    st.dataframe(top_measure, hide_index=True, width="stretch")
    st.subheader("Delay by centrality quartile")
    group_measure = "degree_centrality" if measure == "degree" else measure
    group = groups.loc[groups["centrality_measure"].eq(group_measure)].copy()
    if not group.empty:
        st.bar_chart(group.set_index("quartile")["observation_weighted_mean_delay"], height=280)
        st.dataframe(group[["quartile", "station_count", "observation_count", "observation_weighted_mean_delay", "observation_weighted_on_time_rate"]], hide_index=True, width="stretch")


def render_explainability() -> None:
    st.markdown('<div class="eyebrow">Explainability and errors</div>', unsafe_allow_html=True)
    st.title("Understand model behaviour")
    st.caption("These views reuse the saved Ridge coefficient analysis and saved v2 prediction error summaries. Tree estimators were not saved with feature-level explainers.")
    coefficients = get_ridge_coefficients().copy()
    if coefficients.empty:
        st.warning("Saved Ridge coefficients are unavailable. Expected reports/feature_ablation_v2_resumed_ridge_coefficients.csv.")
        return
    numeric = coefficients.loc[~coefficients["source_feature"].isin(["train", "station", "scheduled_time_of_day", "network_component_id"])].drop_duplicates("source_feature").head(15).sort_values("coefficient")
    st.subheader("Largest numeric Ridge coefficients")
    st.bar_chart(numeric.set_index("source_feature")["coefficient"], height=360)
    st.caption("Signed coefficients show direction within the saved Ridge model; magnitudes are not causal or directly comparable across one-hot and scaled fields.")
    images_left, images_right = st.columns(2)
    with images_left:
        st.image(str(PLOT_DIR / "explainability_v2_actual_vs_predicted.png"), caption="Saved v2 actual versus predicted values")
    with images_right:
        st.image(str(PLOT_DIR / "explainability_v2_residual_distribution.png"), caption="Saved v2 residual distribution")
    st.subheader("Where errors concentrate")
    bands = get_error_bands()
    if bands.empty:
        st.warning("Saved error-band analysis is unavailable.")
        return
    models = sorted(bands["model"].unique().tolist())
    chosen = st.selectbox("Error summary model", models)
    band_view = bands.loc[bands["model"].eq(chosen)].copy()
    st.dataframe(band_view, hide_index=True, width="stretch")
    st.bar_chart(band_view.set_index("actual_delay_band")["mae_minutes"], height=280)
    st.subheader("Errors by degree-centrality group")
    centrality = get_error_centrality().loc[lambda d: d["model"].eq(chosen)].copy()
    st.dataframe(centrality, hide_index=True, width="stretch")
    st.bar_chart(centrality.set_index("degree_centrality_group")["mean_absolute_error_minutes"], height=280)


def main() -> None:
    _inject_css()
    with st.sidebar:
        st.markdown('<div class="brand-mark"><div class="brand-icon" aria-hidden="true">R</div><div><div class="brand-name">Railway Intelligence</div><div class="brand-sub">Arrival delay research app</div></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-label">Explore</div>', unsafe_allow_html=True)
        page = st.radio("Navigate", ["Prediction", "Overview", "Model Performance", "Network Analysis", "Explainability"], label_visibility="collapsed", help="Choose a project page. Prediction is first for quick access.")
        st.divider()
        st.markdown('<div class="sidebar-status"><strong>Model ready</strong>Random Forest | complete v2 features<br>Saved model | no live retraining</div>', unsafe_allow_html=True)
    if page == "Overview":
        render_home()
    elif page == "Prediction":
        render_prediction()
    elif page == "Model Performance":
        render_performance()
    elif page == "Network Analysis":
        render_network()
    else:
        render_explainability()


if __name__ == "__main__":
    main()
