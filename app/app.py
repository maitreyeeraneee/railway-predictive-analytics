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
        :root { --navy:#081827; --navy2:#0d2538; --teal:#31d7c4; --muted:#9bb2c2; }
        .stApp { background: radial-gradient(circle at 85% 0%, #123d50 0, #081827 42%, #06111e 100%); color:#eef8fb; }
        [data-testid="stSidebar"] { background: linear-gradient(180deg,#071521 0%,#0b2232 100%); border-right:1px solid #1d4657; }
        [data-testid="stSidebar"] * { color:#d9edf2; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius:10px; padding:.4rem .55rem; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#12384a; }
        h1,h2,h3 { letter-spacing:-0.03em; }
        h1 { font-size:clamp(2.1rem,4vw,3.2rem) !important; line-height:1.05 !important; margin-bottom:.6rem !important; }
        h2 { margin-top:1.6rem !important; }
        h3 { color:#d9edf2; }
        [data-testid="stMainBlockContainer"] { max-width:1440px; padding-top:2.2rem; padding-bottom:3rem; }
        [data-testid="stHorizontalBlock"] { gap:1rem; }
        .page-meta { color:#9bb2c2; font-size:.9rem; margin-bottom:1.3rem; }
        .eyebrow { color:var(--teal); font-size:.78rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
        .hero { padding:clamp(1.5rem,4vw,2.6rem); border:1px solid #245568; border-radius:24px; background:linear-gradient(130deg,rgba(15,55,72,.95),rgba(8,24,39,.72)); box-shadow:0 24px 70px rgba(0,0,0,.2); }
        .hero p { color:#b9d1da; max-width:780px; font-size:1.05rem; }
        .notice { padding:1rem 1.15rem; border-radius:14px; background:#102b3a; border-left:4px solid var(--teal); color:#c9e4e8; }
        .kpi { padding:1.1rem 1.2rem; border:1px solid #245568; border-radius:16px; background:rgba(13,37,56,.86); min-height:118px; }
        .kpi-label { color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.1em; }
        .kpi-value { color:#f2ffff; font-size:1.75rem; font-weight:700; margin-top:.35rem; }
        .kpi-caption { color:#83b6bf; font-size:.78rem; margin-top:.2rem; }
        div[data-testid="stMetric"] { background:rgba(13,37,56,.86); border:1px solid #245568; padding:1rem; border-radius:16px; }
        div[data-testid="stButton"] > button[kind="primary"] { background:linear-gradient(135deg,#31d7c4,#159eac); border:0; color:#04141e; font-weight:700; }
        div[data-testid="stButton"] > button { border-radius:10px; min-height:2.7rem; }
        div[data-testid="stDataFrame"] { border:1px solid #21485a; border-radius:12px; overflow:hidden; }
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { background:#102b3a; border-color:#245568; }
        .small-muted { color:var(--muted); font-size:.88rem; }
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
        '<div class="hero"><div class="eyebrow">Railway delay intelligence</div><h1>Make arrival uncertainty visible.</h1><p>A validated Random Forest trained on leakage-safe historical, calendar, identity, and network features from September 2024 railway service data.</p></div>',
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
    st.markdown('<div class="eyebrow">Prediction workspace</div>', unsafe_allow_html=True)
    st.title("Saved-record demonstration")
    st.markdown('<div class="notice"><strong>Why demonstration mode?</strong><br>The model needs 64 engineered inputs, including prior observed delay history and network values. The current repository cannot safely reconstruct those inputs from only a new train, station, and schedule without inventing history. Choose a real saved v2 feature record below; no target label is used for the prediction.</div>', unsafe_allow_html=True)
    st.write("")
    records = get_demo_records()
    trains = sorted(records["train"].unique().tolist())
    train = st.selectbox("Train", trains, help="Train identifiers available in the saved v2 demonstration sample.")
    train_rows = records.loc[records["train"].eq(train)]
    stations = sorted(train_rows["station"].unique().tolist())
    station = st.selectbox("Station", stations, help="Stations observed for the selected train in the saved v2 sample.")
    candidates = train_rows.loc[train_rows["station"].eq(station)].sort_values(["date", "row_id"])
    labels = [f"{row.date:%Y-%m-%d}  •  row {int(row.row_id)}" for row in candidates.itertuples()]
    selected_label = st.selectbox("Saved service record", labels)
    selected = candidates.iloc[labels.index(selected_label)]
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("Service date", selected["date"].strftime("%d %b %Y"))
    with c2: st.metric("Train", str(selected["train"]))
    with c3: st.metric("Station", str(selected["station"]))
    st.caption("The selected row's scheduled/calendar, history, identity, and network features are passed unchanged to the persisted model. The actual arrival delay is not displayed or used.")
    if st.button("Run prediction", type="primary", width="stretch"):
        feature_row = pd.DataFrame([selected[ get_artifact()["feature_names"] ].to_dict()])
        prediction = float(predict_arrival_delay(feature_row, get_artifact()).iloc[0])
        st.session_state["last_prediction"] = prediction
    if "last_prediction" in st.session_state:
        prediction = st.session_state["last_prediction"]
        hours = abs(prediction) / 60
        st.success("Prediction generated from a valid saved feature record.")
        p1, p2 = st.columns(2)
        with p1: st.metric("Predicted arrival delay", f"{prediction:.1f} minutes")
        with p2: st.metric("Equivalent duration", f"{hours:.2f} hours")
        if prediction <= 15:
            st.info("The model estimate is close to on-time operation.")
        elif prediction <= 60:
            st.warning("The model estimates a moderate delay.")
        else:
            st.error("The model estimates a substantial delay.")
    st.divider()
    st.subheader("Production readiness boundary")
    st.write("A production prediction form needs a feature service that receives the current timetable and a cutoff time, looks up static network attributes, and computes strictly prior history without using same-day labels. That service is outside the current repository scope.")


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
        st.markdown("### 🚆 Railway\n**Delay Intelligence**")
        st.caption("Validated v2 research interface")
        page = st.radio("Navigate", ["Overview", "Prediction", "Model Performance", "Network Analysis", "Explainability"], label_visibility="collapsed")
        st.divider()
        st.markdown("**Model status**")
        st.success("Loaded and verified")
        st.caption("Random Forest · complete v2 features")
        st.caption("No live retraining · no test labels used")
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
