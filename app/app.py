"""Simple Streamlit dashboard for the saved railway delay research outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict_arrival_delay_v2 import load_model, predict_arrival_delay  # noqa: E402

REPORTS = ROOT / "reports"
FEATURE_PATH = ROOT / "data" / "processed" / "railway_features_v2.csv.gz"
MANIFEST_PATH = REPORTS / "final_model_v2_manifest.json"
PLOT_DIR = REPORTS
DEMO_ROWS = 20_000

st.set_page_config(page_title="Railway Delay Intelligence", page_icon="R", layout="wide", initial_sidebar_state="expanded")


def _css() -> None:
    st.markdown("""
    <style>
    :root { --navy:#071521; --panel:#102b3b; --teal:#43ddca; --muted:#9bb2c2; --line:#245568; }
    .stApp { background:linear-gradient(145deg,#071521 0%,#091b2a 60%,#06111d 100%); color:#eef8fb; }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#06131f,#0b2635); border-right:1px solid #1d4657; }
    [data-testid="stSidebar"] * { color:#d9edf2; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { border:1px solid transparent; border-radius:11px; padding:.45rem .6rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:rgba(38,125,130,.30); border-color:rgba(67,221,202,.44); box-shadow:inset 3px 0 #43ddca; }
    [data-testid="stMainBlockContainer"] { max-width:1420px; padding:3.2rem clamp(1rem,3vw,2.6rem) 3.5rem; }
    h1,h2,h3 { letter-spacing:-.03em; } h1 { font-size:clamp(2rem,4vw,3rem)!important; margin-bottom:.35rem!important; }
    h2 { margin-top:1.45rem!important; } h3 { color:#d9edf2; }
    .brand { display:flex; gap:.65rem; align-items:center; padding:.3rem .1rem .8rem; }
    .brand-icon { display:grid; place-items:center; width:34px; height:34px; border-radius:10px; color:#08202c; background:var(--teal); font-weight:800; }
    .brand-name { color:#f1fbfc; font-weight:700; } .brand-sub { color:#96b5c1; font-size:.76rem; }
    .eyebrow,.section-kicker { color:var(--teal); font-size:.72rem; font-weight:750; letter-spacing:.14em; text-transform:uppercase; }
    .eyebrow { margin-bottom:.35rem; } .subtitle,.small-muted { color:var(--muted); }
    .hero,.notice { border:1px solid var(--line); border-radius:16px; background:#0d2a3b; padding:1.35rem 1.5rem; }
    .hero p { color:#b9d1da; max-width:820px; font-size:1.02rem; } .notice { padding:.85rem 1rem; color:#c9e4e8; border-left:3px solid var(--teal); }
    .overview-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:1rem; margin-top:1rem; }
    .info-card { border:1px solid var(--line); border-radius:14px; background:rgba(13,38,53,.72); padding:1rem 1.1rem; }
    .info-card h3 { margin:.05rem 0 .45rem; font-size:1.05rem; } .info-card p { color:#b9d1da; margin:.2rem 0; line-height:1.5; }
    .workflow { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.65rem; margin:.75rem 0 1rem; }
    .workflow-step { border:1px solid var(--line); border-radius:12px; background:#0d2a3b; padding:.8rem; min-height:105px; }
    .workflow-step span { color:var(--teal); font-weight:800; font-size:.75rem; } .workflow-step strong { display:block; margin:.3rem 0; } .workflow-step small { color:var(--muted); line-height:1.35; }
    .compare-label { color:var(--teal); font-size:.72rem; font-weight:750; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.35rem; }
    @media(max-width:800px) { .overview-grid,.workflow { grid-template-columns:1fr; } }
    [data-testid="stVerticalBlockBorderWrapper"] { border-color:rgba(43,88,105,.78); border-radius:16px; background:rgba(13,38,53,.65); }
    .kpi { padding:.9rem 1rem; border:1px solid var(--line); border-radius:13px; background:var(--panel); min-height:100px; }
    .kpi-label { color:var(--muted); font-size:.73rem; text-transform:uppercase; letter-spacing:.09em; } .kpi-value { color:#f2ffff; font-size:1.55rem; font-weight:700; margin-top:.3rem; } .kpi-caption { color:#83b6bf; font-size:.76rem; margin-top:.15rem; }
    div[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); padding:.8rem; border-radius:13px; }
    div[data-testid="stButton"] > button[kind="primary"] { background:linear-gradient(135deg,#31d7c4,#159eac); border:0; color:#04141e; font-weight:700; }
    div[data-testid="stButton"] > button { border-radius:10px; min-height:2.6rem; }
    div[data-testid="stDataFrame"] { border:1px solid rgba(35,72,90,.75); border-radius:13px; overflow:hidden; margin:.55rem 0 1.15rem; }
    [data-testid="stPlotlyChart"], [data-testid="stVegaLiteChart"] { border:1px solid rgba(35,72,90,.75); border-radius:13px; overflow:hidden; }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { background:var(--panel); border-color:var(--line); }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_artifact() -> dict:
    return load_model()


def read_csv(name: str, **kwargs) -> pd.DataFrame:
    path = REPORTS / name
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def get_manifest() -> dict:
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.cache_data(show_spinner="Loading saved demonstration records...")
def get_demo_records() -> pd.DataFrame:
    manifest = get_artifact()
    cols = ["row_id", "date", "train", "station", *manifest["feature_names"]]
    parts, rows = [], 0
    for chunk in pd.read_csv(FEATURE_PATH, compression="gzip", usecols=cols, chunksize=10_000):
        parts.append(chunk); rows += len(chunk)
        if rows >= DEMO_ROWS: break
    frame = pd.concat(parts, ignore_index=True).head(DEMO_ROWS)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["train"] = frame["train"].astype(str); frame["station"] = frame["station"].astype(str)
    return frame


def _result_type(row) -> str:
    text = f"{row.get('model','')} {row.get('source','')} {row.get('configuration','')}".lower()
    if "baseline" in text: return "Baseline"
    if "ablation" in text or row.get("family") == "ablation" or str(row.get("configuration", "")).lower() not in ("complete", "canonical", "canonical_features", "baseline", ""): return "Feature experiment"
    if "tuned" in text or "selected_once" in text or "alpha=100" in text: return "Tuned model"
    return "Model"


def _condition(row) -> str:
    text = f"{row.get('source','')} {row.get('report','')}".lower()
    if "feature ablation resumed" in text: return "v2 complete: 64 engineered features"
    if "canonical" in text: return "Canonical: 20 shared features"
    if "ablation" in text or row.get("family") == "ablation": return "v2 ablation: feature groups"
    return "v2 complete: 64 engineered features"


def _display_model(row) -> str:
    """Use stable names so copies of one experiment merge cleanly."""
    model = str(row.get("model", "")).strip()
    lowered = model.lower()
    source = str(row.get("source", "")).lower()
    if "ridge complete" in lowered or lowered == "ridge (alpha=10)":
        return "Ridge"
    if lowered in {"hgb complete", "histgradientboosting", "histogram gradient boosting"}:
        return "Histogram gradient boosting (tuned)" if "tuned" in source or "selected_once" in source else "Histogram gradient boosting"
    if lowered in {"random forest complete", "random forest"}:
        return "Random Forest (tuned)" if "tuned" in source or "selected_once" in source else "Random Forest"
    return model


@st.cache_data(show_spinner=False)
def all_model_results() -> pd.DataFrame:
    """Combine reports and keep one row per condition/model/experiment."""
    frames = []
    sources = [("Canonical evaluation", "canonical_model_metrics.csv", "canonical"), ("v2 tree comparison", "tree_v2_model_comparison.csv", "v2"), ("v2 Ridge comparison", "ridge_v2_model_comparison.csv", "v2"), ("Feature ablation", "feature_ablation_v2_ridge_only_comparison.csv", "ablation"), ("Feature ablation resumed", "feature_ablation_v2_resumed_metrics.csv", "v2"), ("Explainability comparison", "explainability_v2_model_comparison.csv", "v2"), ("Explainability summary", "explainability_v2_performance_summary.csv", "v2")]
    for report, filename, family in sources:
        frame = read_csv(filename)
        if frame.empty or "model" not in frame.columns: continue
        frame = frame.copy(); frame["report"] = report; frame["family"] = family; frame["report_file"] = filename
        for col in ["source", "configuration", "selected_parameters", "alpha"]:
            if col not in frame: frame[col] = ""
        frames.append(frame)
    if not frames: return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True, sort=False)
    for col in ["mae_minutes", "rmse_minutes", "r2", "test_rows"]: result[col] = pd.to_numeric(result[col], errors="coerce")
    result["result_type"] = result.apply(_result_type, axis=1)
    result["condition"] = result.apply(_condition, axis=1)
    result["model"] = result.apply(_display_model, axis=1)
    result["configuration"] = result["configuration"].fillna("").astype(str)
    # Canonical reports use both blank and canonical_features labels for the
    # same setup; baseline/complete copies in other reports are also merged.
    result["setup_key"] = result.apply(lambda r: "canonical" if r["condition"].startswith("Canonical") else ("complete" if r["condition"].startswith("v2 complete") and r["result_type"] != "Baseline" else ("baseline" if r["result_type"] == "Baseline" else r["configuration"])), axis=1)
    result["experiment_key"] = result["condition"] + " | " + result["result_type"] + " | " + result["model"] + " | " + result["setup_key"]
    result = result.groupby("experiment_key", sort=False, dropna=False).agg({
        "condition":"first", "result_type":"first", "model":"first", "configuration":"first",
        "source": lambda s: ", ".join(dict.fromkeys(str(x) for x in s if str(x) not in ("", "nan"))),
        "mae_minutes":"first", "rmse_minutes":"first", "r2":"first", "test_rows":"first",
        "report": lambda s: ", ".join(dict.fromkeys(s)), "report_file": lambda s: ", ".join(dict.fromkeys(s)),
        "selected_parameters":"first", "alpha":"first", "family":"first", "setup_key":"first",
    }).reset_index()
    return result


def kpi(label: str, value: str, caption: str) -> None:
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-caption">{caption}</div></div>', unsafe_allow_html=True)


def page_intro(kicker: str, title: str, text: str) -> None:
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True); st.title(title); st.markdown(f'<p class="subtitle">{text}</p>', unsafe_allow_html=True)


def takeaway(text: str) -> None:
    st.markdown(f'<div class="notice"><strong>Takeaway</strong> · {text}</div>', unsafe_allow_html=True)


def render_overview() -> None:
    manifest, results = get_manifest(), all_model_results()
    metrics = manifest.get("metrics_reference", {})
    feature_count = len(manifest.get("feature_names", []))
    st.markdown('<div class="eyebrow">Project overview</div>', unsafe_allow_html=True)
    st.title("Railway arrival delay prediction")
    st.markdown('<p class="subtitle">A research project using September 2024 Indian Railway service records to estimate arrival delay in minutes.</p>', unsafe_allow_html=True)
    st.markdown('<div class="hero"><h3>In one sentence</h3><p>The project turns timetable, train, station, prior-delay, and network information into a saved model that estimates how late a service may arrive.</p></div>', unsafe_allow_html=True)

    st.subheader("Project at a glance")
    cols = st.columns(4)
    with cols[0]: kpi("Records", "1,282,325", "usable service rows")
    with cols[1]: kpi("Period", "1–30 Sep 2024", "one month of data")
    with cols[2]: kpi("Final inputs", str(feature_count), "engineered features")
    with cols[3]: kpi("Final model", manifest.get("model_name", "Random Forest"), f"MAE {metrics.get('mae_minutes', 0):.1f} min")

    st.markdown('<div class="overview-grid"><div class="info-card"><h3>Problem</h3><p>Railway delays vary by service, station, timetable, and recent operating history. The goal is to estimate arrival delay early enough to make that uncertainty visible.</p></div><div class="info-card"><h3>Dataset</h3><p><strong>Source:</strong> train_routes_delays_Sep2024.csv<br><strong>Coverage:</strong> 1,282,325 rows from 1–30 September 2024<br><strong>Target:</strong> supplied arrival delay in minutes.</p></div></div>', unsafe_allow_html=True)

    st.subheader("Project workflow")
    st.markdown('<div class="workflow"><div class="workflow-step"><span>01 · Raw data</span><strong>Service records</strong><small>Train, station, schedule, actual arrival, and delay fields.</small></div><div class="workflow-step"><span>02 · Features</span><strong>Context added</strong><small>Calendar, prior delay history, identities, and network measures.</small></div><div class="workflow-step"><span>03 · Evaluation</span><strong>Chronological test</strong><small>Train on 1–23 Sep; test on 24–30 Sep.</small></div><div class="workflow-step"><span>04 · Prediction</span><strong>Saved model</strong><small>Final Random Forest returns an estimated delay in minutes.</small></div></div>', unsafe_allow_html=True)

    st.subheader("Key findings")
    findings = st.columns(3)
    with findings[0]:
        st.markdown('<div class="info-card"><h3>Final saved result</h3><p>The selected Random Forest reached <strong>27.23 min MAE</strong>, <strong>62.81 min RMSE</strong>, and <strong>R² 0.314</strong> on the saved v2 test evaluation.</p></div>', unsafe_allow_html=True)
    with findings[1]:
        st.markdown('<div class="info-card"><h3>History mattered most</h3><p>In the Ridge ablation, historical-delay features reached <strong>28.04 min MAE</strong>. Network-only features reached <strong>37.99 min MAE</strong>.</p></div>', unsafe_allow_html=True)
    with findings[2]:
        st.markdown('<div class="info-card"><h3>Hard cases remain</h3><p>Very large delays were the hardest to predict. The saved error report has its largest average error in the <strong>over-720-minute</strong> group.</p></div>', unsafe_allow_html=True)

    st.subheader("What I started with vs what I achieved")
    st.caption("This comparison stays within the v2 evaluation family: the same 300,392-row test period is used for both rows.")
    compare = pd.DataFrame([
        {"Stage":"Started with · training-median baseline", "Data / approach":"One constant value from training data", "Features":"0 engineered inputs", "MAE (min)":29.196, "RMSE (min)":79.091, "R²":-0.088},
        {"Stage":"Achieved · selected Random Forest", "Data / approach":"Chronological model with prior history and network context", "Features":f"{feature_count} engineered inputs", "MAE (min)":27.229, "RMSE (min)":62.811, "R²":0.314},
    ])
    st.dataframe(compare, hide_index=True, width="stretch")

    st.subheader("Limitations")
    st.markdown('<div class="notice">This is a saved research model, not a live forecast. The current demo uses pre-engineered historical records; prior-day label availability, delay-label semantics, the static network snapshot, and future-season performance are not fully verified.</div>', unsafe_allow_html=True)
    if not results.empty: st.caption(f"Model Performance audits {len(results)} saved result rows across the project reports. Use that tab for the full comparison and evaluation conditions.")


def render_prediction() -> None:
    page_intro("Prediction", "Estimate an arrival delay", "Choose a saved service record. The estimate is the model's predicted delay in minutes.")
    st.markdown('<div class="notice"><strong>Demo mode</strong> · This project does not yet have a live form for rebuilding prior-history features. Choose one of the saved records below; the actual delay is hidden from the model.</div>', unsafe_allow_html=True)
    records = get_demo_records()
    with st.container(border=True):
        st.markdown('<div class="section-kicker">1 · Choose a saved service</div>', unsafe_allow_html=True); a,b,c = st.columns([1,1,1.25])
        with a: train = st.selectbox("Train", sorted(records.train.unique()))
        train_rows = records[records.train.eq(train)]
        with b: station = st.selectbox("Station", sorted(train_rows.station.unique()))
        candidates = train_rows[train_rows.station.eq(station)].sort_values(["date","row_id"])
        labels = [f"{r.date:%d %b %Y} · record {int(r.row_id)}" for r in candidates.itertuples()]
        with c: selected_label = st.selectbox("Service record", labels)
        selected = candidates.iloc[labels.index(selected_label)]; st.caption(f"Selected: Train {selected.train} · {selected.station} · {selected.date:%d %b %Y}")
        run = st.button("Get delay estimate", type="primary", width="stretch")
    if run:
        row = pd.DataFrame([selected[get_artifact()["feature_names"]].to_dict()]); st.session_state["last_prediction"] = float(predict_arrival_delay(row, get_artifact()).iloc[0])
    if "last_prediction" in st.session_state:
        prediction = st.session_state["last_prediction"]; st.markdown('<div class="section-kicker" style="margin-top:1.25rem">2 · Read the result</div>', unsafe_allow_html=True); a,b = st.columns(2)
        with a: st.metric("Predicted delay", f"{prediction:.1f} min")
        with b: st.metric("Plain meaning", "Near on time" if prediction <= 15 else "Moderate delay" if prediction <= 60 else "Large delay")
        if prediction <= 15: st.success("The estimate is close to on time.")
        elif prediction <= 60: st.warning("The estimate suggests a moderate delay.")
        else: st.error("The estimate suggests a substantial delay.")
    takeaway("Use this page as a demonstration of the saved model. It is not a live operational forecast service.")


def render_performance() -> None:
    page_intro("Model performance", "See every saved result", "Models, baselines, tuned versions, and feature experiments are shown with their evaluation condition.")
    results = all_model_results()
    if results.empty: st.error("No saved model reports were found."); return
    st.markdown('<div class="notice"><strong>Important</strong> · Compare rows only within the same condition. Canonical results use 20 features; v2 results use 64 engineered features; ablations intentionally remove feature groups. A lower score in one condition is not automatically better than a score in another.</div>', unsafe_allow_html=True)
    conditions = sorted(results.condition.unique()); chosen = st.multiselect("Show evaluation conditions", conditions, default=conditions); view = results[results.condition.isin(chosen)].copy(); type_filter = st.multiselect("Show result types", sorted(view.result_type.unique()), default=sorted(view.result_type.unique())); view = view[view.result_type.isin(type_filter)]
    if view.empty: st.info("Choose at least one condition and result type."); return
    best = view.loc[view.mae_minutes.idxmin()]; a,b,c,d = st.columns(4)
    with a: kpi("Lowest MAE", f"{best.mae_minutes:.2f} min", f"{best.model} · {best.condition.split(':')[0]}")
    with b: kpi("Rows shown", f"{len(view):,}", "saved result rows")
    with c: kpi("Models", f"{view.model.nunique():,}", "names in view")
    with d: kpi("Test rows", f"{int(view.test_rows.max()):,}", "largest saved holdout")
    st.subheader("Metric table"); table = view[["condition","result_type","model","configuration","source","mae_minutes","rmse_minutes","r2","test_rows","report_file"]].copy(); table.columns = ["Condition","Type","Model","Setup","Experiment/source","MAE (min)","RMSE (min)","R²","Test rows","Saved report file"]; st.dataframe(table.sort_values(["Condition","MAE (min)"]), hide_index=True, width="stretch")
    st.subheader("Quick view within a single condition"); chart_condition = st.selectbox("Condition for chart", sorted(view.condition.unique())); chart = view[view.condition.eq(chart_condition)].copy(); chart["label"] = chart.model + " · " + chart.result_type; l,r = st.columns(2)
    with l: st.caption("MAE: average absolute difference between predicted and actual delay."); st.bar_chart(chart.set_index("label")["mae_minutes"], height=300)
    with r: st.caption("R²: how much variation is explained in this same test set; higher is better."); st.bar_chart(chart.set_index("label")["r2"], height=300)
    takeaway("The table is the audit: every displayed row comes from a saved report, and the report filename is shown so the result can be traced.")


def render_network() -> None:
    page_intro("Network analysis", "How station connections relate to delay", "Explore whether more connected stations show different delay patterns. These are descriptive patterns, not causes.")
    stations, components = read_csv("network_v2_station_connectivity.csv"), read_csv("network_v2_component_summary.csv"); correlations, groups, top = read_csv("network_v2_centrality_delay_correlations.csv"), read_csv("network_v2_delay_by_centrality_group.csv"), read_csv("network_v2_top_stations.csv")
    if stations.empty or components.empty: st.warning("Saved network tables are unavailable."); return
    labels = {"Connections (degree)":"degree","Weighted connections":"weighted_degree","Betweenness":"betweenness","Closeness":"closeness"}; label = st.selectbox("What should station importance mean?", list(labels)); measure = labels[label]; a,b,c,d = st.columns(4)
    with a: kpi("Stations", f"{len(stations):,}", "saved station table")
    with b: kpi("Connections", f"{int(components.edge_count.sum()):,}", "network edges")
    with c: kpi("Groups", f"{len(components):,}", "connected components")
    with d: kpi("Largest group", f"{int(components.station_count.max()):,}", "stations")
    st.subheader("Station importance and average delay"); st.caption("Each dot is a station; the chart checks whether station importance and average delay move together."); plot = stations[[measure,"mean_arrival_delay","observation_count","station"]].dropna().rename(columns={measure:"importance"}).sort_values("observation_count", ascending=False).head(2500); st.scatter_chart(plot, x="importance", y="mean_arrival_delay", size="observation_count", color="#31d7c4", height=360)
    st.subheader("Most connected stations"); st.caption("These stations rank highest on the selected network measure."); selected_top = top[top.ranking_measure.str.contains(label, case=False, na=False, regex=False)].head(10) if not top.empty else pd.DataFrame(); st.dataframe(selected_top if not selected_top.empty else stations.sort_values(measure, ascending=False).head(10), hide_index=True, width="stretch")
    st.subheader("Delay by station group"); st.caption("Bars show average delay for four groups, from lower to higher network importance."); group_measure = "degree_centrality" if measure == "degree" else measure; group = groups[groups.centrality_measure.eq(group_measure)] if not groups.empty else pd.DataFrame()
    if not group.empty: st.bar_chart(group.set_index("quartile")["observation_weighted_mean_delay"], height=280)
    takeaway("Network charts show association only. Traffic volume, timetable mix, and station type may also explain the pattern.")


def render_explainability() -> None:
    page_intro("Explainability", "Why predictions differ", "The saved analysis shows which inputs are linked with a Ridge estimate and which cases are hardest to predict.")
    st.markdown('<div class="notice"><strong>Read this simply</strong> · A positive coefficient is linked with a higher estimate and a negative coefficient with a lower estimate. These are patterns in one saved Ridge model, not proof that a feature causes delay.</div>', unsafe_allow_html=True)
    coefficients = read_csv("feature_ablation_v2_resumed_ridge_coefficients.csv")
    if coefficients.empty: st.warning("Saved Ridge coefficients are unavailable."); return
    numeric = coefficients[~coefficients.source_feature.isin(["train","station","scheduled_time_of_day","network_component_id"])].drop_duplicates("source_feature").copy()
    numeric["absolute_coefficient"] = numeric["coefficient"].abs()
    numeric = numeric.nlargest(12, "absolute_coefficient").sort_values("coefficient")
    st.subheader("Most noticeable saved Ridge inputs")
    st.caption("These are the largest numeric coefficients in absolute size. Coefficient size is not a universal feature-importance score.")
    st.bar_chart(numeric.set_index("source_feature")["coefficient"], height=330)

    bands = read_csv("explainability_v2_error_by_delay_band.csv")
    centrality = read_csv("explainability_v2_error_by_centrality_group.csv")
    if not bands.empty:
        chosen = st.selectbox("Model error summary", sorted(bands.model.unique()))
        band = bands[bands.model.eq(chosen)].copy()
        hardest = band.loc[band.mae_minutes.idxmax(), "actual_delay_band"]
        st.subheader("Where the model struggles")
        st.caption(f"The largest average error for {chosen} is in the {hardest.replace('_', ' ')} delay group.")
        l, r = st.columns(2)
        with l: st.bar_chart(band.set_index("actual_delay_band")["mae_minutes"], height=280)
        with r: st.dataframe(band[["actual_delay_band", "row_count", "mae_minutes", "within_30_minutes_pct"]], hide_index=True, width="stretch")
    if not centrality.empty:
        centrality = centrality[centrality.model.eq(chosen)].copy()
        st.subheader("Errors by station importance")
        st.caption("The highest centrality group has the largest saved average error for this model; this may also reflect service mix and traffic volume.")
        st.bar_chart(centrality.set_index("degree_centrality_group")["mean_absolute_error_minutes"], height=260)

    l, r = st.columns(2)
    with l:
        st.caption("Actual vs predicted: points closer to the diagonal are more accurate.")
        path = PLOT_DIR / "explainability_v2_actual_vs_predicted.png"
        if path.exists(): st.image(str(path), width="stretch")
    with r:
        st.caption("Residuals: shows how far predictions miss the actual delay.")
        path = PLOT_DIR / "explainability_v2_residual_distribution.png"
        if path.exists(): st.image(str(path), width="stretch")
    takeaway("The saved Ridge analysis is the available feature-level explanation. Detailed tree explanations were not saved, so this page does not invent them or retrain a model.")


def main() -> None:
    _css()
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-icon">R</div><div><div class="brand-name">Railway Intelligence</div><div class="brand-sub">Arrival delay research app</div></div></div>', unsafe_allow_html=True); st.markdown('<div class="section-kicker">Explore</div>', unsafe_allow_html=True); page = st.radio("Navigate", ["Overview","Prediction","Model Performance","Network Analysis","Explainability"], label_visibility="collapsed"); st.divider(); st.caption("Saved results only · no retraining")
    if page == "Overview": render_overview()
    elif page == "Prediction": render_prediction()
    elif page == "Model Performance": render_performance()
    elif page == "Network Analysis": render_network()
    else: render_explainability()


if __name__ == "__main__":
    main()
