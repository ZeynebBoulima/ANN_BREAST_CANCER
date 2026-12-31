"""Breast Cancer ANN - Research Dashboard (Streamlit).

Seven pages: Overview, Dataset Explorer, Taguchi Optimization, Grid Search Lab,
Model Evaluation, Explainable AI, Prediction Studio.

All numbers come from the files exported by the notebook (artifacts/ and
artifacts/results/). Nothing is simulated: when a file is missing, the page says
which export is needed instead of inventing values.
"""
from pathlib import Path
import ast
import json
import re

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
BASE = Path(__file__).parent
ART = BASE / "artifacts"
RESULTS = ART / "results"

FEATURES = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry", "mean fractal dimension",
    "radius error", "texture error", "perimeter error", "area error", "smoothness error", "compactness error",
    "concavity error", "concave points error", "symmetry error", "fractal dimension error",
    "worst radius", "worst texture", "worst perimeter", "worst area", "worst smoothness",
    "worst compactness", "worst concavity", "worst concave points", "worst symmetry", "worst fractal dimension",
]
GROUPS = {"Mean": FEATURES[:10], "Error (SE)": FEATURES[10:20], "Worst": FEATURES[20:]}

VIOLET, CYAN, TEAL, PINK, AMBER, BLUE = "#7C3AED", "#0891B2", "#0D9488", "#DB2777", "#D97706", "#2563EB"
TEXT, MUTED = "#1E2440", "#5B6485"
COLORWAY = [VIOLET, CYAN, PINK, AMBER, TEAL, BLUE]
DIAG_COLORS = {"Benign": TEAL, "Malignant": PINK}

st.set_page_config(page_title="Breast Cancer ANN | Research Dashboard", page_icon="🧬",
                   layout="wide", initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=DM+Sans:wght@400;500;700&display=swap');
:root{--bg:#F7F8FC;--panel:#FFFFFF;--line:rgba(71,85,140,.18);--text:#1E2440;--muted:#5B6485;
--violet:#7C3AED;--cyan:#0891B2;--teal:#0D9488;--pink:#DB2777;--amber:#D97706}
.stApp{background:radial-gradient(1100px 560px at 8% -8%,rgba(124,58,237,.24),transparent 60%),
radial-gradient(900px 480px at 100% 0%,rgba(8,145,178,.14),transparent 55%),var(--bg);
color:var(--text);font-family:'DM Sans',system-ui,sans-serif}
h1,h2,h3,h4{font-family:'Sora','DM Sans',sans-serif!important;letter-spacing:-.01em;color:var(--text)}
.block-container{padding-top:1.4rem;max-width:1450px}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#FFFFFF 0%,#F1F0FB 100%);border-right:1px solid var(--line)}
[data-testid="stSidebar"] div[role="radiogroup"]{gap:.3rem}
[data-testid="stSidebar"] [data-testid="stRadioOption"],[data-testid="stSidebar"] div[role="radiogroup"]>label{padding:.62rem .85rem;border-radius:12px;
border:1px solid transparent;transition:all .18s ease;cursor:pointer;width:100%}
[data-testid="stSidebar"] [data-testid="stRadioOption"]>div>div:first-child{display:none}
[data-testid="stSidebar"] div[role="radiogroup"]>label>div:first-child{display:none}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover,[data-testid="stSidebar"] div[role="radiogroup"]>label:hover{background:rgba(124,58,237,.12);border-color:var(--line);transform:translateX(3px)}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"],[data-testid="stSidebar"] div[role="radiogroup"]>label:has(input:checked){
background:linear-gradient(90deg,rgba(124,58,237,.42),rgba(8,145,178,.16));border-color:rgba(124,58,237,.6);box-shadow:0 6px 22px rgba(124,58,237,.2)}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p,[data-testid="stSidebar"] div[role="radiogroup"]>label p{font-weight:500;font-size:.98rem;margin:0}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes drift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
.hero{padding:2rem 2.1rem;border-radius:22px;border:1px solid rgba(124,58,237,.35);margin-bottom:1.1rem;
background:linear-gradient(120deg,#EDE9FE,#DBEAFE,#CCFBF1);background-size:200% 200%;
animation:drift 14s ease infinite,fadeUp .5s ease both;box-shadow:0 10px 30px rgba(71,85,140,.12)}
.hero h1{margin:.2rem 0 .35rem 0;font-size:2.35rem;line-height:1.1}
.hero p{color:#3F4766;margin:0;font-size:1.05rem;max-width:52rem}
.tag{display:inline-block;font-size:.78rem;letter-spacing:.08em;text-transform:uppercase;color:#6D28D9;font-weight:700}
.chips{margin-top:.9rem;display:flex;flex-wrap:wrap;gap:.45rem}
.chip{padding:.28rem .75rem;border-radius:999px;border:1px solid var(--line);background:rgba(255,255,255,.75);font-size:.82rem;color:#1E2440}
.pagehead{margin:.1rem 0 1rem 0;animation:fadeUp .4s ease both}
.pagehead h2{margin:0;font-size:1.75rem}
.pagehead p{margin:.25rem 0 0 0;color:var(--muted);max-width:60rem}
.kpi{padding:1rem 1.1rem;border-radius:18px;border:1px solid var(--line);background:linear-gradient(160deg,#FFFFFF,#F8F9FF);
animation:fadeUp .5s ease both;transition:transform .18s ease,box-shadow .18s ease;position:relative;overflow:hidden;min-height:112px}
.kpi:hover{transform:translateY(-3px);box-shadow:0 12px 28px rgba(71,85,140,.16)}
.kpi:before{content:"";position:absolute;right:-30px;top:-30px;width:110px;height:110px;border-radius:50%;background:var(--accent,#8B5CF6);opacity:.16;filter:blur(6px)}
.kpi-label{font-size:.78rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:700}
.kpi-value{font-family:'Sora',sans-serif;font-size:2rem;font-weight:700;margin-top:.15rem;color:var(--text)}
.kpi-value span{font-size:1rem;color:var(--muted);margin-left:.15rem}
.kpi-sub{font-size:.82rem;color:var(--muted);margin-top:.1rem}
.insight{display:flex;gap:.8rem;padding:.9rem 1rem;border-radius:16px;border:1px solid var(--line);background:#FFFFFF;
margin-bottom:.7rem;animation:fadeUp .5s ease both}
.insight .ico{font-size:1.35rem;line-height:1.2}
.insight b{color:#111633}
.insight .t{font-size:.95rem;color:#333B5C}
.callout{padding:1rem 1.15rem;border-radius:16px;border:1px solid rgba(124,58,237,.4);background:linear-gradient(120deg,rgba(124,58,237,.20),rgba(8,145,178,.08));margin:.4rem 0 1rem 0}
.callout .lab{font-size:.75rem;letter-spacing:.08em;text-transform:uppercase;color:#6D28D9;font-weight:700}
.callout .big{font-family:'Sora',sans-serif;font-size:1.35rem;font-weight:700;margin:.15rem 0}
.callout .sm{color:#3F4766;font-size:.92rem}
.step{display:flex;align-items:center;gap:.75rem;padding:.55rem .2rem}
.dot{width:26px;height:26px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:.8rem;font-weight:700;flex:0 0 26px}
.dot.ok{background:linear-gradient(135deg,#8B5CF6,#22D3EE);color:#fff}
.dot.todo{border:1px dashed var(--muted);color:var(--muted)}
.step .n{font-weight:600}.step .d{color:var(--muted);font-size:.85rem}
.verdict{padding:1.1rem 1.2rem;border-radius:18px;border:1px solid var(--line);margin-bottom:.6rem}
.verdict.b{background:linear-gradient(120deg,rgba(13,148,136,.22),rgba(13,148,136,.05));border-color:rgba(13,148,136,.5)}
.verdict.m{background:linear-gradient(120deg,rgba(219,39,119,.24),rgba(219,39,119,.05));border-color:rgba(219,39,119,.55)}
.verdict .v{font-family:'Sora',sans-serif;font-size:1.6rem;font-weight:700}
.warn{padding:.8rem 1rem;border-radius:14px;background:rgba(251,191,36,.10);border:1px solid rgba(251,191,36,.35);color:#92400E;font-size:.9rem}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]){border-color:var(--line)}
[data-baseweb="tab-list"]{gap:.35rem}
[data-baseweb="tab"]{border-radius:10px;padding:.35rem .9rem}
.stButton>button{border-radius:12px;border:1px solid var(--line);background:rgba(124,58,237,.14);color:var(--text);transition:all .15s ease}
.stButton>button:hover{border-color:var(--violet);background:rgba(124,58,237,.30);transform:translateY(-1px)}
.stButton>button[kind="primary"]{background:linear-gradient(90deg,#8B5CF6,#22D3EE);border:none;color:#FFFFFF;font-weight:700}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Small helpers (UI)
# --------------------------------------------------------------------------- #
# Streamlit >= 1.50 replaces use_container_width by width="stretch"
NEW_API = tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 50)


def plot(fig, key, height=380, margin=None):
    """Apply the dashboard theme to a Plotly figure and display it (works on old and new Streamlit)."""
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="DM Sans, system-ui, sans-serif"), colorway=COLORWAY,
        margin=margin or dict(l=10, r=10, t=52, b=10), title=dict(font=dict(size=15, color=TEXT), x=0.01),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.22),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color=TEXT, bordercolor=VIOLET))
    fig.update_xaxes(gridcolor="rgba(71,85,140,.10)", zeroline=False, linecolor="rgba(71,85,140,.25)", automargin=True)
    fig.update_yaxes(gridcolor="rgba(71,85,140,.10)", zeroline=False, linecolor="rgba(71,85,140,.25)", automargin=True)
    if NEW_API:
        st.plotly_chart(fig, width="stretch", theme=None, key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, theme=None, key=key)


def table(df, **kw):
    if NEW_API:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def page_header(title, subtitle):
    st.markdown(f'<div class="pagehead"><h2>{title}</h2><p>{subtitle}</p></div>', unsafe_allow_html=True)


def kpi(label, value, unit="", sub="", accent=VIOLET):
    return (f'<div class="kpi" style="--accent:{accent}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}<span>{unit}</span></div><div class="kpi-sub">{sub}</div></div>')


def insight(icon, html):
    st.markdown(f'<div class="insight"><div class="ico">{icon}</div><div class="t">{html}</div></div>', unsafe_allow_html=True)


def callout(label, big, small=""):
    st.markdown(f'<div class="callout"><div class="lab">{label}</div><div class="big">{big}</div><div class="sm">{small}</div></div>',
                unsafe_allow_html=True)


def missing(file_name, how="Run the matching notebook section and export it."):
    st.info(f"`{file_name}` was not found. {how}")


def find_col(df, *candidates):
    """Return the first column whose normalised name matches one of the candidates."""
    norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in df.columns}
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]", "", cand.lower())
        if key in norm:
            return norm[key]
    return None


def to_pct(s):
    """Accuracy columns may be stored as 0-1 or 0-100: return percentages."""
    s = pd.to_numeric(s, errors="coerce")
    return s * 100 if s.dropna().max() <= 1.5 else s


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
@st.cache_data
def read_csv(name):
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_dataset():
    """Dataset with a clean 'diagnosis' column (Benign / Malignant). Falls back to scikit-learn's WDBC copy."""
    df = None
    p = ART / "dataset_features.csv"
    if p.exists():
        df = pd.read_csv(p)
        if "diagnosis" not in df.columns or sum(f in df.columns for f in FEATURES) < 30:
            df = None
    if df is None:
        from sklearn.datasets import load_breast_cancer
        ds = load_breast_cancer()
        df = pd.DataFrame(ds.data, columns=ds.feature_names)
        df["diagnosis"] = np.where(ds.target == 0, "Malignant", "Benign")
        return df
    raw = df["diagnosis"]
    text = raw.astype(str).str.strip().str.lower()
    mapping = {"m": "Malignant", "malignant": "Malignant", "b": "Benign", "benign": "Benign"}
    if text.isin(mapping).all():
        df["diagnosis"] = text.map(mapping)
    else:  # numeric labels: WDBC has 212 malignant and 357 benign, the rarer class is malignant
        rare = raw.value_counts().idxmin()
        df["diagnosis"] = np.where(raw == rare, "Malignant", "Benign")
    return df


@st.cache_data
def get_feature_stats():
    p = ART / "feature_stats.csv"
    if p.exists():
        return pd.read_csv(p).set_index("feature")
    df = load_dataset()
    return pd.DataFrame({"mean": df[FEATURES].mean(), "min": df[FEATURES].min(), "max": df[FEATURES].max()})


@st.cache_data
def effect_sizes():
    """Standardised difference between malignant and benign means (Cohen's d) for each feature."""
    df = load_dataset()
    m, b = df[df.diagnosis == "Malignant"][FEATURES], df[df.diagnosis == "Benign"][FEATURES]
    pooled = np.sqrt(((len(m) - 1) * m.var() + (len(b) - 1) * b.var()) / (len(m) + len(b) - 2))
    return ((m.mean() - b.mean()) / pooled).rename("d")


@st.cache_resource
def load_taguchi():
    p = ART / "taguchi_model.pt"
    if not p.exists():
        return None
    import torch  # imported lazily: the other pages do not need it
    from torch import nn
    meta = json.loads((ART / "taguchi_metadata.json").read_text())
    model = nn.Sequential(nn.Linear(30, meta["hidden_neurons"]), nn.Sigmoid(), nn.Linear(meta["hidden_neurons"], 2))
    model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    model.eval()
    return model, joblib.load(ART / "taguchi_scaler.joblib"), meta


@st.cache_resource
def load_grid():
    p = ART / "grid_model.keras"
    if not p.exists():
        return None
    import tensorflow as tf
    model = tf.keras.models.load_model(p)
    return model, joblib.load(ART / "grid_scaler.joblib"), json.loads((ART / "grid_metadata.json").read_text())


def predict_malignant(kind, bundle, x_df):
    """Return (P(benign), P(malignant)) for one row of 30 measurements."""
    model, scaler, _ = bundle
    xs = scaler.transform(x_df).astype(np.float32)
    if kind == "taguchi":
        import torch
        with torch.no_grad():
            probs = torch.softmax(model(torch.tensor(xs)), dim=1).numpy()[0]
    else:
        probs = np.asarray(model.predict(xs, verbose=0)[0]).reshape(-1)
        if probs.size == 1:  # single sigmoid output
            probs = np.array([1 - probs[0], probs[0]])
    return float(probs[0]), float(probs[1])


def normalize_grid(g):
    """Accept the notebook summary or a raw GridSearchCV results file."""
    if g is None:
        return None
    if find_col(g, "Mean_validation_accuracy"):
        return g.rename(columns={find_col(g, "Mean_validation_accuracy"): "Mean_validation_accuracy"})
    if not {"mean_test_score", "params"} <= set(g.columns):
        return g
    agg = {"Mean_validation_accuracy": ("mean_test_score", "mean")}
    part = find_col(g, "Partition")
    if part:
        agg["Std_across_partitions"] = ("mean_test_score", "std")
        agg["Partitions_evaluated"] = (part, "nunique")
    return g.assign(params=g["params"].astype(str)).groupby("params", as_index=False).agg(**agg)


def expand_params(grid):
    """Split the grid-search 'params' column (dict or 'k=v' text) into one column per hyper-parameter."""
    g = grid.copy()
    if "params" in g.columns:
        def parse(v):
            if isinstance(v, dict):
                return v
            try:
                d = ast.literal_eval(str(v))
                if isinstance(d, dict):
                    return d
            except Exception:
                pass
            return {k.strip(): val.strip().strip("'\"") for k, val in re.findall(r"([\w\.]+)\s*[=:]\s*([^,;|}]+)", str(v))}
        parsed = pd.DataFrame([parse(v) for v in g["params"]], index=g.index)
        parsed.columns = [re.sub(r"^(param_)?(ann__)?", "", str(c)) for c in parsed.columns]
        for c in parsed.columns:
            num = pd.to_numeric(parsed[c], errors="coerce")
            g[c] = num if num.notna().all() else parsed[c]
        return g, list(parsed.columns)
    skip = {"mean_validation_accuracy", "std_across_partitions", "partitions_evaluated", "param_key", "rank"}
    cols = [c for c in g.columns if re.sub(r"[^a-z_]", "", c.lower()) not in skip and c.lower().replace(" ", "_") not in skip]
    return g, [c for c in cols if g[c].nunique() <= 12]


# --------------------------------------------------------------------------- #
# Navigation
# --------------------------------------------------------------------------- #
PAGES = ["🏠  Overview", "🔬  Dataset Explorer", "🧪  Taguchi Optimization", "🧭  Grid Search Lab",
         "📊  Model Evaluation", "💡  Explainable AI", "🎛️  Prediction Studio"]
REQUIRED = [
    ("Dataset & exploration", ART / "dataset_features.csv"),
    ("Taguchi experiments", RESULTS / "taguchi_snr_summary.csv"),
    ("Grid Search", RESULTS / "grid_search_summary.csv"),
    ("Final test metrics", RESULTS / "final_test_metrics.csv"),
    ("Method comparison", RESULTS / "comparison_taguchi_vs_grid_search.csv"),
    ("Cross-validation", RESULTS / "10_fold_cross_validation_results.csv"),
    ("SHAP importance", RESULTS / "shap_global_importance.csv"),
    ("Trained models", ART / "taguchi_model.pt"),
]
with st.sidebar:
    st.markdown("### 🧬 Breast Cancer ANN")
    st.caption("Research dashboard · WDBC")
    page = st.radio("Sections", PAGES, label_visibility="collapsed")
    st.divider()
    done = sum(p.exists() for _, p in REQUIRED)
    st.markdown(f"**Project artifacts** · {done}/{len(REQUIRED)}")
    st.progress(done / len(REQUIRED))
    for name, p in REQUIRED:
        st.caption(("✅ " if p.exists() else "⬜ ") + name)
    st.divider()
    st.caption("Academic project · ESPRIT · 2026–2027")

metrics = read_csv("final_test_metrics.csv")
comparison = read_csv("comparison_taguchi_vs_grid_search.csv")
snr = read_csv("taguchi_snr_summary.csv")
grid = normalize_grid(read_csv("grid_search_summary.csv"))
runs = read_csv("taguchi_all_runs.csv")
cv = read_csv("10_fold_cross_validation_results.csv")
shap_df = read_csv("shap_global_importance.csv")


# --------------------------------------------------------------------------- #
# Page 1 - Overview
# --------------------------------------------------------------------------- #
def page_overview():
    st.markdown("""<div class="hero"><span class="tag">ESPRIT · Academic research project</span>
<h1>Breast cancer classification with neural networks</h1>
<p>Two ways of tuning an artificial neural network on the Wisconsin Diagnostic Breast Cancer data: a Taguchi-inspired
experimental design and an exhaustive Grid Search. Explore the data, the experiments, the results and the explanations.</p>
<div class="chips"><span class="chip">569 tumours</span><span class="chip">30 measurements</span><span class="chip">Benign vs malignant</span>
<span class="chip">Taguchi S/N</span><span class="chip">Grid Search</span><span class="chip">SHAP</span></div></div>""", unsafe_allow_html=True)

    m = metrics.set_index("Metric")["Value"].to_dict() if metrics is not None else {}
    if m:
        specs = [("Test accuracy", "Test Accuracy", VIOLET), ("Sensitivity", "Sensitivity (Recall)", PINK),
                 ("Precision", "Precision", CYAN), ("F1-score", "F1-score", TEAL), ("ROC-AUC", "ROC-AUC", BLUE)]
        cols = st.columns(len(specs) + (1 if cv is not None else 0))
        for col, (label, key, color) in zip(cols, specs):
            if key in m:
                v = float(m[key])
                shown = f"{100 * v:.2f}" if key != "ROC-AUC" else f"{v:.3f}"
                col.markdown(kpi(label, shown, "%" if key != "ROC-AUC" else "", "held-out test set", color), unsafe_allow_html=True)
            else:
                col.markdown(kpi(label, "—", "", "not exported", color), unsafe_allow_html=True)
        if cv is not None:
            acc_col = find_col(cv, "Test Accuracy (%)", "Test Accuracy")
            fold_col = find_col(cv, "Fold")
            if acc_col and fold_col:
                folds = cv[cv[fold_col].astype(str).str.contains("K-")]
                if not folds.empty:
                    vals = to_pct(folds[acc_col])
                    cols[-1].markdown(kpi("10-fold CV", f"{vals.mean():.2f}", "%", f"± {vals.std():.2f} across folds", AMBER), unsafe_allow_html=True)
    else:
        st.info("Key figures will appear here once the notebook has exported `final_test_metrics.csv`.")

    left, right = st.columns([1.15, 1])
    with left:
        with st.container(border=True):
            st.markdown("#### 🧭 Project pipeline")
            steps = [("Data exploration", "Classes, distributions, correlations", ART / "dataset_features.csv"),
                     ("Taguchi / S/N experiments", "Hidden neurons × data partitions", RESULTS / "taguchi_snr_summary.csv"),
                     ("Grid Search", "Hidden units, learning rate, activation, optimizer", RESULTS / "grid_search_summary.csv"),
                     ("Common evaluation", "Same held-out test set for both methods", RESULTS / "comparison_taguchi_vs_grid_search.csv"),
                     ("Cross-validation", "10 folds for robustness", RESULTS / "10_fold_cross_validation_results.csv"),
                     ("Explainability", "SHAP feature contributions", RESULTS / "shap_global_importance.csv"),
                     ("Interactive prediction", "Trained models exported", ART / "taguchi_model.pt")]
            html = "".join(f'<div class="step"><div class="dot {"ok" if p.exists() else "todo"}">{"✓" if p.exists() else i + 1}</div>'
                           f'<div><div class="n">{n}</div><div class="d">{d}</div></div></div>' for i, (n, d, p) in enumerate(steps))
            st.markdown(html, unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            labels = [k for k in ["Test Accuracy", "Sensitivity (Recall)", "Specificity", "Precision", "F1-score", "ROC-AUC"] if k in m]
            if len(labels) >= 3:
                vals = [float(m[k]) for k in labels]
                short = {"Test Accuracy": "Accuracy", "Sensitivity (Recall)": "Sensitivity"}
                labels = [short.get(k, k) for k in labels]
                fig = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=labels + labels[:1], fill="toself",
                                                line=dict(color=CYAN, width=2), fillcolor="rgba(8,145,178,.22)", name="Final model"))
                fig.update_layout(title="Metric profile of the final model", showlegend=False,
                                  polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[max(0, min(vals) - 0.08), 1.0], gridcolor="rgba(71,85,140,.18)", tickfont=dict(size=10)),
                                            angularaxis=dict(gridcolor="rgba(71,85,140,.18)")))
                plot(fig, "ov_radar", 390, margin=dict(l=95, r=95, t=60, b=30))
            else:
                st.markdown("#### Metric profile")
                missing("final_test_metrics.csv", "Export the final test metrics from the notebook.")

    st.markdown("### ✨ Automatic insights")
    notes = build_insights()
    if notes:
        c1, c2 = st.columns(2)
        for i, (ico, txt) in enumerate(notes):
            with (c1 if i % 2 == 0 else c2):
                insight(ico, txt)
    else:
        st.caption("Insights are generated from the exported results as soon as they are available.")
    st.markdown('<div class="warn">⚠️ Academic prototype only: this model is not a medical diagnosis tool.</div>', unsafe_allow_html=True)


def build_insights():
    """Plain-language findings computed from the exported files (no hard-coded numbers)."""
    out = []
    if metrics is not None:
        m = metrics.set_index("Metric")["Value"].to_dict()
        if "Test Accuracy" in m and "Sensitivity (Recall)" in m:
            out.append(("🎯", f"The final model reaches <b>{100 * float(m['Test Accuracy']):.1f}%</b> accuracy on unseen data and detects "
                              f"<b>{100 * float(m['Sensitivity (Recall)']):.1f}%</b> of malignant tumours."))
    if comparison is not None and "Method" in comparison.columns and "Test accuracy" in comparison.columns and len(comparison) >= 2:
        best = comparison.sort_values("Test accuracy", ascending=False).iloc[0]
        gap = comparison["Test accuracy"].max() - comparison["Test accuracy"].min()
        out.append(("⚖️", f"On the common test set, <b>{best['Method']}</b> has the highest accuracy; the gap between methods is only "
                          f"<b>{100 * gap:.2f} points</b>." + (" The two methods are practically equivalent." if gap < 0.02 else "")))
    sn, ac, ns, pa = (find_col(snr, "SNR (dB)"), find_col(snr, "Mean validation accuracy"), find_col(snr, "Hidden neurons"), find_col(snr, "Partition")) if snr is not None else (None,) * 4
    if sn and ns and pa:
        b = snr.loc[snr[sn].idxmax()]
        spread = snr.groupby(pa)[sn].agg(lambda s: s.max() - s.min()).mean()
        out.append(("🧪", f"The best Taguchi setting is <b>{int(b[ns])} hidden neurons</b> with the <b>{b[pa]}</b> partition (S/N = {b[sn]:.2f} dB). "
                          f"Within a partition, S/N varies by only {spread:.2f} dB on average across neuron counts."))
    if grid is not None and "Mean_validation_accuracy" in grid.columns:
        g, pcols = expand_params(grid)
        top = g.sort_values("Mean_validation_accuracy", ascending=False).iloc[0]
        desc = ", ".join(f"{c}={top[c]}" for c in pcols[:4]) if pcols else "see Grid Search Lab"
        out.append(("🧭", f"Best Grid Search configuration: <b>{desc}</b> with <b>{to_pct(pd.Series([top['Mean_validation_accuracy']])).iloc[0]:.2f}%</b> mean validation accuracy."))
    if cv is not None:
        acc_col, fold_col = find_col(cv, "Test Accuracy (%)", "Test Accuracy"), find_col(cv, "Fold")
        if acc_col and fold_col:
            f = cv[cv[fold_col].astype(str).str.contains("K-")]
            if not f.empty:
                v = to_pct(f[acc_col])
                out.append(("🔁", f"Across 10 folds, accuracy ranges from <b>{v.min():.1f}%</b> to <b>{v.max():.1f}%</b> (mean {v.mean():.2f}%), "
                                  f"which shows how stable the result is."))
    if shap_df is not None and {"feature", "mean_abs_shap"} <= set(shap_df.columns):
        top3 = shap_df.sort_values("mean_abs_shap", ascending=False).head(3)["feature"].tolist()
        out.append(("💡", "The model relies mostly on <b>" + "</b>, <b>".join(top3) + "</b> to separate benign from malignant tumours."))
    return out


# --------------------------------------------------------------------------- #
# Page 2 - Dataset Explorer
# --------------------------------------------------------------------------- #
def page_dataset():
    page_header("Dataset Explorer", "Wisconsin Diagnostic Breast Cancer: 30 measurements describing the cell nuclei of each tumour.")
    df = load_dataset()
    n_m, n_b = int((df.diagnosis == "Malignant").sum()), int((df.diagnosis == "Benign").sum())
    cols = st.columns(4)
    for col, (l, v, s, c) in zip(cols, [("Observations", len(df), "tumours", VIOLET), ("Features", 30, "mean · error · worst", CYAN),
                                        ("Benign", n_b, f"{100 * n_b / len(df):.1f}% of cases", TEAL), ("Malignant", n_m, f"{100 * n_m / len(df):.1f}% of cases", PINK)]):
        col.markdown(kpi(l, v, "", s, c), unsafe_allow_html=True)
    st.write("")
    t1, t2, t3, t4 = st.tabs(["Classes", "Feature explorer", "Two-feature scatter", "Correlations"])

    with t1:
        c1, c2 = st.columns([1, 1.3])
        with c1:
            fig = go.Figure(go.Pie(labels=["Benign", "Malignant"], values=[n_b, n_m], hole=.62, marker=dict(colors=[TEAL, PINK], line=dict(color="#FFFFFF", width=3)),
                                   textinfo="percent", sort=False))
            fig.update_layout(title="Class distribution", annotations=[dict(text=f"{len(df)}<br>cases", showarrow=False, font=dict(size=18, color=TEXT))])
            plot(fig, "ds_pie", 340)
        with c2:
            st.markdown("##### Which measurements separate the two classes best?")
            d = effect_sizes().abs().sort_values(ascending=True).tail(10)
            fig = go.Figure(go.Bar(x=d.values, y=d.index, orientation="h", marker=dict(color=d.values, colorscale=[[0, "#DDD6FE"], [1, CYAN]])))
            fig.update_layout(title="Top 10 by effect size (|Cohen's d|)", xaxis_title="Standardised gap between class means")
            plot(fig, "ds_effect", 340)
        st.caption("A larger gap means the two classes overlap less on that measurement, so it is easier for a model to use.")

    with t2:
        c1, c2 = st.columns([1, 3])
        group = c1.radio("Measurement type", list(GROUPS), key="ds_group")
        feat = c1.selectbox("Feature", GROUPS[group], key="ds_feat")
        with c2:
            fig = px.histogram(df, x=feat, color="diagnosis", nbins=35, marginal="box", barmode="overlay", opacity=.72, color_discrete_map=DIAG_COLORS)
            fig.update_layout(title=f"Distribution of {feat}")
            plot(fig, "ds_hist", 430)
        stats = df.groupby("diagnosis")[feat].agg(["mean", "median", "std", "min", "max"]).round(3).reset_index()
        table(stats)

    with t3:
        c1, c2, c3 = st.columns(3)
        fx = c1.selectbox("X axis", FEATURES, index=0, key="sc_x")
        fy = c2.selectbox("Y axis", FEATURES, index=7, key="sc_y")
        size = c3.checkbox("Size by mean area", value=False)
        fig = px.scatter(df, x=fx, y=fy, color="diagnosis", color_discrete_map=DIAG_COLORS, opacity=.75,
                         size="mean area" if size else None, hover_data=["diagnosis"])
        fig.update_layout(title=f"{fx} vs {fy}")
        plot(fig, "ds_scatter", 470)
        st.caption("Pick two high effect-size features: the classes usually form two clouds that a neural network can separate.")

    with t4:
        corr_path = ART / "correlation_matrix.csv"
        corr = pd.read_csv(corr_path, index_col=0) if corr_path.exists() else df[FEATURES].corr()
        group = st.multiselect("Show feature groups", list(GROUPS), default=list(GROUPS), key="corr_groups")
        keep = [f for g in group for f in GROUPS[g] if f in corr.index]
        if len(keep) >= 2:
            fig = px.imshow(corr.loc[keep, keep], color_continuous_scale=[[0, CYAN], [.5, "#F8FAFC"], [1, PINK]], zmin=-1, zmax=1, aspect="auto")
            fig.update_layout(title="Feature correlation matrix")
            plot(fig, "ds_corr", 620)
            pairs = corr.loc[keep, keep].where(np.triu(np.ones((len(keep), len(keep))), 1).astype(bool)).stack().rename("correlation").reset_index()
            pairs.columns = ["Feature A", "Feature B", "Correlation"]
            pairs = pairs.reindex(pairs["Correlation"].abs().sort_values(ascending=False).index).head(8)
            st.markdown("##### Most correlated pairs")
            table(pairs.round(3))
            st.caption("Strong correlations (radius, perimeter, area) mean several inputs carry almost the same information.")


# --------------------------------------------------------------------------- #
# Page 3 - Taguchi Optimization
# --------------------------------------------------------------------------- #
def page_taguchi():
    page_header("Taguchi Optimization", "Which number of hidden neurons and which data partition give a model that is both accurate and stable?")
    with st.container(border=True):
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.markdown("##### How to read this page")
            st.markdown("- Each **experiment** trains networks with a given number of hidden neurons on a given train/validation/test partition.\n"
                        "- The experiment is **repeated** with random splits and initialisations (the noise).\n"
                        "- The **S/N ratio** summarises the repeated validation accuracies: high **and** stable gives a high value.")
        with c2:
            st.latex(r"S/N=-10\log_{10}\left(\frac{1}{m}\sum_{i=1}^{m}\frac{1}{y_i^{2}}\right)")
            st.caption("y: validation accuracy of run i · m: number of repeated runs · larger-the-better")
    if snr is None:
        missing("taguchi_snr_summary.csv", "Run the Taguchi section of the notebook.")
        return
    pa, ns, sn, ac = find_col(snr, "Partition"), find_col(snr, "Hidden neurons"), find_col(snr, "SNR (dB)"), find_col(snr, "Mean validation accuracy")
    if not (pa and ns and sn):
        st.error("Expected columns: Partition, Hidden neurons, SNR (dB).")
        return
    d = snr.copy()
    if ac:
        d[ac] = to_pct(d[ac])
    best = d.loc[d[sn].idxmax()]
    callout("Best Taguchi configuration", f"{int(best[ns])} hidden neurons · partition {best[pa]}",
            f"S/N = {best[sn]:.2f} dB" + (f" · mean validation accuracy {best[ac]:.2f}%" if ac else ""))

    parts = sorted(d[pa].unique(), key=lambda s: str(s))
    c1, c2 = st.columns([2, 1])
    sel = c1.multiselect("Partitions to display", parts, default=parts, key="tg_parts")
    metric_options = [sn] + ([ac] if ac else [])
    metric = c2.radio("Metric", metric_options, horizontal=True, key="tg_metric")
    dd = d[d[pa].isin(sel)]
    if dd.empty:
        st.warning("Select at least one partition.")
        return
    l, r = st.columns([1.35, 1])
    with l:
        fig = px.line(dd, x=ns, y=metric, color=pa, markers=True)
        for p, g in dd.groupby(pa):
            top = g.loc[g[metric].idxmax()]
            fig.add_trace(go.Scatter(x=[top[ns]], y=[top[metric]], mode="markers", marker=dict(symbol="star", size=15, color=AMBER, line=dict(color="#FFFFFF", width=1)),
                                     showlegend=False, hovertemplate=f"best for {p}<extra></extra>"))
        fig.update_layout(title=f"{metric} by hidden-neuron count (★ = best per partition)")
        plot(fig, "tg_line", 410)
    with r:
        piv = dd.pivot_table(index=pa, columns=ns, values=metric)
        fig = px.imshow(piv, aspect="auto", text_auto=".2f", color_continuous_scale=[[0, "#EDE9FE"], [.5, VIOLET], [1, CYAN]])
        fig.update_layout(title=f"Heat map of {metric}", coloraxis_showscale=False)
        plot(fig, "tg_heat", 410)

    st.markdown("##### Optimal neuron count per partition")
    bp = d.loc[d.groupby(pa)[sn].idxmax()].sort_values(sn, ascending=False)
    cols = st.columns(len(bp))
    for col, (_, row) in zip(cols, bp.iterrows()):
        col.markdown(kpi(f"Partition {row[pa]}", int(row[ns]), " neurons", f"S/N {row[sn]:.2f} dB", VIOLET if row[sn] < bp[sn].max() else AMBER), unsafe_allow_html=True)

    st.markdown("##### Do the differences matter? Run-to-run variability")
    if runs is not None:
        rp, rn, rv = find_col(runs, "Partition"), find_col(runs, "Hidden neurons"), find_col(runs, "Validation accuracy")
        if rp and rn and rv:
            rr = runs[runs[rp].isin(sel)].copy()
            rr[rv] = to_pct(rr[rv])
            view = st.radio("View", ["Box plot", "Violin"], horizontal=True, key="tg_view")
            fig = (px.box if view == "Box plot" else px.violin)(rr, x=rn, y=rv, color=rp)
            fig.update_layout(title="Validation accuracy across repeated runs", boxmode="group")
            plot(fig, "tg_runs", 400)
            spread = rr.groupby([rp, rn])[rv].mean().groupby(level=0).agg(lambda s: s.max() - s.min()).mean()
            noise = rr.groupby([rp, rn])[rv].std().mean()
            verdict = ("smaller than" if spread < noise else "larger than")
            callout("Interpretation", f"Neuron count changes mean accuracy by {spread:.2f} points; one run varies by ±{noise:.2f}",
                    f"The effect of the neuron count is {verdict} the random run-to-run variation. "
                    + ("Several neuron counts are therefore statistically hard to distinguish: prefer the simplest network with a high S/N." if spread < noise else
                       "The neuron count has a clear effect on performance."))
        else:
            st.info("`taguchi_all_runs.csv` needs the columns Partition, Hidden neurons, Validation accuracy.")
    else:
        missing("taguchi_all_runs.csv", "Export every repeated run to see the variability.")
    with st.expander("Raw S/N table"):
        table(snr)


# --------------------------------------------------------------------------- #
# Page 4 - Grid Search Lab
# --------------------------------------------------------------------------- #
def page_grid():
    page_header("Grid Search Lab", "Every combination of hidden units, learning rate, activation and optimizer, ranked by validation accuracy (batch size fixed at 32).")
    if grid is None:
        missing("grid_search_summary.csv", "Run the Grid Search section of the notebook.")
        return
    acc, std = find_col(grid, "Mean_validation_accuracy"), find_col(grid, "Std_across_partitions")
    if not acc:
        st.error("Expected a Mean_validation_accuracy column.")
        return
    g, pcols = expand_params(grid.drop(columns=[c for c in ["param_key"] if c in grid.columns]))
    g["Accuracy (%)"] = to_pct(g[acc])
    g = g.sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)
    g.insert(0, "Rank", np.arange(1, len(g) + 1))
    top = g.iloc[0]
    callout("Best Grid Search configuration", " · ".join(f"{c}: {top[c]}" for c in pcols[:4]) if pcols else "see table below",
            f"Mean validation accuracy {top['Accuracy (%)']:.2f}%" + (f" · std across partitions {top[std]:.4f}" if std else "") + f" · {len(g)} configurations tested")

    st.markdown("##### Filters")
    mask = pd.Series(True, index=g.index)
    cols = st.columns(max(1, min(4, len(pcols))))
    for col, p in zip(cols, pcols[:4]):
        vals = sorted(g[p].dropna().unique(), key=lambda v: str(v))
        choice = col.multiselect(p, vals, default=vals, key=f"gs_{p}")
        mask &= g[p].isin(choice)
    f = g[mask]
    if f.empty:
        st.warning("No configuration matches these filters.")
        return
    l, r = st.columns([1.25, 1])
    with l:
        st.markdown(f"##### Ranking ({len(f)} configurations)")
        show = ["Rank"] + pcols[:6] + ["Accuracy (%)"] + ([std] if std else [])
        try:
            table(f[show].head(25), column_config={"Accuracy (%)": st.column_config.ProgressColumn("Accuracy (%)", min_value=float(g["Accuracy (%)"].min()), max_value=float(g["Accuracy (%)"].max()), format="%.2f")})
        except Exception:
            table(f[show].head(25))
    with r:
        color = pcols[0] if pcols else None
        sym = pcols[1] if len(pcols) > 1 else None
        if std:
            fs = f.copy()
            for c_ in (color, sym):  # discrete colours and symbols, whatever the parameter type
                if c_:
                    fs[c_] = fs[c_].astype(str)
            fig = px.scatter(fs, x="Accuracy (%)", y=std, color=color, symbol=sym, hover_data=pcols[:4], color_discrete_sequence=COLORWAY)
            fig.update_traces(marker=dict(size=11, line=dict(width=1, color="#FFFFFF")))
            fig.update_layout(title="Accuracy vs stability (bottom-right is best)", yaxis_title="Std across partitions")
        else:
            fig = px.histogram(f, x="Accuracy (%)", nbins=25)
            fig.update_layout(title="Accuracy distribution")
        plot(fig, "gs_scatter", 420)

    if pcols:
        st.markdown("##### Which hyper-parameter matters most?")
        rows = []
        for p in pcols:
            means = g.groupby(p)["Accuracy (%)"].mean()
            if len(means) > 1:
                rows.append((p, means.max() - means.min(), means.idxmax()))
        if rows:
            imp = pd.DataFrame(rows, columns=["Hyper-parameter", "Accuracy spread", "Best value"]).sort_values("Accuracy spread")
            c1, c2 = st.columns([1, 1.3])
            with c1:
                fig = go.Figure(go.Bar(x=imp["Accuracy spread"], y=imp["Hyper-parameter"], orientation="h", marker=dict(color=imp["Accuracy spread"], colorscale=[[0, "#DDD6FE"], [1, CYAN]]),
                                       text=imp["Best value"].astype(str), textposition="auto", hovertemplate="%{y}: spread %{x:.2f} pts<extra></extra>"))
                fig.update_layout(title="Spread of mean accuracy across values (label = best value)", xaxis_title="Accuracy points")
                plot(fig, "gs_imp", 330)
            with c2:
                pick = st.selectbox("Inspect one hyper-parameter", [r[0] for r in rows], key="gs_inspect")
                fig = px.box(g, x=pick, y="Accuracy (%)", color=pick, points="all")
                fig.update_layout(title=f"Accuracy by {pick}", showlegend=False)
                plot(fig, "gs_box", 330)
        if len(pcols) >= 3:
            dims = pcols[:4]
            fig = px.parallel_categories(f.head(40), dimensions=dims, color="Accuracy (%)", color_continuous_scale=[[0, "#DDD6FE"], [1, CYAN]])
            fig.update_layout(title="Paths followed by the 40 best configurations")
            plot(fig, "gs_par", 380)
    with st.expander("Full table"):
        table(g)


# --------------------------------------------------------------------------- #
# Page 5 - Model Evaluation
# --------------------------------------------------------------------------- #
def page_eval():
    page_header("Model Evaluation", "Both tuned networks are compared on the same held-out test set, then checked with 10-fold cross-validation.")
    metric_cols = ["Test accuracy", "Precision", "Sensitivity", "Specificity", "F1-score", "ROC-AUC"]
    if comparison is None or "Method" not in comparison.columns:
        missing("comparison_taguchi_vs_grid_search.csv", "Run the final comparison cell of the notebook.")
    else:
        wanted = [c for c in metric_cols if c in comparison.columns]
        winners = {c: comparison.loc[comparison[c].idxmax(), "Method"] for c in wanted}
        n_wins = pd.Series(winners).value_counts()
        callout("Head-to-head", f"{n_wins.index[0]} leads on {int(n_wins.iloc[0])} of {len(wanted)} metrics",
                "Differences below one or two points are usually within the noise of a test set of this size.")
        cols = st.columns(len(wanted))
        for col, c in zip(cols, wanted):
            vals = comparison.set_index("Method")[c]
            col.markdown(kpi(c, f"{100 * vals.max():.1f}" if c != "ROC-AUC" else f"{vals.max():.3f}", "%" if c != "ROC-AUC" else "", f"best: {winners[c]}", AMBER if c == "Test accuracy" else VIOLET), unsafe_allow_html=True)
        st.write("")
        l, r = st.columns([1.4, 1])
        with l:
            long = comparison.melt(id_vars="Method", value_vars=wanted, var_name="Metric", value_name="Score")
            fig = px.bar(long, x="Metric", y="Score", color="Method", barmode="group", text_auto=".3f", color_discrete_sequence=[VIOLET, CYAN, PINK, AMBER])
            fig.update_traces(textfont_size=11, textposition="outside", cliponaxis=False)
            fig.update_layout(title="Performance on the common held-out test set", yaxis_range=[max(0, long["Score"].min() - .1), 1.04])
            plot(fig, "ev_bar", 420)
        with r:
            fig = go.Figure()
            for i, (_, row) in enumerate(comparison.iterrows()):
                v = [float(row[c]) for c in wanted]
                fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=[w.replace("Test accuracy", "Accuracy") for w in wanted] + ["Accuracy" if wanted[0] == "Test accuracy" else wanted[0]], name=str(row["Method"]), fill="toself", opacity=.55, line=dict(color=COLORWAY[i % 4])))
            fig.update_layout(title="Radar view", polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[max(0, comparison[wanted].min().min() - .06), 1], gridcolor="rgba(71,85,140,.18)"), angularaxis=dict(gridcolor="rgba(71,85,140,.18)")))
            plot(fig, "ev_radar", 420, margin=dict(l=95, r=95, t=60, b=30))
        with st.expander("Comparison table"):
            table(comparison)

    st.markdown("### Errors and ranking quality")
    cm, roc = read_csv("confusion_matrices.csv"), read_csv("roc_curves.csv")
    if cm is not None and {"Method", "TN", "FP", "FN", "TP"} <= set(cm.columns):
        cols = st.columns(len(cm))
        for col, (i, row) in zip(cols, cm.iterrows()):
            z = [[row.TN, row.FP], [row.FN, row.TP]]
            fig = go.Figure(go.Heatmap(z=z, x=["Pred. benign", "Pred. malignant"], y=["Actual benign", "Actual malignant"], text=z, texttemplate="%{text}",
                                       colorscale=[[0, "#F8FAFC"], [1, VIOLET]], showscale=False, textfont=dict(size=20)))
            fig.update_layout(title=f"Confusion matrix · {row.Method}", yaxis_autorange="reversed")
            with col:
                plot(fig, f"ev_cm_{i}", 320)
                st.caption(f"Missed malignant tumours: **{int(row.FN)}** · false alarms: **{int(row.FP)}**")
    else:
        with st.expander("Confusion matrices: export needed"):
            st.write("Add `confusion_matrices.csv` (columns `Method, TN, FP, FN, TP`) with the snippet in `notebook_export_snippet.py`.")
    if roc is not None and {"Method", "FPR", "TPR"} <= set(roc.columns):
        fig = go.Figure()
        for i, (m, g) in enumerate(roc.groupby("Method")):
            fig.add_trace(go.Scatter(x=g["FPR"], y=g["TPR"], mode="lines", name=str(m), line=dict(width=3, color=COLORWAY[i % 4])))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=MUTED), name="chance", showlegend=False))
        fig.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
        plot(fig, "ev_roc", 400)
    else:
        with st.expander("ROC curves: export needed"):
            st.write("Add `roc_curves.csv` (columns `Method, FPR, TPR`) with the snippet in `notebook_export_snippet.py`.")

    st.markdown("### Robustness: 10-fold cross-validation")
    if cv is None:
        missing("10_fold_cross_validation_results.csv", "Export the cross-validation table.")
        return
    acc_col, fold_col = find_col(cv, "Test Accuracy (%)", "Test Accuracy"), find_col(cv, "Fold")
    tr_col = find_col(cv, "Training Accuracy (%)", "Train Accuracy (%)", "Training Accuracy")
    folds = cv[cv[fold_col].astype(str).str.contains("K-")] if fold_col else pd.DataFrame()
    if folds.empty or not acc_col:
        table(cv)
        return
    v = to_pct(folds[acc_col])
    fig = go.Figure()
    fig.add_hrect(y0=v.mean() - v.std(), y1=v.mean() + v.std(), fillcolor="rgba(139,92,246,.14)", line_width=0)
    fig.add_trace(go.Bar(x=folds[fold_col], y=v, marker=dict(color=v, colorscale=[[0, PINK], [.5, VIOLET], [1, CYAN]]), name="Test accuracy", text=v.round(1), textposition="outside"))
    if tr_col:
        fig.add_trace(go.Scatter(x=folds[fold_col], y=to_pct(folds[tr_col]), mode="lines+markers", name="Training accuracy", line=dict(color=AMBER, width=2)))
    fig.add_hline(y=v.mean(), line_dash="dash", line_color=AMBER, annotation_text=f"mean {v.mean():.2f}%")
    fig.update_layout(title="Accuracy by fold (band = ±1 standard deviation)", yaxis_range=[max(0, v.min() - 6), 101.5], yaxis_title="Accuracy (%)")
    plot(fig, "ev_cv", 400)
    st.caption(f"Mean test accuracy {v.mean():.2f}% · standard deviation {v.std():.2f} · lowest fold {v.min():.1f}%.")


# --------------------------------------------------------------------------- #
# Page 6 - Explainable AI
# --------------------------------------------------------------------------- #
def page_xai():
    page_header("Explainable AI", "SHAP estimates how much each measurement pushes the predicted probability of malignancy up or down.")
    if shap_df is None or not {"feature", "mean_abs_shap"} <= set(shap_df.columns):
        missing("shap_global_importance.csv", "Run the SHAP export cell of the notebook.")
        st.caption("For an individual explanation, use the Prediction Studio after exporting the models.")
        return
    s = shap_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    top = s.iloc[0]
    callout("Most influential measurement", str(top["feature"]), f"Mean |SHAP| = {top['mean_abs_shap']:.4f}. The top 5 features carry {100 * s.head(5)['mean_abs_shap'].sum() / s['mean_abs_shap'].sum():.0f}% of the total importance.")
    n = st.slider("Number of features to display", 5, min(30, len(s)), 15, key="xai_n")
    l, r = st.columns([1.4, 1])
    with l:
        d = s.head(n).iloc[::-1]
        fig = go.Figure(go.Bar(x=d["mean_abs_shap"], y=d["feature"], orientation="h", marker=dict(color=d["mean_abs_shap"], colorscale=[[0, "#DDD6FE"], [.5, VIOLET], [1, CYAN]])))
        fig.update_layout(title="Global importance (mean |SHAP|)", xaxis_title="Average contribution to the model output")
        plot(fig, "xai_bar", 120 + 24 * n + 120)
    with r:
        def grp(f):
            return "Worst" if str(f).startswith("worst") else ("Error (SE)" if str(f).endswith("error") else "Mean")
        share = s.assign(Group=s["feature"].map(grp)).groupby("Group")["mean_abs_shap"].sum()
        fig = go.Figure(go.Pie(labels=share.index, values=share.values, hole=.6, marker=dict(colors=[VIOLET, CYAN, PINK], line=dict(color="#FFFFFF", width=3))))
        fig.update_layout(title="Importance by measurement type")
        plot(fig, "xai_pie", 320)
        dom = share.idxmax()
        insight("🔎", f"<b>{dom}</b> measurements carry {100 * share.max() / share.sum():.0f}% of the model's attention.")
    es = effect_sizes()
    j = s.set_index("feature").join(es.abs().rename("abs_d"), how="inner")
    if len(j) >= 5:
        fig = px.scatter(j.reset_index(), x="abs_d", y="mean_abs_shap", hover_name="feature", color="mean_abs_shap", color_continuous_scale=[[0, VIOLET], [1, CYAN]])
        fig.update_layout(title="Does the model rely on the features that separate the classes best?", xaxis_title="Class separation in the data (|Cohen's d|)", yaxis_title="Mean |SHAP|", coloraxis_showscale=False)
        fig.update_traces(marker=dict(size=11, line=dict(width=1, color="#FFFFFF")))
        plot(fig, "xai_scatter", 400)
        st.caption("Points on the diagonal: the model uses what the data shows. Points far above it: the model combines the feature with others.")
    st.caption("SHAP explains the model, it does not prove causes. For one patient profile, open the Prediction Studio.")


# --------------------------------------------------------------------------- #
# Page 7 - Prediction Studio
# --------------------------------------------------------------------------- #
def _init_inputs():
    stats = get_feature_stats()
    for i, f in enumerate(FEATURES):
        if f"in_{i}" not in st.session_state:
            st.session_state[f"in_{i}"] = float(stats.loc[f, "mean"])


def _apply_preset(kind):
    df = load_dataset()
    stats = get_feature_stats()
    if kind == "Dataset mean":
        vals = stats["mean"]
    else:
        vals = df[df.diagnosis == kind][FEATURES].median()
    for i, f in enumerate(FEATURES):
        lo, hi = float(stats.loc[f, "min"]), float(stats.loc[f, "max"])
        st.session_state[f"in_{i}"] = float(np.clip(vals[f], lo, hi))


def page_studio():
    page_header("Prediction Studio", "Adjust the measurements and watch the models react in real time. Start from a typical profile, then change what you want.")
    st.markdown('<div class="warn">⚠️ Research demonstration only: not for medical diagnosis or clinical decisions.</div>', unsafe_allow_html=True)
    st.write("")
    tag, grd = load_taguchi(), load_grid()
    bundles = {k: v for k, v in [("Taguchi ANN (PyTorch)", ("taguchi", tag)), ("Grid Search ANN (Keras)", ("grid", grd))] if v[1] is not None}
    if not bundles:
        st.error("No model artifact found. Run all notebook cells, including the export cell, then copy the `artifacts/` folder beside `app.py`.")
        return
    _init_inputs()
    stats, df = get_feature_stats(), load_dataset()

    st.markdown("##### 1 · Start from a profile")
    c = st.columns(4)
    c[0].button("🟢 Typical benign", on_click=_apply_preset, args=("Benign",))
    c[1].button("🔴 Typical malignant", on_click=_apply_preset, args=("Malignant",))
    c[2].button("⚪ Dataset mean", on_click=_apply_preset, args=("Dataset mean",))
    mode = c[3].radio("Input mode", ["Guided", "Full (30)"], horizontal=True, label_visibility="collapsed", key="studio_mode")

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("##### 2 · Adjust the measurements")
        if mode == "Guided":
            if shap_df is not None and {"feature", "mean_abs_shap"} <= set(shap_df.columns):
                order = shap_df.sort_values("mean_abs_shap", ascending=False)["feature"].tolist()
                why = "most influential for the model (SHAP)"
            else:
                order = effect_sizes().abs().sort_values(ascending=False).index.tolist()
                why = "best at separating the classes in the data"
            n = st.slider("Number of features to adjust", 3, 12, 6, key="studio_n")
            shown = [f for f in order if f in FEATURES][:n]
            st.caption(f"The {n} features below are the {why}. The other {30 - n} keep the profile values.")
            for f in shown:
                _slider(f, stats)
        else:
            tabs = st.tabs(list(GROUPS))
            for tab, (g, feats) in zip(tabs, GROUPS.items()):
                with tab:
                    cc = st.columns(2)
                    for j, f in enumerate(feats):
                        with cc[j % 2]:
                            _slider(f, stats)

    x = pd.DataFrame([[st.session_state[f"in_{i}"] for i in range(30)]], columns=FEATURES)
    results = {}
    for name, (kind, bundle) in bundles.items():
        try:
            results[name] = predict_malignant(kind, bundle, x)
        except Exception as exc:
            st.error(f"{name}: prediction failed ({exc})")
    with right:
        st.markdown("##### 3 · Model response")
        if results:
            first = next(iter(results.values()))
            pm = first[1]
            fig = go.Figure(go.Indicator(mode="gauge+number", value=100 * pm, number=dict(suffix="%", font=dict(size=44, color=TEXT)),
                                         title=dict(text="Estimated probability of malignancy", font=dict(size=14, color=MUTED)),
                                         gauge=dict(axis=dict(range=[0, 100], tickcolor=MUTED), bar=dict(color=PINK if pm >= .5 else TEAL, thickness=.28), bgcolor="rgba(0,0,0,0)",
                                                    borderwidth=0, steps=[dict(range=[0, 50], color="rgba(13,148,136,.16)"), dict(range=[50, 100], color="rgba(219,39,119,.16)")],
                                                    threshold=dict(line=dict(color=AMBER, width=3), value=50))))
            plot(fig, "st_gauge", 290)
            label = "Malignant" if pm >= .5 else "Benign"
            st.markdown(f'<div class="verdict {"m" if pm >= .5 else "b"}"><div class="v">Model output: {label}</div>'
                        f'<div class="sm" style="color:#3F4766">A model score, not a clinical risk estimate.</div></div>', unsafe_allow_html=True)
            if len(results) > 1:
                labels = [(n, "Malignant" if r[1] >= .5 else "Benign") for n, r in results.items()]
                agree = len({l for _, l in labels}) == 1
                insight("🤝" if agree else "⚡", "Both models <b>agree</b>." if agree else "The two models <b>disagree</b> on this profile: treat the result with extra caution.")
                fig = go.Figure(go.Bar(x=[100 * r[1] for r in results.values()], y=list(results), orientation="h", marker=dict(color=[PINK if r[1] >= .5 else TEAL for r in results.values()]),
                                       text=[f"{100 * r[1]:.1f}%" for r in results.values()], textposition="auto"))
                fig.update_layout(title="P(malignant) by model", xaxis_range=[0, 100])
                plot(fig, "st_models", 200)
    st.markdown("##### 4 · How does this profile compare?")
    base = df[FEATURES]
    show = GROUPS["Mean"]
    lo, hi = base[show].min(), base[show].max()
    norm = lambda s: ((s[show] - lo) / (hi - lo)).clip(0, 1)
    fig = go.Figure()
    for lab, series, color in [("Typical benign", df[df.diagnosis == "Benign"][show].median(), TEAL), ("Typical malignant", df[df.diagnosis == "Malignant"][show].median(), PINK), ("Your profile", x.iloc[0], AMBER)]:
        v = norm(series).tolist()
        fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=[s.replace("mean ", "") for s in show] + [show[0].replace("mean ", "")], name=lab, line=dict(color=color, width=3 if lab == "Your profile" else 2),
                                      fill="toself" if lab == "Your profile" else None, opacity=.9))
    fig.update_layout(title="Mean measurements, scaled between the dataset minimum and maximum", polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 1], gridcolor="rgba(71,85,140,.18)", showticklabels=False), angularaxis=dict(gridcolor="rgba(71,85,140,.18)")))
    plot(fig, "st_radar", 430, margin=dict(l=95, r=95, t=60, b=30))

    st.markdown("##### 5 · Why this prediction? (local SHAP)")
    name = st.selectbox("Model to explain", list(bundles), key="studio_shap_model")
    if st.button("Explain this prediction with SHAP", key="studio_shap_btn"):
        explain_local(name, bundles[name], x)


def _slider(feature, stats):
    i = FEATURES.index(feature)
    lo, hi = float(stats.loc[feature, "min"]), float(stats.loc[feature, "max"])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = 0.0, max(1.0, hi if np.isfinite(hi) else 1.0)
    st.session_state[f"in_{i}"] = float(np.clip(st.session_state[f"in_{i}"], lo, hi))
    st.slider(feature, min_value=lo, max_value=hi, step=(hi - lo) / 400, key=f"in_{i}", format="%.4g")


def explain_local(name, bundle_pair, x):
    kind, bundle = bundle_pair
    try:
        import shap
        bg_path = ART / "shap_background.csv"
        if not bg_path.exists():
            st.error("SHAP background sample is missing. Re-run the notebook export cell.")
            return
        background = pd.read_csv(bg_path)[FEATURES].astype(float)

        def predict_positive(arr):
            arr = pd.DataFrame(np.asarray(arr, dtype=np.float32), columns=FEATURES)
            scaled = bundle[1].transform(arr).astype(np.float32)
            if kind == "taguchi":
                import torch
                with torch.no_grad():
                    return torch.softmax(bundle[0](torch.tensor(scaled)), dim=1).numpy()[:, 1]
            out = np.asarray(bundle[0].predict(scaled, verbose=0))
            return out[:, 1] if out.shape[1] > 1 else out[:, 0]

        with st.spinner("Computing SHAP values..."):
            explanation = shap.Explainer(predict_positive, background, algorithm="permutation")(x, max_evals=61)
        values = np.asarray(explanation.values).reshape(-1)
        local = pd.DataFrame({"Feature": FEATURES, "SHAP value": values})
        local = local.reindex(local["SHAP value"].abs().sort_values(ascending=False).index).head(12).sort_values("SHAP value")
        fig = go.Figure(go.Bar(x=local["SHAP value"], y=local["Feature"], orientation="h", marker=dict(color=[PINK if v > 0 else TEAL for v in local["SHAP value"]])))
        fig.update_layout(title="Local SHAP explanation (pink pushes toward malignant, teal toward benign)", xaxis_title="SHAP value")
        plot(fig, "st_shap", 440)
        st.caption("This is an approximate explanation of the model, not of the disease.")
    except Exception as exc:
        st.error(f"SHAP explanation could not be generated: {exc}")


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
{PAGES[0]: page_overview, PAGES[1]: page_dataset, PAGES[2]: page_taguchi, PAGES[3]: page_grid,
 PAGES[4]: page_eval, PAGES[5]: page_xai, PAGES[6]: page_studio}[page]()