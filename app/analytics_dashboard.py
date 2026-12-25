from __future__ import annotations

from pathlib import Path
from typing import Optional
import base64
import io
import json
import math

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components
from PIL import Image

# ============================================================
# Fine-Grained Animal Classification — Research Studio
# A read-only, interactive dashboard over the local results/.
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="Research Studio | Fine-Grained Animal Classification",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Design system ----------
BG = "#0B1020"
PANEL = "#111A2E"
PANEL_2 = "#16223A"
BORDER = "rgba(148,163,184,.16)"
TEXT = "#E8EEF9"
MUTED = "#91A0B8"
ACCENT = "#D2FF00"
CYAN = "#D2FF00"
ORANGE = "#FF6B35"
PINK = "#F18AB5"
GREEN = "#7BD6A5"


PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Manrope, sans-serif", color=TEXT),
    margin=dict(l=20, r=20, t=55, b=25),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="#17243C", font_color=TEXT),
)

# ---------- Data utilities ----------
@st.cache_data(show_spinner=False)
def inventory(root_str: str, refresh_key: int):
    root = Path(root_str)
    if not root.exists():
        return [], [], []
    csvs = sorted(root.rglob("*.csv"))
    imgs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    txts = sorted(root.rglob("*.txt"))
    return csvs, imgs, txts

@st.cache_data(show_spinner=False)
def read_csv_cached(path_str: str, mtime: float):
    try:
        return pd.read_csv(path_str)
    except Exception:
        try:
            return pd.read_csv(path_str, index_col=0)
        except Exception:
            return None

def load_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        return read_csv_cached(str(path), path.stat().st_mtime)
    except Exception:
        return None

def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)

def find_file(files, names=(), contains=()):
    for p in files:
        if p.name.lower() in {n.lower() for n in names}:
            return p
    for p in files:
        s = str(p).lower()
        if any(token.lower() in s for token in contains):
            return p
    return None

def col_match(df, names):
    cols = list(df.columns)
    lower = {str(c).lower(): c for c in cols}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    for n in names:
        for c in cols:
            if n.lower() in str(c).lower():
                return c
    return None

def numeric(df):
    return list(df.select_dtypes(include="number").columns)

def plotly_style(fig, height=420):
    fig.update_traces(marker_line_width=0)
    fig.update_layout(bargap=0.35, title_font_size=15)
    fig.update_layout(**PLOT_LAYOUT, height=height)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    return fig

def metric_card(label, value, sub=""):
    st.markdown(
        f'<div class="metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )

def section(title, subtitle=None):
    st.markdown(f'<div class="section-kicker">RESEARCH MODULE</div>', unsafe_allow_html=True)
    st.subheader(title)
    if subtitle:
        st.markdown(f'<div class="muted">{subtitle}</div>', unsafe_allow_html=True)

def show_table(df, height=400):
    st.dataframe(df, width="stretch", height=height, hide_index=True)

def gallery(paths, cols=3, limit=36):
    paths = paths[:limit]
    if not paths:
        st.info("No matching visual artifacts found yet.")
        return
    for start in range(0, len(paths), cols):
        grid = st.columns(cols)
        for col, path in zip(grid, paths[start:start+cols]):
            with col:
                try:
                    st.image(Image.open(path), width="stretch")
                    st.caption(rel(path))
                except Exception:
                    st.caption(f"Could not render: {rel(path)}")

# ---------- Race-poster look and interactions ----------
LIME, INK, OLIVE, CREAM = "#D2FF00", "#111112", "#2D3126", "#F4F3F1"
FONTS = "https://fonts.googleapis.com/css2?family=Big+Shoulders+Display:wght@600;900&family=Manrope:wght@400;700&display=swap"

FX_CSS = f"""<style>
@import url('{FONTS}');
html,body,.stApp,p,li,label {{font-family:'Manrope',sans-serif;}}
.stApp {{background:{INK}; color:{CREAM};}}
[data-testid="stHeader"] {{background:transparent;}}
footer,.eyebrow,.section-kicker {{display:none;}}
.block-container {{max-width:1180px; padding:3.5rem 2rem 4rem;}}
h1,h2,h3 {{font-family:'Big Shoulders Display',sans-serif!important; letter-spacing:.005em!important;}}
.stApp h1 {{font-size:clamp(2.2rem,4vw,3.4rem)!important; line-height:1; margin-top:2rem;}}
p,li {{color:#C9C9C4;}}
.muted,.metric-label,.metric-sub {{color:#8D8F86; font-size:.82rem;}}
[data-testid="stSidebar"] {{background:#17171A; border-right:1px solid #26262A;}}
[data-testid="stSidebar"] [role="radiogroup"] label {{width:100%; padding:.5rem .75rem; border-radius:8px; transition:background .15s;}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{display:none;}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{background:#222226;}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:{LIME};}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {{color:{INK}!important; font-weight:700;}}
.metric {{border-top:1px solid #34343A; padding:1rem 0; min-height:110px; transition:border-color .2s;}}
.metric:hover {{border-color:{LIME};}}
.metric-value {{font:900 3rem/1.1 'Big Shoulders Display',sans-serif;}}
.insight {{border-bottom:1px solid #26262A; padding:.9rem 0;}}
.mono {{color:{LIME};}}
.stButton button,.stDownloadButton button {{border-radius:999px; border:1px solid #34343A; background:transparent;}}
.stButton button:hover,.stDownloadButton button:hover {{border-color:{LIME}; color:{LIME};}}
[data-testid="stDataFrame"] {{border:1px solid #26262A; border-radius:10px; overflow:hidden;}}
hr {{border-color:#26262A; margin:2.5rem 0;}}
</style>"""


def _html(code, height):
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(code, height=height)
    else:
        components.html(code, height=height)


def _data_uri(img):
    img = img.convert("RGB")
    img.thumbnail((1400, 1400))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


HERO = """<link href="__FONTS__" rel="stylesheet">
<style>
body{margin:0;background:#111112;color:#F4F3F1;font-family:Manrope,sans-serif;overflow:hidden}
canvas{display:block;width:100%;height:400px;border-radius:14px;background:#1B1B1E;cursor:crosshair;touch-action:pan-y}
.t{position:absolute;left:32px;bottom:72px;pointer-events:none;font:900 clamp(40px,6vw,76px)/.9 'Big Shoulders Display',Impact,sans-serif;text-shadow:0 2px 24px rgba(0,0,0,.6)}
.strip{color:#8D8F86;border-bottom:1px solid #26262A;overflow:hidden;white-space:nowrap;font:400 13px Manrope,sans-serif;padding:14px 0}
.strip span{display:inline-block;padding-left:100%;animation:run 45s linear infinite}
.strip:hover span{animation-play-state:paused}
@keyframes run{to{transform:translateX(-100%)}}
@media(prefers-reduced-motion:reduce){.strip span{animation:none;padding:0 16px}}
</style>
<canvas id="c" aria-label="Move over the image to reveal colour"></canvas>
<div class="t">Can it see<br>without colour?</div>
<div class="strip"><span>__TICK__</span></div>
<script>
const c=document.getElementById('c'),x=c.getContext('2d'),src=__IMG__;
const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
let img=new Image(),grey=document.createElement('canvas'),m=null,px=0,py=0,r=110;
function size(){c.width=c.clientWidth;c.height=400}
function cover(g){const s=Math.max(c.width/img.width,c.height/img.height),w=img.width*s,h=img.height*s;
 g.drawImage(img,(c.width-w)/2,(c.height-h)/2,w,h)}
function frame(t){
 if(c.width!==c.clientWidth&&c.clientWidth)size();
 const idle=still?0:t/1600;
 const tx=m?m.x:c.width*(.65+.2*Math.sin(idle)),ty=m?m.y:200+80*Math.sin(idle*1.7);
 px+=(tx-px)*.15;py+=(ty-py)*.15;
 if(img.width&&c.width){
  grey.width=c.width;grey.height=c.height;const g=grey.getContext('2d');
  g.filter='grayscale(1) brightness(.55)';cover(g);x.drawImage(grey,0,0);
  x.save();x.beginPath();
  for(let a=0;a<=6.3;a+=.1){const k=r+(still?0:5*Math.sin(a*3+t/600)+3*Math.sin(a*5-t/800));
   x.lineTo(px+k*Math.cos(a),py+k*Math.sin(a))}
  x.clip();cover(x);x.restore();
 }
 requestAnimationFrame(frame)}
c.onpointermove=e=>{const b=c.getBoundingClientRect();m={x:e.clientX-b.left,y:e.clientY-b.top}};
c.onpointerleave=()=>m=null;
c.onwheel=e=>{e.preventDefault();r=Math.max(50,Math.min(260,r-e.deltaY*.2))};
img.src=src;size();requestAnimationFrame(frame);
</script>"""


def _scores(report):
    """Return (frame indexed by breed, f1 column) without the average rows."""
    if report is None or report.empty:
        return None, None
    df = report.set_index(report.columns[0])
    df = df[~df.index.astype(str).str.lower().isin(["accuracy", "macro avg", "weighted avg"])]
    f1 = next((c for c in df.columns if "f1" in str(c).lower()), None)
    return df, f1


def apply_fx(root: Path, report, plot_layout: dict):
    """Call once, in place of the old hero block."""
    st.markdown(FX_CSS, unsafe_allow_html=True)
    plot_layout["font"] = dict(family="Manrope, sans-serif", color=CREAM)
    plot_layout["colorway"] = [LIME, CREAM, "#FF6B35", "#7F8177"]
    plot_layout["hoverlabel"] = dict(bgcolor=LIME, font_color=INK)

    upload = st.sidebar.file_uploader("Hero photo (a pet from your dataset)", type=["jpg", "jpeg", "png"])
    found = next(iter(sorted((root / "data").rglob("*.jpg"))), None) if (root / "data").exists() else None
    pick = upload or found
    img = _data_uri(Image.open(pick)) if pick else ""

    df, f1 = _scores(report)
    tick = "Upload a pet photo in the sidebar, then move your cursor over it"
    if f1:
        worst = df[f1].astype(float).nsmallest(6)
        tick = "Toughest breeds: " + " / ".join(f"{str(n).replace('_', ' ')} {v:.2f}" for n, v in worst.items())
    tick = tick.replace("<", "&lt;")
    _html(HERO.replace("__FONTS__", FONTS).replace("__IMG__", json.dumps(img)).replace("__TICK__", tick), 448)


def duel(report, plot_layout: dict):
    """Pick two breeds and compare them."""
    df, f1 = _scores(report)
    if f1 is None or len(df) < 2:
        return
    st.subheader("Breed head-to-head")
    names = list(df.index)
    a_col, b_col = st.columns(2)
    a = a_col.selectbox("Breed one", names, index=0)
    b = b_col.selectbox("Breed two", names, index=1)
    cols = [c for c in df.columns if any(k in str(c).lower() for k in ("precision", "recall", "f1"))]
    fig = go.Figure()
    for name, color, sign, col in ((a, LIME, -1, a_col), (b, CREAM, 1, b_col)):
        vals = df.loc[name, cols].astype(float)
        col.metric(f"{name} F1", f"{float(df.loc[name, f1]):.3f}")
        fig.add_bar(y=cols, x=sign * vals, name=str(name), orientation="h", marker_color=color,
                    text=[f"{v:.2f}" for v in vals], hoverinfo="name+text")
    fig.update_layout(**plot_layout)
    fig.update_layout(barmode="relative", height=300)
    fig.update_xaxes(range=[-1.05, 1.05], showticklabels=False)
    st.plotly_chart(fig)

# ---------- Load local artifacts ----------
if not RESULTS.exists():
    st.error(f"Could not find the results directory: {RESULTS}")
    st.stop()

if "refresh_key" not in st.session_state:
    st.session_state.refresh_key = 0

csv_files, image_files, text_files = inventory(str(RESULTS), st.session_state.refresh_key)

# ---------- Navigation ----------
with st.sidebar:
    st.markdown('<div class="eyebrow">MODEL RESEARCH / 01</div>', unsafe_allow_html=True)
    st.markdown("## ◈ Research Studio")
    st.caption("Fine-Grained Animal Image Classification")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Model performance", "Class-level analysis", "Explainability",
         "Colour laboratory", "Spatial colour laboratory", "Artifact explorer"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**LOCAL ARTIFACTS**")
    st.metric("CSV datasets", len(csv_files))
    st.metric("Visual outputs", len(image_files))
    st.metric("Text summaries", len(text_files))
    if st.button("↻ Refresh artifacts", width="stretch"):
        st.session_state.refresh_key += 1
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.caption("Read-only mode · Files are loaded from `results/`")

# Shared artifact selectors
report_path = find_file(csv_files, names=("classification_report.csv",), contains=("classification_report", "class_report"))
spatial_corr_path = find_file(csv_files, names=("spatial_color_correlations.csv",))
spatial_data_path = find_file(csv_files, names=("spatial_feature_dataset.csv",))
color_per_image_path = find_file(csv_files, names=("per_image_results.csv",), contains=("color_ablation/per_image",))
history_paths = [p for p in csv_files if "history" in p.name.lower() or "train" in p.name.lower()]

# ---------- Header ----------
apply_fx(ROOT, load_csv(report_path) if report_path else None, PLOT_LAYOUT)

# ---------- OVERVIEW ----------
if page == "Overview":
    st.markdown('<div class="eyebrow">01 / PROJECT SNAPSHOT</div>', unsafe_allow_html=True)
    st.title("From baseline learning to model behaviour")
    st.markdown("A guided view of the dataset, strongest model, and the research questions explored.")

    # Prefer actual report-derived class count; use known project dataset size as context.
    class_count = 37
    if report_path:
        tmp = load_csv(report_path)
        if tmp is not None and not tmp.empty:
            class_count = min(37, len(tmp))
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("BREED CATEGORIES", str(class_count), "Oxford-IIIT Pet")
    with c2: metric_card("TRAINING IMAGES", "2,944", "Training split")
    with c3: metric_card("VALIDATION IMAGES", "736", "Held-out validation split")
    with c4: metric_card("BEST VALIDATION ACCURACY", "90.90%", "Fine-tuned ResNet18")

    st.markdown("")
    left, right = st.columns([1.15, .85], gap="large")
    with left:
        section("Research pipeline", "The experiments are organized around model quality and interpretation.")
        stages = [
            ("01", "Baseline CNN", "Train a compact CNN from scratch."),
            ("02", "Transfer learning", "Fine-tune ImageNet-pretrained ResNet18."),
            ("03", "Evaluation", "Measure class-wise performance and confusion patterns."),
            ("04", "Explainability", "Inspect Grad-CAM and occlusion responses."),
            ("05", "Colour ablations", "Compare RGB, reduced saturation and grayscale."),
            ("06", "Spatial statistics", "Relate foreground colour distributions to margin changes."),
        ]
        for n, title, desc in stages:
            st.markdown(f'<div class="insight"><span class="mono">{n}</span> &nbsp; <strong>{title}</strong><br><span class="muted">{desc}</span></div>', unsafe_allow_html=True)
    with right:
        section("Research questions", "The dashboard is designed to make these questions inspectable.")
        st.markdown(
            """
            <div class="insight"><strong>How well does transfer learning perform?</strong><br><span class="muted">Compare training behaviour and per-class evaluation.</span></div>
            <div class="insight"><strong>Where does the classifier fail?</strong><br><span class="muted">Inspect confusing breed pairs and visual explanations.</span></div>
            <div class="insight"><strong>Does colour affect predictions?</strong><br><span class="muted">Measure prediction changes under controlled input transformations.</span></div>
            <div class="insight"><strong>Which colour statistics relate to sensitivity?</strong><br><span class="muted">Explore within-breed associations and uncertainty.</span></div>
            """, unsafe_allow_html=True
        )
    st.divider()
    section("Latest artifact inventory", "Automatically discovered files under the local results directory.")
    inv = pd.DataFrame(
        [{"Artifact": rel(p), "Type": "CSV"} for p in csv_files] +
        [{"Artifact": rel(p), "Type": "Image"} for p in image_files] +
        [{"Artifact": rel(p), "Type": "Text"} for p in text_files]
    )
    if not inv.empty:
        show_table(inv.head(20), 300)
    else:
        st.info("No artifacts have been generated yet.")

# ---------- MODEL PERFORMANCE ----------
elif page == "Model performance":
    st.markdown('<div class="eyebrow">02 / MODEL PERFORMANCE</div>', unsafe_allow_html=True)
    st.title("Training behaviour & model evaluation")
    st.markdown("Explore saved training histories and checkpoint metadata.")

    if history_paths:
        selected_history = st.selectbox("Training history", history_paths, format_func=rel)
        hist = load_csv(selected_history)
        if hist is not None and not hist.empty:
            st.caption(f"Source: `{rel(selected_history)}`")
            st.dataframe(hist, width="stretch", height=220)
            epoch_col = col_match(hist, ["epoch"])
            metric_cols = [c for c in numeric(hist) if c != epoch_col and any(k in str(c).lower() for k in ["loss", "acc", "accuracy", "f1"])]
            if epoch_col and metric_cols:
                selected_metrics = st.multiselect("Metrics to display", metric_cols, default=metric_cols[:min(4, len(metric_cols))])
                if selected_metrics:
                    fig = go.Figure()
                    for col in selected_metrics:
                        fig.add_trace(go.Scatter(x=hist[epoch_col], y=hist[col], mode="lines+markers", name=str(col)))
                    fig.update_layout(title="Training curves", xaxis_title="Epoch", yaxis_title="Metric")
                    st.plotly_chart(plotly_style(fig), width="stretch")
            else:
                st.info("Could not infer epoch and metric columns in this file.")
    else:
        st.info("No training-history CSV files found. Add or generate a history CSV to enable this view.")

    st.divider()
    section("Classification report", "Select a metric to inspect class-level model behaviour.")
    if report_path:
        report = load_csv(report_path)
        if report is not None and not report.empty:
            label_col = report.columns[0]
            num_cols = numeric(report)
            if num_cols:
                metric = st.selectbox("Evaluation metric", num_cols, index=num_cols.index(col_match(report, ["f1-score", "f1_score"])) if col_match(report, ["f1-score", "f1_score"]) in num_cols else 0)
                plot_df = report[[label_col, metric]].copy()
                plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
                plot_df = plot_df.dropna()
                plot_df[label_col] = plot_df[label_col].astype(str)
                plot_df = plot_df[~plot_df[label_col].str.lower().isin(["accuracy", "macro avg", "weighted avg"])]
                sort_order = st.radio("Sort classes", ["Lowest first", "Highest first", "Original order"], horizontal=True)
                if sort_order == "Lowest first": plot_df = plot_df.sort_values(metric)
                elif sort_order == "Highest first": plot_df = plot_df.sort_values(metric, ascending=False)
                fig = px.bar(plot_df, x=label_col, y=metric, color=metric, color_continuous_scale="Tealgrn",
                             hover_data={label_col: True, metric: ":.3f"}, title=f"Per-class {metric}")
                fig.update_layout(xaxis_title="Breed", yaxis_title=metric, coloraxis_showscale=False)
                st.plotly_chart(plotly_style(fig, 500), width="stretch")
                st.download_button("Download filtered metrics", plot_df.to_csv(index=False), "filtered_class_metrics.csv", "text/csv")
            show_table(report, 350)
    else:
        st.warning("Classification report not found. Expected a file containing `classification_report` in its name.")

    checkpoints = sorted(p for p in RESULTS.rglob("*") if p.is_file() and p.suffix.lower() in {".pth", ".pt"})
    if checkpoints:
        section("Saved model checkpoints")
        cp = pd.DataFrame([{"Checkpoint": rel(p), "Size (MB)": round(p.stat().st_size / 1048576, 2)} for p in checkpoints])
        show_table(cp, 250)

# ---------- CLASS LEVEL ----------
elif page == "Class-level analysis":
    st.markdown('<div class="eyebrow">03 / CLASS DIAGNOSTICS</div>', unsafe_allow_html=True)
    st.title("Which breeds are difficult to distinguish?")
    st.markdown("Filter the classification report, rank weak classes, and inspect available confusion artifacts.")
    duel(load_csv(report_path) if report_path else None, PLOT_LAYOUT)
    if report_path:
        report = load_csv(report_path)
        if report is not None and not report.empty:
            label_col = report.columns[0]
            nums = numeric(report)
            metric_col = col_match(report, ["f1-score", "f1_score"]) or (nums[0] if nums else None)
            if metric_col:
                data = report.copy()
                data[metric_col] = pd.to_numeric(data[metric_col], errors="coerce")
                data = data.dropna(subset=[metric_col])
                data = data[~data[label_col].astype(str).str.lower().isin(["accuracy", "macro avg", "weighted avg"])]
                classes = sorted(data[label_col].astype(str).unique())
                chosen = st.multiselect("Select breeds", classes, default=classes)
                data = data[data[label_col].astype(str).isin(chosen)]
                threshold = st.slider("Highlight classes below this score", 0.0, 1.0, 0.75, 0.01)
                data["Performance group"] = data[metric_col].apply(lambda x: "Needs attention" if x < threshold else "At / above threshold")
                a, b, c = st.columns(3)
                with a: metric_card("CLASSES IN VIEW", str(len(data)), "After breed filter")
                with b: metric_card("MEAN F1", f"{data[metric_col].mean():.3f}" if len(data) else "—", "Selected classes")
                with c: metric_card("BELOW THRESHOLD", str((data[metric_col] < threshold).sum()), f"Threshold: {threshold:.2f}")
                fig = px.bar(data.sort_values(metric_col), x=metric_col, y=label_col, orientation="h",
                             color="Performance group", color_discrete_map={"Needs attention": ORANGE, "At / above threshold": CYAN},
                             hover_data=[metric_col], title=f"Class ranking · {metric_col}")
                fig.update_layout(xaxis_title=metric_col, yaxis_title="", legend_title="")
                st.plotly_chart(plotly_style(fig, max(450, len(data)*24)), width="stretch")
                show_table(data.sort_values(metric_col), 360)
                st.download_button("Export current class selection", data.to_csv(index=False), "class_diagnostics.csv", "text/csv")
    else:
        st.info("No classification report found.")

    confusion_files = [p for p in csv_files if any(t in str(p).lower() for t in ["confusion_pairs", "breed_confusion", "misclassified"])]
    if confusion_files:
        st.divider()
        section("Confusion-pair explorer", "Inspect the saved most-confused class pairs.")
        selected = st.selectbox("Confusion artifact", confusion_files, format_func=rel)
        df = load_csv(selected)
        if df is not None:
            st.dataframe(df, width="stretch", height=400)
            search = st.text_input("Filter rows by breed or text")
            if search:
                mask = df.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
                show_table(df[mask], 300)

# ---------- EXPLAINABILITY ----------
elif page == "Explainability":
    st.markdown('<div class="eyebrow">04 / MODEL INTERPRETABILITY</div>', unsafe_allow_html=True)
    st.title("What visual evidence does the model use?")
    st.markdown("Browse Grad-CAM, occlusion sensitivity and error-analysis artifacts.")
    explain_images = [p for p in image_files if any(t in str(p).lower() for t in ["grad_cam", "gradcam", "occlusion", "heatmap", "error_gallery"])]
    explain_csvs = [p for p in csv_files if any(t in str(p).lower() for t in ["grad_cam", "gradcam", "occlusion", "confusion_pairs", "breed_confusion"])]
    if explain_images:
        query = st.text_input("Search visual artifacts", placeholder="e.g. Bengal, Egyptian_Mau, correct, error")
        shown = [p for p in explain_images if query.lower() in rel(p).lower()] if query else explain_images
        gallery(shown, cols=3, limit=60)
    else:
        st.info("No Grad-CAM or occlusion images found yet.")
    if explain_csvs:
        st.divider()
        selected = st.selectbox("Analysis table", explain_csvs, format_func=rel)
        df = load_csv(selected)
        if df is not None:
            show_table(df, 420)
            st.download_button("Download analysis table", df.to_csv(index=False), selected.name, "text/csv")

# ---------- COLOUR LAB ----------
elif page == "Colour laboratory":
    st.markdown('<div class="eyebrow">05 / CONTROLLED ABLATION</div>', unsafe_allow_html=True)
    st.title("Colour sensitivity laboratory")
    st.markdown("Compare prediction behaviour across RGB, reduced-saturation and grayscale inputs.")

    color_files = [
        p for p in csv_files
        if any(t in str(p).lower() for t in ["color_ablation", "colour", "color_sensitivity", "all_cat_color"])
    ]
    if color_files:
        # Prefer the breed-condition summary for this overview; raw per-image data remains selectable.
        preferred = next((i for i, p in enumerate(color_files) if "breed_condition_summary" in p.name.lower()), 0)
        selected = st.selectbox("Experiment output", color_files, index=preferred, format_func=rel)
        df = load_csv(selected)

        if df is not None and not df.empty:
            st.caption(f"Loaded `{rel(selected)}` · {len(df):,} rows · {len(df.columns)} columns")
            breed_col = col_match(df, ["true_class", "breed", "class", "breed_name"])
            condition_col = col_match(df, ["condition", "input_condition", "transformation", "mode"])
            numeric_cols = numeric(df)

            # Filter controls: each Streamlit column is its own context manager.
            filter_cols = st.columns([1.2, 1.2, 1])
            with filter_cols[0]:
                if breed_col:
                    breeds = sorted(df[breed_col].dropna().astype(str).unique().tolist())
                    breed_filter = st.multiselect("Breed filter", breeds, default=breeds, key="colour_breed_filter")
                else:
                    breed_filter = None
                    st.caption("No breed column detected")
            with filter_cols[1]:
                if condition_col:
                    conditions = sorted(df[condition_col].dropna().astype(str).unique().tolist())
                    condition_filter = st.multiselect("Input condition", conditions, default=conditions, key="colour_condition_filter")
                else:
                    condition_filter = None
                    st.caption("No condition column detected")
            with filter_cols[2]:
                st.metric("Rows in source", f"{len(df):,}")

            view = df.copy()
            if breed_col and breed_filter is not None:
                view = view[view[breed_col].astype(str).isin(breed_filter)]
            if condition_col and condition_filter is not None:
                view = view[view[condition_col].astype(str).isin(condition_filter)]

            st.markdown(f"**{len(view):,} rows** after filters")
            if view.empty:
                st.warning("No rows match the selected filters. Select at least one breed and one condition.")
            else:
                # Remove numeric identifiers/count columns from the default metric suggestions.
                metric_candidates = [
                    c for c in numeric_cols
                    if not any(token in str(c).lower() for token in ["index", "unnamed", "count", "images", "support", "n_"])
                ]
                preferred_metric_tokens = [
                    "accuracy", "acc", "true_probability", "true_prob", "true_margin",
                    "margin", "f1", "precision", "recall", "correct_rate", "confidence"
                ]
                preferred_metrics = [
                    c for token in preferred_metric_tokens
                    for c in metric_candidates if token in str(c).lower()
                ]
                # Preserve order while removing duplicates.
                preferred_metrics = list(dict.fromkeys(preferred_metrics))
                ordered_metrics = preferred_metrics + [c for c in metric_candidates if c not in preferred_metrics]

                if condition_col and ordered_metrics:
                    default_metric = ordered_metrics[0]
                    metric = st.selectbox(
                        "Metric to compare",
                        ordered_metrics,
                        index=ordered_metrics.index(default_metric),
                        key="colour_metric_select",
                    )
                    view[metric] = pd.to_numeric(view[metric], errors="coerce")
                    valid = view.dropna(subset=[metric]).copy()

                    if not valid.empty:
                        summary = (
                            valid.groupby(condition_col, dropna=False)[metric]
                            .agg(mean="mean", std="std", observations="count")
                            .reset_index()
                        )
                        # A single observation has undefined SD; hide error bars in that case.
                        use_error = summary["std"].notna().any() and (summary["std"].fillna(0) > 0).any()
                        fig = px.bar(
                            summary,
                            x=condition_col,
                            y="mean",
                            color=condition_col,
                            hover_data={"observations": True, "mean": ":.4f", "std": ":.4f"},
                            title=f"Mean {metric} by input condition",
                            text_auto=".3f",
                        )
                        if use_error:
                            fig.update_traces(error_y=dict(type="data", array=summary["std"].fillna(0), visible=True))
                        fig.update_layout(showlegend=False, xaxis_title="Input condition", yaxis_title=f"Mean {metric}")
                        st.plotly_chart(plotly_style(fig), width="stretch")

                        if breed_col:
                            per_breed = (
                                valid.groupby([breed_col, condition_col], dropna=False)[metric]
                                .mean().reset_index()
                            )
                            view_mode = st.radio(
                                "Breed comparison view",
                                ["Trend lines", "Heatmap"],
                                horizontal=True,
                                key="colour_breed_view",
                            )
                            if view_mode == "Trend lines":
                                fig2 = px.line(
                                    per_breed, x=condition_col, y=metric, color=breed_col,
                                    markers=True, hover_data={metric: ":.4f"},
                                    title=f"{metric} across input conditions by breed",
                                )
                                st.plotly_chart(plotly_style(fig2, 520), width="stretch")
                            else:
                                pivot = per_breed.pivot(index=breed_col, columns=condition_col, values=metric)
                                fig2 = px.imshow(
                                    pivot, aspect="auto", color_continuous_scale="Viridis",
                                    labels=dict(x="Input condition", y="Breed", color=metric),
                                    title=f"Breed × condition · {metric}",
                                )
                                st.plotly_chart(plotly_style(fig2, max(450, 28 * len(pivot))), width="stretch")

                            # Paired change from RGB where the source has an RGB condition.
                            rgb_names = [v for v in per_breed[condition_col].dropna().unique() if str(v).lower() in {"rgb", "original", "baseline"}]
                            gray_names = [v for v in per_breed[condition_col].dropna().unique() if "gray" in str(v).lower() or "grey" in str(v).lower() or "grayscale" in str(v).lower()]
                            if rgb_names and gray_names:
                                base = per_breed[per_breed[condition_col] == rgb_names[0]][[breed_col, metric]].rename(columns={metric: "RGB"})
                                gray = per_breed[per_breed[condition_col] == gray_names[0]][[breed_col, metric]].rename(columns={metric: "Grayscale"})
                                delta = base.merge(gray, on=breed_col, how="inner")
                                delta["Grayscale − RGB"] = delta["Grayscale"] - delta["RGB"]
                                st.markdown("#### Change under grayscale relative to RGB")
                                st.caption("Negative values indicate a lower value for the selected metric under grayscale. Interpretation depends on the metric's definition.")
                                delta_fig = px.bar(
                                    delta.sort_values("Grayscale − RGB"),
                                    x="Grayscale − RGB", y=breed_col, orientation="h",
                                    color="Grayscale − RGB", color_continuous_scale="RdBu",
                                    color_continuous_midpoint=0,
                                    title="Per-breed grayscale effect",
                                    hover_data={"RGB": ":.4f", "Grayscale": ":.4f"},
                                )
                                st.plotly_chart(plotly_style(delta_fig, max(420, len(delta) * 25)), width="stretch")
                                st.download_button(
                                    "Download RGB vs grayscale differences",
                                    delta.to_csv(index=False),
                                    "rgb_vs_grayscale_by_breed.csv",
                                    "text/csv",
                                )
                    else:
                        st.warning(f"The selected metric '{metric}' contains no usable numeric values after filtering.")
                elif not condition_col:
                    st.warning("Could not identify an input-condition column. Available columns are shown below; rename the relevant column to 'condition' or 'input_condition' for automatic comparison.")
                else:
                    st.warning("No suitable numeric metric columns were found in this file.")

                with st.expander("Inspect filtered raw data"):
                    show_table(view, 400)
                st.download_button(
                    "Download filtered experiment data",
                    view.to_csv(index=False),
                    "filtered_colour_experiment.csv",
                    "text/csv",
                )
    else:
        st.info("No colour-ablation CSVs found.")

    colour_images = [p for p in image_files if any(t in str(p).lower() for t in ["color", "colour", "coat", "saturation", "grayscale"])]
    if colour_images:
        st.divider()
        section("Colour experiment figures")
        gallery(colour_images, cols=2, limit=40)

# ---------- SPATIAL COLOUR LAB ----------
elif page == "Spatial colour laboratory":
    st.markdown('<div class="eyebrow">06 / SPATIAL STATISTICS</div>', unsafe_allow_html=True)
    st.title("Spatial colour relationship explorer")
    st.markdown("Investigate which foreground colour statistics are associated with changes in true-class margin.")
    if spatial_corr_path:
        corr = load_csv(spatial_corr_path)
        if corr is not None and not corr.empty:
            outcome_col = col_match(corr, ["outcome"])
            feature_col = col_match(corr, ["feature"])
            rho_col = col_match(corr, ["within_breed_spearman"])
            p_col = col_match(corr, ["adjusted_p_value", "bh_adjusted_p", "adjusted_p"])
            if outcome_col:
                outcomes = sorted(corr[outcome_col].dropna().astype(str).unique())
                outcome = st.selectbox("Model outcome", outcomes)
                view = corr[corr[outcome_col].astype(str) == outcome].copy()
            else:
                view = corr.copy()
            if rho_col:
                view[rho_col] = pd.to_numeric(view[rho_col], errors="coerce")
                view = view.dropna(subset=[rho_col])
                order = st.radio("Association direction", ["All", "Positive", "Negative"], horizontal=True)
                if order == "Positive": view = view[view[rho_col] > 0]
                if order == "Negative": view = view[view[rho_col] < 0]
                if p_col:
                    view[p_col] = pd.to_numeric(view[p_col], errors="coerce")
                    sig_only = st.toggle("Only show BH-adjusted p < 0.05", value=False)
                    if sig_only: view = view[view[p_col] < 0.05]
                view = view.sort_values(rho_col, key=lambda s: s.abs(), ascending=False)
                limit = st.slider("Number of features", 5, max(5, min(82, len(view))), min(25, max(5, len(view))))
                top = view.head(limit)
                if feature_col:
                    fig = px.bar(top.sort_values(rho_col), x=rho_col, y=feature_col, orientation="h",
                                 color=rho_col, color_continuous_scale="RdBu", color_continuous_midpoint=0,
                                 hover_data=[p_col] if p_col else None,
                                 title="Within-breed Spearman associations")
                    fig.update_layout(xaxis_title="Within-breed Spearman ρ", yaxis_title="", coloraxis_showscale=False)
                    st.plotly_chart(plotly_style(fig, max(450, len(top)*23)), width="stretch")
                show_table(top, 420)
                st.download_button("Download current feature selection", top.to_csv(index=False), "spatial_correlations_filtered.csv", "text/csv")
            else:
                show_table(view, 420)
    else:
        st.warning("spatial_color_correlations.csv not found.")

    if spatial_data_path:
        st.divider()
        section("Image-level feature dataset", "Filter the extracted features by breed and inspect relationships interactively.")
        data = load_csv(spatial_data_path)
        if data is not None and not data.empty:
            breed_col = col_match(data, ["breed", "true_class"])
            outcome_col = col_match(data, ["grayscale_margin_change"])
            feature_options = numeric(data)
            if breed_col:
                breeds = sorted(data[breed_col].dropna().astype(str).unique())
                selected_breeds = st.multiselect("Breeds in scatter plot", breeds, default=breeds[:min(6, len(breeds))])
                data = data[data[breed_col].astype(str).isin(selected_breeds)]
            if len(feature_options) >= 2 and outcome_col:
                x_feature = st.selectbox("Colour feature (x-axis)", [c for c in feature_options if c != outcome_col])
                fig = px.scatter(data, x=x_feature, y=outcome_col, color=breed_col if breed_col else None,
                                 hover_data=[c for c in [breed_col] if c],
                                 trendline=None, title=f"{x_feature} vs grayscale margin change")
                fig.add_hline(y=0, line_dash="dash", line_color=ORANGE, annotation_text="No margin change")
                st.plotly_chart(plotly_style(fig, 480), width="stretch")
            with st.expander("Inspect image-level data"):
                show_table(data.head(500), 400)
            st.download_button("Download filtered feature dataset", data.to_csv(index=False), "spatial_features_filtered.csv", "text/csv")
    summary_files = [p for p in text_files if "spatial_color_relationship" in str(p).lower() or "experiment_summary" in p.name.lower()]
    for path in summary_files:
        with st.expander(f"Experiment notes · {rel(path)}"):
            try:
                st.code(path.read_text(encoding="utf-8"), language="text")
            except Exception as exc:
                st.warning(str(exc))
    spatial_images = [p for p in image_files if "spatial_color_relationship" in str(p).lower()]
    if spatial_images:
        st.divider()
        section("Spatial analysis visual outputs")
        gallery(spatial_images, cols=2, limit=30)

# ---------- ARTIFACT EXPLORER ----------
elif page == "Artifact explorer":
    st.markdown('<div class="eyebrow">07 / REPRODUCIBILITY</div>', unsafe_allow_html=True)
    st.title("Artifact explorer")
    st.markdown("Search, preview, filter and export the exact files generated by your experiments.")
    kind = st.selectbox("Artifact type", ["All", "CSV", "Image", "Text"])
    query = st.text_input("Search by filename or experiment folder", placeholder="e.g. grad_cam, spatial_color, official_evaluation")
    artifacts = ([("CSV", p) for p in csv_files] + [("Image", p) for p in image_files] + [("Text", p) for p in text_files])
    filtered = [(k, p) for k, p in artifacts if (kind == "All" or k == kind) and query.lower() in rel(p).lower()]
    st.caption(f"{len(filtered)} artifacts match your search.")
    if filtered:
        labels = [f"{k}  ·  {rel(p)}" for k, p in filtered]
        choice = st.selectbox("Select an artifact to inspect", labels)
        k, path = filtered[labels.index(choice)]
        st.markdown(f'<div class="insight"><span class="muted">SELECTED FILE</span><br><strong class="mono">{rel(path)}</strong></div>', unsafe_allow_html=True)
        if k == "CSV":
            df = load_csv(path)
            if df is not None:
                st.caption(f"{len(df):,} rows · {len(df.columns)} columns")
                st.dataframe(df, width="stretch", height=520)
                st.download_button("Download CSV", df.to_csv(index=False), path.name, "text/csv")
            else:
                st.error("Could not parse this CSV.")
        elif k == "Image":
            try: st.image(Image.open(path), width="stretch")
            except Exception as exc: st.error(str(exc))
        else:
            try: st.code(path.read_text(encoding="utf-8"), language="text")
            except Exception as exc: st.error(str(exc))
    else:
        st.info("No artifacts match the current search.")

# ---------- Footer ----------
st.divider()
st.markdown(
    '<div class="muted">RESEARCH STUDIO · Local artifacts only · Interactive visualizations powered by Plotly · '
    'No training, inference, or source result files are modified by this dashboard.</div>',
    unsafe_allow_html=True,
)
