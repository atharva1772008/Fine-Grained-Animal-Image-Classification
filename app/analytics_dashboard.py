from __future__ import annotations

from pathlib import Path
from typing import Optional
import base64
import io
import json
import math
import sys

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components
from PIL import Image
from huggingface_hub import hf_hub_download

# ============================================================
# Fine-Grained Animal Classification — Research Studio
# A read-only, interactive dashboard over the local results/.
# ============================================================

# Make the repository root importable when Streamlit runs this file directly.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.resnet18.inference import ResNetPetPredictor

RESULTS = ROOT / "results"

st.set_page_config(
    page_title="Research Studio | Fine-Grained Animal Classification",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# The local checkpoint is preferred; otherwise it is downloaded from Hugging Face.
HF_MODEL_REPO_ID = "atharva150905/fine-grained-animal-resnet18"
HF_MODEL_FILENAME = "resnet18_official_finetuned_best.pth"
LOCAL_CHECKPOINT = RESULTS / "resnet18" / HF_MODEL_FILENAME


def resolve_model_checkpoint() -> str:
    """Return a local checkpoint path, downloading from the Hub if necessary."""
    if LOCAL_CHECKPOINT.is_file():
        return str(LOCAL_CHECKPOINT)
    return hf_hub_download(repo_id=HF_MODEL_REPO_ID, filename=HF_MODEL_FILENAME, repo_type="model")


@st.cache_resource(show_spinner=False)
def load_pet_predictor() -> ResNetPetPredictor:
    """Load the classifier once per Streamlit process, on first use."""
    return ResNetPetPredictor(checkpoint_path=resolve_model_checkpoint())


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

# Hero photo, stored in the script so it works locally and when deployed.
HERO_PHOTO = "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AAAAAAAAWE1QIHICAAA8P3hwYWNrZXQgYmVnaW49IiIgaWQ9Ilc1TTBNcENlaGlIenJlU3pOVGN6a2M5ZCI/Pgo8eDp4bXBtZXRhIHhtbG5zOng9ImFkb2JlOm5zOm1ldGEvIiB4OnhtcHRrPSJHbyBYTVAgU0RLIDEuMCI+PHJkZjpSREYgeG1sbnM6cmRmPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj48cmRmOkRlc2NyaXB0aW9uIHhtbG5zOnhtcFJpZ2h0cz0iaHR0cDovL25zLmFkb2JlLmNvbS94YXAvMS4wL3JpZ2h0cy8iIHJkZjphYm91dD0iIiB4bXBSaWdodHM6V2ViU3RhdGVtZW50PSJodHRwczovL3d3dy5pc3RvY2twaG90by5jb20vbGVnYWwvbGljZW5zZS1hZ3JlZW1lbnQ/dXRtX21lZGl1bT1vcmdhbmljJmFtcDt1dG1fc291cmNlPWdvb2dsZSZhbXA7dXRtX2NhbXBhaWduPWlwdGN1cmwiPjwvcmRmOkRlc2NyaXB0aW9uPjxyZGY6RGVzY3JpcHRpb24geG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIiByZGY6YWJvdXQ9IiI+PGRjOmNyZWF0b3I+PHJkZjpTZXE+PHJkZjpsaT5TZXJlZ3JhZmY8L3JkZjpsaT48L3JkZjpTZXE+PC9kYzpjcmVhdG9yPjwvcmRmOkRlc2NyaXB0aW9uPjwvcmRmOlJERj48L3g6eG1wbWV0YT4KPD94cGFja2V0IGVuZD0idyI/Pg=="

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
canvas{display:block;width:100%;height:400px;border-radius:14px;background:#000;cursor:crosshair;touch-action:pan-y}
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
function cover(g){const k=Math.min(c.width/img.width,c.height/img.height),w=img.width*k,h=img.height*k,
 left=Math.max(0,Math.min(c.width-w,c.width*.68-w/2));
 g.fillStyle='#000';g.fillRect(0,0,c.width,c.height);g.drawImage(img,left,(c.height-h)/2,w,h)}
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

    img = "data:image/jpeg;base64," + HERO_PHOTO

    df, f1 = _scores(report)
    tick = "Move your cursor over the photo to reveal its colour"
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
        ["Overview", "Model performance", "Live image classifier", "Class-level analysis", "Explainability",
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

# ---------- LIVE IMAGE CLASSIFIER ----------
if page == "Live image classifier":
    st.title("Pet breed identifier")
    st.markdown("Upload a cat or dog photograph to get the model's top three breed predictions.")

    info_left, info_right = st.columns(2)
    with info_left:
        metric_card("MODEL ARCHITECTURE", "ResNet18", "ImageNet-pretrained, fine-tuned")
    with info_right:
        metric_card("OUTPUT CLASSES", "37", "Oxford-IIIT Pet breed categories")

    st.caption(
        "The checkpoint is downloaded from Hugging Face on first use and cached. "
        "A checkpoint under results/resnet18/ takes priority."
    )

    st.warning(
        "**Important limitation:** this model was trained to recognise only 37 breeds. Images of other breeds, "
        "mixed breeds, wild animals or non-animal objects may receive incorrect predictions, because the model "
        "is not designed to detect unsupported inputs."
    )
    with st.expander("See the 37 supported breeds"):
        st.markdown("**25 dog breeds**")
        st.markdown(
            "American Bulldog · American Pit Bull Terrier · Basset Hound · Beagle · Boxer · Chihuahua · "
            "English Cocker Spaniel · English Setter · German Shorthaired · Great Pyrenees · Havanese · "
            "Japanese Chin · Keeshond · Leonberger · Miniature Pinscher · Newfoundland · Pomeranian · Pug · "
            "Saint Bernard · Samoyed · Scottish Terrier · Shiba Inu · Staffordshire Bull Terrier · "
            "Wheaten Terrier · Yorkshire Terrier"
        )
        st.markdown("**12 cat breeds**")
        st.markdown(
            "Abyssinian · Bengal · Birman · Bombay · British Shorthair · Egyptian Mau · Maine Coon · "
            "Persian · Ragdoll · Russian Blue · Siamese · Sphynx"
        )

    uploaded_file = st.file_uploader(
        "Choose a pet photograph",
        type=["jpg", "jpeg", "png"],
        key="live_classifier_upload",
        help="Use a clear image containing one cat or dog.",
    )

    if uploaded_file is None:
        st.info("Upload a JPG, JPEG, or PNG image to begin.")
    else:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception as exc:
            st.error(f"Could not read the uploaded image: {exc}")
        else:
            preview_col, result_col = st.columns(2, gap="large")
            with preview_col:
                st.image(image, caption=f"{image.width} × {image.height} pixels", width="stretch")
            with result_col:
                if st.button("Identify breed", type="primary", width="stretch", key="run_live_pet_prediction"):
                    try:
                        with st.spinner("Loading the model and analysing the image…"):
                            predictions = load_pet_predictor().predict(image)
                        if not predictions:
                            st.warning("The model did not return any predictions.")
                        else:
                            best = predictions[0]
                            metric_card("PREDICTED BREED", best["breed"], f"Top score {best['confidence']:.2f}%")
                            st.markdown("#### Top 3 predictions")
                            for rank, result in enumerate(predictions[:3], start=1):
                                st.markdown(f"**{rank}. {result['breed']}**: {result['confidence']:.2f}%")
                                st.progress(max(0.0, min(float(result["confidence"]) / 100.0, 1.0)))
                            st.info(
                                "Research prototype: these scores are softmax outputs, not calibrated probabilities. "
                                "Predictions may be unreliable for unusual poses, multiple animals, low-quality images, "
                                "or breeds outside the 37 training categories."
                            )
                    except Exception as exc:
                        st.error(f"Inference could not be completed: {exc}")
                        st.caption(
                            "Check that the Hugging Face repository is public and contains "
                            f"`{HF_MODEL_FILENAME}`."
                        )

# ---------- OVERVIEW ----------
elif page == "Overview":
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
