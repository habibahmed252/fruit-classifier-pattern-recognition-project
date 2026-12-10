"""Fruit recognition dashboard: one photo, ten fruits, six models.

Run it with:  streamlit run app.py
"""
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from skimage.color import rgb2gray, rgb2hsv
from torchvision.models import ResNet18_Weights, resnet18

from features import crop_fruit, describe, shape_features

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Fruit Recognition", page_icon="🍏", layout="wide")

INK, MUTED, LINE, CARD, ACCENT, SOFT, BG = (
    "#ECF3EE", "#A3B4AA", "#27342D", "#141C18", "#5AD49C", "#16241C", "#0E1512")

CSS = f"""
<style>
  :root, .stApp {{ --primary-color: {ACCENT}; --background-color: {BG};
    --secondary-background-color: #161F1A; --text-color: {INK};
    --font: "Segoe UI", "Noto Sans Arabic", system-ui, -apple-system, sans-serif; }}
  .stApp, .block-container {{ background: {BG}; }}
  .block-container {{ max-width: 1060px; padding: 1.4rem 1.4rem 4rem; }}
  h1, h2, h3, h4, p, span, div, td, th, label {{
    font-family: "Segoe UI", "Noto Sans Arabic", system-ui, -apple-system, sans-serif; }}
  .hero {{ padding: .3rem 0 1.2rem; border-bottom: 1px solid {LINE}; margin-bottom: 1.6rem; }}
  .kicker {{ font-size: .74rem; letter-spacing: .16em; text-transform: uppercase; color: {ACCENT}; font-weight: 600; }}
  .hero .title {{ font-size: clamp(1.9rem, 4.6vw, 2.7rem); line-height: 1.1; margin: .45rem 0 .5rem;
    color: {INK}; font-weight: 650; letter-spacing: -.02em; }}
  .lede {{ font-size: clamp(.95rem, 2.4vw, 1.06rem); color: {MUTED}; max-width: 46rem; line-height: 1.6;
    margin: 0 0 1.1rem; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: .5rem; }}
  .stat {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 10px; padding: .45rem .7rem; line-height: 1.15; }}
  .stat b {{ display: block; font-size: 1.05rem; color: {INK}; font-weight: 650; }}
  .stat span {{ font-size: .74rem; color: {MUTED}; }}
  .sec {{ margin: 2.3rem 0 .9rem; }}
  .sec h2 {{ font-size: 1.02rem; margin: 0 0 .2rem; color: {INK}; font-weight: 650; letter-spacing: -.01em; }}
  .sec p {{ margin: 0; font-size: .86rem; color: {MUTED}; line-height: 1.55; max-width: 46rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(148px, 1fr)); gap: .6rem; margin-top: .8rem; }}
  .card {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 12px; padding: .7rem .8rem .75rem; }}
  .card.on {{ background: {SOFT}; border-color: {ACCENT}; box-shadow: inset 0 0 0 1px {ACCENT}; }}
  .card .name {{ font-size: .95rem; color: {INK}; font-weight: 600; }}
  .card .meta {{ font-size: .72rem; color: {MUTED}; margin-top: .1rem; }}
  .bar {{ height: 4px; border-radius: 3px; background: #1E2A24; margin-top: .55rem; overflow: hidden; }}
  .bar i {{ display: block; height: 100%; background: {ACCENT}; border-radius: 3px; }}
  .pick {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; padding: 1.1rem 1.2rem 1.2rem; }}
  .pick .label {{ font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: {ACCENT}; font-weight: 600; }}
  .pick .top {{ font-size: clamp(1.7rem, 5vw, 2.2rem); color: {INK}; font-weight: 650; letter-spacing: -.02em;
    margin: .15rem 0 0; }}
  .pick .conf {{ font-size: .88rem; color: {MUTED}; margin: .1rem 0 1rem; }}
  .run {{ display: flex; align-items: center; gap: .7rem; margin: .45rem 0; }}
  .run .n {{ width: 8.4rem; font-size: .86rem; color: {INK}; flex: none; }}
  .run .t {{ flex: 1; height: 7px; border-radius: 4px; background: #1E2A24; overflow: hidden; }}
  .run .t i {{ display: block; height: 100%; background: {ACCENT}; }}
  .run .v {{ width: 3rem; text-align: right; font-size: .8rem; color: {MUTED}; font-variant-numeric: tabular-nums; flex: none; }}
  .run.dim .n {{ color: {MUTED}; }}
  .run.dim .t i {{ background: #3E6B54; }}
  table.tbl {{ width: 100%; border-collapse: collapse; margin-top: .7rem; font-size: .88rem; }}
  table.tbl th {{ text-align: left; font-size: .7rem; letter-spacing: .1em; text-transform: uppercase; color: {MUTED};
    font-weight: 600; padding: 0 .6rem .5rem 0; border-bottom: 1px solid {LINE}; }}
  table.tbl td {{ padding: .55rem .6rem .55rem 0; border-bottom: 1px solid #1B2520; color: {INK}; }}
  table.tbl td.num {{ font-variant-numeric: tabular-nums; color: {MUTED}; }}
  table.tbl tr.best td {{ font-weight: 600; }}
  table.tbl tr.best td:first-child::after {{ content: "best"; font-size: .64rem; letter-spacing: .08em;
    text-transform: uppercase; color: {ACCENT}; background: {SOFT}; border: 1px solid {ACCENT}; border-radius: 5px;
    padding: .1rem .32rem; margin-left: .4rem; }}
  .why {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; padding: 1rem 1.2rem 1.1rem;
    margin-top: .9rem; }}
  .why .h {{ font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: {ACCENT}; font-weight: 600;
    margin-bottom: .5rem; }}
  .why ul {{ margin: 0; padding-left: 1.05rem; }}
  .why li {{ font-size: .86rem; color: {INK}; line-height: 1.6; margin: .15rem 0; }}
  .why li b {{ font-weight: 600; }}
  .why .fine {{ font-size: .75rem; color: {MUTED}; line-height: 1.55; margin-top: .6rem;
    border-top: 1px solid #1B2520; padding-top: .55rem; }}
  .chip {{ display: inline-block; width: .6rem; height: .6rem; border-radius: 3px; margin-right: .35rem;
    vertical-align: middle; }}
  .note {{ font-size: .8rem; color: {MUTED}; line-height: 1.6; margin-top: .7rem; }}
  .note b {{ color: {INK}; font-weight: 600; }}
  div[data-testid="stFileUploaderDropzone"] {{ background: {CARD}; border: 1px dashed {LINE}; border-radius: 12px;
    padding: 1.1rem; }}
  div[data-testid="stFileUploaderDropzone"] button {{ background: transparent; border-color: {LINE}; color: {INK}; }}
  div[data-testid="stFileUploaderDropzone"] small {{ color: {MUTED}; }}
  div[data-testid="stRadio"] label p {{ font-size: .88rem; color: {INK}; }}
  div[data-testid="stImage"] img {{ border-radius: 12px; max-height: 400px; object-fit: contain; }}
  div[data-testid="stExpander"] details {{ border: 1px solid {LINE}; border-radius: 12px; background: {CARD}; }}
  .foot {{ margin: 2.4rem 0 .5rem; text-align: center; font-size: .72rem; font-weight: 400;
    letter-spacing: .04em; color: #4C7A5E; }}
  [data-testid="stAppDeployButton"] {{ display: none; }}
  header[data-testid="stHeader"] {{ background: transparent; }}
  footer, #MainMenu {{ visibility: hidden; }}
  @media (max-width: 640px) {{
    .block-container {{ padding: 1.1rem .9rem 3rem; }}
    .grid {{ grid-template-columns: repeat(2, 1fr); }}
    .run .n {{ width: 6.6rem; font-size: .8rem; }}
    .pick {{ padding: .9rem 1rem 1rem; }}
  }}
</style>
"""


@st.cache_resource(show_spinner=False)
def load():
    model_file = BASE / "models.joblib"
    if not model_file.exists():
        model_file = BASE / "10-models.joblib"  # the copy committed on 8 December
    bundle = joblib.load(model_file)
    weights = ResNet18_Weights.DEFAULT
    backbone = resnet18(weights=weights).eval()
    backbone.fc = torch.nn.Identity()
    mapping = None
    map_file = BASE / "kmeans_map.json"
    if map_file.exists():
        mapping = json.loads(map_file.read_text())
    return (bundle, backbone, weights.transforms(),
            json.loads((BASE / "metrics.json").read_text()),
            json.loads((BASE / "per_model.json").read_text()), mapping)


bundle, backbone, prep, metrics, per_model, cluster_map = load()
if cluster_map is None:  # read fresh, so a cached loader from before the file existed cannot hide it
    _map_file = BASE / "kmeans_map.json"
    if _map_file.exists():
        cluster_map = json.loads(_map_file.read_text())
classes = bundle["classes"]
models = bundle["models"]
best_model = metrics["best"]
counts = metrics.get("per_class_counts", {})


def embedding(image):
    with torch.no_grad():
        return backbone(torch.stack([prep(image.convert("RGB"))])).numpy()


def predict(image):
    """Every classifier's top three picks, plus the K-Means cluster the photo lands in."""
    vector = describe(image).reshape(1, -1)
    deep = embedding(image)
    out = []
    for name, model in models.items():
        X = deep if name == "CNN" else vector
        probability = model.predict_proba(X)[0]
        labels = [str(c) for c in model.classes_]
        ranked = sorted(zip(labels, probability.tolist()), key=lambda pair: -pair[1])[:3]
        out.append({"model": name, "pick": ranked[0][0], "confidence": ranked[0][1], "top3": ranked})
    out.sort(key=lambda row: row["model"] != best_model)
    return out, int(bundle["kmeans"].predict(vector)[0])


def open_image(source):
    image = Image.open(source)
    image.load()
    return ImageOps.exif_transpose(image).convert("RGB")


def pct(p):
    """A percentage with the precision the number deserves: never a flat 100%."""
    if p >= .999:
        return ">99.9%"
    return f"{p * 100:.2f}%" if p >= .995 else f"{p * 100:.1f}%"


def class_grid(picked=None):
    report = per_model.get(best_model, {}).get("report", {})
    cards = []
    for name in classes:
        f1 = report.get(name, {}).get("f1-score")
        f1 = 0.0 if f1 is None else float(f1)
        photos = counts.get(name)
        meta = f"{photos} photos" if photos else ""
        if f1:
            meta = f"{meta} · F1 {f1:.2f}".strip(" ·")
        on = " on" if name == picked else ""
        cards.append(
            f'<div class="card{on}"><div class="name">{name}</div>'
            f'<div class="meta">{meta}</div>'
            f'<div class="bar"><i style="width:{max(f1, .02) * 100:.0f}%"></i></div></div>')
    return f'<div class="grid">{"".join(cards)}</div>'


def runs(top3):
    """Top pick plus the two runners-up, drawn as bars."""
    rows = []
    for index, (name, score) in enumerate(top3):
        dim = "" if index == 0 else " dim"
        rows.append(f'<div class="run{dim}"><span class="n">{name}</span>'
                    f'<span class="t"><i style="width:{max(score, .01) * 100:.0f}%"></i></span>'
                    f'<span class="v">{pct(score)}</span></div>')
    return "".join(rows)



def colour_name(hue, sat, val):
    if val < .18:
        return "very dark"
    if sat < .18:
        return "grey" if val < .8 else "white"
    if hue < 15 or hue >= 345:
        return "red"
    if hue < 40:
        return "orange"
    if hue < 70:
        return "yellow"
    if hue < 160:
        return "green"
    if hue < 200:
        return "teal"
    if hue < 265:
        return "blue"
    if hue < 310:
        return "purple"
    return "pink"


def why(image, top3):
    """The evidence the handmade feature vector carries for this crop, said in words."""
    fruit = crop_fruit(image)
    rgb = np.asarray(fruit, dtype=np.float32) / 255
    hsv = rgb2hsv(rgb)
    mask = (hsv[..., 1] > .15) | (hsv[..., 2] < .8)
    if mask.sum() < 50:
        mask = np.ones_like(mask, dtype=bool)
    hue = float(np.median(hsv[..., 0][mask])) * 360
    sat = float(np.mean(hsv[..., 1][mask]))
    val = float(np.mean(hsv[..., 2][mask]))
    shape = shape_features(mask)
    circularity, solidity = float(shape[5]), float(shape[2])
    gray = rgb2gray(rgb)
    detail = (float(np.mean(np.abs(np.diff(gray, axis=0)))) +
              float(np.mean(np.abs(np.diff(gray, axis=1))))) / 2
    patch = tuple(int(c) for c in (np.clip(rgb[mask].mean(axis=0), 0, 1) * 255))
    pick, pick_p = top3[0]
    runner, runner_p = top3[1]
    return {
        "colour": colour_name(hue, sat, val),
        "hex": "#%02X%02X%02X" % patch,
        "hue": hue, "sat": sat,
        "round": ("round with a clean edge" if circularity > .8 else
                  "roughly round" if circularity > .55 else "long or uneven in outline"),
        "circularity": circularity, "solidity": solidity,
        "texture": ("smooth surface, little fine detail" if detail < .03 else
                    "some surface detail" if detail < .07 else "busy, high-detail surface"),
        "pick": pick, "pick_p": pick_p, "runner": runner, "runner_p": runner_p,
        "margin": pick_p - runner_p,
    }


st.markdown(CSS, unsafe_allow_html=True)
st.markdown(f"""
<div class="hero">
  <div class="kicker">Pattern recognition · ten fruit classes</div>
  <div class="title">Fruit recognition</div>
  <p class="lede">Upload a photo or take one with the camera. Six models look at the same picture and
  each one names the fruit; the CNN is the model the app relies on, right {metrics['rows'][0]['accuracy']:.0%}
  of the time on {metrics['test_images']} photos it never saw.</p>
  <div class="stats">
    <div class="stat"><b>{len(classes)}</b><span>classes</span></div>
    <div class="stat"><b>{len(models) + 1}</b><span>models</span></div>
    <div class="stat"><b>{metrics['train_images']:,}</b><span>training photos</span></div>
    <div class="stat"><b>{metrics['test_images']}</b><span>test photos</span></div>
    <div class="stat"><b>{metrics['rows'][0]['accuracy']:.0%}</b><span>best accuracy</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="sec"><h2>The ten classes</h2><p>These are the only fruits the models know. '
            'The bar under each name is that class\'s F1 score for the CNN.</p></div>',
            unsafe_allow_html=True)
placeholder = st.empty()
placeholder.markdown(class_grid(), unsafe_allow_html=True)

st.markdown('<div class="sec"><h2>Try it</h2><p>Either path sends the same photo through the same models.</p></div>',
            unsafe_allow_html=True)
if "cam_shot" not in st.session_state:
    st.session_state.cam_shot = 0
if "cam_photo" not in st.session_state:
    st.session_state.cam_photo = None
if "photo_source_seen" not in st.session_state:
    st.session_state.photo_source_seen = None

mode = st.radio("Photo source", ["Upload a photo", "Use the camera"], horizontal=True,
                label_visibility="collapsed")
if mode != st.session_state.photo_source_seen:
    st.session_state.photo_source_seen = mode
    st.session_state.cam_shot += 1
    st.session_state.cam_photo = None

if mode == "Use the camera":
    shot = st.camera_input("Take a photo of a fruit", key=f"camera_{st.session_state.cam_shot}",
                           help="Works on a phone browser: this opens the camera.")
    if shot is not None:
        # Keep the photo, then remount the widget so the live preview is back straight away.
        st.session_state.cam_photo = shot.getvalue()
        st.session_state.cam_shot += 1
        st.rerun()
    if st.session_state.cam_photo is None:
        st.caption("Point the camera at one fruit and take the shot.")
    source = io.BytesIO(st.session_state.cam_photo) if st.session_state.cam_photo else None
else:
    source = st.file_uploader("Choose a fruit photo", type=["jpg", "jpeg", "png", "webp"])
    if source is None:
        st.caption("JPG, PNG or WEBP. One fruit, filling a good part of the frame, works best.")

if source is None:
    st.markdown('<div class="note">Nothing to look at yet. Pick a photo and the result appears here.</div>',
                unsafe_allow_html=True)
else:
    image = open_image(source)
    picks, cluster = predict(image)
    top = picks[0]
    placeholder.markdown(class_grid(picked=top["pick"]), unsafe_allow_html=True)

    st.markdown('<div class="sec"><h2>Result</h2><p>The CNN\'s answer for this photo, then what each of the '
                'other models makes of it.</p></div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.image(image, width="stretch")
        st.caption("Your photo, and underneath it the 64 × 64 crop the models actually score.")
        st.image(crop_fruit(image).resize((176, 176), Image.Resampling.NEAREST), width=176,
                 caption="Cropped to the fruit, then resized to 64 × 64 for the models")
    with right:
        st.markdown(f"""
        <div class="pick">
          <div class="label">{top['model']} · most likely</div>
          <div class="top">{top['pick']}</div>
          <div class="conf">{pct(top['confidence'])} confidence · the other two candidates:</div>
          {runs(top['top3'])}
        </div>
        """, unsafe_allow_html=True)
        if top["confidence"] < .6:
            st.markdown('<div class="note">Below 60% confidence. That usually means the fruit is not one of the '
                        'ten, or it is small, dark or half hidden in the frame.</div>', unsafe_allow_html=True)
        w = why(image, top["top3"])
        st.markdown(f"""
        <div class="why">
          <div class="h">Why this pick</div>
          <ul>
            <li><b>Colour</b> <span class="chip" style="background:{w['hex']}"></span>mostly {w['colour']}
              (hue {w['hue']:.0f} degrees, saturation {w['sat']:.0%})</li>
            <li><b>Shape</b> {w['round']} (circularity {w['circularity']:.2f}, solidity {w['solidity']:.2f})</li>
            <li><b>Surface</b> {w['texture']}</li>
            <li><b>Margin</b> {w['pick']} at {pct(w['pick_p'])} against the next class,
              {w['runner']} at {pct(w['runner_p'])}</li>
          </ul>
          <div class="fine">This is the evidence the classical models\' feature vector carries for the crop on the
          left, not a proof of cause and not a per-model attribution. The CNN does not use these named features: it
          reads the whole crop through a pretrained backbone, so the margin is all it gives. K-Means gives no reason
          beyond the group it landed in.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="sec"><h2>All six models on this photo</h2><p>Same input, six different methods. '
                'Five are classifiers; K-Means only groups the photo, and the name beside it is the majority fruit in '
                'that group, not a prediction.</p></div>',
                unsafe_allow_html=True)
    rows = []
    for row in picks:
        rows.append(f'<tr class="{"best" if row["model"] == best_model else ""}">'
                    f'<td>{row["model"]}</td><td>{row["pick"]}</td>'
                    f'<td class="num">{pct(row["confidence"])}</td>'
                    f'<td class="num">{", ".join(n for n, _ in row["top3"][1:])}</td></tr>')
    if cluster_map:
        label = cluster_map.get("clusters", {}).get(str(cluster), {}).get("label", "no majority class")
        kmeans_cell = f'{label} <span style="color:{MUTED}">(cluster {cluster})</span>'
    else:
        kmeans_cell = f'Cluster {cluster} <span style="color:{MUTED}">(no fruit name)</span>'
    rows.append(f'<tr><td>K-Means</td><td>{kmeans_cell}</td><td class="num">-</td><td class="num">-</td></tr>')
    st.markdown(f"""<table class="tbl">
      <tr><th>Model</th><th>Pick</th><th>Confidence</th><th>Next two</th></tr>
      {''.join(rows)}</table>""", unsafe_allow_html=True)
    st.markdown('<div class="note"><b>K-Means</b> is not a classifier. It puts the photo into one of ten '
                'groups found without using the labels at all, so the group number means nothing on its own; '
                'naming a fruit for it would need a separate majority vote over the training photos in that group.'
                + (f' That mapping is stored: adjusted Rand index {cluster_map.get("ari", "n/a")}, purity '
                   f'{cluster_map.get("purity", "n/a")}.' if cluster_map else ' No such mapping is stored with '
                   'the saved model, so the app shows the group number only.') + '</div>',
                unsafe_allow_html=True)

st.markdown('<div class="sec"><h2>Evaluation</h2><p>Everything below was measured on the 458 held-out test '
            'photos, never used in training.</p></div>', unsafe_allow_html=True)

table = pd.DataFrame(metrics["rows"]).rename(columns={
    "model": "Model", "accuracy": "Accuracy", "precision": "Precision",
    "recall": "Recall", "f1": "F1"})
table["Model"] = [f"{m}  (best)" if m == metrics["best"] else m for m in table["Model"]]
st.dataframe(table, hide_index=True, width="stretch")
st.caption(f"K-Means is clustering, not classification, so it is scored with the adjusted Rand index: "
           f"{metrics['kmeans_ari']} on the training features. It is shown in the dashboard for comparison only.")
st.caption("The CNN row is transfer learning: a ResNet18 backbone pretrained on ImageNet turns each photo into "
           "an embedding, and a logistic-regression head fitted on our photos makes the pick. A small CNN trained "
           "from scratch on the same photos scores far lower - see the README for that comparison.")
for name in [m["model"] for m in metrics["rows"]]:
    if name not in per_model:
        continue
    with st.expander(f"{name} · confusion matrix (rows = truth, columns = prediction)"):
        st.dataframe(pd.DataFrame(per_model[name]["confusion"], index=classes, columns=classes),
                     width="stretch")

st.markdown('<div class="foot">developed | Habiba Ahmed</div>', unsafe_allow_html=True)
