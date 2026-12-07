"""Streamlit dashboard: upload a photo, get the fruit."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import describe, open_image

ARTIFACTS = Path(__file__).resolve().parent
st.set_page_config(page_title="Fruit Recognition", page_icon="🍎", layout="wide")


@st.cache_resource
def load():
    bundle = joblib.load(ARTIFACTS / "best_model.joblib")
    return bundle, bundle["metrics"]


bundle, metrics = load()
classes = bundle["classes"]

st.title("Fruit Recognition")
st.caption(f"10 fruit types · {metrics['model']} · {metrics['real_test_accuracy']:.0%} on "
           f"{metrics['real_test_images']} real photos it never saw")

with st.sidebar:
    st.subheader("Supported fruits")
    pictures = {item["class"]: item["image"] for item in bundle["prototypes"]}
    for row in range(0, len(classes), 2):
        columns = st.columns(2)
        for column, kind in zip(columns, classes[row:row + 2]):
            image = np.frombuffer(pictures[kind], np.uint8).reshape(160, 160, 3)
            column.image(image, caption=kind, width="stretch")
    st.caption(f"Model: {metrics['model']} · {len(classes)} classes")

predict_tab, results_tab = st.tabs(["Predict", "How well it works"])

with predict_tab:
    uploads = st.file_uploader("Upload one photo or several", type=["jpg", "jpeg", "png", "webp"],
                               accept_multiple_files=True)
    if not uploads:
        st.info("Pick a photo of a fruit, or several at once.")
    rows = []
    for upload in uploads or []:
        image = open_image(upload)
        probabilities = bundle["estimator"].predict_proba([describe(image)])[0]
        order = np.argsort(-probabilities)[:3]
        rows.append((upload.name, image, [(bundle["estimator"].classes_[i], float(probabilities[i])) for i in order]))

    for name, image, top in rows:
        left, right = st.columns([1, 1])
        left.image(image, caption=name, width="stretch")
        best, confidence = top[0]
        if confidence < .4:
            right.warning(f"Not sure: closest guess {best} at {confidence:.0%}. "
                          "Try a closer, well-lit photo of one fruit.")
        else:
            right.success(f"{best} · {confidence:.0%} confident")
        right.dataframe(pd.DataFrame({"fruit": [c for c, _ in top],
                                      "probability": [round(p, 3) for _, p in top]}),
                        hide_index=True, width="stretch")

with results_tab:
    left, right = st.columns([1, 2])
    left.metric("Real photos, never trained on", f"{metrics['real_test_accuracy']:.0%}",
                help=f"{metrics['real_test_images']} photos from Wikimedia Commons")
    left.metric("Fruits-360 studio test set", f"{metrics['studio_test_accuracy']:.0%}")
    left.metric("Clustering ARI", f"{metrics['clustering']['adjusted_rand_index']:.2f}")
    right.dataframe(pd.DataFrame(metrics["per_class"]).T, width="stretch")
    st.caption("Per class: precision, recall, F1 and how many test photos.")
    with st.expander("Confusion matrix (rows = truth, columns = prediction)"):
        st.dataframe(pd.read_csv(ARTIFACTS / "confusion_matrix.csv", index_col=0), width="stretch")
    with st.expander("Model comparison"):
        st.dataframe(pd.read_csv(ARTIFACTS / "model_comparison.csv"), hide_index=True, width="stretch")
