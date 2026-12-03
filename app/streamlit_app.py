import sys
import time
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
from PIL import Image

from app.inference import load_champion, setup_tracing, traced_predict

GITHUB_URL = "https://github.com/Mtalharajpoot/modelforge-mlops"

st.set_page_config(page_title="ModelForge MLOps", page_icon="♻️")


@st.cache_resource(show_spinner="Loading approved champion model...")
def get_model():
    setup_tracing()
    return load_champion()


st.title("ModelForge MLOps")
st.write(
    "Image classifier built with transfer learning (MobileNetV3-Small). "
    "Only the approved champion model from the model manifest is served."
)

try:
    model, classes, manifest = get_model()
except Exception:
    st.error("The approved model could not be loaded. Please try again later.")
    st.stop()

st.caption("Classes: " + ", ".join(classes))
st.info(
    f"Active model: **Champion {manifest['version']}** | "
    f"validation accuracy {manifest['validation_accuracy']:.4f} | "
    f"checkpoint SHA-256 {manifest['sha256'][:12]}..."
)

uploaded = st.file_uploader("Upload an image (JPG or PNG)")

if uploaded is not None:
    data = uploaded.getvalue()
    try:
        st.image(Image.open(io.BytesIO(data)), caption="Preview", use_container_width=True)
    except Exception:
        st.warning("Preview is not available for this file.")

    if st.button("Predict"):
        t0 = time.perf_counter()
        try:
            res = traced_predict(model, classes, manifest, uploaded.name, data)
            total_ms = (time.perf_counter() - t0) * 1000
            st.success(f"Predicted class: **{res['label']}**")
            st.metric("Confidence", f"{res['confidence'] * 100:.1f}%")
            c1, c2 = st.columns(2)
            c1.metric("Model latency", f"{res['latency_ms']:.1f} ms")
            c2.metric("Total time", f"{total_ms:.1f} ms")
            st.caption(f"Model version {manifest['version']} | request id {res['request_id']}")
            if res["confidence"] < 0.6:
                st.warning("Low confidence: please treat this prediction with caution.")
        except ValueError as e:
            st.error(str(e))
        except Exception:
            st.error("Something went wrong while processing the image. Please try another file.")

st.divider()
st.caption(
    "Limitations: learning demo trained on a small Kaggle subset (metal, paper, plastic) "
    "of 600 images; it can be wrong on other items or unusual photos. "
    "Traces are stored locally in this demo and are not durable cloud monitoring."
)
st.markdown(f"[GitHub repository and model information]({GITHUB_URL})")