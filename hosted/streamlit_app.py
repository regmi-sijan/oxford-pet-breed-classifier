from pathlib import Path
import runpy
import sys

import streamlit as st
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import CHECKPOINT as CLASSIFIER_CHECKPOINT
from pet_detector import CHECKPOINT as DETECTOR_CHECKPOINT, WEIGHTS as DETECTOR_WEIGHTS


@st.cache_resource(show_spinner="Preparing the pet classifier…")
def prepare_models():
    torch.set_num_threads(2)
    models = (
        (
            CLASSIFIER_CHECKPOINT,
            "https://github.com/regmi-sijan/oxford-pet-breed-classifier/releases/download/model-v1/classifier-37.pt",
            "203bb52b1ca6b6874e7881d56ffd31a0f1458d8a5599509ad0eec0019eca2ffd",
        ),
        (DETECTOR_CHECKPOINT, DETECTOR_WEIGHTS.url,
         "fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533"),
    )
    for path, url, checksum in models:
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(url, str(path), hash_prefix=checksum, progress=False)
    return True


try:
    prepare_models()
except (OSError, RuntimeError):
    st.error("The model files could not be downloaded. Refresh the page to try again.")
    st.stop()

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
