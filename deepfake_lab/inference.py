"""Local cropped-image inference. Scores are not proof that an image is genuine."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import expit

from .data import to_tensor, transform
from .models import SmallCNN, frequency_features


def predict(image_path, checkpoint, cam_path=None):
    checkpoint = Path(checkpoint)
    model = None
    if checkpoint.suffix == ".json":
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        with Image.open(image_path) as source:
            image = transform(source, state["size"])
        features = frequency_features(image)
        logit = float(((features-np.asarray(state["mean"]))/np.asarray(state["scale"]))
                      @ np.asarray(state["coef"]) + state["intercept"])
    else:
        # Tensor-only loading; do not unpickle arbitrary downloaded Python objects.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = SmallCNN()
        model.load_state_dict(state["state_dict"])
        model.eval()
        with Image.open(image_path) as source:
            image = transform(source, state["size"])
        x = to_tensor(image).unsqueeze(0)
        with torch.no_grad():
            logit = float(model(x).item())
    c = state["calibration"]
    p = float(expit(logit/c["temperature"]))
    label = int(p >= c["decision_threshold"])
    accepted = max(p,1-p) >= c["reject_below"] and label == int(p >= .5)
    result = {"score_fake":p,"predicted_label":label,
              "decision":("model flags possible forgery" if label else "model finds no forgery signal")
                         if accepted else "abstain: review required",
              "accepted":bool(accepted),"dataset_kind":state.get("dataset_kind","unknown"),
              "limitation":"Exploratory face-crop score; calibration was fitted on mean clip logits, so single-frame confidence/coverage is not validated"}
    if state.get("dataset_kind") == "procedural_smoke":
        result["warning"] = "FUNCTIONAL TEST MODEL ONLY. Not trained on real deepfakes."
    if cam_path:
        if model is None:
            raise ValueError("Class activation maps require a CNN checkpoint")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        with torch.no_grad():
            cam = np.asarray(model.cam(x)[0].tolist())
        fig, ax = plt.subplots(figsize=(4.5,4.5),constrained_layout=True)
        ax.imshow(image)
        vmax = max(1e-8,float(np.abs(cam).max()))
        ax.imshow(cam,cmap="RdBu_r",alpha=.5,vmin=-vmax,vmax=vmax,
                  extent=(0,state["size"],state["size"],0),interpolation="bilinear")
        ax.set_title("Signed class activation map\nQualitative diagnostic, not proof of manipulation",fontsize=10)
        ax.axis("off")
        fig.savefig(cam_path,dpi=150)
        plt.close(fig)
    return result
