"""Fixed-protocol experiments. No test-set tuning, pretrained weights or downloads."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from PIL import Image
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .data import CONDITIONS, Frames, audit, load_manifest, transform
from .metrics import aggregate, evaluate, fit_calibration, group_auc_interval
from .models import SmallCNN, frequency_features


def seed_all(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def frame_logits(model, samples, size, condition="clean", batch_size=32):
    model.eval()
    logits = []
    with torch.no_grad():
        for x, _, _ in DataLoader(Frames(samples,size,condition),batch_size=batch_size):
            logits.extend(model(x).tolist())
    return np.asarray(logits)


def train_cnn(train, val, size, epochs, batch_size, seed, augmented, out, threads):
    seed_all(seed, threads)
    model = SmallCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss(reduction="none")
    loader = DataLoader(Frames(train,size,augment=augmented),batch_size=batch_size,
                        shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    history, best_auc, best_epoch, best_state = [], -1., 0, None
    from sklearn.metrics import roc_auc_score
    for epoch in range(1, epochs+1):
        model.train()
        total_loss, count = 0., 0
        for x, y, weights in loader:
            optimizer.zero_grad()
            loss = (criterion(model(x), y.float()) * weights.float()).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*len(y)
            count += len(y)
        clips = aggregate(val, frame_logits(model,val,size,batch_size=batch_size))
        auc = float(roc_auc_score([c["label"] for c in clips], [c["logit"] for c in clips]))
        history.append({"epoch":epoch,"training_weighted_bce":total_loss/count,"validation_clip_auc":auc})
        if auc > best_auc:  # earliest epoch wins ties
            best_auc, best_epoch = auc, epoch
            best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    write_json(out, {"history":history,"selected_epoch":best_epoch,
                     "selection_split":"val","selection_metric":"clip ROC-AUC"})
    return model, best_epoch


def make_features(samples, size, condition):
    values = []
    for s in samples:
        with Image.open(s.path) as im:
            values.append(frequency_features(transform(im, size, condition)))
    return np.stack(values)


def run(manifest, output, epochs=10, seeds=(11,23,37), size=96, batch_size=32,
        threads=4, benchmark=False):
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    if epochs < 1 or size < 32 or batch_size < 1 or threads < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid run settings")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to overwrite existing results: {output}")
    samples = load_manifest(manifest)
    audit_result = audit(samples)
    metadata_file = manifest.parent / "dataset.json"
    if not metadata_file.is_file():
        raise ValueError("dataset.json must describe provenance and kind")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    kind = metadata.get("kind")
    if kind not in ("procedural_smoke", "real_authorized"):
        raise ValueError("Verify dataset provenance/rights and set kind=real_authorized in dataset.json")
    if benchmark and kind != "real_authorized":
        raise ValueError("A procedural fixture cannot be reported as a deepfake benchmark")
    if kind == "real_authorized" and any(not metadata.get(k) or "EDIT:" in metadata[k]
                                         for k in ("name","source_url","rights_note","split_policy")):
        raise ValueError("Real-data metadata needs a name, source URL, rights note and split policy")
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    split = {k:[s for s in samples if s.split == k] for k in ("train","val","cal","test","external")}
    write_json(output / "audit.json", audit_result)
    config = {"epochs":epochs,"seeds":list(seeds),"image_size":size,"batch_size":batch_size,
              "threads":threads,"dataset":metadata,"protocol":"PROTOCOL.md",
              "python":sys.version,"platform":platform.platform(),"torch":torch.__version__,
              "numpy":np.__version__,"sklearn":sklearn.__version__,
              "evaluation_unit":"clip: mean frame logit", "conditions":list(CONDITIONS),
              "training_augmentations":["clean","jpeg45","resize50","horizontal flip"],
              "cpu_only":True,"learning_rate":.001,"weight_decay":.0001}
    project = Path(__file__).resolve().parents[1]
    config["source_sha256"] = {p.relative_to(project).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*sorted((project / "deepfake_lab").glob("*.py")), project / "PROTOCOL.md"] if p.exists()}
    write_json(output / "config.json",config)
    start = time.perf_counter()
    report, predictions, calibration_records = [], [], {}

    def score(name, seed, predict_fn):
        cal_clips = aggregate(split["cal"], predict_fn(split["cal"],"clean"))
        labels, logits = [c["label"] for c in cal_clips], [c["logit"] for c in cal_clips]
        calibration = fit_calibration(labels, logits)
        calibration_records[f"{name}_{seed}"] = calibration
        for split_name in ("test","external"):
            if not split[split_name]:
                continue
            for condition in CONDITIONS:
                clips = aggregate(split[split_name],predict_fn(split[split_name],condition))
                metrics, p, accepted = evaluate([c["label"] for c in clips],
                                                [c["logit"] for c in clips],calibration)
                raw, _, _ = evaluate([c["label"] for c in clips],[c["logit"] for c in clips],
                                    {"temperature":1.,"decision_threshold":.5,"reject_below":0.})
                metrics.update({"model":name,"seed":seed,"split":split_name,"condition":condition,
                                "raw_nll":raw["nll"],"raw_brier":raw["brier"],
                                "raw_ece_10_bins":raw["ece_10_bins"]})
                metrics["auc_group_bootstrap_95"] = group_auc_interval(clips,p)
                report.append(metrics)
                for c, probability, keep in zip(clips,p,accepted):
                    predictions.append({**c,"model":name,"seed":seed,"split":split_name,
                        "condition":condition,"score_fake":float(probability),
                        "predicted_label":int(probability >= calibration["decision_threshold"]),
                        "accepted":bool(keep)})
        return calibration

    train_clips = {s.clip_id:s for s in split["train"]}
    prior = float(np.mean([s.label for s in train_clips.values()]))
    prior_logit = float(np.log(prior / (1-prior)))
    score("training_prior",0,lambda ss,c: np.full(len(ss),prior_logit))
    baseline = make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=0))
    frame_data = Frames(split["train"],size)
    baseline.fit(make_features(split["train"],size,"clean"), [s.label for s in split["train"]],
                 standardscaler__sample_weight=np.asarray(frame_data.weights),
                 logisticregression__sample_weight=np.asarray(frame_data.weights))
    score("frequency_logistic",0,lambda ss,c: baseline.decision_function(make_features(ss,size,c)))
    # Save portable coefficients, not executable pickle files.
    write_json(checkpoints / "frequency_logistic.json", {
        "size":size,"dataset_kind":kind,"mean":baseline[0].mean_.tolist(),"scale":baseline[0].scale_.tolist(),
        "coef":baseline[1].coef_[0].tolist(),"intercept":float(baseline[1].intercept_[0]),
        "calibration":calibration_records["frequency_logistic_0"]})
    for augmented in (False,True):
        name = "cnn_augmented" if augmented else "cnn_clean"
        for seed in seeds:
            print(f"Training {name}, seed {seed}",flush=True)
            model, selected_epoch = train_cnn(split["train"],split["val"],size,epochs,batch_size,
                seed,augmented,output / f"{name}_{seed}_history.json",threads)
            calibration = score(name,seed,lambda ss,c: frame_logits(model,ss,size,c,batch_size))
            torch.save({"state_dict":model.state_dict(),"size":size,"calibration":calibration,
                        "model":name,"seed":seed,"selected_epoch":selected_epoch,
                        "dataset_kind":kind},checkpoints / f"{name}_{seed}.pt")
    write_json(output / "calibration.json",calibration_records)
    with (output / "predictions.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    summary = {"dataset_kind":kind,"real_deepfake_benchmark_run":kind == "real_authorized",
               "warning":"Procedural pipeline check only; not evidence of deepfake accuracy" if kind == "procedural_smoke"
                         else "Dataset-specific results; not a universal authenticity detector",
               "elapsed_seconds":time.perf_counter()-start,"metrics":report}
    write_json(output / "summary.json",summary)
    make_report(output,summary)
    print(f"Saved {len(report)} evaluations to {output}",flush=True)
    return summary


def make_report(output, summary):
    report = summary["metrics"]
    models = list(dict.fromkeys(r["model"] for r in report))
    fig, axes = plt.subplots(1,2,figsize=(11,4.1),constrained_layout=True)
    for name in models:
        values = [[r["roc_auc"] for r in report if r["model"]==name and r["condition"]==c
                   and r["split"]=="test"] for c in CONDITIONS]
        mean = [np.mean(v) for v in values]
        std = [np.std(v,ddof=1) if len(v)>1 else 0 for v in values]
        axes[0].errorbar(CONDITIONS,mean,yerr=std,marker="o",capsize=3,label=name)
        axes[1].plot(CONDITIONS,[np.mean([r["coverage"] for r in report
            if r["model"]==name and r["condition"]==c and r["split"]=="test"])
            for c in CONDITIONS],marker="o",label=name)
    axes[0].set_ylabel("Clip ROC-AUC, mean and seed SD")
    axes[1].set_ylabel("Accepted clip fraction")
    for ax in axes:
        ax.set_ylim(-.03,1.03)
        ax.tick_params(axis="x",rotation=25)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,loc="best")
    fig.suptitle("PROCEDURAL SMOKE TEST - NOT DEEPFAKE RESULTS" if summary["dataset_kind"]=="procedural_smoke"
                 else "Image-degradation evaluation; external data reported separately")
    fig.savefig(output / "robustness.png",dpi=160)
    plt.close(fig)
    lines = ["# Execution report", "", summary["warning"], "",
             "Evaluation unit: clip, formed by averaging frame logits. The table uses the test split.",
             "Seed SD is descriptive training variation. Per-run group-bootstrap intervals are in summary.json.",
             "", "| Model | Condition | Clip AUC mean | Seed SD | Balanced accuracy | Coverage |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name in models:
        for c in CONDITIONS:
            rs = [r for r in report if r["model"]==name and r["condition"]==c and r["split"]=="test"]
            auc = [r["roc_auc"] for r in rs]
            lines.append(f"| {name} | {c} | {np.mean(auc):.3f} | {np.std(auc,ddof=1) if len(auc)>1 else 0:.3f} | "
                         f"{np.mean([r['balanced_accuracy'] for r in rs]):.3f} | {np.mean([r['coverage'] for r in rs]):.3f} |")
    lines += ["", "![Image-degradation diagnostics](robustness.png)", "",
              "No pretrained detector, face identity recognition, temporal model or unseen-generator guarantee.",
              "Thresholds and temperature are fitted on clean calibration clips only; test shifts receive no refitting.",
              "Consult PROTOCOL.md before interpreting values. Procedural fixture numbers must never be used as deepfake-detection achievements."]
    (output / "REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
