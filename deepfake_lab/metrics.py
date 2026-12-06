"""Calibration fitted on cal only, clip metrics and group bootstrap intervals."""

from collections import defaultdict

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score, roc_auc_score)


def aggregate(samples, logits):
    if len(samples) != len(logits) or not np.isfinite(logits).all():
        raise ValueError("Every sample needs exactly one finite logit")
    clips = defaultdict(list)
    for s, z in zip(samples, logits):
        clips[s.clip_id].append((s, float(z)))
    result = []
    for clip_id in sorted(clips):
        entries = clips[clip_id]
        s = entries[0][0]
        result.append({"clip_id": clip_id, "group_id": s.group_id, "label": s.label,
                       "source": s.source, "method": s.method, "frames": len(entries),
                       "logit": float(np.mean([z for _, z in entries]))})
    return result


def fit_calibration(labels, logits, coverage=.8):
    labels, logits = np.asarray(labels), np.asarray(logits, dtype=float)
    if set(labels) != {0, 1}:
        raise ValueError("Calibration requires both labels")
    def nll(log_t):
        z = logits / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - labels * z))
    fit = minimize_scalar(nll, bounds=(np.log(.05), np.log(20)), method="bounded")
    temperature = float(np.exp(fit.x))
    p = expit(logits / temperature)
    # Include 'predict none positive' as well as all possible score cut points.
    candidates = np.unique(np.r_[0., p, np.nextafter(p.max(), np.inf)])
    best = max(candidates, key=lambda t: (balanced_accuracy_score(labels, p >= t),
                                          -abs(float(t) - .5), -float(t)))
    confidence = np.maximum(p, 1 - p)
    reject_below = float(np.quantile(confidence, 1 - coverage, method="lower"))
    return {"temperature": temperature, "decision_threshold": float(best),
            "reject_below": reject_below, "target_calibration_coverage": coverage,
            "calibration_clips": len(labels), "fit_split": "cal",
            "note": "Softmax/sigmoid confidence is not a verified authenticity probability"}


def evaluate(labels, logits, calibration):
    labels, logits = np.asarray(labels), np.asarray(logits, dtype=float)
    p = expit(logits / calibration["temperature"])
    pred = p >= calibration["decision_threshold"]
    fixed = p >= .5
    confidence = np.maximum(p, 1-p)
    # Reject when a calibrated-threshold class disagrees with the confident argmax.
    accepted = (confidence >= calibration["reject_below"]) & (pred == fixed)
    ece = 0.
    edges = np.linspace(0, 1, 11)
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        mask = (p >= a) & ((p < b) if i < 9 else (p <= b))
        if mask.any():
            ece += float(mask.mean() * abs(p[mask].mean() - labels[mask].mean()))
    positives, negatives = labels == 1, labels == 0
    auc = float(roc_auc_score(labels, p)) if len(set(labels)) == 2 else None
    z = logits / calibration["temperature"]
    return {"clips": len(labels), "positive_clips": int(positives.sum()),
            "negative_clips": int(negatives.sum()), "roc_auc": auc,
            "average_precision": float(average_precision_score(labels, p)) if positives.any() else None,
            "balanced_accuracy": float(balanced_accuracy_score(labels, pred)) if auc is not None else None,
            "accuracy": float(accuracy_score(labels, pred)),
            "f1": float(f1_score(labels, pred, zero_division=0)),
            "fixed_05_balanced_accuracy": float(balanced_accuracy_score(labels, fixed)) if auc is not None else None,
            "false_positive_rate": float(pred[negatives].mean()) if negatives.any() else None,
            "true_positive_rate": float(pred[positives].mean()) if positives.any() else None,
            "nll": float(np.mean(np.logaddexp(0, z) - labels * z)),
            "brier": float(np.mean((p-labels)**2)), "ece_10_bins": ece,
            "coverage": float(accepted.mean()),
            "selective_risk": float((pred[accepted] != labels[accepted]).mean()) if accepted.any() else None,
            "accepted_clips": int(accepted.sum())}, p, accepted


def group_auc_interval(clips, probabilities, seed=1337, repetitions=200):
    groups = sorted({c["group_id"] for c in clips})
    if len(groups) < 2:
        return {"low": None, "high": None, "valid_resamples": 0}
    by_group = {g: [i for i, c in enumerate(clips) if c["group_id"] == g] for g in groups}
    labels = np.asarray([c["label"] for c in clips])
    rng, values = np.random.default_rng(seed), []
    for _ in range(repetitions):
        idx = [i for g in rng.choice(groups, size=len(groups), replace=True) for i in by_group[g]]
        if len(set(labels[idx])) == 2:
            values.append(roc_auc_score(labels[idx], np.asarray(probabilities)[idx]))
    return {"low": float(np.quantile(values, .025)) if values else None,
            "high": float(np.quantile(values, .975)) if values else None,
            "valid_resamples": len(values), "unit": "dependency group", "groups": len(groups)}
