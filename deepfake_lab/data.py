"""Explicit manifests, leakage checks and label-independent image transformations."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset

SPLITS = ("train", "val", "cal", "test", "external")
CONDITIONS = ("clean", "jpeg45", "jpeg20", "resize50", "blur1")
FIELDS = ("sample_id", "path", "label", "clip_id", "group_id", "split",
          "source", "method", "origin_ids", "identity_ids")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    path: Path
    relative_path: str
    label: int
    clip_id: str
    group_id: str
    split: str
    source: str
    method: str
    origin_ids: tuple[str, ...]
    identity_ids: tuple[str, ...]


def load_manifest(path: str | Path) -> list[Sample]:
    path = Path(path).resolve()
    root = path.parent
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing manifest columns: {sorted(missing)}")
        samples = []
        for r in reader:
            if not all(r[k].strip() for k in FIELDS if k != "identity_ids"):
                raise ValueError("Every field except identity_ids must be nonempty")
            rel = Path(r["path"])
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Image paths must stay beneath the manifest folder")
            resolved = (root / rel).resolve()
            if not resolved.is_relative_to(root):
                raise ValueError("Image path escapes manifest folder")
            label = int(r["label"])
            if label not in (0, 1) or r["split"] not in SPLITS:
                raise ValueError("Labels must be 0/1 and splits must be explicit")
            ids = []
            for key in ("origin_ids", "identity_ids"):
                value = json.loads(r[key] or "[]")
                if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
                    raise ValueError(f"{key} must be a JSON array of nonempty strings")
                ids.append(tuple(sorted(set(value))))
            if not ids[0]:
                raise ValueError("origin_ids must identify all known source/donor videos")
            samples.append(Sample(r["sample_id"], resolved, rel.as_posix(), label,
                                  r["clip_id"], r["group_id"], r["split"], r["source"],
                                  r["method"], ids[0], ids[1]))
    if not samples:
        raise ValueError("Manifest is empty")
    return samples


def pixel_hash(image: Image.Image) -> str:
    image = ImageOps.exif_transpose(image).convert("RGB")
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def audit(samples: list[Sample], require_training: bool = True) -> dict:
    """Reject supplied dependency/identity overlap and exact decoded-pixel duplicates.

    Metadata cannot establish unknown identities or detect all visual near-duplicates.
    All identities/origins must be namespaced across datasets by the data preparer.
    """
    seen_samples, seen_paths, hashes = set(), set(), {}
    tokens: dict[tuple[str, str], tuple[str, str]] = {}
    clips: dict[str, tuple] = {}
    digest = hashlib.sha256()
    for s in samples:
        if s.sample_id in seen_samples or s.path in seen_paths:
            raise ValueError("Duplicate sample_id or image path")
        seen_samples.add(s.sample_id)
        seen_paths.add(s.path)
        for kind, values in (("clip", (s.clip_id,)), ("group", (s.group_id,)),
                             ("origin", s.origin_ids), ("identity", s.identity_ids)):
            for value in values:
                key = (kind, value)
                if key in tokens and tokens[key][0] != s.split:
                    raise ValueError(f"Cross-split {kind} leakage: {value}")
                # Origins and identities also need the same bootstrap/dependency group.
                if key in tokens and tokens[key][1] != s.group_id:
                    raise ValueError(f"Related {kind} values must share group_id: {value}")
                tokens[key] = (s.split, s.group_id)
        clip_meta = (s.label, s.split, s.group_id, s.source, s.method,
                     s.origin_ids, s.identity_ids)
        if s.clip_id in clips and clips[s.clip_id] != clip_meta:
            raise ValueError(f"Inconsistent clip metadata: {s.clip_id}")
        clips[s.clip_id] = clip_meta
        with Image.open(s.path) as im:
            im.load()
            if min(im.size) < 16:
                raise ValueError(f"Image too small: {s.sample_id}")
            h = pixel_hash(im)
        if h in hashes:
            raise ValueError(f"Duplicate decoded pixels: {s.sample_id}, {hashes[h]}")
        hashes[h] = s.sample_id
        digest.update(json.dumps([s.sample_id, h, s.label, s.clip_id, s.group_id,
                                  s.split, s.source, s.method, s.origin_ids,
                                  s.identity_ids], sort_keys=True).encode())
    counts = {}
    for split in SPLITS:
        subset = [s for s in samples if s.split == split]
        if not subset:
            continue
        clip_subset = {s.clip_id: s for s in subset}
        counts[split] = {"frames": len(subset), "clips": len(clip_subset),
                         "groups": len({s.group_id for s in subset}),
                         "clip_labels": dict(Counter(s.label for s in clip_subset.values()))}
        if {s.label for s in subset} != {0, 1}:
            raise ValueError(f"Both labels required in {split}")
    if require_training and any(split not in counts for split in SPLITS[:4]):
        raise ValueError("Training needs train, val, cal and test splits")
    source_labels = defaultdict(set)
    for s in samples:
        source_labels[s.source].add(s.label)
    return {"counts": counts, "manifest_and_pixels_sha256": digest.hexdigest(),
            "identity_metadata_fraction": sum(bool(s.identity_ids) for s in samples) / len(samples),
            "single_label_sources": sorted(k for k, v in source_labels.items() if len(v) == 1),
            "checks": ["explicit splits", "dependency groups", "supplied origins and identities",
                       "consistent clip metadata", "unique decoded pixels"],
            "limitations": ["No automatic identity recognition or near-duplicate search",
                            "Correct source/donor metadata remains the preparer's responsibility"]}


def transform(image: Image.Image, size: int, condition: str = "clean") -> Image.Image:
    """Common resize first, then one controlled degradation, for both labels."""
    image = ImageOps.exif_transpose(image).convert("RGB").resize(
        (size, size), Image.Resampling.BILINEAR)
    if condition.startswith("jpeg"):
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=int(condition[4:]), subsampling=2)
        with Image.open(io.BytesIO(buf.getvalue())) as decoded:
            return decoded.convert("RGB").copy()
    if condition == "resize50":
        return image.resize((max(1, size // 2),) * 2, Image.Resampling.BILINEAR).resize(
            (size, size), Image.Resampling.BILINEAR)
    if condition == "blur1":
        return image.filter(ImageFilter.GaussianBlur(radius=1.0))
    if condition != "clean":
        raise ValueError(f"Unknown condition: {condition}")
    return image


def to_tensor(image: Image.Image) -> torch.Tensor:
    # Buffer conversion supports older PyTorch builds with a newer NumPy install.
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
    return torch.frombuffer(bytearray(array.tobytes()), dtype=torch.float32).reshape(
        array.shape).clone()


class Frames(Dataset):
    def __init__(self, samples: list[Sample], size: int, condition="clean", augment=False):
        self.samples, self.size, self.condition, self.augment = samples, size, condition, augment
        by_clip = Counter(s.clip_id for s in samples)
        self.weights = [1.0 / by_clip[s.clip_id] for s in samples]
        scale = len(samples) / len(by_clip) if by_clip else 1
        self.weights = [v * scale for v in self.weights]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        condition = self.condition
        if self.augment:
            # JPEG20 and blur remain outside training augmentation.
            condition = ("clean", "jpeg45", "resize50")[int(torch.randint(3, ()).item())]
        with Image.open(s.path) as im:
            im = transform(im, self.size, condition)
        if self.augment and torch.rand(()).item() < .5:
            im = ImageOps.mirror(im)
        return to_tensor(im), float(s.label), self.weights[idx]
