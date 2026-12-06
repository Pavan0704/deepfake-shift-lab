"""Procedural functional fixtures and extraction from user-authorized local videos."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import FIELDS, audit, load_manifest, pixel_hash


def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def make_demo(root, groups=48, seed=704):
    """NOT a deepfake dataset. Geometric shapes with a deliberate patch shortcut."""
    root = Path(root)
    if groups < 20:
        raise ValueError("Use at least 20 fixture groups")
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Refusing to overwrite nonempty data folder: {root}")
    (root / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(groups)
    boundaries = (int(.60*groups), int(.75*groups), int(.85*groups))
    assignments = {}
    for rank, g in enumerate(order):
        assignments[int(g)] = ("train" if rank < boundaries[0] else "val"
                               if rank < boundaries[1] else "cal" if rank < boundaries[2] else "test")
    rows = []
    for g in range(groups):
        base_color = rng.integers(80, 190, size=3)
        yy, xx = np.mgrid[:96, :96]
        background = rng.uniform(20, 70, size=3)
        radius = rng.uniform(23, 31)
        cx, cy = rng.uniform(44, 52, size=2)
        ellipse = ((xx-cx)/radius)**2 + ((yy-cy)/(radius*1.2))**2 < 1
        for label in (0, 1):
            for frame in range(2):
                array = np.zeros((96, 96, 3)) + background
                array[ellipse] = base_color
                array += rng.normal(0, 4, size=array.shape)
                if label:
                    # Obvious diagnostic signal; not an actual face-manipulation method.
                    patch = ((xx//2 + yy//2) % 2)*85 - 42
                    inside = (xx > cx-11) & (xx < cx+11) & (yy > cy-10) & (yy < cy+10)
                    array[inside] += patch[inside, None]
                im = Image.fromarray(np.uint8(np.clip(array, 0, 255)))
                draw = ImageDraw.Draw(im)
                draw.ellipse((cx-13, cy-8, cx-8, cy-3), fill=(35,35,35))
                draw.ellipse((cx+8, cy-8, cx+13, cy-3), fill=(35,35,35))
                sid = f"fixture_{g:04d}_{label}_{frame}"
                rel = f"images/{sid}.png"
                im.save(root / rel)
                rows.append(dict(sample_id=sid, path=rel, label=label,
                                 clip_id=f"fixture:{g}:{label}", group_id=f"fixture:{g}",
                                 split=assignments[g], source="procedural_fixture",
                                 method="checker_patch_fixture" if label else "pristine_fixture",
                                 origin_ids=json.dumps([f"fixture:origin:{g}"]),
                                 identity_ids=json.dumps([f"fixture:shape:{g}"])))
    write_rows(root / "manifest.csv", rows)
    (root / "dataset.json").write_text(json.dumps({
        "kind": "procedural_smoke", "name": "Geometric diagnostic fixtures",
        "seed": seed, "groups": groups,
        "rights_note": "Generated geometric shapes; no photographs or real identities",
        "warning": "NOT REAL DEEPFAKES. Metrics establish pipeline execution only.",
        "split_policy": "disjoint generated shape groups; paired labels remain together"
    }, indent=2), encoding="utf-8")
    return root / "manifest.csv"


def extract_videos(video_csv, output, frames=8, already_cropped=False, margin=.20):
    """Uniform frame sampling; optional largest-face Haar crop for both labels.

    No automatic face identity inference or source/donor reconstruction is performed.
    User must supply those dependencies in the CSV before training.
    """
    import cv2
    video_csv, output = Path(video_csv).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Extraction output must be a new empty directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir()
    with video_csv.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = set(FIELDS) - {"sample_id", "identity_ids"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Video CSV needs these fields: {sorted(required)}")
        videos = list(reader)
    if frames < 1:
        raise ValueError("frames must be positive")
    cascade = None
    if not already_cropped:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if cascade.empty():
            raise RuntimeError("OpenCV Haar detector was unavailable")
    rows, skipped, seen_pixels = [], [], set()
    for r in videos:
        rel = Path(r["path"])
        path = (video_csv.parent / rel).resolve()
        if rel.is_absolute() or not path.is_relative_to(video_csv.parent):
            raise ValueError("Video paths must stay beneath CSV folder")
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or total < 1:
            cap.release()
            raise ValueError(f"Cannot decode video: {rel}")
        for frame in np.unique(np.linspace(0, total-1, min(frames, total)).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
            ok, bgr = cap.read()
            if not ok:
                skipped.append({"clip_id": r["clip_id"], "frame": int(frame), "reason": "decode"})
                continue
            if cascade is not None:
                boxes = cascade.detectMultiScale(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
                                                 scaleFactor=1.1, minNeighbors=5, minSize=(24,24))
                if len(boxes) == 0:
                    skipped.append({"clip_id": r["clip_id"], "frame": int(frame), "reason": "no_face"})
                    continue
                x, y, w, h = max(boxes, key=lambda b: b[2]*b[3])
                dx, dy = int(margin*w), int(margin*h)
                bgr = bgr[max(0,y-dy):min(bgr.shape[0],y+h+dy),
                          max(0,x-dx):min(bgr.shape[1],x+w+dx)]
            sid = hashlib.sha256(f'{r["clip_id"]}:{frame}'.encode()).hexdigest()[:24]
            img_path = f"images/{sid}.png"
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            content_hash = pixel_hash(image)
            if content_hash in seen_pixels:
                skipped.append({"clip_id":r["clip_id"],"frame":int(frame),"reason":"duplicate_pixels"})
                continue
            seen_pixels.add(content_hash)
            image.save(output / img_path)
            rows.append({**{k:r.get(k, "[]" if k == "identity_ids" else "")
                            for k in FIELDS}, "sample_id":sid, "path":img_path})
        cap.release()
    write_rows(output / "manifest.csv", rows)
    (output / "extraction.json").write_text(json.dumps({"frames_per_clip":frames,
        "detector":"already cropped" if already_cropped else "OpenCV Haar largest frontal face",
        "margin":margin, "skipped_frames":skipped,
        "video_csv_sha256":hashlib.sha256(video_csv.read_bytes()).hexdigest()}, indent=2), encoding="utf-8")
    result = audit(load_manifest(output / "manifest.csv"))
    # Do not silently call unidentified local images a verified research dataset.
    (output / "dataset.json").write_text(json.dumps({"kind":"unverified_local",
        "name":"EDIT: authorized dataset name/version", "source_url":"EDIT: original dataset URL",
        "rights_note":"EDIT: access approval and applicable dataset terms",
        "split_policy":"EDIT: official splits and origin/identity grouping procedure",
        "audit":result}, indent=2), encoding="utf-8")
    return output / "manifest.csv"
