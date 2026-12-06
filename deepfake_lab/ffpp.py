"""Build metadata for an already-authorized FaceForensics++ download.

No dataset requests or terms acceptance are automated here.
"""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .data import FIELDS


def make_video_csv(root, split_dir, output, compression="c23", methods=("Deepfakes",)):
    root, split_dir, output = Path(root).resolve(), Path(split_dir).resolve(), Path(output).resolve()
    if output.parent != root:
        raise ValueError("Put the video CSV directly inside the dataset root for relative paths")
    if output.exists():
        raise ValueError("Refusing to overwrite an existing video CSV")
    parent, split_of = {}, {}

    def find(x):
        parent.setdefault(x,x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a,b):
        aa,bb=find(a),find(b)
        parent[max(aa,bb)]=min(aa,bb)

    split_hashes = {}
    for split in ("train","val","test"):
        p = split_dir / f"{split}.json"
        pairs=json.loads(p.read_text(encoding="utf-8"))
        split_hashes[split]=hashlib.sha256(p.read_bytes()).hexdigest()
        for pair in pairs:
            if not isinstance(pair,list) or len(pair) != 2 or not all(isinstance(v,str) for v in pair):
                raise ValueError("Official split files must contain pairs of video-ID strings")
            a,b=pair
            for value in (a,b):
                if value in split_of and split_of[value] != split:
                    raise ValueError("An original video appears in multiple official splits")
                split_of[value]=split
            union(a,b)
    clips=[]
    original_dir=root/"original_sequences"/"youtube"/compression/"videos"
    for p in sorted(original_dir.glob("*.mp4")):
        if p.stem not in split_of:
            raise ValueError(f"Original video missing from split metadata: {p.name}")
        clips.append((p,0,"original",[p.stem]))
    if not clips:
        raise ValueError(f"No originals found under {original_dir}")
    for method in methods:
        files=sorted((root/"manipulated_sequences"/method/compression/"videos").glob("*.mp4"))
        if not files:
            raise ValueError(f"No local videos for requested manipulation method: {method}")
        for p in files:
            ids=p.stem.split("_")
            if len(ids)!=2 or any(v not in split_of for v in ids):
                raise ValueError(f"Cannot determine both source/donor IDs for {p.name}")
            union(*ids)
            clips.append((p,1,method,ids))
    components=defaultdict(list)
    for video_id in split_of:
        components[find(video_id)].append(video_id)
    assignments={}
    for component,ids in components.items():
        official={split_of[v] for v in ids}
        if len(official)!=1:
            raise ValueError("A source/donor component crosses official splits")
        split=next(iter(official))
        if split == "val":
            # Hold out half of the official validation dependency groups for calibration.
            key=",".join(sorted(ids))
            split="cal" if int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%2 else "val"
        assignments[component]=split
    rows=[]
    for p,label,method,ids in clips:
        component=find(ids[0])
        group="ffpp:component:"+hashlib.sha256(",".join(sorted(components[component])).encode()).hexdigest()[:16]
        rows.append(dict(path=p.relative_to(root).as_posix(),label=label,
                         clip_id=f"ffpp:{method}:{p.stem}",group_id=group,
                         split=assignments[component],source="FaceForensics++",method=method,
                         origin_ids=json.dumps([f"ffpp:original:{v}" for v in sorted(ids)]),identity_ids="[]"))
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=[k for k in FIELDS if k!="sample_id"])
        writer.writeheader(); writer.writerows(rows)
    (output.with_suffix(".provenance.json")).write_text(json.dumps({
        "compression":compression,"methods":list(methods),"split_files_sha256":split_hashes,
        "original_clip_count":sum(r["label"]==0 for r in rows),
        "manipulated_clip_count":sum(r["label"]==1 for r in rows),
        "identity_disjoint":False,
        "limitation":"Groups preserve supplied original/donor IDs, not unknown human or YouTube-source identities"},indent=2),encoding="utf-8")
    return output
