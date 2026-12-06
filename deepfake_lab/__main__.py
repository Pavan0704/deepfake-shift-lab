import argparse
import json
from pathlib import Path

from .data import audit, load_manifest
from .experiment import run
from .prepare import extract_videos, make_demo


def main():
    parser = argparse.ArgumentParser(description="Deepfake Shift Lab: explicit datasets and evaluation")
    sub = parser.add_subparsers(dest="command",required=True)
    demo = sub.add_parser("demo",help="Run procedural functional fixtures; not real deepfakes")
    demo.add_argument("--data",default="data/demo")
    demo.add_argument("--groups",type=int,default=48)
    exp = sub.add_parser("run",help="Train/evaluate a prepared, audited manifest")
    exp.add_argument("--manifest",required=True)
    exp.add_argument("--benchmark",action="store_true",help="Refuse procedural data")
    for p in (demo,exp):
        p.add_argument("--output",required=True)
        p.add_argument("--epochs",type=int,default=10 if p is exp else 2)
        p.add_argument("--seeds",type=int,nargs="+",default=[11,23,37] if p is exp else [11,23])
        p.add_argument("--size",type=int,default=96 if p is exp else 64)
        p.add_argument("--batch-size",type=int,default=32)
        p.add_argument("--threads",type=int,default=4)
    aud = sub.add_parser("audit",help="Validate splits, provenance grouping and duplicate pixels")
    aud.add_argument("--manifest",required=True)
    prepare = sub.add_parser("prepare-videos",help="Extract frames from authorized local videos")
    prepare.add_argument("--video-csv",required=True)
    prepare.add_argument("--output",required=True)
    prepare.add_argument("--frames",type=int,default=8)
    prepare.add_argument("--already-face-cropped",action="store_true")
    ffpp = sub.add_parser("prepare-ffpp",help="Create video CSV for an authorized local FaceForensics++ download")
    ffpp.add_argument("--root",required=True)
    ffpp.add_argument("--splits",required=True)
    ffpp.add_argument("--output",required=True)
    ffpp.add_argument("--compression",default="c23",choices=["raw","c23","c40"])
    ffpp.add_argument("--methods",nargs="+",default=["Deepfakes"],
                      choices=["Deepfakes","Face2Face","FaceSwap","NeuralTextures","FaceShifter"])
    pred = sub.add_parser("predict",help="Score one face crop using a local checkpoint")
    pred.add_argument("--image",required=True)
    pred.add_argument("--checkpoint",required=True)
    pred.add_argument("--cam",help="Optional signed class activation map PNG")
    args = parser.parse_args()
    if args.command in ("demo","run"):
        if args.command == "demo":
            root = Path(args.data)
            if (root / "manifest.csv").exists():
                metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
                if metadata.get("kind") != "procedural_smoke" or metadata.get("groups") != args.groups:
                    raise ValueError("Existing demo metadata differs; choose a fresh --data folder")
                manifest = root / "manifest.csv"
            else:
                manifest = make_demo(root,args.groups)
        else:
            manifest = args.manifest
        run(manifest,args.output,epochs=args.epochs,seeds=args.seeds,size=args.size,
            batch_size=args.batch_size,threads=args.threads,benchmark=getattr(args,"benchmark",False))
    elif args.command == "audit":
        print(json.dumps(audit(load_manifest(args.manifest)),indent=2))
    elif args.command == "prepare-videos":
        print(extract_videos(args.video_csv,args.output,args.frames,args.already_face_cropped))
    elif args.command == "prepare-ffpp":
        from .ffpp import make_video_csv
        print(make_video_csv(args.root,args.splits,args.output,args.compression,args.methods))
    elif args.command == "predict":
        from .inference import predict
        print(json.dumps(predict(args.image,args.checkpoint,args.cam),indent=2))


if __name__ == "__main__":
    main()
