"""Tests target failure modes that would invalidate an experimental claim."""

import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from deepfake_lab.data import CONDITIONS, audit, load_manifest, to_tensor, transform
from deepfake_lab.metrics import aggregate, evaluate, fit_calibration, group_auc_interval
from deepfake_lab.models import SmallCNN, frequency_features
from deepfake_lab.prepare import make_demo


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.manifest = make_demo(Path(cls.temp.name)/"fixtures",groups=20)
        cls.samples = load_manifest(cls.manifest)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_valid_fixture_groups_are_disjoint(self):
        result = audit(self.samples)
        self.assertEqual(set(result["counts"]),{"train","val","cal","test"})
        self.assertEqual(result["counts"]["train"]["frames"],48)

    def test_same_clip_cannot_cross_splits(self):
        changed = [replace(self.samples[0],split="external"),*self.samples[1:]]
        with self.assertRaisesRegex(ValueError,"Cross-split"):
            audit(changed)

    def test_donor_video_cannot_cross_splits(self):
        a = self.samples[0]
        b = next(s for s in self.samples if s.split != a.split)
        changed = [replace(s,origin_ids=(a.origin_ids[0],)) if s == b else s for s in self.samples]
        with self.assertRaisesRegex(ValueError,"Cross-split origin"):
            audit(changed)

    def test_identity_cannot_cross_splits(self):
        a = self.samples[0]
        b = next(s for s in self.samples if s.split != a.split)
        changed = [replace(s,identity_ids=a.identity_ids) if s == b else s for s in self.samples]
        with self.assertRaisesRegex(ValueError,"Cross-split identity"):
            audit(changed)

    def test_related_clips_share_bootstrap_group(self):
        a = self.samples[0]
        changed = [replace(s,group_id="wrong") if s.clip_id == a.clip_id else s for s in self.samples]
        with self.assertRaisesRegex(ValueError,"Related origin"):
            audit(changed)

    def test_duplicate_decoded_pixels_rejected(self):
        a = self.samples[0]
        path = a.path.parent / "duplicate.png"
        with Image.open(a.path) as im:
            im.save(path)
        duplicate = replace(a,path=path,sample_id="duplicate",clip_id="duplicate")
        with self.assertRaisesRegex(ValueError,"Duplicate decoded pixels"):
            audit([*self.samples,duplicate])

    def test_mixed_labels_in_clip_rejected(self):
        changed = [replace(self.samples[0],label=1-self.samples[0].label),*self.samples[1:]]
        with self.assertRaisesRegex(ValueError,"Inconsistent clip metadata"):
            audit(changed)

    def test_path_escape_rejected(self):
        with self.manifest.open(newline="",encoding="utf-8") as f:
            reader=csv.DictReader(f)
            fieldnames=reader.fieldnames
            rows=list(reader)
        rows[0]["path"]="../outside.png"
        path=self.manifest.parent/"bad.csv"
        with path.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fieldnames)
            w.writeheader(); w.writerows(rows)
        with self.assertRaisesRegex(ValueError,"beneath"):
            load_manifest(path)

    def test_transformations_have_same_output_contract(self):
        with Image.open(self.samples[0].path) as image:
            for condition in CONDITIONS:
                out=transform(image,64,condition)
                self.assertEqual(out.size,(64,64))
                tensor=to_tensor(out)
                self.assertEqual(tuple(tensor.shape),(3,64,64))
                self.assertTrue(torch.isfinite(tensor).all())
                self.assertTrue(0 <= tensor.min() and tensor.max() <= 1)

    def test_frequency_features_are_finite(self):
        features=frequency_features(Image.new("RGB",(64,64),(127,127,127)))
        self.assertEqual(features.shape,(24,))
        self.assertTrue(np.isfinite(features).all())

    def test_clip_aggregation_does_not_count_frames_as_independent(self):
        clips=aggregate(self.samples[:4],[0.,2.,-2.,0.])
        self.assertEqual(len(clips),2)
        self.assertEqual(sorted(c["logit"] for c in clips),[-1.,1.])

    def test_incomplete_or_nonfinite_predictions_rejected(self):
        with self.assertRaisesRegex(ValueError,"finite logit"):
            aggregate(self.samples[:2],[1.])
        with self.assertRaisesRegex(ValueError,"finite logit"):
            aggregate(self.samples[:2],[1.,float("nan")])

    def test_calibration_reduces_overconfident_nll(self):
        y=np.array([0,0,1,1,0,1])
        z=np.array([-5.,5.,5.,-5.,-5.,5.])
        cal=fit_calibration(y,z)
        before,_,_=evaluate(y,z,{"temperature":1.,"decision_threshold":.5,"reject_below":0.})
        after,_,_=evaluate(y,z,cal)
        self.assertLess(after["nll"],before["nll"])
        self.assertEqual(cal["fit_split"],"cal")

    def test_empty_accepted_set_is_explicit(self):
        metrics,_,_=evaluate([0,1],[0.,0.],
            {"temperature":1.,"decision_threshold":.5,"reject_below":.99})
        self.assertEqual(metrics["coverage"],0)
        self.assertIsNone(metrics["selective_risk"])

    def test_group_bootstrap_is_reproducible(self):
        clips=[{"label":i%2,"group_id":str(i//2)} for i in range(8)]
        p=[.1,.8,.2,.9,.4,.7,.3,.6]
        a=group_auc_interval(clips,p,repetitions=25)
        b=group_auc_interval(clips,p,repetitions=25)
        self.assertEqual(a,b)
        self.assertEqual(a["groups"],4)

    def test_cam_average_reconstructs_logit_minus_bias(self):
        model=SmallCNN().eval()
        x=torch.rand(2,3,64,64)
        with torch.no_grad():
            torch.testing.assert_close(model.cam(x).mean((1,2))+model.head.bias,model(x))

    def test_synthetic_fixture_cannot_be_a_benchmark(self):
        from deepfake_lab.experiment import run
        with self.assertRaisesRegex(ValueError,"cannot be reported"):
            run(self.manifest,Path(self.temp.name)/"forbidden",benchmark=True,epochs=1,seeds=[1])

    def test_real_claim_requires_provenance_fields(self):
        from deepfake_lab.experiment import run
        root=Path(self.temp.name)/"incomplete"
        manifest=make_demo(root,groups=20)
        (root/"dataset.json").write_text(json.dumps({"kind":"real_authorized"}),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"metadata needs"):
            run(manifest,Path(self.temp.name)/"bad_provenance",benchmark=True,epochs=1,seeds=[1])


class VideoTests(unittest.TestCase):
    def test_actual_video_decode_and_frame_extraction(self):
        import cv2
        from deepfake_lab.data import FIELDS
        from deepfake_lab.prepare import extract_videos
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            manifest=make_demo(root/"source",groups=20)
            samples=load_manifest(manifest)
            clips={}
            for s in samples:
                clips.setdefault(s.clip_id,[]).append(s)
            rows=[]
            for i,(clip,frames) in enumerate(clips.items()):
                name=f"clip_{i:03d}.mp4"
                writer=cv2.VideoWriter(str(root/name),cv2.VideoWriter_fourcc(*"mp4v"),5.,(96,96))
                self.assertTrue(writer.isOpened())
                for s in frames:
                    with Image.open(s.path) as im:
                        writer.write(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))
                writer.release()
                s=frames[0]
                rows.append(dict(path=name,label=s.label,clip_id=s.clip_id,group_id=s.group_id,
                                 split=s.split,source=s.source,method=s.method,
                                 origin_ids=json.dumps(s.origin_ids),identity_ids=json.dumps(s.identity_ids)))
            csv_path=root/"videos.csv"
            with csv_path.open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=[k for k in FIELDS if k!="sample_id"])
                w.writeheader(); w.writerows(rows)
            result=extract_videos(csv_path,root/"extracted",frames=2,already_cropped=True)
            self.assertEqual(len(load_manifest(result)),80)
            self.assertEqual(len(audit(load_manifest(result))["counts"]),4)


class FFPPTests(unittest.TestCase):
    def fixture(self,root):
        splits=root/"splits"
        splits.mkdir(parents=True)
        pairs={"train":[["000","001"],["002","003"]],
               "val":[["010","011"],["012","013"]],"test":[["020","021"]]}
        for split,values in pairs.items():
            (splits/f"{split}.json").write_text(json.dumps(values),encoding="utf-8")
            for pair in values:
                for v in pair:
                    p=root/"original_sequences"/"youtube"/"c23"/"videos"/f"{v}.mp4"
                    p.parent.mkdir(parents=True,exist_ok=True); p.touch()
                p=root/"manipulated_sequences"/"Deepfakes"/"c23"/"videos"/f"{pair[0]}_{pair[1]}.mp4"
                p.parent.mkdir(parents=True,exist_ok=True); p.touch()
        return splits

    def test_ffpp_source_and_donor_are_grouped(self):
        from deepfake_lab.ffpp import make_video_csv
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            splits=self.fixture(root)
            output=make_video_csv(root,splits,root/"videos.csv")
            with output.open(newline="",encoding="utf-8") as f:
                rows=list(csv.DictReader(f))
            related=[r for r in rows if r["clip_id"] in ("ffpp:original:000","ffpp:original:001","ffpp:Deepfakes:000_001")]
            self.assertEqual(len(related),3)
            self.assertEqual(len({r["group_id"] for r in related}),1)
            self.assertEqual({r["split"] for r in related},{"train"})

    def test_ffpp_cross_split_manipulation_is_rejected(self):
        from deepfake_lab.ffpp import make_video_csv
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            splits=self.fixture(root)
            (root/"manipulated_sequences"/"Deepfakes"/"c23"/"videos"/"000_020.mp4").touch()
            with self.assertRaisesRegex(ValueError,"crosses official"):
                make_video_csv(root,splits,root/"videos.csv")


if __name__ == "__main__":
    unittest.main()
