# Deepfake Shift Lab

An **AI-assisted computer-vision learning project** on face-forgery detection under JPEG compression, resizing and blur. It compares a small PyTorch CNN, an augmented CNN and a frequency-feature logistic baseline, with clip-level evaluation and a separate calibration split.

**Current status:** the implementation and procedural end-to-end checks run locally. **Real-deepfake benchmark: not run.** No real face dataset or pretrained detector is bundled. Procedural fixture metrics must not be presented as deepfake accuracy.

Project owner: Pavan Gupta. Initial design, implementation, experiment execution and documentation were produced with OpenAI Codex assistance. Pavan should work through [LEARNING_GUIDE.md](LEARNING_GUIDE.md), reproduce the runs and record his own changes before using it as interview evidence. No independent-authorship or research-novelty claim is made.

## What is implemented

- Explicit clip/dependency-group splits; supplied source/donor and known-identity overlap checks; duplicate-pixel audit.
- FaceForensics++ metadata adapter and uniform video-frame extraction, with optional largest-face cropping.
- From-scratch CNN and transparent frequency/quality baseline, plus a training-prior reference.
- Validation-only checkpoint selection; a separate clean calibration split for temperature, decision and rejection thresholds.
- Five paired image conditions, clip-level metrics, group-bootstrap AUC intervals, seed summaries and saved predictions.
- Local face-crop scoring and signed class activation maps for the CNN.

Read [PROTOCOL.md](PROTOCOL.md) for what each check establishes and what remains unknown.

## Quick start

Use Python 3.10+ and an isolated environment. No GPU or torchvision is needed. This example uses Windows PowerShell; activation paths differ on Linux/macOS.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m deepfake_lab demo --data data/demo --output results/my_smoke --epochs 2 --seeds 11 23 --size 64
```

Choose a fresh output directory for each run. The program refuses to overwrite results. Existing fixture data can be reused when its group count matches. The supplied [smoke execution report](results/smoke/REPORT.md) and [verification record](VERIFICATION.md) describe the checks actually run here.

The local environment has an older CPU-only PyTorch build beside NumPy 2 and prints a compatibility warning on tensor initialization. The project avoids their unsupported array bridge through buffer conversion. The tested run is recorded in its config. For a new environment, prefer a current supported PyTorch/NumPy pair; no global installation was changed by this project.

## Run on real data

First obtain an authorized dataset. FaceForensics++ and Celeb-DF require requests through their original providers; this repository neither submits those requests nor mirrors their data. See [DATA_SETUP.md](DATA_SETUP.md).

After local extraction, complete the provenance fields in `dataset.json`, audit the manifest and run:

```powershell
python -m deepfake_lab audit --manifest data/face_crops/manifest.csv
python -m deepfake_lab run --manifest data/face_crops/manifest.csv --output results/benchmark/first_run --benchmark --epochs 10 --seeds 11 23 37 --size 96
```

The `--benchmark` guard refuses procedural data. A real run saves local checkpoints, per-clip predictions, environment/configuration hashes and metrics. It does not automatically make the results publishable: inspect data provenance, leakage warnings and failure cases first.

## Inspect a local model

The following command works after the corresponding demo run. Its model is trained on geometric fixtures and is **unsuitable for judging real faces**.

```powershell
python -m deepfake_lab predict --image data/demo/images/fixture_0000_1_0.png --checkpoint results/my_smoke/checkpoints/cnn_clean_11.pt --cam results/my_smoke/example_cam.png
```

Supply a cropped face for a real-data-trained model. Single-image scoring is exploratory because calibration was fitted to mean clip logits. A low score does not establish that media is genuine; a high score does not establish deception. The heatmap is a qualitative model diagnostic.

## For a PhD CV

The defensible current wording is software-focused, not a performance claim. See [CV_ENTRY.md](CV_ENTRY.md). Add real-data findings only after training/evaluation and checking their provenance. The main value of this project is understanding experimental design, generalization failures and uncertainty, rather than a high accuracy figure.

## Repository and data

Source code is MIT licensed; dataset terms remain separate. Raw/cropped data and checkpoints are ignored by Git. Public publication is a later step, after reviewing metadata and results; no GitHub repository has been created or uploaded in this session. Use [GITHUB_CHECKLIST.md](GITHUB_CHECKLIST.md) when ready.

## Sources

- Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019. [Original repository and access instructions](https://github.com/ondyari/FaceForensics).
- Li et al., *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics*, CVPR 2020. [Original repository and access instructions](https://github.com/yuezunli/celeb-deepfakeforensics).
- Le et al., *OpenForensics: Large-Scale Challenging Dataset for Multi-Face Forgery Detection and Segmentation In-the-Wild*, ICCV 2021. [Original project](https://sites.google.com/view/ltnghia/research/openforensics). Its multi-face task differs from this project's clip-based pipeline; no OpenForensics benchmark is implemented.

These sources motivate data selection and limitations. The small CNN and frequency baseline here are educational baselines, not reproductions of the papers' reported systems.
