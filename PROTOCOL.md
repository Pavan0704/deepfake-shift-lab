# Experimental protocol

Status: implementation validated with procedural fixtures. No real-deepfake benchmark has been run.

## Question

How do JPEG compression, downsampling and blur affect a face-forgery classifier's discrimination, calibration and decision to abstain? Does a simple augmentation bundle change those effects compared with clean training? This is a learning project and a baseline study, with no novelty or state-of-the-art claim.

## Data and leakage controls

The unit of evaluation is a **clip**, scored by the arithmetic mean of its frame logits. All frames from a clip share a label, group, source, manipulation method and split. A dependency group contains the known source video, donor video and their manipulated derivatives. Supplied identity identifiers also stay in one group. Split assignments must be made before frame extraction.

The manifest requires `train`, `val`, `cal` and `test`; `external` is optional and receives no fitting. It rejects cross-split clip/group/source-origin/known-identity overlap, inconsistent clip metadata and duplicate decoded pixels. Groups are also the resampling units for uncertainty intervals. It cannot infer missing origins, recognize people or detect all visual near-duplicates. Unknown identities mean identity-disjoint evaluation has **not** been established.

The FaceForensics++ adapter preserves official train/test assignments, connects original/donor pairs, and deterministically divides official validation dependency groups between `val` and `cal` using a SHA-256 parity rule. It rejects components crossing official splits. It does not reconstruct shared underlying YouTube videos or human identities from the original clip IDs. This is a modified validation protocol, not an official leaderboard submission.

Raw data, cropped faces and checkpoints are excluded from Git. Dataset approval and original provider terms remain required. Setting `kind=real_authorized` is the preparer's documented assertion, not an automatic verification of rights or authenticity labels.

## Models and fitting

1. Training-prior constant predictor, using clip class prevalence.
2. Logistic regression over 16 radial log-power features, six colour moments and two gradient magnitudes. Standardization and coefficients are fitted on training frames with equal total weight per clip. `C=1`, no test-based feature selection.
3. Small CNN trained from scratch: three convolution blocks with 16/32/64 channels, GroupNorm, ReLU and average pooling; global average pooling and one linear output. No pretrained weights.
4. The same CNN with a training-only augmentation bundle: uniform choice of clean, JPEG quality 45 or half-size down/up sampling, plus random horizontal flip. Both classes use the same distribution. This compares a **bundle**, not an isolated compression intervention.

CNN defaults: image size 96, 10 epochs, batch size 32, AdamW with learning rate 0.001 and weight decay 0.0001, seeds 11/23/37, four CPU threads. Clip inverse-frame-count loss weights give equal expected clip contribution. Clean validation clip ROC-AUC selects the checkpoint, with earliest-epoch tie breaking. Data-order RNG is separate from augmentation RNG. No hyperparameter search is included.

## Calibration and decisions

After selecting the model, positive temperature scaling minimizes clip NLL on **clean calibration clips only**, with temperature bounded to [0.05, 20]. A decision threshold maximizes calibration balanced accuracy, with deterministic tie breaking. The lower 20th percentile of calibration confidence defines an intended 80% pre-filter coverage. A clip is additionally rejected if the thresholded label disagrees with the probability argmax. Ties and this disagreement filter can change achieved coverage even on calibration data; test coverage is measured, not promised.

All calibration values remain frozen for clean, JPEG45, JPEG20, half-size down/up sampling and Gaussian blur radius 1 test images. Transformations are applied **after the common square resize**. JPEG45 and resize50 are seen during augmented training; JPEG20 and blur1 are outside that bundle. Original dataset compression precedes these additional transformations.

## Reporting

Save all clip logits, scores, decisions, group IDs and metadata; training loss/validation histories; calibration parameters; source/configuration hashes and environment versions. Report clip ROC-AUC, average precision, balanced accuracy, fixed-0.5 balanced accuracy, F1, FPR, TPR, NLL, Brier score, 10-bin probability ECE, coverage and selective risk. Show raw and temperature-scaled calibration metrics.

Per-run ROC-AUC uncertainty uses 200 bootstrap resamples of dependency groups. Repeated clips within a sampled group stay together. The interval does not capture unknown identity overlap or dataset-selection bias. Mean and sample SD across training seeds describe optimization variability; they are not independent-data confidence intervals. The frequency and prior baselines are deterministic single fits.

The default report separates external data in JSON/CSV; its summary figure and table show the test split only. There is no unseen-dataset result unless external data is actually provided. FPR/TPR are at the calibration-selected threshold, not claims about a guaranteed operating point.

## Interpretation limits

- Procedural fixtures are geometric shapes with a deliberately easy checkerboard patch signal. They test software execution only, not detection of real deepfakes.
- Source-dependent codecs, capture conditions, cropping and face-selection failures can be shortcuts. Compare sources and inspect failures before drawing conclusions.
- This is a frame-based detector aggregated over clips, without motion/audio modeling, a modern pretrained detector comparison or unseen-generator guarantees.
- A signed class activation map is an exact spatial contribution diagnostic for this architecture, not proof of manipulation or a causal explanation.
- Single-face-crop inference applies clip-fitted calibration to one frame and is exploratory. Its confidence and coverage have not been independently validated.
- Report failures and negative results. Do not select new settings after examining test metrics without explicitly labelling the work exploratory and using a fresh final test set.
