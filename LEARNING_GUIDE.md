# Understand and extend the project

Before using this project in an interview, reproduce it and make at least one change that you can explain. Keep a short record of your own work in `OWNER_CONTRIBUTIONS.md`.

## 1. Follow one prediction

Read `data.py`, `models.py` and `inference.py`. Trace a file through RGB conversion, resizing, tensor conversion, convolution, pooling, logit, temperature scaling and the decision/rejection rules. Explain the difference between a logit, a model score and evidence that media is authentic.

Run the procedural demo and inspect its deliberately obvious checker patch. Explain why successful classification of that patch says nothing about realistic face swaps.

## 2. Try to break the evaluation

Read `tests/test_protocol.py`. Deliberately move a frame to a different split, copy an image under a new filename and put a donor ID in a test clip. Confirm the audits reject those cases. Explain why different filenames and different dataset names do not prove independence.

Distinguish a clip, a known source/donor dependency component and a person. The software cannot infer a person's identity. Explain why the current FaceForensics++ adapter does not establish identity-disjoint testing.

## 3. Understand fitting boundaries

Draw the sequence in your own notes: train fits weights; validation selects a checkpoint; calibration fits temperature and thresholds; test measures the frozen system. Explain why changing settings after reading test results can turn a reported result into an exploratory one.

Inspect calibration.json. Explain why a ranking metric such as ROC-AUC can remain strong while balanced accuracy at a fixed threshold is poor. Explain why an 80% calibration coverage target need not yield 80% coverage after degradation.

## 4. Obtain and inspect real data

Use the original dataset provider. Start with a manageable authorized subset, preserving groups and classes in every required split. Review cropped faces and failure logs locally. Do not publish those images by default.

Run the fixed settings before trying improvements. Preserve a weak model or negative result; do not silently replace it with a better-looking setting.

## 5. Make one independent extension

Choose one and record the hypothesis before running it:

- Compare the current augmentation bundle with compression-only augmentation, while keeping the remaining protocol fixed.
- Replace the small CNN with an appropriately licensed pretrained backbone and compare the computational budget and results honestly.
- Add a held-out manipulation method or authorized external dataset; record which models/generators are actually unseen.
- Audit near-duplicate images or known repeated people and quantify how the split changes.

## Interview questions you should be able to answer

1. What failure mode does each leakage check catch, and what can still leak?
2. Why average frame logits and evaluate clips rather than quote frame accuracy?
3. What information can the frequency baseline exploit besides a manipulation?
4. Which transformations were seen in augmented training, and which were held out?
5. What can and cannot be concluded from a signed class activation map?
6. Which parts did AI generate, which parts have you reproduced, and what did you personally change?

Do not memorize a high metric. Be able to inspect a failure and explain the assumptions behind it.
