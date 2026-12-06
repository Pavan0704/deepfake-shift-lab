# Model card

## Status and intended use

Educational, AI-assisted software project owned by Pavan Gupta. The saved local smoke models have been trained only on generated geometric diagnostic fixtures. No real-deepfake benchmark is available, and these models must not be used to judge real people or media. There are no publicly supplied pretrained weights.

An eventual real-data model would support research comparisons of image degradation and uncertainty, rather than establish media authenticity, intent or wrongdoing. The project is not a verified forensic tool or a substitute for provenance evidence.

## Architecture and outputs

The CNN uses three convolutional blocks and global average pooling followed by a linear score. The frequency baseline uses radial log-power statistics and simple colour/gradient features with logistic regression. Scores use clip-level temperature scaling. A separate decision threshold and confidence filter can produce an abstention.

The single-face-crop CLI is an exploratory inspection interface; its clip-fitted calibration is not validated for single frames. The optional signed class activation map displays spatial contributions for the CNN, without proving that the highlighted region was manipulated.

## Training and evaluation data

Current execution: geometric ellipse/eye fixtures, with a designed checker patch for class 1. No photographs, video identities or actual deepfake generators. The video extraction integration test encodes these same procedural shapes as temporary MP4 files. This is a functional test, not a substitute dataset.

Planned real data: an authorized FaceForensics++ subset, preserving official train/test splits and reserving separate validation/calibration dependency groups. Other datasets require explicit manifests. Dataset licensing and access terms are separate from the MIT code license.

## Limitations

- Identity and near-duplicate leakage remain possible when metadata is missing.
- Compression, image sources, preprocessing and cropping can become shortcuts.
- The Haar cropper detects frontal faces imperfectly and selects only the largest detected face.
- There is no temporal/audio model, domain-adapted pretrained backbone or unseen-generator guarantee.
- Calibration and abstention can fail under distribution shift; measured coverage and error must be reported together.
- Demographic performance and fairness have not been evaluated. Do not infer them from aggregate detection metrics.

## Authorship and reproducibility

Initial design, implementation, experiment execution and documentation were produced with Codex assistance. Pavan needs to understand, reproduce and extend the implementation before claiming individual technical ownership beyond the accurately disclosed software project. Configuration, source hashes and per-clip outputs accompany the smoke run.
