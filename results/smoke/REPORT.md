# Execution report

Procedural pipeline check only; not evidence of deepfake accuracy

Evaluation unit: clip, formed by averaging frame logits. The table uses the test split.
Seed SD is descriptive training variation. Per-run group-bootstrap intervals are in summary.json.

| Model | Condition | Clip AUC mean | Seed SD | Balanced accuracy | Coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| training_prior | clean | 0.500 | 0.000 | 0.500 | 1.000 |
| training_prior | jpeg45 | 0.500 | 0.000 | 0.500 | 1.000 |
| training_prior | jpeg20 | 0.500 | 0.000 | 0.500 | 1.000 |
| training_prior | resize50 | 0.500 | 0.000 | 0.500 | 1.000 |
| training_prior | blur1 | 0.500 | 0.000 | 0.500 | 1.000 |
| frequency_logistic | clean | 1.000 | 0.000 | 1.000 | 1.000 |
| frequency_logistic | jpeg45 | 1.000 | 0.000 | 1.000 | 1.000 |
| frequency_logistic | jpeg20 | 0.672 | 0.000 | 0.500 | 1.000 |
| frequency_logistic | resize50 | 0.531 | 0.000 | 0.500 | 1.000 |
| frequency_logistic | blur1 | 0.562 | 0.000 | 0.500 | 1.000 |
| cnn_clean | clean | 0.547 | 0.022 | 0.500 | 0.688 |
| cnn_clean | jpeg45 | 0.500 | 0.022 | 0.500 | 0.688 |
| cnn_clean | jpeg20 | 0.492 | 0.011 | 0.500 | 0.688 |
| cnn_clean | resize50 | 0.539 | 0.011 | 0.469 | 0.719 |
| cnn_clean | blur1 | 0.523 | 0.011 | 0.469 | 0.719 |
| cnn_augmented | clean | 0.555 | 0.011 | 0.500 | 0.688 |
| cnn_augmented | jpeg45 | 0.508 | 0.011 | 0.500 | 0.688 |
| cnn_augmented | jpeg20 | 0.500 | 0.022 | 0.500 | 0.688 |
| cnn_augmented | resize50 | 0.539 | 0.011 | 0.500 | 0.688 |
| cnn_augmented | blur1 | 0.531 | 0.022 | 0.500 | 0.688 |

![Image-degradation diagnostics](robustness.png)

No pretrained detector, face identity recognition, temporal model or unseen-generator guarantee.
Thresholds and temperature are fitted on clean calibration clips only; test shifts receive no refitting.
Consult PROTOCOL.md before interpreting values. Procedural fixture numbers must never be used as deepfake-detection achievements.
