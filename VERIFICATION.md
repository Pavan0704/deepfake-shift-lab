# Verification record

Verified locally on 6 December 2026. This record concerns software execution, not real-deepfake performance.

| Check | Observed outcome |
| --- | --- |
| Automated protocol/integration tests | 21 passed |
| Procedural data generation | 48 dependency groups, 96 labelled fixture clips, 192 image frames |
| Split counts | Train 112 frames/56 clips/28 groups; validation 32/16/8; calibration 16/8/4; test 32/16/8 |
| Full training workflow | Four CNN training runs: clean/augmented, seeds 11 and 23, two epochs each, image size 64 |
| Baselines | Training-prior and frequency-logistic fits completed |
| Degradation evaluation | Five conditions per fit; 30 saved evaluation records and 480 clip prediction rows |
| Saved CNN checkpoint replay | Checked against saved clean test clip logits, tolerance 1e-6 |
| Local inference | CNN and portable JSON frequency model executed |
| Class activation map | Generated and visually inspected on a procedural fixture |
| Robustness figure | Generated and visually inspected; explicitly labelled as procedural |
| MP4 integration test | Temporary procedural videos encoded, decoded and extracted successfully |
| FaceForensics++ adapter | Metadata grouping and cross-split rejection tested with structural fixtures; actual dataset not available |
| Real face/deepfake evaluation | Not run |
| Face detection on real people | Not tested |
| Public GitHub upload | Not performed |

The recorded end-to-end run took about 14 seconds on this CPU. Timing is local and is not a throughput claim for real videos or a larger benchmark. The small CNN has 23,873 parameters.

The frequency model detects the designed checker signal on clean fixtures and degrades when it is removed by image processing. The short CNN smoke run is close to chance on these fixtures. Neither outcome is evidence about realistic deepfakes. Results were retained rather than tuned to produce an attractive number.

The machine has PyTorch 2.0.1+cpu, NumPy 2.4.2 and no GPU. That older PyTorch build emits a NumPy-bridge initialization warning. Buffer-based input conversion and list-based output conversion executed successfully. The project did not change global dependencies. See results/smoke/config.json for versions, settings and source hashes.

Ignored local files include the generated data, trained checkpoints and execution logs. They can be regenerated with the documented commands. The source archive includes code, tests, documentation and clearly labelled smoke reports, without datasets or checkpoints.
