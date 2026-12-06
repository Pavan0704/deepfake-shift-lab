# Dataset setup

No dataset is downloaded yet. Command-line network access was unavailable during construction. All saved model-training results use the procedural functional fixture and are labelled accordingly.

## Recommended first experiment

Start with an authorized FaceForensics++ download containing original videos and the Deepfakes manipulation method at the same compression level, plus the official split JSON files. Use the original provider's [access form and terms](https://github.com/ondyari/FaceForensics#access). The provider sends its download script after accepting a request. Do not use a third-party mirror to bypass that process.

Keep the original directory layout inside `data/ffpp` and place the official `train.json`, `val.json` and `test.json` in `data/ffpp/splits`. The expected video locations are `original_sequences/youtube/c23/videos/*.mp4` and `manipulated_sequences/Deepfakes/c23/videos/*.mp4`.

```powershell
python -m deepfake_lab prepare-ffpp --root data/ffpp --splits data/ffpp/splits --output data/ffpp/video_manifest.csv --compression c23 --methods Deepfakes
python -m deepfake_lab prepare-videos --video-csv data/ffpp/video_manifest.csv --output data/face_crops --frames 8
```

The metadata adapter has fixture-based tests. Actual FaceForensics++ downloads and its video encodings have not been exercised locally yet. If a provider changes its layout, inspect the files and update the adapter rather than silently guessing labels or dependencies.

The extraction command uses the largest detected frontal face per sampled frame and logs detection/decode failures. It does not establish face identity. Use `--already-face-cropped` only for videos already containing the intended cropped face. No face found means the frame is skipped, not center-cropped as a hidden fallback. Review failures by class and source; detector failures can bias the dataset.

After extraction, complete `data/face_crops/dataset.json`:

```json
{
  "kind": "real_authorized",
  "name": "FaceForensics++ local subset, Deepfakes, c23",
  "source_url": "https://github.com/ondyari/FaceForensics",
  "rights_note": "Record your actual provider access approval and applicable terms here",
  "split_policy": "Official train/test; official val dependency components split deterministically into validation/calibration. Original/donor clip IDs grouped. Human identities not verified."
}
```

These are instructions for recording actual provenance, not a claim that approval has been obtained. Do not store access tokens, private emails, approval correspondence or personal identifiers in a public repository.

## Other local data

Use a CSV containing the same fields as [examples/video_manifest_template.csv](examples/video_manifest_template.csv), except that the template's placeholder paths must be replaced with actual local files. Paths are relative to the CSV folder and must remain below it. The template is a schema example, not a valid complete dataset.

| Field | Meaning |
| --- | --- |
| `path` | Relative path to the video, or to the face image in an image manifest |
| `label` | 0 for original, 1 for manipulated |
| `clip_id` | One unique video identifier, shared across its frames |
| `group_id` | Connected component containing all known source/donor/identity dependencies |
| `split` | `train`, `val`, `cal`, `test`, or optional `external` |
| `source` | Dataset/acquisition source, with both classes represented where possible |
| `method` | `original` or actual manipulation method |
| `origin_ids` | JSON array of all known source/donor video identifiers |
| `identity_ids` | JSON array of known source/donor human identity IDs, or `[]` if unknown |
| `sample_id` | Unique frame ID, required only in an image manifest |

Namespace origin and identity IDs across datasets. If the same original appears in two datasets, use a shared dependency identifier. The tool cannot identify that relationship on its own. Unknown identities must not be described as identity-disjoint testing.

For Celeb-DF, apply through the [original access page](https://github.com/yuezunli/celeb-deepfakeforensics). It can later serve as an external evaluation set using the generic manifest. **No dedicated Celeb-DF parser or cross-dataset result is currently provided.** Check source/donor and identity overlap rather than treating a different dataset name as proof of independence.

## Before interpreting a benchmark

- Use one acquisition/preprocessing policy for both classes. Preserve original split metadata and local checksums.
- Inspect class, group and clip counts in the audit. Review `single_label_sources` for a possible source shortcut.
- Review near-duplicates and repeated people separately; exact-pixel checks do not cover them.
- Run the fixed protocol once. Keep exploratory follow-ups labelled as such, with a fresh final test set where possible.
- Publish aggregate results and code only after checking provider terms. Keep faces, source videos and access credentials out of Git.
