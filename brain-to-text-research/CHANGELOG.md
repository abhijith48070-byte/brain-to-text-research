# Changelog

## 0.2.0 — NeuroBridge integrated research workspace

- Consolidated the original Brain-to-Text research code, EEG motor-imagery lab, IntentCore, and neural-to-semantic alignment scaffold.
- Added research positioning and dataset/model provenance documentation.
- Added a Python 3.10–3.12 GitHub Actions test workflow and a bug-report issue template.
- Added the missing bridge dependency manifest.
- Corrected EEG plotting units to microvolts and made the Neural Lab fail clearly if session metadata is unavailable rather than silently falling back to a random split.
- Clarified that maximum predicted class probability is not calibrated safety confidence.
- Added validation preventing paired stimulus IDs from crossing alignment groups, reducing a potential source of train/test leakage.
- Fixed retrieval metrics to avoid mutating caller-provided arrays.
- Expanded alignment tests for stimulus leakage and input immutability.

## Earlier Brain-to-Text project notes

- Focused the original repository on the recording-derived phoneme feature round trip and offline email draft preview.
- Preserved the prior exploratory outcome: real-feature decoding 43.2% WER, synthetic round trip 90.7%, shuffled phones 96.5%; no synthetic sentence was exact.
- Synthetic feature sequences are bootstrap samples from training recordings, not generated neural activity. Their labels come from the same adapted BIT/CTC model used to decode them.


## Research-first refinement (2026-12-31)

- Reframed the primary near-term question around held-out-session and held-out-stimulus neural–semantic retrieval.
- Added an explicit experiment protocol documenting dataset requirements, splits, leakage controls, baselines, metrics and current omissions.
- Added validation-MRR-based epoch selection to the contrastive projector; the final test group is not used for early stopping.
- Updated ridge regression to use a dual solve when neural feature dimension exceeds the number of training trials.
- Added tests for the dual ridge path, positive regularisation and validation-based model selection.
- Clarified that permutation controls, uncertainty intervals, real paired-data evaluation and participant-level analysis remain future work.
