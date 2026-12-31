# Experiment protocol: held-out-session neural–semantic alignment

This document is a protocol template. Complete and freeze it before running a final test evaluation. Do not fill unknown dataset facts by assumption.

## 1. Study definition

- Research question: Does a neural-to-semantic mapping retrieve the correct paired stimulus representation on a held-out recording session and held-out stimulus set?
- Dataset name/version/citation: **TO BE SELECTED**
- Neural modality and acquisition details: **TO BE DOCUMENTED**
- Participants, sessions, trials and exclusions: **TO BE DOCUMENTED**
- Task and label/stimulus definition: **TO BE DOCUMENTED**
- Data access and licence: **TO BE VERIFIED**

Do not begin a scientific run until the dataset has genuine trial-aligned neural observations and corresponding stimulus/transcript targets. The rows in the `.npz` must refer to the same trial. Synthetic embeddings may be used for unit tests only.

## 2. Data contract

The input `.npz` contains:

- `neural`: finite float array `(N, Dn)`, one documented neural representation per trial.
- `semantic`: finite float array `(N, Ds)`, one frozen-encoder representation of the paired stimulus/transcript.
- `groups`: string array `(N,)`, participant/session group identifiers.
- `pair_ids`: string array `(N,)`, stable trial/stimulus-pair identifiers.

The loader rejects pair IDs that occur in more than one group. If the study tests generalisation to unseen stimulus identities, ensure the grouping strategy prevents repeated identities or near-duplicates crossing splits. Describe precisely what `pair_ids` represents.

## 3. Split and leakage controls

- Training groups: all groups except the explicitly designated validation and test groups.
- Validation group: used for model selection (currently contrastive epoch selection by validation MRR).
- Test group: held out until all modelling and analysis choices are frozen.
- Fit feature means/standard deviations on training groups only.
- Fit the ridge and contrastive models on training groups only.
- Do not use test labels for model selection, threshold selection, calibration, early stopping or feature design.
- For participant generalisation, hold out participants, not merely sessions from participants already represented in training.
- If repeated stimuli occur across sessions, add a stimulus-disjoint evaluation or clearly limit the claim to session generalisation for known stimuli.

## 4. Models and controls

Minimum comparisons:

1. Ridge regression from neural to semantic embeddings.
2. NeuralProjector trained with symmetric InfoNCE contrastive loss.
3. Permutation control: break neural–semantic pair correspondence within the training set, repeat across multiple fixed seeds, and compare the distribution with the correctly paired model.
4. Chance/reference retrieval baseline, explicitly defined for the candidate set.

Potential later baselines (only if compatible with the dataset): EEGNet or other modality-appropriate neural encoders, frozen pretrained neural encoders, and simple linear probes. Do not claim a baseline was evaluated until it has actually been run.

## 5. Metrics

Primary metric: Recall@1 on the held-out candidate set, selected before test evaluation.

Secondary metrics: Recall@5, mean reciprocal rank and median rank. Report candidate-set size because retrieval metrics depend on it. Report per-participant and per-session metrics rather than only pooled scores. Include uncertainty intervals only when the sampling unit and resampling procedure are defensible; do not bootstrap individual trials as independent if observations are clustered by participant/session.

## 6. Analysis and reporting

Report dataset provenance, participant/session counts, trial counts, preprocessing, encoder layer/pooling, semantic encoder/version, split IDs, seeds, hyperparameters, candidate construction, exclusions, missing data and software versions. Include confusion matrices for classification tasks and failure examples where permitted. Report negative/null findings.

The final report must distinguish exploratory analyses from confirmatory analyses. Do not tune against the final test group.

## 7. Current implementation behaviour

`neurobridge.alignment.train` fits preprocessing and models on training groups, selects the contrastive training epoch using validation MRR, and then reports held-out test retrieval. Ridge alpha is currently a command-line setting and must be chosen without test feedback. The runner does not yet perform nested cross-validation, permutation testing, calibration, confidence intervals or participant-level hierarchical analysis; these remain planned additions.

## 8. Reproducibility command

After preparing a real paired dataset and documenting its provenance:

```bash
python -m neurobridge.alignment.train \
  --data data/paired_embeddings.npz \
  --validation-group <validation_group_id> \
  --test-group <test_group_id> \
  --epochs 100 \
  --seed 7 \
  --out results/alignment_report.json
```

Do not run this command on synthetic data and present its output as a neuroscience result.
