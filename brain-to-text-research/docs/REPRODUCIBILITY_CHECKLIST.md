# Reproducibility and research-integrity checklist

Use this checklist before sharing results with a lab or submitting a manuscript.

## Repository and environment
- [ ] Record the exact Git commit.
- [ ] Record Python and operating-system versions.
- [ ] Record PyTorch, NumPy, SciPy and all relevant package versions.
- [ ] Record CPU/GPU, CUDA and deterministic settings.
- [ ] Confirm a clean environment can install dependencies.
- [ ] Run all unit tests and save output.

## Data provenance
- [ ] Cite the dataset's original publication and repository.
- [ ] Record exact files, versions, download dates and SHA-256 hashes.
- [ ] Confirm the dataset license and permitted use.
- [ ] Record participant, session, task and trial counts.
- [ ] Do not include private or restricted data in Git.

## Split integrity
- [ ] Save a machine-readable manifest of train/validation/test trial IDs.
- [ ] Confirm no duplicate or overlapping trials across partitions.
- [ ] Confirm no test-derived statistics enter preprocessing.
- [ ] Confirm no test labels enter adaptation, lexicon tuning or language-model selection.
- [ ] Confirm hyperparameters are selected without test results.
- [ ] Distinguish random-trial, chronological and session-held-out evaluation.

## Model provenance
- [ ] Cite the original model and implementation.
- [ ] Record checkpoint source and hash.
- [ ] Document every fine-tuning/adaptation step.
- [ ] State which parameters are frozen or trainable.
- [ ] Record seeds and training configuration.

## Metrics and reporting
- [ ] Specify WER tokenisation and normalisation exactly.
- [ ] Report raw substitutions, deletions and insertions where available.
- [ ] Report trial count and session count with each metric.
- [ ] Report per-session performance, not only a pooled average.
- [ ] Include uncertainty intervals where statistically justified.
- [ ] Include baselines, controls and ablations.
- [ ] Label synthetic experiments as synthetic diagnostics.
- [ ] Do not conflate phoneme decoding, prompted speech decoding and unconstrained inner-speech decoding.

## Scientific claims
- [ ] State participant count prominently.
- [ ] State recording modality and implant/recording context.
- [ ] Avoid claims of generalisation unsupported by the data.
- [ ] Describe failed experiments and negative results.
- [ ] Separate current results from planned work.
- [ ] Obtain supervisor/co-author approval before public submission.

## Release readiness
- [ ] README commands work from a clean checkout.
- [ ] Tests pass in CI.
- [ ] No credentials, private data or large unlicensed files are committed.
- [ ] Licenses and upstream attributions are preserved.
- [ ] Results include configuration and provenance metadata.
