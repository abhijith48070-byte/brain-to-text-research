# NeuroBridge research plan

## Working title

**Robust Neural Representation Alignment Across Recording Sessions for Constrained Brain-to-AI Interaction**

## Immediate objective

Establish whether neural representations from a defined, prompted task can be mapped to paired semantic/task representations and retain retrieval performance on held-out recording sessions and stimuli.

## Why this is a necessary step

The long-term brain-to-AI vision depends on a reliable representation interface between neural recordings and downstream AI. A generative model cannot compensate for information that the neural decoder has not recovered. The first task is therefore to measure what information is recoverable under a clearly defined modality, dataset and task, and how robust that information is under session shift.

## Work packages

### WP1 — Dataset selection and provenance

Select a dataset with trial-aligned neural recordings, prompted stimuli/transcripts, participant/session metadata and documented access terms. Confirm whether the data support session-held-out and stimulus-held-out analyses. Do not assume that the existing motor-imagery dataset supports semantic alignment.

### WP2 — Reproducible neural representation extraction

Choose and document a neural encoder, layer and pooling operation. Extract one representation per trial. Keep trial identity and group metadata intact. Freeze preprocessing choices using training data only.

### WP3 — Alignment baselines and models

Compare ridge regression with a contrastive neural projector. Add a permutation control and a defined chance/reference baseline. Select model settings using validation data only.

### WP4 — Generalisation and uncertainty

Evaluate held-out sessions and, if sample size permits, held-out participants. Examine calibration and abstention as a separate follow-up experiment. Do not equate softmax or maximum class probability with calibrated confidence.

### WP5 — Downstream interaction prototype

Only after a decoder has a validated output contract, connect constrained concept estimates to IntentCore. Preserve fail-closed behaviour and explicit user confirmation for consequential actions. This is a systems demonstration, not proof of semantic thought decoding.

## Hypotheses

- H1: Contrastive alignment outperforms ridge on held-out paired retrieval.
- H2: Session shift reduces retrieval compared with an appropriate within-session reference.
- H3: Limited calibration data can recover some session-shift loss without test-label use.
- H4: Results exceed permutation controls and remain when stimulus identity is held out.

## Success criteria

Success is not a predetermined accuracy number. It is a reproducible, leakage-controlled result with a clearly defined task, credible baselines, transparent uncertainty, per-group reporting and limitations. A null result is acceptable if the experiment is rigorous and informative.

## Explicit non-goals for the first study

- Decoding arbitrary private thoughts.
- Generating detailed imagined scenes from ordinary EEG.
- Claiming equivalence between implanted-cortex recordings and scalp EEG.
- Treating simulated inputs or synthetic feature patches as neural evidence.
- Claiming an end-to-end real-time brain-to-AI interface.
