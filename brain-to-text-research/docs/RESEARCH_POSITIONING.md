# NeuroBridge: research positioning and evidence boundary

## One-sentence description

NeuroBridge is a research workspace investigating whether task-relevant information in neural recordings can be represented and decoded robustly enough to support constrained, uncertainty-aware interaction with AI systems.

## Primary near-term research question

**How well do trial-level neural representations align with paired, experimentally defined semantic or task representations when evaluation is performed on held-out recording sessions and stimuli?**

This is deliberately narrower than unrestricted thought decoding. It can be tested with datasets containing trial-aligned neural recordings, known prompted stimuli or transcripts, and participant/session metadata.

## Why this question

A downstream generative model cannot recover information that is not reliably present in its input. Before attempting open-ended brain-to-AI interaction, the project needs to establish what information is recoverable from a specified neural modality and task, how stable the representation is across sessions, and when the decoder should abstain.

## Three layers of the programme

1. **Neural decoding and robustness (near-term):** establish transparent baselines, strict held-out-session evaluation, participant-level reporting and uncertainty analysis for constrained tasks.
2. **Neural–semantic alignment (main research direction):** test whether trial-aligned neural representations retrieve their paired semantic targets on unseen sessions/stimuli, compared with simple baselines and chance/permutation controls.
3. **Context-aware brain-to-AI interaction (long-term):** investigate how validated, uncertainty-aware representations might feed an intent and planning layer. IntentCore is currently a downstream software prototype, not a live neural interface.

## Existing evidence and implementation

- **Brain-to-Text:** an exploratory neural-recording-to-phoneme-to-text pipeline using public implanted-cortex recordings. The upstream project reports a one-participant result of 43.2% WER on 50 held-out March examples. This result is inherited from the upstream repository and has not been independently reproduced in this integration.
- **EEG motor imagery:** a separate CSP + logistic-regression experiment using BCI Competition IV 2a through MOABB. It concerns prompted left-hand, right-hand, feet and tongue imagery—not semantic imagery or unrestricted thought decoding.
- **Alignment code:** paired-embedding data validation, ridge regression, a contrastive projector and group-held-out retrieval metrics are implemented. No suitable real paired neural–semantic dataset is bundled; therefore there is no neural–semantic performance result yet.
- **IntentCore:** manual, simulated and replayed inputs can be interpreted by a downstream action/planning layer. It is not currently connected to a live neural decoder.
- **Software quality:** unit tests cover software contracts and edge cases. Passing tests do not validate a neuroscience hypothesis.

## Primary hypotheses to test

- H1: A learned neural-to-semantic projection improves held-out paired retrieval over a regularised ridge baseline.
- H2: Retrieval degrades under recording-session shift compared with a within-session reference condition.
- H3: A limited, separately designated calibration set can improve session robustness without using final test labels.
- H4: Any apparent alignment benefit remains above a permutation/chance control and survives stimulus-identity-disjoint evaluation.

These are hypotheses, not established findings. Null results are scientifically informative and must be reported.

## Claims not supported by the current repository

The repository does not demonstrate decoding arbitrary thoughts, free-form imagined scenes, unrestricted intent, or a general-purpose brain-to-AI interface. It does not establish that scalp EEG can reproduce results obtained with implanted cortical recordings. Synthetic signals and feature patches are software tests, not human neural evidence. Semantic alignment has not yet been validated on real paired data.
