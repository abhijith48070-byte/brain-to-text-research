# NeuroBridge research plan

## Working title

**Session-Generalising Neural-to-Semantic Representation Alignment for Context-Aware Brain-to-AI Interaction**

## Motivation

A brain-to-AI interface requires more than a downstream language model. It needs a reliable representation of information recoverable from neural activity, a principled mapping from that representation to semantic content, and an uncertainty-aware mechanism for translating partial evidence into user intentions.

## First tractable research question

Can trial-level neural representations be aligned with embeddings of their paired prompted stimuli/transcripts, and how does retrieval performance change when evaluation is performed on a held-out recording session?

## Hypotheses (to test, not assume)

- H1: A learned neural-to-semantic projection will outperform a ridge regression baseline on held-out-session paired retrieval.
- H2: Performance will degrade under session shift relative to within-session validation.
- H3: Session-specific calibration/adaptation using a limited calibration subset can recover some of the lost performance without using held-out test labels.

## Experimental protocol

1. Select a dataset with trial-aligned neural recordings, participant/session identifiers and prompted stimulus/transcript labels.
2. Export one fixed neural representation per trial from a documented encoder layer and pooling operation.
3. Encode paired text with a frozen semantic encoder.
4. Split by group: train sessions, validation session, final held-out test session. Prefer an additional leave-one-participant-out analysis when sample size allows.
5. Compare ridge regression and contrastive projection.
6. Evaluate paired retrieval (Recall@1, Recall@5, median rank, MRR), per-session and pooled.
7. Run permutation/chance controls and ablations for encoder layer, pooling, embedding normalisation and calibration size.
8. Freeze analysis choices before final test evaluation.

## What this first study does not establish

It does not establish unrestricted thought decoding, free-form imagined visual scene decoding, EEG generalisation, or real-world intent inference. Prompted speech/word data constrain the scientific claim to information associated with the recorded task and labels.

## Link to the masterplan

The alignment model is the representation interface between neural decoders and downstream AI. IntentCore remains the downstream uncertainty-aware intent/action engine. Future datasets can add visual imagery, spatial relations, affective content or richer task intentions without replacing this interface.
