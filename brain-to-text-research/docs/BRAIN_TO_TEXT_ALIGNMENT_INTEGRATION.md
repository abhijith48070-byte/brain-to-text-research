# Brain-to-Text → Neural Semantic Alignment: integration plan

## What the upstream model currently provides

The public Brain-to-Text repository describes a neural recording → phoneme decoder → text pipeline using Stanford public implanted-cortex recordings. Its `bit_encoder.py` defines `NeuralEncoder.forward(...)`, which returns encoded temporal tokens, a validity mask, and optional tapped-layer states. Its `refine_decode.py` currently exports decoder logits and references for evaluation. The current report path does not export a reusable per-trial neural embedding.

## Minimal integration change

1. Add a separate export command in the upstream Brain-to-Text repository; do not change the existing evaluation output format.
2. During the same preprocessing and split construction used by the decoder, run the neural encoder on each trial.
3. Pool only valid temporal tokens, e.g. masked mean over the encoder's output tokens. Record the exact layer, pooling rule, time window, preprocessing, participant and session.
4. Export one neural vector per trial with its stable `pair_id`, `session_id`, split label and reference transcript.
5. Compute semantic embeddings for the paired reference transcript using a frozen, documented text encoder. Record model name, version, tokenizer and normalization.
6. Join the two modalities by `pair_id`; reject missing or duplicate pairs. Save `neural`, `semantic`, `groups`, and `pair_ids` to NPZ.
7. Split by session (and ideally participant) before any fitting, normalization, feature selection or model selection.

## Leakage controls

- Do not tune text encoder, pooling, layer, temperature or epochs on the final test group.
- Do not fit feature normalisation on validation/test sessions.
- Do not include the reference transcript or language-model-derived features in the neural vector.
- Keep a participant/session manifest and trial IDs for audit.
- Report all groups, sample counts, excluded trials and preprocessing choices.
- Compare against a ridge baseline and a chance/permutation control.
- Report per-session metrics, not only pooled metrics.

## Interpretation

Successful retrieval would show that a learned representation contains information associated with the paired prompted transcript in this dataset and protocol. It would not show arbitrary imagined scene decoding, open-ended thought reading, generalisation to EEG, or generalisation to other people unless those claims are separately tested.

## Upstream source

https://github.com/abhijith48070-byte/brain-to-text-research
