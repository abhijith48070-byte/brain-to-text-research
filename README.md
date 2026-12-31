# NeuroBridge

**A research programme and software workspace for neural-to-semantic-to-intent interaction.**

The long-term goal is a brain-to-AI interface that uses neural activity to infer a person's intended meaning, represents that information in a form AI systems can use, and supports the creation or execution of useful outputs. This repository is a first research scaffold toward that goal—not a claim that arbitrary thoughts or imagined scenes can currently be decoded.

## One workspace, three connected parts

```text
Brain-to-Text (upstream neural speech decoder)
        │  neural recordings → decoded speech / model outputs
        ▼
Neural-to-Semantic Alignment (new research module)
        │  paired neural and semantic embeddings
        ▼
IntentCore (existing safe intent and action engine)
        │  calibrated concept probabilities → act / ask / abstain
        ▼
Draft-level generative tools (email / game / reservation)
```

### Included

- `intentcore/`: your existing IntentCore implementation, preserved.
- `bridge/`: your existing CSP + logistic-regression motor-imagery feasibility bridge, preserved.
- `tests/`: existing IntentCore tests plus new alignment interface tests.
- `neurobridge/alignment/`: new paired-embedding alignment experiment, with a ridge baseline, contrastive projector, and group-held-out retrieval metrics.
- `neurobridge/adapters/`: strict adapter for calibrated per-slot decoder probabilities into IntentCore.
- `docs/`: research plan, reproducibility checklist, and lab outreach brief where available.
- `brain-to-text-research/`: the actual source snapshot you uploaded from your public Brain-to-Text repository, included directly in this workspace.

## Important scientific boundary

Your Brain-to-Text GitHub README reports an exploratory one-participant implanted-cortex imagined-speech experiment. It reports 43.2% WER on 50 held-out March examples for real recordings. The same README explicitly says synthetic feature-patch round trips are not brain activity and do not demonstrate imagined-word decoding. The existing recordings are implanted-cortex recordings, not consumer EEG. Treat all reported metrics as repository-reported until independently reproduced.

IntentCore currently has simulated/manual/replay inputs; its README explicitly says it does not contain a real EEG/implant decoder. Its 101 unit tests establish software behavior, not neural decoding performance. The `bridge/` motor-imagery work is a separate EEG feasibility experiment and must not be represented as semantic or imagery decoding.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -t .

# Existing IntentCore demo (typed input, not neural decoding)
python -m intentcore demo --concept task=email --concept recipient=professor --concept purpose=thanks

# Existing simulated decoder demonstration (simulation only)
python -m intentcore demo --concept task=game --concept players=two --concept theme=adventure --margin 4
```

## Neural-to-semantic alignment experiment

The new experiment expects paired embeddings from the same trials:

- `neural`: `(N, Dn)` neural representations exported from a neural encoder.
- `semantic`: `(N, Ds)` semantic embeddings computed from the paired stimulus/transcript using a documented frozen text encoder.
- `groups`: `(N,)` session or participant-session identifiers.
- `pair_ids`: `(N,)` stable pair identifiers.

Create an `.npz` with those four arrays. The neural and semantic rows must correspond to the same trial. Do not use synthetic neural features or model-generated text as if they were observed brain data.

Run:

```bash
python -m neurobridge.alignment.train \
  --data data/paired_embeddings.npz \
  --validation-group participant_session_02 \
  --test-group participant_session_03 \
  --epochs 100 \
  --out results/alignment_report.json
```

The script fits preprocessing on training groups only, compares a ridge regression baseline with a symmetric contrastive neural projector, selects no hyperparameters on the test group, and reports paired retrieval metrics. The held-out test group should be evaluated once after choices are frozen. For a multi-participant study, hold out participants as well as sessions.

This is an experiment runner, not a result. No neural-semantic dataset is bundled, so no scientific performance claim is made by this repository.

## Connecting Brain-to-Text

The uploaded Brain-to-Text source is included locally under `brain-to-text-research/`; no Git submodule download is needed.

The Brain-to-Text model uses a neural encoder whose forward pass returns encoded temporal tokens. The next integration task is to export a documented pooled representation per trial from that encoder, keeping the same split boundaries as the existing decoder evaluation. Pair it with the corresponding prompted reference/transcript embedding. Do not use test references to fit the alignment model or select its hyperparameters.

See `docs/BRAIN_TO_TEXT_ALIGNMENT_INTEGRATION.md` for the exact data contract and extraction plan.

## Connecting aligned outputs to IntentCore

IntentCore requires calibrated probabilities over its closed concept vocabulary. An embedding similarity score is **not** a calibrated class probability. The adapter therefore refuses uncalibrated outputs and requires `calibrated: true`, a session ID, and a calibration ID. A real task/slot classifier and session-specific calibration experiment must be completed before passing outputs to IntentCore.

Example contract: `examples/decoder_output.schema.json`.

```python
from intentcore.vocab import default_vocabulary
from neurobridge.adapters.intentcore_json import observation_from_calibrated_json

obs = observation_from_calibrated_json("decoder_output.json", default_vocabulary())
```

IntentCore's existing action gate should remain fail-closed. A decoded signal must never confirm sending an email, spending money, booking, or another consequential action. The current tools are draft-level only.

## Research question

Can neural representations from a participant/session be mapped into a semantic embedding space in a way that generalises to held-out recording sessions, and can calibrated downstream concept estimates support context-aware, uncertainty-aware intent reconstruction?

The first study should focus on a dataset with trial-aligned neural recordings and known prompted stimuli/transcripts. This tests representation alignment under constrained labels; it does not test unrestricted private thought decoding. A later study can investigate visual imagery or richer semantic content using a dataset designed for those questions.

## Current status

| Component | Status |
|---|---|
| IntentCore software core | Included; existing tests retained |
| Motor-imagery bridge | Included; no claim of semantic decoding |
| Brain-to-Text | Uploaded source snapshot included; not automatically synced with GitHub |
| Neural-to-semantic training/evaluation code | Implemented as experiment scaffold; requires real paired embeddings |
| Decoder-to-IntentCore adapter | Implemented with calibration checks; requires a real calibrated decoder |
| End-to-end live neural-to-AI system | Not yet implemented |

## Provenance

The IntentCore source is included from the user's uploaded `intentcore.zip` and retains its MIT license. Brain-to-Text remains in its upstream repository and has its own dependency, data, model and licensing requirements. Check all upstream licenses before redistributing any weights or dataset files.

## Run the NeuroBridge MVP interface

This workspace includes a local browser interface that exercises the existing IntentCore pipeline. It currently accepts manually selected concepts and generates local email/game/reservation drafts. It does **not** connect to a live neural decoder.

```bash
python run_neurobridge.py
```

Open `http://127.0.0.1:8765` in your browser. Generated files are written to `artifacts/`; audit events are written to `logs/neurobridge.jsonl`. The server binds to localhost only and does not send emails or make bookings.
