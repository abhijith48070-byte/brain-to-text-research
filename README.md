# NeuroBridge

**Research workspace for neural-signal decoding, neural-to-semantic alignment, and uncertainty-aware brain-to-AI interaction.**

NeuroBridge combines the existing Brain-to-Text research code with an EEG motor-imagery lab, an experimental neural-to-semantic alignment module, and IntentCore, a guarded intent/action layer. The long-term goal is to investigate how information represented in neural activity can be translated into useful AI interactions.

> **Scientific scope:** This repository is research software, not a general-purpose thought reader. The included EEG experiment classifies four prompted motor-imagery tasks. The Brain-to-Text work is an exploratory imagined-speech decoder based on implanted-cortex recordings. Neither establishes reliable decoding of arbitrary thoughts or imagined scenes. Synthetic signals and feature patches are testing tools, not evidence of neural decoding.

## Architecture

```text
Human neural recordings / public datasets
                 |
                 v
        Signal preprocessing
                 |
                 v
       Neural representation
          /           \
         v             v
 Brain-to-Text     EEG motor imagery
 imagined speech   CSP + classifier
         \             /
          v           v
      Neural-to-semantic alignment
                 |
                 v
       Calibrated intent estimates
                 |
                 v
             IntentCore
       (act / ask / abstain)
                 |
                 v
       Generative AI / draft tools
```

The modules are not yet a single end-to-end live BCI. Their current capabilities and boundaries are described below.

## Repository contents

### 1. Brain-to-Text research (existing source)

The original Brain-to-Text repository source is included at the repository root. It contains the neural speech encoder/decoder experiments, phoneme reconstruction and lexicon components, refinement/evaluation scripts, email demonstration, fixtures, and previously generated result artifacts.

Key entry points include `bit_encoder.py`, `bit_transfer.py`, `phoneme_roundtrip.py`, `refine_decode.py`, `refine_neural.py`, `fetch_data.py`, and `email_pipeline.py`. The original project description is preserved in `docs/BRAIN_TO_TEXT_ORIGINAL_README.md`.

The original dependency list is preserved as `requirements-brain-to-text.txt`. Follow the upstream dataset/model instructions and licensing requirements before downloading or using external data and pretrained models.

### 2. Public EEG Neural Lab

`neural_lab.py` and `run_neural_lab.sh` provide a Streamlit experiment using BCI Competition IV 2a through MOABB. The dataset contains prompted motor-imagery classes. The experiment uses CSP features and logistic regression and supports cross-session evaluation. A synthetic sandbox is also available for software testing; its results must not be presented as human EEG results.

Run on macOS:

```bash
cd NeuroBridge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-neural-lab.txt
./run_neural_lab.sh
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). The first dataset download may take time.

### 3. Neural-to-semantic alignment

`neurobridge/alignment/` contains an experimental paired-embedding alignment pipeline with a ridge baseline, a contrastive projector, and held-out-group retrieval metrics.

It expects an `.npz` file containing:
- `neural`: neural representations, shape `(N, Dn)`;
- `semantic`: paired semantic embeddings, shape `(N, Ds)`;
- `groups`: session or participant-session group IDs, shape `(N,)`;
- `pair_ids`: stable matched-trial IDs, shape `(N,)`.

Example:

```bash
python -m neurobridge.alignment.train \
  --data data/paired_embeddings.npz \
  --validation-group participant_session_02 \
  --test-group participant_session_03 \
  --epochs 100 \
  --out results/alignment_report.json
```

No real paired neural-semantic dataset is bundled, so this code is an experiment scaffold, not a reported scientific result. Fit preprocessing and tune hyperparameters only on training/validation groups; keep the held-out test group untouched until final evaluation.

### 4. IntentCore and decoder adapter

`intentcore/` contains the intent planning, policy, audit, and draft-tool engine. `neurobridge/adapters/` defines a strict adapter for calibrated concept probabilities. Similarity scores or uncalibrated model outputs must not be passed as probabilities. The gate should remain fail-closed, and consequential actions must require explicit user confirmation.

The local MVP interface can be launched with:

```bash
python run_neurobridge.py
```

Then open `http://127.0.0.1:8765`. This interface uses manually selected concepts; it is not a live neural interface.

## Development and tests

Create an environment and install the relevant dependency sets for the module you want to run. The project contains tests for IntentCore, the bridge, and alignment interfaces:

```bash
python -m unittest discover -s tests -t .
```

The Brain-to-Text module has its own test files, including `test_email_pipeline.py` and `test_phoneme_roundtrip.py`; run them in an environment with its declared dependencies installed.

## Current capability status

| Capability | Status |
|---|---|
| Brain-to-Text experimental decoder source | Included; reported results require independent reproduction |
| Public EEG motor-imagery experiment | Included; constrained prompted-task classification |
| Synthetic signal sandbox | Included for software testing only |
| Neural-to-semantic alignment code | Experimental scaffold; requires real paired data |
| IntentCore reasoning and policy engine | Included; manual/simulated/replay inputs supported |
| Calibrated neural decoder → IntentCore | Adapter contract exists; real calibrated integration remains future work |
| Live neural acquisition | Not implemented |
| General imagined-scene or unrestricted thought decoding | Not implemented |
| End-to-end brain-to-AI generation from live signals | Not implemented |

## Research and safety principles

- Report dataset, participant, session, split, preprocessing, and metric details.
- Avoid session/trial leakage and tune only on training/validation data.
- Distinguish implanted-cortex recordings from scalp EEG; results do not transfer automatically between modalities.
- Distinguish actual neural recordings from synthetic data, replayed outputs, and simulated inputs.
- Report uncertainty and abstain when decoder confidence is insufficient.
- Neural predictions alone must never authorise sending messages, purchases, bookings, or other consequential actions.

## Licensing and provenance

This repository combines code from multiple project components. Review the relevant license files and upstream model/dataset terms before redistribution or reuse. Dataset access and pretrained model weights may have separate terms. Do not assume that a code license grants rights to redistribute research data or model artifacts.
