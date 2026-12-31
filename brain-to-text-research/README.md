# NeuroBridge

**Research workspace investigating robust neural representations for constrained, context-aware brain-to-AI interaction.**

**Primary near-term question:** can trial-level neural representations be aligned with paired semantic or task representations and retain retrieval performance on held-out recording sessions and stimuli?

NeuroBridge combines exploratory neural decoding, an EEG motor-imagery experiment, a neural-to-semantic alignment scaffold, and IntentCore, a downstream intent/action prototype. The long-term goal is to investigate how validated information represented in neural activity could support useful AI interactions. The alignment module has not yet been evaluated on a real paired neural–semantic dataset; no neural-semantic performance result is claimed.

> **Scientific scope:** This repository is research software, not a general-purpose thought reader. The included EEG experiment classifies four prompted motor-imagery tasks. The Brain-to-Text work is an exploratory imagined-speech decoder based on implanted-cortex recordings. Neither establishes reliable decoding of arbitrary thoughts or imagined scenes. Synthetic signals and feature patches are testing tools, not evidence of neural decoding.

## Research focus and evidence status

The first tractable study is constrained neural-to-semantic retrieval under held-out-session and held-out-stimulus evaluation. The protocol, hypotheses, leakage controls and current implementation omissions are documented in `docs/EXPERIMENT_PROTOCOL.md`. The research positioning and claim boundaries are in `docs/RESEARCH_POSITIONING.md`.

Current evidence is deliberately separated by modality and task: implanted-cortex speech decoding is not scalp EEG; prompted motor imagery is not semantic decoding; synthetic patches are not neural data; and the IntentCore software tests do not validate neural decoding.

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

`neural_lab.py` and `run_neural_lab.sh` provide a Streamlit experiment using BCI Competition IV 2a through MOABB. The dataset contains prompted motor-imagery classes. The experiment uses CSP features and logistic regression and supports cross-session evaluation. EEG values are converted from volts to microvolts for display. If session metadata is missing, the app stops rather than silently substituting a random split. A synthetic sandbox is also available for software testing; its results must not be presented as human EEG results.

Run on macOS:

```bash
cd NeuroBridge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-neural-lab.txt
python -m streamlit run neural_lab.py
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

Create an environment and install the relevant dependency sets for the module you want to run. For the bridge experiment, install `requirements-bridge.txt`. The project contains tests for IntentCore, the bridge, and alignment interfaces:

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

## Quick-start commands

| Task | Command |
|---|---|
| Install public EEG lab | `python -m pip install -r requirements-neural-lab.txt` |
| Launch public EEG lab | `python -m streamlit run neural_lab.py` |
| Run bridge synthetic smoke test | `python -m bridge.run --synthetic --subjects 1 2 3` |
| Run bridge on public EEG | `python -m pip install -r requirements-bridge.txt && python -m bridge.run --classes 2 --out results/bridge_2class.json` |
| Run software tests | `python -m unittest discover -s tests -t .` |
| Byte-compile Python files | `python -m compileall -q .` |

## Research and safety principles

- Report dataset, participant, session, split, preprocessing, and metric details.
- Avoid session/trial leakage and tune only on training/validation data.
- Distinguish implanted-cortex recordings from scalp EEG; results do not transfer automatically between modalities.
- Distinguish actual neural recordings from synthetic data, replayed outputs, and simulated inputs.
- Do not call a classifier maximum probability a calibrated confidence unless calibration has been evaluated on a separate calibration set.
- Report uncertainty and abstain when decoder confidence is insufficient.
- Neural predictions alone must never authorise sending messages, purchases, bookings, or other consequential actions.

## Licensing and provenance

This repository combines code from multiple project components. Review the relevant license files and upstream model/dataset terms before redistribution or reuse. Dataset access and pretrained model weights may have separate terms. Do not assume that a code license grants rights to redistribute research data or model artifacts.
