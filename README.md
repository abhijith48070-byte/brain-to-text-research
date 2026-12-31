NeuroBridge

Towards Neural-to-Semantic Intelligence and Brain–AI Interaction

NeuroBridge is an open research and engineering programme exploring how neural activity can be transformed into meaningful representations that AI systems can understand, reason about, and use.

The long-term vision is to develop a brain-to-AI interface that connects neural signals with semantic representations, reconstructs user intent under uncertainty, and enables more natural interaction between humans and intelligent systems.

Rather than treating neural decoding as an isolated prediction problem, NeuroBridge investigates a broader pipeline:

Neural Activity → Representation Learning → Semantic Alignment → Intent Reconstruction → AI Interaction

The project is an evolving research framework. Its components have different levels of experimental maturity, and the complete neural-to-AI pipeline has not yet been demonstrated.

⸻

1. Research Vision

Human communication involves more than converting neural activity into words.

Meaning, context, intention, uncertainty, and the desired outcome all influence how people communicate.

NeuroBridge explores whether neural representations can be connected to semantic representations and subsequently used to reconstruct higher-level intent.

The central research direction is to investigate three interconnected problems:

1. Neural Representation: How can useful representations be extracted from neural recordings?
2. Semantic Alignment: Can neural representations be mapped into a semantic space that preserves meaningful information?
3. Intent Reconstruction: Can semantic information support reliable, uncertainty-aware interaction with AI systems?

The ultimate objective is to investigate interfaces in which users can communicate with AI systems through neural information rather than relying exclusively on conventional input methods.

This remains a long-term research objective, not an established capability of the current implementation.

⸻

2. System Architecture

NeuroBridge is organised around three connected components.

              NEURAL RECORDINGS
                     |
                     v
             BRAIN-TO-TEXT
          Neural Speech Decoding
                     |
                     v
           NEURAL REPRESENTATIONS
                     |
                     v
        NEURAL-SEMANTIC ALIGNMENT
          Representation Mapping
                     |
                     v
          SEMANTIC REPRESENTATIONS
                     |
                     v
                INTENTCORE
          Intent Reconstruction
                     |
                     v
           UNCERTAINTY GATE
             Act / Ask / Abstain
                     |
                     v
              AI INTERACTION
          Drafts and Useful Outputs

Component A — Brain-to-Text

The existing Brain-to-Text research work explores neural speech decoding using implanted-cortex recordings.

Its exploratory imagined-speech experiment investigates the relationship between neural activity, phoneme predictions, and language reconstruction.

The upstream project README reports:

* A one-participant implanted-cortex experiment.
* A reported word error rate of 43.2% on 50 held-out March examples.
* Synthetic feature-patch experiments used for pipeline testing.

These are repository-reported results and have not been independently reproduced as part of NeuroBridge.

Synthetic feature patches are not actual brain recordings and do not demonstrate imagined-word decoding.

The recordings are from implanted cortex, not consumer EEG.

Role in NeuroBridge: Provide a potential source of neural representations for subsequent alignment experiments.

Component B — Neural-to-Semantic Alignment

This is the central new research direction within NeuroBridge.

The objective is to investigate whether representations extracted from neural recordings can be mapped into a semantic embedding space.

The current implementation provides:

* Paired neural and semantic embedding inputs.
* Ridge regression as a baseline.
* A symmetric contrastive neural projector.
* Group-held-out evaluation.
* Paired retrieval metrics.
* Train-only preprocessing.
* Validation-based model selection.
* Test-set separation to reduce evaluation leakage.

The experiment requires four corresponding data arrays:

Input	Description
neural	Neural representations with shape (N, Dn)
semantic	Semantic embeddings with shape (N, Ds)
groups	Session or participant-session identifiers
pair_ids	Stable identifiers connecting corresponding observations

Each neural representation must correspond to its paired semantic observation.

The current repository does not include a real paired neural-semantic dataset. Consequently, the implementation is an experimental framework rather than evidence of successful neural-semantic decoding.

Component C — IntentCore

IntentCore is the intent reconstruction and interaction layer.

It provides a structured pipeline for converting observations into possible actions while accounting for uncertainty and execution policies.

Its architecture includes:

Concept Source
      |
      v
Observation
      |
      v
Intent Reconstruction
      |
      v
Action Gate
      |
      +------ Act
      |
      +------ Ask
      |
      +------ Abstain
      |
      v
AI Planner
      |
      v
Policy Engine
      |
      v
Execution Tools
      |
      v
Audit Log

IntentCore currently supports manual, simulated, and replayed inputs.

It does not contain a live EEG or implanted-neural decoder.

The system uses a closed concept vocabulary and requires calibrated probabilities for downstream observations.

An embedding similarity score alone is not a calibrated probability.

The existing adapter therefore checks calibration metadata before accepting decoder outputs.

Safety principle: Uncertain neural interpretations must not independently authorise consequential actions.

Sending emails, spending money, making reservations, or performing other consequential operations must require appropriate confirmation.

⸻

3. Research Questions

NeuroBridge is guided by the following research questions.

RQ1 — Neural Representation Learning

Can useful neural representations be extracted from recordings while preserving information relevant to a person’s intended communication?

RQ2 — Neural-Semantic Alignment

Can neural representations be mapped into a semantic embedding space that preserves meaningful information about paired stimuli or linguistic content?

RQ3 — Cross-Session Generalisation

Can an alignment model trained on one recording session generalise to previously unseen sessions or participants?

RQ4 — Uncertainty-Aware Intent Reconstruction

Can calibrated semantic or concept-level estimates support reliable intent reconstruction while allowing the system to ask for clarification or abstain when uncertain?

RQ5 — Context-Aware AI Interaction

Can reconstructed intent be used to support useful AI interactions without allowing uncertain neural predictions to trigger consequential actions?

These questions form a progressive research programme. They are not claims that the corresponding capabilities have already been achieved.

⸻

4. Current Research and Engineering Status

Component	Current status
Brain-to-Text	Existing exploratory research source included
IntentCore	Existing software implementation integrated
Motor-imagery bridge	CSP and logistic-regression feasibility implementation
Neural-semantic alignment	Training and evaluation scaffold implemented
Ridge baseline	Implemented
Contrastive neural projector	Implemented
Group-held-out retrieval evaluation	Implemented
IntentCore decoder adapter	Implemented with calibration checks
Real paired neural-semantic dataset	Not yet integrated
Real calibrated semantic decoder	Not yet implemented
Live neural-to-AI interaction	Not yet implemented

The repository includes software components and experimental infrastructure, but the complete system remains a research objective.

⸻

5. Experimental Methodology

The initial alignment study is intended to investigate representation mapping using trial-aligned neural recordings and known stimuli or transcripts.

Proposed experimental pipeline

1. Obtain neural recordings associated with known experimental trials.
2. Extract neural representations using a documented neural encoder.
3. Generate semantic embeddings from the corresponding stimuli or transcripts using a documented frozen text encoder.
4. Match neural and semantic observations using stable trial identifiers.
5. Divide observations into training, validation, and held-out test groups.
6. Train a ridge regression baseline.
7. Train the contrastive neural projector.
8. Compare retrieval performance on held-out groups.
9. Investigate cross-session and cross-participant generalisation.

Evaluation considerations

The experiment should report:

* Dataset and recording modality.
* Participant and session information.
* Neural encoder and semantic encoder.
* Preprocessing methodology.
* Training and validation configuration.
* Held-out evaluation metrics.
* Baseline comparisons.
* Retrieval performance.
* Statistical uncertainty.
* Limitations and potential sources of leakage.

Preprocessing must be fitted using training data only.

The test group must not be used for hyperparameter selection.

For multi-participant experiments, participant-level separation should be considered in addition to session-level separation.

Running the alignment experiment

Prepare an .npz file containing:

neural
semantic
groups
pair_ids

Then execute:

python -m neurobridge.alignment.train \
  --data data/paired_embeddings.npz \
  --validation-group participant_session_02 \
  --test-group participant_session_03 \
  --epochs 100 \
  --out results/alignment_report.json

The command runs the implemented alignment experiment and generates a report.

It does not establish scientific validity by itself. Meaningful conclusions require appropriate real-world data, experimental controls, and reproducible evaluation.

⸻

6. Connecting Brain-to-Text with NeuroBridge

The Brain-to-Text source snapshot is included under:

brain-to-text-research/

The intended integration involves extracting representations from the neural encoder and pairing them with the corresponding experimental stimuli or transcripts.

The integration must preserve the original experimental split boundaries.

In particular:

* Neural and semantic observations must correspond to the same trials.
* Test references must not be used for training.
* Test data must not influence model selection.
* Synthetic neural features must not be represented as observed neural activity.
* Representation extraction must be documented and reproducible.

The integration plan is documented in:

docs/BRAIN_TO_TEXT_ALIGNMENT_INTEGRATION.md

⸻

7. Motor-Imagery Research Bridge

NeuroBridge also includes a separate motor-imagery feasibility implementation under:

bridge/

It uses Common Spatial Patterns (CSP) and logistic regression for motor-imagery classification.

This component provides a separate investigation into neural signal processing and classification.

Motor-imagery classification is not equivalent to semantic decoding, imagined speech recognition, or unrestricted thought interpretation.

Its results should therefore be evaluated and reported independently.

⸻

8. Safety and Responsible Research

NeuroBridge is intended to investigate human-centred neural interaction.

The project follows several important principles:

Uncertainty must be represented.

Neural predictions are estimates, not direct access to a person’s thoughts.

Calibration matters.

Similarity scores and uncalibrated model outputs must not be treated as reliable probabilities.

Consequential actions require confirmation.

A neural prediction should not independently authorise financial transactions, bookings, communications, or other consequential operations.

Evaluation must be reproducible.

Data splits, preprocessing, model selection, and evaluation procedures must be documented.

Scientific limitations must be disclosed.

Results from implanted neural recordings, scalp EEG, motor-imagery experiments, and simulated data must not be treated as interchangeable.

⸻

9. Repository Structure

brain-to-text-research/
│
├── .github/
│   ├── ISSUE_TEMPLATE/
│   └── workflows/
│
├── bridge/
│   └── Motor-imagery feasibility implementation
│
├── intentcore/
│   └── Intent reconstruction and action engine
│
├── neurobridge/
│   ├── adapters/
│   │   └── IntentCore integration
│   │
│   └── alignment/
│       └── Neural-semantic alignment experiments
│
├── brain-to-text-research/
│   └── Brain-to-Text source snapshot
│
├── docs/
│   ├── BRAIN_TO_TEXT_ALIGNMENT_INTEGRATION.md
│   ├── DATASETS_AND_MODELS.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── REPRODUCIBILITY_CHECKLIST.md
│   ├── RESEARCH_PLAN.md
│   └── RESEARCH_POSITIONING.md
│
├── examples/
│
├── tests/
│
├── neural_lab.py
├── run_neural_lab.sh
├── run_neurobridge.py
├── webapp.py
│
├── pyproject.toml
├── requirements-alignment.txt
├── requirements-bridge.txt
└── requirements-neural-lab.txt

⸻

10. Installation and Quick Start

Requirements

* Python 3.10 or later.
* A compatible environment for the selected dependencies.
* Additional dependencies for individual research components.

Create an environment

python -m venv .venv
source .venv/bin/activate

Install the project

python -m pip install --upgrade pip
python -m pip install -e .

Run the tests

python -m unittest discover -s tests -t .

Run the IntentCore demonstration

python -m intentcore demo \
  --concept task=email \
  --concept recipient=professor \
  --concept purpose=thanks

This demonstration uses typed concepts. It does not involve neural decoding.

Run the local NeuroBridge interface

python run_neurobridge.py

Open:

http://127.0.0.1:8765

The local interface allows users to select concepts and generate draft-level outputs.

It currently does not connect to a live neural decoder, send emails, or make reservations.

⸻

11. Opportunities for Research Collaboration

NeuroBridge is an evolving research programme, and feedback from researchers working in neuroscience, machine learning, and brain-computer interfaces is particularly valuable.

Areas where research discussion and contributions would be useful include:

* Neural representation learning.
* Neural-semantic alignment methods.
* Cross-session and cross-participant generalisation.
* Trial-aligned neural and semantic datasets.
* Neural decoding evaluation methodologies.
* Representation learning and contrastive objectives.
* Probability calibration and uncertainty estimation.
* Safe interfaces between neural decoding and AI systems.

Researchers interested in reviewing the methodology, discussing experimental design, or suggesting suitable datasets are welcome to explore the repository.

⸻

12. Roadmap

Stage 1 — Research Infrastructure

* Integrate existing IntentCore implementation.
* Include Brain-to-Text source snapshot.
* Add neural-semantic alignment scaffold.
* Implement ridge regression baseline.
* Implement contrastive alignment model.
* Add group-held-out evaluation infrastructure.
* Add decoder adapter with calibration checks.
* Add software tests and CI workflow.

Stage 2 — Experimental Validation

* Identify an appropriate paired neural-semantic dataset.
* Extract documented neural representations.
* Generate corresponding semantic embeddings.
* Run baseline alignment experiments.
* Evaluate cross-session generalisation.
* Investigate cross-participant generalisation.
* Publish reproducible experimental results.

Stage 3 — Intent Reconstruction

* Develop a real concept-level decoder.
* Investigate session-specific calibration.
* Evaluate uncertainty and abstention.
* Connect validated decoder outputs to IntentCore.

Stage 4 — Advanced Brain–AI Interaction

* Investigate richer semantic representations.
* Explore context-aware intent reconstruction.
* Evaluate interactive neural-to-AI workflows.
* Investigate safe, confirmation-based AI actions.

⸻

13. Scientific Limitations

NeuroBridge does not currently decode arbitrary thoughts, unrestricted imagined scenes, or general human intentions directly from neural activity.

The current components have distinct limitations:

* Brain-to-Text is an exploratory implanted-cortex research implementation.
* The motor-imagery bridge is a separate EEG classification experiment.
* The alignment framework requires real paired neural-semantic observations.
* IntentCore currently accepts manual, simulated, and replayed inputs.
* The decoder adapter requires calibrated concept probabilities.
* The complete live neural-to-AI pipeline has not been implemented or experimentally validated.

These limitations are central to interpreting the project correctly.

⸻

14. Citation and Licensing

NeuroBridge combines original project code with third-party research software and external data or model interfaces.

The root repository includes an MIT licence for applicable original project code.

Individual components, external datasets, pretrained weights, and upstream implementations may have separate licensing and attribution requirements.

Please consult:

LICENSE
CITATION.cff
THIRD_PARTY_NOTICES.md

The Brain-to-Text source and other upstream components should be cited and used according to their respective requirements.

⸻

15. The Long-Term Goal

The long-term direction of NeuroBridge is to investigate a different way for humans to interact with intelligent systems.

Instead of limiting interaction to conventional keyboards, screens, and spoken commands, the research explores whether neural representations can eventually provide a meaningful interface between human cognition and AI systems.

Achieving this requires progress in neural decoding, representation learning, semantic alignment, uncertainty modelling, and responsible AI interaction.

NeuroBridge is an attempt to bring these research directions together into one coherent, testable framework.

⸻

Repository: brain-to-text-research

Research direction: Neural Representation Learning · Neural-Semantic Alignment · Intent Reconstruction · Brain–AI Interaction
