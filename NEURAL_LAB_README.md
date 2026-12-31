# NeuroBridge Neural Lab

This is the first data-driven neural-signal module in NeuroBridge. It is deliberately scoped to **motor imagery**: a participant was cued to imagine moving their left hand, right hand, feet or tongue. It does not decode unrestricted thoughts.

## Run on macOS

```bash
cd ~/Downloads/NeuroBridge
chmod +x run_neural_lab.sh
./run_neural_lab.sh
```

The first run creates `.venv`, installs dependencies and launches Streamlit. Open the local URL printed in Terminal (usually `http://localhost:8501`).

If you already have a virtual environment, use:

```bash
source .venv/bin/activate
python -m pip install -r requirements-neural-lab.txt
python -m streamlit run neural_lab.py
```

## Real dataset

Select **Public human EEG dataset** and a participant. Press **Download / load EEG and run experiment**. MOABB downloads BCI Competition IV 2a (BNCI2014-001) on first use. The dataset contains 9 participants, 22 EEG channels, 250 Hz recordings and four prompted motor-imagery classes across two sessions. Two-class mode uses left vs right hand imagery; four-class mode uses left hand, right hand, feet and tongue imagery.

The app trains on one session and tests on the other where the dataset metadata exposes both sessions. It reports held-out accuracy, balanced accuracy, confusion matrix, trial-level prediction and a signal plot. No test-session samples are used to fit the classifier.

## Synthetic mode

Synthetic mode generates toy oscillatory signals and checks the feature/decoder/UI pipeline. It is not human neural data and its metrics must never be presented as BCI performance.

## Method and limitations

The public-data path uses MOABB's standard paradigm preprocessing and MNE's Common Spatial Patterns (CSP), followed by standardisation and logistic regression. The split is by recording session to expose cross-session shift. Results are participant-specific and may vary; this is a baseline experiment, not a clinical system or general-purpose BCI.

Dataset: BCI Competition IV Dataset 2a / BNCI2014-001. Cite Tangermann et al. (2012), *Review of the BCI Competition IV*, Frontiers in Neuroscience 6:55, DOI: 10.3389/fnins.2012.00055. Dataset licence is CC BY-ND 4.0; consult the source terms before redistributing any dataset files or derivatives.
