# Bridge: real EEG meets the safety gate

**Question:** the gate promises that, among the actions it takes, at most `target_risk` are wrong. That promise assumes
the decoder behaves the same during calibration and use. Real EEG changes between recording days. Does the promise hold
on a different day, and does recalibrating fix it?

**Data:** BCI Competition IV 2a through MOABB: 9 people, two recording days each, imagined left hand, right hand, feet
and tongue. Public. `--classes 2` uses left vs right only.

## What the experiment does, per person
1. Train a CSP + logistic-regression decoder on day 1 and get honest probabilities for every day-1 trial using
   leave-one-run-out cross-validation (each trial is predicted by a model that never saw its run).
2. Calibrate the gate on those day-1 predictions (`RiskControlledGate`).
3. Train on all of day 1, deploy on day 2, and count how often the gate acts and how often those actions are wrong.
4. Recalibrate on the first 2 runs of day 2 and test on the remaining runs.
5. Chain 3 held-out trials into one "action needing 3 concepts" and repeat, sharing the risk across the three.

## Run
```
python -m pip install -r requirements-bridge.txt
python -m bridge.run --synthetic --subjects 1 2 3          # smoke test, no download, numbers are not brain data
python -m bridge.run --subjects 1 2 3 --classes 2 --out bridge_2class.json
python -m bridge.run --classes 2 --out bridge_all_2class.json   # all 9 people
python -m bridge.run --classes 4 --target-risk 0.2 --out bridge_all_4class.json
python -m unittest discover -s tests -t .
```

## Limits
- One decoder family, one dataset, nine people: this is a feasibility check, not a benchmark.
- Chains are built from separate trials, which treats concepts as independent. Real concept sequences may not be.
- Do not compare numbers with published accuracies without matching their protocol.
