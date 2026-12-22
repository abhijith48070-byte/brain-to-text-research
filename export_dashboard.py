"""Export a small, de-identified visualization of the held-out word experiment."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.io import loadmat
from transfer import load, WORDS

def export(data, model_file, destination):
    ck = joblib.load(model_file)
    path = data / "t12.2023.08.15_imagined1stMotor_raw.mat"
    x, y, blocks = load(path)
    d = loadmat(path, variable_names=["binnedTX", "goTrialEpochs", "trialCues", "blockNum", "binSize"])
    go = d["goTrialEpochs"][:, 0].astype(int) - 1
    cues = d["trialCues"].ravel().astype(int)
    block = d["blockNum"].ravel()
    n = int(500 / int(d["binSize"].item()))
    # Match transfer.load's trial inclusion exactly.
    windows = []
    for g, c in zip(go, cues):
        if not 2 <= c <= 8:
            continue
        start, end = g, g+n
        if start < 0 or end > len(block) or block[start] != block[end-1]:
            continue
        windows.append(d["binnedTX"][start:end].astype(int))
    assert len(windows) == len(x)
    idx = np.flatnonzero(blocks == ck["held"])
    scores = ck["model"].decision_function(ck["scaler"].transform(x[idx] - ck["center"]))
    predictions = ck["model"].predict(ck["scaler"].transform(x[idx] - ck["center"]))
    trials = []
    for j, i in enumerate(idx):
        trials.append({"id":j, "reference":WORDS[int(y[i])], "prediction":WORDS[int(predictions[j])],
                       "scores":[round(float(v),4) for v in scores[j]],
                       "signal":windows[i].tolist()})
    payload = {"words":WORDS, "block":int(ck["held"]), "bin_ms":int(d["binSize"].item()),
               "window_ms":n*int(d["binSize"].item()), "trials":trials,
               "accuracy":float(np.mean(predictions == y[idx]))}
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text("window.NEURAL_DATA = " + json.dumps(payload,separators=(",",":")) + ";\n")
    print(f"Exported {len(trials)} held-out trials to {destination}")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--model",type=Path,default=Path("results/word_classifier.joblib"))
    p.add_argument("--out",type=Path,default=Path("dashboard/neural-data.js"))
    a=p.parse_args(); export(a.data,a.model,a.out)
