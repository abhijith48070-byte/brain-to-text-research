"""Exploratory transfer comparison on T12's seven isolated words."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

WORDS = ["ban", "choice", "day", "feel", "kite", "though", "were"]

def load(path, reading=False):
    d = loadmat(path, variable_names=["binnedTX", "spikePow", "goTrialEpochs",
                                      "trialCues", "blockNum", "binSize"])
    # Align a 500 ms window to go onset. Reading occurs before go.
    n = int(500 / int(d["binSize"].item()))
    go = d["goTrialEpochs"][:,0].astype(int)-1
    cues = d["trialCues"].ravel().astype(int)
    blocks = d["blockNum"].ravel()
    raw = np.concatenate([d["binnedTX"].astype(float),
                          np.sign(d["spikePow"])*np.log1p(np.abs(d["spikePow"]))],axis=1)
    xs, ys, bs = [], [], []
    for g,c in zip(go,cues):
        if not 2 <= c <= 8:
            continue
        start, end = (g-n,g) if reading else (g,g+n)
        if start < 0 or end > len(raw) or blocks[start] != blocks[end-1]:
            continue
        # Two temporal halves retain a little timing information.
        xs.append(np.concatenate([v.mean(0) for v in np.array_split(raw[start:end],2)]))
        ys.append(c-2); bs.append(int(blocks[g]))
    return np.asarray(xs), np.asarray(ys), np.asarray(bs)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,default=Path("results/transfer.json"))
    a = p.parse_args()
    prefix = "t12.2023.08.15_"
    source = {
        "attempted": load(a.data/(prefix+"attempted_raw.mat")),
        "reading": load(a.data/(prefix+"reading_raw.mat"),reading=True)}
    x,y,b = load(a.data/(prefix+"imagined1stMotor_raw.mat"))
    results = {}
    for nblocks in (1,2,3):
        for held in np.unique(b):
            available = [v for v in np.unique(b) if v != held]
            for subset in itertools.combinations(available,nblocks):
                mask = np.isin(b,subset); test = b == held
                xt,yt = x[mask],y[mask]
                for name, domains in {"target_only":[], "attempted":["attempted"],
                                      "reading":["reading"], "both":["attempted","reading"]}.items():
                    # Estimate domain means using training data only.
                    center = xt.mean(0)
                    xx, yy, weights = [xt-center], [yt], [np.ones(len(yt))]
                    for domain in domains:
                        sx,sy,_ = source[domain]
                        xx.append(sx-sx.mean(0)); yy.append(sy)
                        weights.append(np.full(len(sy),len(yt)/(len(domains)*len(sy))))
                    xx, yy, weights = np.concatenate(xx),np.concatenate(yy),np.concatenate(weights)
                    # Keep total training weight constant across comparisons.
                    weights *= len(yt) / weights.sum()
                    scaler = StandardScaler().fit(xx, sample_weight=weights)
                    model = RidgeClassifier(alpha=1000).fit(scaler.transform(xx),yy,sample_weight=weights)
                    pred = model.predict(scaler.transform(x[test]-center))
                    key = f"{nblocks}_blocks/{name}"
                    results.setdefault(key,[]).append(float(np.mean(pred==y[test])))
    report = {"scope":"Exploratory seven-word classification, one participant and session; overlapping folds",
              "chance":1/7,"mean_accuracy":{k:float(np.mean(v)) for k,v in results.items()},
              "fold_accuracies":results}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report["mean_accuracy"],indent=2))

if __name__ == "__main__":
    main()
