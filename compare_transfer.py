"""Compare frozen decoders on identical fresh trials."""
import argparse
import json
from pathlib import Path
import numpy as np
def edit(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):
            nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]

def compare(old, new, seed=42):
    a,b=old["examples"],new["examples"]
    if [v["reference"] for v in a] != [v["reference"] for v in b]:
        raise ValueError("Reference order differs")
    words=[v["reference"].split() for v in a]
    e0=np.array([edit(w,v["prediction"].split()) for w,v in zip(words,a)])
    e1=np.array([edit(w,v["prediction"].split()) for w,v in zip(words,b)])
    lengths=np.array([len(w) for w in words])
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(words),size=(5000,len(words)))
    delta=(e1-e0)[draws].sum(1)/lengths[draws].sum(1)
    return {"trials":len(words),"reference_words":int(lengths.sum()),
            "previous_wer":float(e0.sum()/lengths.sum()),
            "transfer_wer":float(e1.sum()/lengths.sum()),
            "delta_wer":float((e1-e0).sum()/lengths.sum()),
            "trial_bootstrap_95_interval":np.percentile(delta,[2.5,97.5]).tolist(),
            "previous_shuffled_wer":old["shuffled_baseline"]["word_error_rate"],
            "transfer_shuffled_wer":new["shuffled_baseline"]["word_error_rate"]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--transfer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    report=compare(json.loads(a.baseline.read_text()),json.loads(a.transfer.read_text()))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
