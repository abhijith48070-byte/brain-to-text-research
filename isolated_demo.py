"""Train and inspect a seven-word neural classifier on a held-out block."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from transfer import load, WORDS

def train(data, out, held):
    prefix="t12.2023.08.15_"
    x,y,b=load(data/(prefix+"imagined1stMotor_raw.mat"))
    mask=b!=held
    if not mask.any() or not (~mask).any():
        raise ValueError("Held block must exist and leave training blocks")
    center=x[mask].mean(0)
    xx=[x[mask]-center]; yy=[y[mask]]; ww=[np.ones(mask.sum())]
    for name in ("attempted","reading"):
        sx,sy,_=load(data/(prefix+name+"_raw.mat"),reading=name=="reading")
        xx.append(sx-sx.mean(0)); yy.append(sy)
        ww.append(np.full(len(sy),mask.sum()/(2*len(sy))))
    xx,yy,ww=np.concatenate(xx),np.concatenate(yy),np.concatenate(ww)
    ww*=mask.sum()/ww.sum()
    scaler=StandardScaler().fit(xx,sample_weight=ww)
    model=RidgeClassifier(alpha=1000).fit(scaler.transform(xx),yy,sample_weight=ww)
    pred=model.predict(scaler.transform(x[~mask]-center))
    out.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"scaler":scaler,"center":center,"held":held},out/"word_classifier.joblib")
    report={"held_block":held,"train_target_trials":int(mask.sum()),"test_trials":int((~mask).sum()),
            "accuracy":float(np.mean(pred==y[~mask])),"chance":1/7,
            "examples":[{"reference":WORDS[int(t)],"prediction":WORDS[int(p)]}
                        for t,p in list(zip(y[~mask],pred))[:20]]}
    (out/"isolated_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="examples"},indent=2))

def predict(data, model_path, trial):
    ck=joblib.load(model_path)
    x,y,b=load(data/"t12.2023.08.15_imagined1stMotor_raw.mat")
    idx=np.flatnonzero(b==ck["held"])
    if not 0<=trial<len(idx): raise ValueError(f"Trial must be 0..{len(idx)-1}")
    i=idx[trial]
    pred=ck["model"].predict(ck["scaler"].transform(x[i:i+1]-ck["center"]))[0]
    print("Decoded:",WORDS[int(pred)])
    print("Reference (evaluation only):",WORDS[int(y[i])])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","predict"])
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--held",type=int,default=25)
    p.add_argument("--trial",type=int,default=0)
    a=p.parse_args()
    if a.mode=="train": train(a.data,a.out,a.held)
    else: predict(a.data,a.out/"word_classifier.joblib",a.trial)
