"""Open-character imagined-speech CTC research baseline.

Train and validate on disjoint blocks of a single participant/session.
The external evaluation file is read only by the evaluate command.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

import numpy as np
from scipy.io import loadmat
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from decoder import matlab_string, metrics

CHARS = " abcdefghijklmnopqrstuvwxyz'"
STRIDE = 8
BLANK = len(CHARS)
IDS = {c:i for i,c in enumerate(CHARS)}

def normalize_text(text):
    text = str(text).lower().replace("’", "'").replace("‘", "'")
    return " ".join(re.sub("[^a-z ']", " ", text).split())

def read_data(path, stride=STRIDE):
    d = loadmat(path, variable_names=["sentenceFeatures", "sentenceText", "goTrialEpochs", "blockNum"])
    starts = d["goTrialEpochs"][:,0].astype(int)-1
    blocks = d["blockNum"].ravel()[starts]
    result, skipped = [], 0
    for features, text, block in zip(d["sentenceFeatures"].ravel(), d["sentenceText"].ravel(), blocks):
        text = normalize_text(matlab_string(text))
        x = np.asarray(features, dtype=np.float32)
        if not text or x.ndim != 2:
            skipped += 1
            continue
        n = len(x)//stride
        x = x[:n*stride].reshape(n,stride,-1).mean(axis=1)
        x = np.sign(x)*np.log1p(np.abs(x))
        need = len(text)+sum(a==b for a,b in zip(text,text[1:]))
        if len(x)<need or not np.isfinite(x).all():
            skipped += 1
            continue
        result.append((x,text,int(block)))
    print(f"Loaded {len(result)} trials, skipped {skipped} from {Path(path).name}", flush=True)
    return result

class GeneralDecoder(nn.Module):
    def __init__(self, features, hidden=128, classes=BLANK+1):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(features,hidden),nn.LayerNorm(hidden),nn.GELU())
        self.context=nn.Conv1d(hidden,hidden,5,padding=2)
        layer=nn.TransformerEncoderLayer(hidden,4,hidden*2,.15,activation="gelu",
                                         batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,3,enable_nested_tensor=False)
        self.out=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,classes))

    def forward(self, x, lengths):
        t=torch.arange(x.size(1),device=x.device)
        valid=t[None,:] < lengths.to(x.device)[:,None]
        x=self.project(x)*valid[:,:,None]
        x=x+torch.nn.functional.gelu(self.context(x.transpose(1,2)).transpose(1,2))
        # Fixed sinusoidal time positions.
        freq=torch.exp(torch.arange(0,x.size(-1),2,device=x.device)*(-np.log(10000.)/x.size(-1)))
        angles=t[:,None]*freq[None,:]
        pos=torch.stack((angles.sin(),angles.cos()),dim=-1).flatten(1)
        x=x+pos[None,:,:]
        x=self.encoder(x,src_key_padding_mask=~valid)
        return self.out(x).log_softmax(-1).transpose(0,1)

def collate(items, mean, std, augment=False):
    xs = [torch.from_numpy((x-mean)/std) for x,_,_ in items]
    if augment:
        for x in xs:
            x.add_(torch.randn_like(x)*.05)
            channels = torch.rand(x.shape[1]) < .03
            x[:,channels] = 0
            if len(x)>20 and random.random()<.5:
                start=random.randrange(len(x)-4)
                x[start:start+random.randint(1,4)] = 0
    lengths = torch.tensor([len(x) for x in xs])
    ys = [torch.tensor([IDS[c] for c in s],dtype=torch.long) for _,s,_ in items]
    return pad_sequence(xs,batch_first=True),lengths,torch.cat(ys),torch.tensor([len(y) for y in ys])

def greedy(logp, lengths):
    out=[]
    for path,n in zip(logp.argmax(-1).T.cpu().numpy(),lengths):
        prev=-1
        chars=[]
        for token in path[:int(n)]:
            if token != prev and token != BLANK:
                chars.append(CHARS[token])
            prev=token
        out.append(normalize_text("".join(chars)))
    return out

def make_lm(sentences):
    # Character trigram model fitted only on training transcripts.
    counts={}
    for text in sentences:
        context="^^"
        for c in text:
            counts.setdefault(context, [0]*len(CHARS))[IDS[c]] += 1
            context=(context+c)[-2:]
    return {ctx:np.log((np.asarray(values,dtype=float)+.3)/(sum(values)+.3*len(CHARS))).tolist()
            for ctx,values in counts.items()}

def beam_decode(logp, lm, weight=.2, beam_size=12, top_k=6):
    neg=-float("inf")
    beams={"":(0.,neg)}
    fallback=-np.log(len(CHARS))
    for frame in logp:
        top=np.argsort(frame[:BLANK])[-top_k:]
        nxt={}
        def add(prefix, pb=neg, pn=neg):
            ob,on=nxt.get(prefix,(neg,neg))
            nxt[prefix]=(np.logaddexp(ob,pb),np.logaddexp(on,pn))
        for prefix,(pb,pn) in beams.items():
            total=np.logaddexp(pb,pn)
            add(prefix,pb=total+frame[BLANK])
            context=("^^"+prefix)[-2:]
            probs=lm.get(context)
            for token in top:
                token=int(token); char=CHARS[token]
                if prefix.endswith(char):
                    add(prefix,pn=pn+frame[token])
                    base=pb
                else:
                    base=total
                if np.isfinite(base):
                    prior=probs[token] if probs else fallback
                    add(prefix+char,pn=base+frame[token]+weight*prior+.3)
        beams=dict(sorted(nxt.items(),key=lambda kv:np.logaddexp(*kv[1]),reverse=True)[:beam_size])
    return normalize_text(max(beams,key=lambda p:np.logaddexp(*beams[p])))

def infer(model, items, mean, std, batch_size):
    preds=[]
    model.eval()
    with torch.no_grad():
        for i in range(0,len(items),batch_size):
            xs=[torch.from_numpy((x-mean)/std) for x,_,_ in items[i:i+batch_size]]
            lengths=torch.tensor([len(x) for x in xs])
            preds.extend(greedy(model(pad_sequence(xs,batch_first=True),lengths),lengths))
    return preds

def session_id(path):
    # Example: t15.2025.01.05
    return Path(path).name.split("_")[0]

def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, val, splits = [], [], {}
    for path in args.data:
        sid=session_id(path)
        if sid in splits:
            raise ValueError("Use one training file per session: "+sid)
        items=read_data(path)
        blocks=sorted({b for _,_,b in items})
        if len(blocks)<2:
            raise ValueError("At least two training blocks required per session.")
        val_blocks=blocks[-max(1,len(blocks)//5):]
        train.extend(item for item in items if item[2] not in val_blocks)
        val.extend(item for item in items if item[2] in val_blocks)
        splits[sid]={"train_blocks":[b for b in blocks if b not in val_blocks],
                     "val_blocks":val_blocks}
    # Compute training-only normalization without concatenating all frames.
    count=sum(len(x) for x,_,_ in train)
    mean=sum(x.sum(0,dtype=np.float64) for x,_,_ in train)/count
    variance=sum((x.astype(np.float64)**2).sum(0) for x,_,_ in train)/count-mean**2
    std=np.sqrt(np.maximum(variance,1e-8)).astype(np.float32)
    mean=mean.astype(np.float32)
    model=GeneralDecoder(len(mean),args.hidden)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=args.lr*.1)
    loss_fn=nn.CTCLoss(blank=BLANK,zero_infinity=False)
    args.out.mkdir(parents=True,exist_ok=True)
    lm=make_lm([s for _,s,_ in train])
    best=float("inf"); history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        order=list(range(len(train)));random.shuffle(order)
        # Sort within random pools to reduce padding while retaining randomness.
        pool=args.batch_size*12
        order=[j for k in range(0,len(order),pool)
               for j in sorted(order[k:k+pool],key=lambda j:len(train[j][0]))]
        batches=[order[k:k+args.batch_size] for k in range(0,len(order),args.batch_size)]
        random.shuffle(batches)
        order=[j for b in batches for j in b]
        losses=[]
        for i in range(0,len(order),args.batch_size):
            batch=[train[j] for j in order[i:i+args.batch_size]]
            x,l,y,yl=collate(batch,mean,std,True)
            opt.zero_grad()
            loss=loss_fn(model(x,l),y,l,yl)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite CTC loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5)
            opt.step();losses.append(float(loss.detach()))
        sched.step()
        pred=infer(model,val,mean,std,args.batch_size)
        score=metrics([s for _,s,_ in val],pred)
        row={"epoch":epoch,"loss":float(np.mean(losses)),**score}
        history.append(row)
        print(json.dumps(row),flush=True)
        # Character error rate selects the checkpoint without looking at external eval.
        if score["character_error_rate"]<best:
            best=score["character_error_rate"]
            torch.save({"model":model.state_dict(),"mean":torch.from_numpy(mean),
                        "std":torch.from_numpy(std),"features":len(mean),"hidden":args.hidden,
                        "epoch":epoch,"splits":splits,"chars":CHARS,"lm":lm,"stride":STRIDE},args.out/"model.pt")
    (args.out/"training.json").write_text(json.dumps({"train_trials":len(train),"validation_trials":len(val),
        "splits":splits,"history":history,"best_validation_cer":best},indent=2))

def evaluate(args):
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if ck["chars"] != CHARS: raise ValueError("Alphabet mismatch")
    items=read_data(args.data)
    split=ck["splits"].get(session_id(args.data))
    if split and set(b for _,_,b in items) & set(split["train_blocks"]+split["val_blocks"]):
        raise ValueError("Evaluation blocks overlap training or validation blocks.")
    model=GeneralDecoder(ck["features"],ck["hidden"])
    model.load_state_dict(ck["model"])
    mean,std=ck["mean"].numpy(),ck["std"].numpy()
    pred=[]; beam=[]
    model.eval()
    with torch.no_grad():
        for i in range(0,len(items),args.batch_size):
            xs=[torch.from_numpy((x-mean)/std) for x,_,_ in items[i:i+args.batch_size]]
            lengths=torch.tensor([len(x) for x in xs])
            logits=model(pad_sequence(xs,batch_first=True),lengths)
            pred.extend(greedy(logits,lengths))
            for j,n in enumerate(lengths):
                beam.append(beam_decode(logits[:int(n),j].numpy(),ck["lm"]))
    ref=[s for _,s,_ in items]
    shuffled=pred.copy();random.Random(42).shuffle(shuffled)
    report={"scope":"One participant, open-character CTC, prompted imagined speech",
            "checkpoint_epoch":ck["epoch"],"trials":len(items),"test_blocks":sorted({b for _,_,b in items}),
            "metrics":metrics(ref,pred),"trigram_beam_metrics":metrics(ref,beam),"shuffled_baseline":metrics(ref,shuffled),
            "examples":[{"reference":r,"prediction":p,"beam":b} for r,p,b in zip(ref,pred,beam)]}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"evaluation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="examples"},indent=2),flush=True)

def predict(args):
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if args.recording:
        d=loadmat(args.recording,variable_names=["sentenceFeatures"])
        trials=d["sentenceFeatures"].ravel()
        if not 0 <= args.trial < len(trials):
            raise ValueError("Trial index outside recording.")
        raw=np.asarray(trials[args.trial],dtype=np.float32)
    else:
        raw=np.asarray(np.load(args.features,allow_pickle=False),dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != ck["features"]:
        raise ValueError("Expected a time-by-feature matrix matching the checkpoint.")
    stride=ck["stride"]
    n=len(raw)//stride
    x=raw[:n*stride].reshape(n,stride,-1).mean(1)
    x=np.sign(x)*np.log1p(np.abs(x))
    x=torch.from_numpy((x-ck["mean"].numpy())/ck["std"].numpy())[None]
    model=GeneralDecoder(ck["features"],ck["hidden"])
    model.load_state_dict(ck["model"]);model.eval()
    with torch.no_grad():
        logp=model(x,torch.tensor([n]))
    print(json.dumps({"greedy":greedy(logp,[n])[0],
                      "trigram_beam":beam_decode(logp[:,0].numpy(),ck["lm"])},indent=2))

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    tr=sub.add_parser("train")
    tr.add_argument("--data",type=Path,nargs="+",required=True)
    tr.add_argument("--out",type=Path,required=True)
    tr.add_argument("--epochs",type=int,default=60)
    tr.add_argument("--hidden",type=int,default=128)
    tr.add_argument("--lr",type=float,default=.001)
    tr.add_argument("--seed",type=int,default=42)
    ev=sub.add_parser("evaluate")
    ev.add_argument("--data",type=Path,required=True)
    ev.add_argument("--checkpoint",type=Path,required=True)
    ev.add_argument("--out",type=Path,required=True)
    pr=sub.add_parser("predict")
    pr.add_argument("--checkpoint",type=Path,required=True)
    src=pr.add_mutually_exclusive_group(required=True)
    src.add_argument("--recording",type=Path)
    src.add_argument("--features",type=Path,help="Raw sentenceFeatures matrix in .npy format")
    pr.add_argument("--trial",type=int,default=0)
    pr.add_argument("--threads",type=int,default=4)
    for parser in (tr,ev):
        parser.add_argument("--batch-size",type=int,default=12)
        parser.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    if args.command=="train": train(args)
    elif args.command=="evaluate": evaluate(args)
    else: predict(args)

if __name__=="__main__":
    main()
