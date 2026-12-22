"""Attempted-speech pretraining and imagined-speech fine-tuning for T15.

The evaluation files are never used for training or normalization.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch
from scipy.io import loadmat
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from decoder import edit, metrics
from general_decoder import GeneralDecoder, read_data, session_id
from phoneme_decoder import (PHONES, BOUND, BLANK, pronunciations, prepare,
                             collate, collapse, build_trie, lexicon_decode)

STRIDE = 4

class TransferDecoder(nn.Module):
    def __init__(self, features, hidden=128):
        super().__init__()
        self.front = nn.Sequential(nn.Conv1d(features,hidden,5,stride=2,padding=2),
                                   nn.GELU())
        self.encoder = GeneralDecoder(hidden,hidden,BLANK+1)

    def forward(self, x, lengths):
        # Padded input is zero. The convolution preserves the valid boundary.
        x=self.front(x.transpose(1,2)).transpose(1,2)
        lengths=(lengths+1)//2
        return self.encoder(x,lengths),lengths

def session_stats(items):
    count=sum(len(x) for x,_,_,_ in items)
    mu=sum(x.sum(0,dtype=np.float64) for x,_,_,_ in items)/count
    var=sum((x.astype(np.float64)**2).sum(0) for x,_,_,_ in items)/count-mu**2
    return mu.astype(np.float32),np.sqrt(np.maximum(var,1e-8)).astype(np.float32)

def normalize(items,mu,sd):
    for x,_,_,_ in items:
        x-=mu
        x/=sd
    return items

def usable(items):
    return [v for v in items if (len(v[0])+1)//2 >= len(v[3])+sum(a==b for a,b in zip(v[3],v[3][1:]))]

def batches(items,size,augment):
    order=list(range(len(items)))
    if augment:
        random.shuffle(order)
        pool=size*12
        order=[j for k in range(0,len(order),pool)
               for j in sorted(order[k:k+pool],key=lambda j:len(items[j][0]))]
    groups=[order[k:k+size] for k in range(0,len(order),size)]
    if augment: random.shuffle(groups)
    for group in groups:
        yield [items[j] for j in group]

def batch_tensors(items, augment=False):
    # Inputs are already standardized using training-only session statistics.
    xs=[]
    for x,_,_,_ in items:
        t=torch.from_numpy(x.copy())
        if augment:
            if random.random()<.7 and len(t)>12:
                factor=random.uniform(.9,1.1)
                t=torch.nn.functional.interpolate(t.T[None],size=max(2,round(len(t)*factor)),
                    mode="linear",align_corners=False)[0].T.contiguous()
            t.add_(torch.randn_like(t)*.07)
            t[:,torch.rand(t.size(1))<.05]=0
            if len(t)>15 and random.random()<.7:
                start=random.randrange(len(t)-5)
                t[start:start+random.randint(1,5)]=0
        xs.append(t)
    ys=[torch.tensor(v[3],dtype=torch.long) for v in items]
    return pad_sequence(xs,batch_first=True),torch.tensor([len(x) for x in xs]),torch.cat(ys),torch.tensor([len(y) for y in ys])

def validation(model,items,size):
    model.eval();errors=total=0
    with torch.no_grad():
        for batch in batches(items,size,False):
            x,l,_,_=batch_tensors(batch)
            logits,lout=model(x,l)
            for pred,(_,_,_,target) in zip(collapse(logits,lout),batch):
                errors+=edit(target,pred);total+=len(target)
    return errors/total

def train(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    pron=pronunciations()
    source=usable(prepare(read_data(args.source,stride=STRIDE),pron))
    sm,ss=session_stats(source)
    normalize(source,sm,ss)
    target=[];val=[];splits={};stats={}
    for path in args.data:
        sid=session_id(path)
        items=usable(prepare(read_data(path,stride=STRIDE),pron))
        blocks=sorted({v[2] for v in items})
        if len(blocks)<2: raise ValueError("Need at least two target blocks")
        vb=blocks[-max(1,len(blocks)//5):]
        fit=[v for v in items if v[2] not in vb]
        mu,sd=session_stats(fit)
        stats[sid]={"mean":torch.from_numpy(mu),"std":torch.from_numpy(sd)}
        normalize(items,mu,sd)
        target.extend(v for v in items if v[2] not in vb)
        val.extend(v for v in items if v[2] in vb)
        splits[sid]={"train_blocks":[b for b in blocks if b not in vb],"val_blocks":vb}
    if session_id(args.source) in splits:
        sid=session_id(args.source)
        used=set(splits[sid]["train_blocks"]+splits[sid]["val_blocks"])
        if used & {v[2] for v in source}: raise ValueError("Source and target blocks overlap")
    model=TransferDecoder(target[0][0].shape[1],args.hidden)
    loss_fn=nn.CTCLoss(blank=BLANK,zero_infinity=True)
    args.out.mkdir(parents=True,exist_ok=True)
    history=[];best=float("inf")
    for phase,epochs,lr in [("source",args.pretrain,.001),("target",args.epochs,.0003)]:
        if not epochs: continue
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.02)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=lr*.1)
        for epoch in range(1,epochs+1):
            model.train()
            data=source if phase=="source" else target+random.sample(source,min(len(source),max(1,len(target)//4)))
            losses=[]
            for batch in batches(data,args.batch_size,True):
                x,l,y,yl=batch_tensors(batch,True)
                # Time warping can make a rare target too long for CTC.
                keep=[i for i in range(len(batch)) if (int(l[i])+1)//2>=len(batch[i][3])+sum(a==b for a,b in zip(batch[i][3],batch[i][3][1:]))]
                if not keep: continue
                if len(keep)!=len(batch):
                    batch=[batch[i] for i in keep]
                    x,l,y,yl=batch_tensors(batch,False)
                opt.zero_grad()
                logits,lout=model(x,l)
                loss=loss_fn(logits,y,lout,yl)
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite CTC loss")
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
                losses.append(float(loss.detach()))
            sched.step()
            row={"phase":phase,"epoch":epoch,"loss":float(np.mean(losses))}
            if phase=="target":
                score=validation(model,val,args.batch_size)
                row["validation_per"]=score
                if score<best:
                    best=score
                    words=Counter(w for _,s,_,_ in target for w in s.split())
                    pairs=Counter()
                    for _,s,_,_ in target:
                        prev="<s>"
                        for w in s.split(): pairs[prev+" "+w]+=1;prev=w
                    torch.save({"model":model.state_dict(),"features":target[0][0].shape[1],
                        "hidden":args.hidden,"phones":PHONES,"epoch":epoch,"splits":splits,
                        "session_stats":stats,"words":dict(words),"pairs":dict(pairs),"stride":STRIDE,
                        "source_session":session_id(args.source),"source_blocks":sorted({v[2] for v in source})},
                        args.out/"model.pt")
            history.append(row)
            print(json.dumps(row),flush=True)
    (args.out/"training.json").write_text(json.dumps({"source_trials":len(source),
        "target_train_trials":len(target),"validation_trials":len(val),"splits":splits,
        "best_validation_per":best,"history":history},indent=2))

def evaluate(args):
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    sid=session_id(args.data)
    if sid not in ck["session_stats"]: raise ValueError("Session calibration unavailable")
    pron=pronunciations()
    items=usable(prepare(read_data(args.data,stride=ck["stride"]),pron))
    split=ck["splits"][sid]
    if sid==ck.get("source_session") and {v[2] for v in items} & set(ck.get("source_blocks",[])):
        raise ValueError("Evaluation overlaps source pretraining blocks")
    if {v[2] for v in items} & set(split["train_blocks"]+split["val_blocks"]):
        raise ValueError("Evaluation blocks overlap training or validation")
    stats=ck["session_stats"][sid]
    normalize(items,stats["mean"].numpy(),stats["std"].numpy())
    model=TransferDecoder(ck["features"],ck["hidden"])
    model.load_state_dict(ck["model"]);model.eval()
    trie=build_trie(pron);pred=[];errors=total=0
    with torch.no_grad():
        for batch in batches(items,args.batch_size,False):
            x,l,_,_=batch_tensors(batch)
            logits,lout=model(x,l)
            for j,(n,guess,(_,_,_,target)) in enumerate(zip(lout,collapse(logits,lout),batch)):
                errors+=edit(target,guess);total+=len(target)
                pred.append(lexicon_decode(logits[:int(n),j].numpy(),trie,ck["words"],ck["pairs"]))
    ref=[v[1] for v in items]
    shuffled=pred.copy();random.Random(42).shuffle(shuffled)
    report={"scope":"T15, attempted pretraining and imagined-speech fine-tuning",
        "checkpoint_epoch":ck["epoch"],"trials":len(items),"test_blocks":sorted({v[2] for v in items}),
        "phoneme_error_rate":errors/total,"metrics":metrics(ref,pred),
        "shuffled_baseline":metrics(ref,shuffled),
        "examples":[{"reference":r,"prediction":p} for r,p in zip(ref,pred)]}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"evaluation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="examples"},indent=2),flush=True)

def predict(args):
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    sid=args.session or (session_id(args.recording) if args.recording else None)
    if sid not in ck["session_stats"]: raise ValueError("A calibrated session is required")
    if args.recording:
        raw=loadmat(args.recording,variable_names=["sentenceFeatures"])["sentenceFeatures"].ravel()
        if not 0<=args.trial<len(raw): raise ValueError("Trial outside recording")
        raw=np.asarray(raw[args.trial],dtype=np.float32)
    else:
        raw=np.asarray(np.load(args.features,allow_pickle=False),dtype=np.float32)
    if raw.ndim!=2 or raw.shape[1]!=ck["features"]: raise ValueError("Feature shape mismatch")
    stride=ck["stride"];n=len(raw)//stride
    x=raw[:n*stride].reshape(n,stride,-1).mean(1)
    x=np.sign(x)*np.log1p(np.abs(x))
    stats=ck["session_stats"][sid]
    x=torch.from_numpy((x-stats["mean"].numpy())/stats["std"].numpy())[None]
    model=TransferDecoder(ck["features"],ck["hidden"])
    model.load_state_dict(ck["model"]);model.eval()
    with torch.no_grad():
        logits,lout=model(x,torch.tensor([n]))
    print(json.dumps({"text":lexicon_decode(logits[:int(lout[0]),0].numpy(),
                      build_trie(pronunciations()),ck["words"],ck["pairs"])},indent=2))

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    tr=sub.add_parser("train")
    tr.add_argument("--source",type=Path,required=True)
    tr.add_argument("--data",type=Path,nargs="+",required=True)
    tr.add_argument("--out",type=Path,required=True)
    tr.add_argument("--pretrain",type=int,default=40)
    tr.add_argument("--epochs",type=int,default=80)
    tr.add_argument("--hidden",type=int,default=128)
    tr.add_argument("--seed",type=int,default=1337)
    ev=sub.add_parser("evaluate")
    ev.add_argument("--data",type=Path,required=True)
    ev.add_argument("--checkpoint",type=Path,required=True)
    ev.add_argument("--out",type=Path,required=True)
    pr=sub.add_parser("predict");pr.add_argument("--checkpoint",type=Path,required=True)
    src=pr.add_mutually_exclusive_group(required=True)
    src.add_argument("--recording",type=Path);src.add_argument("--features",type=Path)
    pr.add_argument("--trial",type=int,default=0);pr.add_argument("--session")
    pr.add_argument("--threads",type=int,default=4)
    for parser in (tr,ev):
        parser.add_argument("--batch-size",type=int,default=12)
        parser.add_argument("--threads",type=int,default=4)
    args=p.parse_args();torch.set_num_threads(args.threads)
    if args.command=="train": train(args)
    elif args.command=="evaluate": evaluate(args)
    else: predict(args)

if __name__=="__main__": main()
