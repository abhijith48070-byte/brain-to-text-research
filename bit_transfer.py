"""Adapt released BIT T15 neural weights to the Kunz inner-speech recordings.

The encoder implementation is from MAS-BIT under the MIT license. See
licenses/MAS-BIT-MIT.txt. This experiment uses the BIT encoder and phoneme
readout, not the full MAS-BIT language-agent system.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from safetensors import safe_open
from bit_encoder import NeuralEncoder
from decoder import matlab_string, edit, metrics
from general_decoder import normalize_text, session_id
from phoneme_decoder import (PHONES, BOUND, BLANK, pronunciations, encode,
                             collapse, build_trie, lexicon_decode)

BASE_SHA="0bdc7d5b64ea50cd5a20ed677696167c12a46a6ddb5b897787e78e9a28ae07a7"
BIT_VOCAB=["BLANK"]+PHONES+["SIL"]
assert len(BIT_VOCAB)==41

def config():
    return SimpleNamespace(hidden_size=384,patch_size=5,smooth_sd=2,n_heads=6,
        inter_size=512,dropout=.4,input_dropout=.2,n_layers=7,
        max_frames=8192,rope_theta=10000.)

def check_base(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    if h.hexdigest()!=BASE_SHA: raise ValueError("BIT checkpoint checksum mismatch")

class BitModel(nn.Module):
    def __init__(self,base):
        super().__init__()
        check_base(base)
        self.encoder=NeuralEncoder(config(),{"t15":512})
        self.head=nn.Linear(384,41)
        with safe_open(base,framework="pt",device="cpu") as f:
            prefix="encoders.t15."
            state={k[len(prefix):]:f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
            self.encoder.load_state_dict(state,strict=True)
            head={k.removeprefix("phoneme_heads.t15."):f.get_tensor(k)
                  for k in f.keys() if k.startswith("phoneme_heads.t15.")}
        # Reorder original BLANK, phones, SIL to our phones, SIL, BLANK.
        order=list(range(1,40))+[40,0]
        self.head.load_state_dict({k:v[order] for k,v in head.items()})
        self.encoder.eval()

    @torch.no_grad()
    def prefix(self,spikes,valid,timestamp):
        e=self.encoder
        e.eval()
        x,mask,t=e.patch(e.smoothing(spikes),valid,timestamp)
        x=e.input_projections["t15"](x)
        n=x.shape[1]
        attn=torch.eye(n,device=x.device,dtype=torch.long)[None].expand(x.shape[0],-1,-1) | mask[:,None,:].expand(-1,n,-1)
        for layer in e.layers[:-1]: x=layer(x,attn,t)
        return x,mask,t

    def finish(self,x,mask,t):
        n=x.shape[1]
        attn=torch.eye(n,device=x.device,dtype=torch.long)[None].expand(x.shape[0],-1,-1) | mask[:,None,:].expand(-1,n,-1)
        x=self.encoder.layers[-1](x,attn,t)
        x=self.encoder.out_norm(x)
        return self.head(x).log_softmax(-1).transpose(0,1)

def read(path,pron):
    d=loadmat(path,variable_names=["sentenceFeatures","sentenceText","goTrialEpochs","blockNum","binSize"])
    if int(d["binSize"].item())!=10: raise ValueError("Expected original 10 ms bins")
    blocks=d["blockNum"].ravel()[d["goTrialEpochs"][:,0].astype(int)-1]
    rows=[];skipped=0
    for raw,text,block in zip(d["sentenceFeatures"].ravel(),d["sentenceText"].ravel(),blocks):
        text=normalize_text(matlab_string(text))
        y=encode(text,pron)
        x=np.asarray(raw,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=512 or not y:
            skipped+=1;continue
        n=len(x)//2
        x=x[:2*n].reshape(n,2,512).mean(1)
        patches=(n+4)//5
        if patches<len(y)+sum(a==b for a,b in zip(y,y[1:])) or not np.isfinite(x).all():
            skipped+=1;continue
        rows.append((x,text,int(block),y))
    print(f"Loaded {len(rows)} trials, skipped {skipped}: {path.name}",flush=True)
    return rows

def stats(rows):
    n=sum(len(x) for x,_,_,_ in rows)
    mu=sum(x.sum(0,dtype=np.float64) for x,_,_,_ in rows)/n
    var=sum((x.astype(np.float64)**2).sum(0) for x,_,_,_ in rows)/n-mu**2
    return mu.astype(np.float32),np.sqrt(np.maximum(var,1e-8)).astype(np.float32)

def normalize(rows,mu,sd):
    return [((x-mu)/sd,s,b,y) for x,s,b,y in rows]

def cache_prefix(model,rows,batch_size):
    # Sort for efficient padding, restore original order.
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][0]))
    cached=[None]*len(rows)
    for start in range(0,len(order),batch_size):
        ids=order[start:start+batch_size]
        xs=[torch.from_numpy(rows[i][0]) for i in ids]
        lengths=torch.tensor([len(x) for x in xs])
        size=((int(lengths.max())+4)//5)*5
        padded=torch.zeros(len(xs),size,512)
        for j,x in enumerate(xs): padded[j,:len(x)]=x
        valid=(torch.arange(size)[None,:]<lengths[:,None]).long()
        times=torch.arange(size)[None,:].expand(len(xs),-1)
        x,mask,t=model.prefix(padded,valid,times)
        for j,i in enumerate(ids):
            n=int(mask[j].sum())
            cached[i]=(x[j,:n].clone(),t[j,:n].clone(),rows[i][1],rows[i][3])
        if start%40==0: print("Encoded",min(start+batch_size,len(order)),"/",len(order),flush=True)
    return cached

def pack(rows):
    xs=[r[0] for r in rows]
    ts=[r[1] for r in rows]
    x=pad_sequence(xs,batch_first=True)
    t=pad_sequence(ts,batch_first=True)
    lengths=torch.tensor([len(v) for v in xs])
    mask=(torch.arange(x.shape[1])[None,:]<lengths[:,None]).long()
    ys=[torch.tensor(r[3],dtype=torch.long) for r in rows]
    return x,mask,t,lengths,torch.cat(ys),torch.tensor([len(y) for y in ys])

def evaluate_cache(model,rows,size,decode=False,trie=None,words=None,pairs=None):
    model.eval();errors=total=0;pred=[]
    with torch.no_grad():
        for i in range(0,len(rows),size):
            batch=rows[i:i+size]
            x,m,t,l,_,_=pack(batch)
            logp=model.finish(x,m,t)
            for j,(p,n,r) in enumerate(zip(collapse(logp,l),l,batch)):
                errors+=edit(r[3],p);total+=len(r[3])
                if decode: pred.append(lexicon_decode(logp[:int(n),j].numpy(),trie,words,pairs))
    return errors/total,pred

def train(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    pron=pronunciations();model=BitModel(args.base)
    train_rows=[];val_rows=[];session_stats={};splits={}
    for path in args.data:
        sid=session_id(path);rows=read(path,pron)
        blocks=sorted({r[2] for r in rows})
        if len(blocks)<2: raise ValueError("Need multiple blocks")
        vb=blocks[-max(1,len(blocks)//5):]
        fit=[r for r in rows if r[2] not in vb]
        mu,sd=stats(fit)
        session_stats[sid]={"mean":torch.from_numpy(mu),"std":torch.from_numpy(sd)}
        rows=normalize(rows,mu,sd)
        train_rows.extend(r for r in rows if r[2] not in vb)
        val_rows.extend(r for r in rows if r[2] in vb)
        splits[sid]={"train_blocks":[b for b in blocks if b not in vb],"val_blocks":vb}
    train_cache=cache_prefix(model,train_rows,args.cache_batch)
    val_cache=cache_prefix(model,val_rows,args.cache_batch)
    del train_rows,val_rows
    zero_per,_=evaluate_cache(model,val_cache,args.batch_size)
    print("Pretrained validation PER",zero_per,flush=True)
    for p in model.parameters(): p.requires_grad=False
    for module in (model.encoder.layers[-1],model.encoder.out_norm,model.head):
        for p in module.parameters(): p.requires_grad=True
    opt=torch.optim.AdamW([
        {"params":model.encoder.layers[-1].parameters(),"lr":args.lr},
        {"params":model.encoder.out_norm.parameters(),"lr":args.lr},
        {"params":model.head.parameters(),"lr":args.head_lr}],weight_decay=.01)
    lossfn=nn.CTCLoss(blank=BLANK,zero_infinity=True)
    words={};pairs={}
    from collections import Counter
    words=Counter(w for r in train_cache for w in r[2].split())
    pairs=Counter()
    for r in train_cache:
        prev="<s>"
        for w in r[2].split(): pairs[prev+" "+w]+=1;prev=w
    args.out.mkdir(parents=True,exist_ok=True)
    def save(epoch,score):
        torch.save({"last_layer":model.encoder.layers[-1].state_dict(),
            "out_norm":model.encoder.out_norm.state_dict(),"head":model.head.state_dict(),
            "session_stats":session_stats,"splits":splits,"base_sha":BASE_SHA,
            "epoch":epoch,"validation_per":score,"words":dict(words),"pairs":dict(pairs)},
            args.out/"adapter.pt")
    best=zero_per;save(0,best)
    history=[{"epoch":0,"validation_per":zero_per}]
    params=[p for p in model.parameters() if p.requires_grad]
    for epoch in range(1,args.epochs+1):
        model.eval()  # Keep frozen prefix and pretrained dropout deterministic.
        order=list(range(len(train_cache)));random.shuffle(order);losses=[]
        for start in range(0,len(order),args.batch_size):
            rows=[train_cache[i] for i in order[start:start+args.batch_size]]
            x,m,t,l,y,yl=pack(rows)
            opt.zero_grad()
            logp=model.finish(x,m,t)
            loss=lossfn(logp,y,l,yl)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite CTC loss")
            loss.backward();nn.utils.clip_grad_norm_(params,2);opt.step()
            losses.append(float(loss.detach()))
        score,_=evaluate_cache(model,val_cache,args.batch_size)
        row={"epoch":epoch,"loss":float(np.mean(losses)),"validation_per":score}
        history.append(row);print(json.dumps(row),flush=True)
        if score<best: best=score;save(epoch,score)
    (args.out/"training.json").write_text(json.dumps({"splits":splits,"base_sha":BASE_SHA,
        "pretrained_validation_per":zero_per,"best_validation_per":best,
        "train_trials":len(train_cache),"validation_trials":len(val_cache),"history":history},indent=2))

def load_adapter(base,adapter):
    model=BitModel(base)
    ck=torch.load(adapter,map_location="cpu",weights_only=True)
    if ck["base_sha"]!=BASE_SHA: raise ValueError("Adapter base mismatch")
    return model,ck

def apply_adapter(model,ck):
    model.encoder.layers[-1].load_state_dict(ck["last_layer"])
    model.encoder.out_norm.load_state_dict(ck["out_norm"])
    model.head.load_state_dict(ck["head"])
    model.eval()

def evaluate(args):
    model,ck=load_adapter(args.base,args.adapter)
    sid=session_id(args.data)
    if sid not in ck["session_stats"]: raise ValueError("No training calibration for session")
    pron=pronunciations();rows=read(args.data,pron)
    split=ck["splits"][sid]
    if {r[2] for r in rows} & set(split["train_blocks"]+split["val_blocks"]):
        raise ValueError("Evaluation overlaps training or validation blocks")
    s=ck["session_stats"][sid]
    rows=normalize(rows,s["mean"].numpy(),s["std"].numpy())
    cache=cache_prefix(model,rows,args.cache_batch)
    trie=build_trie(pron)
    zero_per,zero=evaluate_cache(model,cache,args.batch_size,True,trie,ck["words"],ck["pairs"])
    apply_adapter(model,ck)
    per,pred=evaluate_cache(model,cache,args.batch_size,True,trie,ck["words"],ck["pairs"])
    refs=[r[1] for r in rows]
    shuffled=pred.copy();random.Random(42).shuffle(shuffled)
    report={"scope":"BIT T15 pretrained encoder and phoneme head, Kunz inner speech",
        "checkpoint_epoch":ck["epoch"],"trials":len(rows),"test_blocks":sorted({r[2] for r in rows}),
        "pretrained_phoneme_error_rate":zero_per,"adapted_phoneme_error_rate":per,
        "pretrained_metrics":metrics(refs,zero),"metrics":metrics(refs,pred),
        "shuffled_baseline":metrics(refs,shuffled),
        "examples":[{"reference":r,"prediction":p,"pretrained":z} for r,p,z in zip(refs,pred,zero)]}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"evaluation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="examples"},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    tr=sub.add_parser("train")
    tr.add_argument("--data",type=Path,nargs="+",required=True)
    tr.add_argument("--out",type=Path,required=True)
    tr.add_argument("--epochs",type=int,default=12)
    tr.add_argument("--lr",type=float,default=2e-5)
    tr.add_argument("--head-lr",type=float,default=1e-4)
    tr.add_argument("--seed",type=int,default=42)
    ev=sub.add_parser("evaluate")
    ev.add_argument("--data",type=Path,required=True)
    ev.add_argument("--adapter",type=Path,required=True)
    ev.add_argument("--out",type=Path,required=True)
    for parser in (tr,ev):
        parser.add_argument("--base",type=Path,required=True)
        parser.add_argument("--threads",type=int,default=4)
        parser.add_argument("--cache-batch",type=int,default=4)
        parser.add_argument("--batch-size",type=int,default=8)
    args=p.parse_args();torch.set_num_threads(args.threads)
    if args.command=="train": train(args)
    else: evaluate(args)

if __name__=="__main__": main()
