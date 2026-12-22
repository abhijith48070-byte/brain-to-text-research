"""Phoneme CTC experiment with a pronunciation lexicon and word priors.

Requires cmudict and wordfreq. All neural training uses the provided recordings.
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
import cmudict
from wordfreq import zipf_frequency, top_n_list
from decoder import edit, metrics
from general_decoder import GeneralDecoder, read_data, session_id

PHONES="AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
BOUND=len(PHONES)
BLANK=BOUND+1
PIDS={p:i for i,p in enumerate(PHONES)}

def pronunciations():
    out={}
    for word,variants in cmudict.dict().items():
        for variant in variants:
            phones=[p.rstrip("012") for p in variant]
            if phones and all(p in PIDS for p in phones):
                out.setdefault(word,[]).append(tuple(PIDS[p] for p in phones))
    return out

def encode(text, pronunciations):
    tokens=[]
    for word in text.split():
        if word not in pronunciations:
            return None
        if tokens: tokens.append(BOUND)
        tokens.extend(pronunciations[word][0])
    return tokens

def prepare(items, pron):
    out=[]; skipped=0
    for x,s,b in items:
        y=encode(s,pron)
        if not y or len(x)<len(y)+sum(a==c for a,c in zip(y,y[1:])):
            skipped+=1
        else: out.append((x,s,b,y))
    print("Phoneme targets:",len(out),"skipped:",skipped,flush=True)
    return out

def collate(items, mean, std, augment=False):
    xs=[torch.from_numpy((x-mean)/std) for x,_,_,_ in items]
    if augment:
        for x in xs:
            x.add_(torch.randn_like(x)*.05)
            x[:,torch.rand(x.size(1))<.03]=0
            if len(x)>20 and random.random()<.5:
                start=random.randrange(len(x)-4);x[start:start+random.randint(1,4)]=0
    ys=[torch.tensor(y,dtype=torch.long) for _,_,_,y in items]
    return pad_sequence(xs,batch_first=True),torch.tensor([len(x) for x in xs]),torch.cat(ys),torch.tensor([len(y) for y in ys])

def collapse(logp, lengths):
    paths=logp.argmax(-1).T.cpu().numpy()
    out=[]
    for path,n in zip(paths,lengths):
        prev=-1; tokens=[]
        for t in path[:int(n)]:
            if t!=prev and t!=BLANK: tokens.append(int(t))
            prev=t
        out.append(tokens)
    return out

def train(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    pron=pronunciations();train=[];val=[];splits={};session_stats={}
    for path in args.data:
        sid=session_id(path)
        if sid in splits: raise ValueError("Duplicate session "+sid)
        items=prepare(read_data(path),pron)
        blocks=sorted({b for _,_,b,_ in items})
        if len(blocks)<2: raise ValueError("Need at least two blocks")
        vb=blocks[-max(1,len(blocks)//5):]
        fit=[v for v in items if v[2] not in vb]
        count=sum(len(x) for x,_,_,_ in fit)
        mu=sum(x.sum(0,dtype=np.float64) for x,_,_,_ in fit)/count
        var=sum((x.astype(np.float64)**2).sum(0) for x,_,_,_ in fit)/count-mu**2
        sd=np.sqrt(np.maximum(var,1e-8)).astype(np.float32)
        mu=mu.astype(np.float32)
        session_stats[sid]={"mean":torch.from_numpy(mu),"std":torch.from_numpy(sd)}
        for x,_,_,_ in items:
            x-=mu
            x/=sd
        train.extend(v for v in items if v[2] not in vb)
        val.extend(v for v in items if v[2] in vb)
        splits[sid]={"train_blocks":[b for b in blocks if b not in vb],"val_blocks":vb}
    mean=np.zeros(train[0][0].shape[1],dtype=np.float32)
    std=np.ones_like(mean)
    model=GeneralDecoder(len(mean),args.hidden,BLANK+1)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=.0001)
    lossfn=nn.CTCLoss(blank=BLANK)
    args.out.mkdir(parents=True,exist_ok=True);best=float("inf");history=[]
    for epoch in range(1,args.epochs+1):
        model.train();order=list(range(len(train)));random.shuffle(order)
        pool=args.batch_size*12
        order=[j for k in range(0,len(order),pool) for j in sorted(order[k:k+pool],key=lambda j:len(train[j][0]))]
        batches=[order[k:k+args.batch_size] for k in range(0,len(order),args.batch_size)]
        random.shuffle(batches);losses=[]
        for ids in batches:
            x,l,y,yl=collate([train[i] for i in ids],mean,std,True)
            opt.zero_grad();loss=lossfn(model(x,l),y,l,yl)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite CTC loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            losses.append(float(loss.detach()))
        sched.step();model.eval();errors=total=0
        with torch.no_grad():
            for i in range(0,len(val),args.batch_size):
                batch=val[i:i+args.batch_size]
                x,l,_,_=collate(batch,mean,std)
                for p,(_,_,_,y) in zip(collapse(model(x,l),l),batch):
                    errors+=edit(y,p);total+=len(y)
        score=errors/total
        row={"epoch":epoch,"loss":float(np.mean(losses)),"phoneme_error_rate":score}
        history.append(row);print(json.dumps(row),flush=True)
        if score<best:
            best=score
            # Word counts are derived only from training transcripts.
            words=Counter(w for _,s,_,_ in train for w in s.split())
            pairs=Counter()
            for _,s,_,_ in train:
                prev="<s>"
                for w in s.split(): pairs[prev+" "+w]+=1;prev=w
            torch.save({"model":model.state_dict(),"mean":torch.from_numpy(mean),"std":torch.from_numpy(std),
                "hidden":args.hidden,"features":len(mean),"epoch":epoch,"splits":splits,"session_stats":session_stats,
                "phones":PHONES,"words":dict(words),"pairs":dict(pairs)},args.out/"model.pt")
    (args.out/"training.json").write_text(json.dumps({"train_trials":len(train),"validation_trials":len(val),
        "splits":splits,"best_validation_per":best,"history":history},indent=2))

def build_trie(pron):
    root={}
    for word in top_n_list("en",75000):
        if word not in pron: continue
        freq=zipf_frequency(word,"en")
        for seq in pron[word][:2]:
            node=root
            for p in seq: node=node.setdefault(p,{})
            node.setdefault("end",[]).append((word,freq))
    # Homophones are ranked by general English frequency.
    def finish(node):
        if "end" in node: node["end"]=sorted(node["end"],key=lambda x:-x[1])[:3]
        for k,v in node.items():
            if k!="end": finish(v)
    finish(root)
    return root

def lexicon_decode(logp, trie, words, pairs, beam_size=24, top_k=8, nbest=1):
    neg=-float("inf")
    # State: completed words, current phone prefix, trie node.
    beams={((),""):(0.,neg,trie)}
    def prior(word, freq, prev):
        # Smoothed training bigram adjustment to the general word prior.
        general=(freq-4.5)*np.log(10)
        count=words.get(prev,0) if prev!="<s>" else sum(v for k,v in pairs.items() if k.startswith("<s> "))
        pair=pairs.get(prev+" "+word,0)
        if count and pair:
            return .25*general + .15*np.log1p(pair)
        return .25*general
    for frame in logp:
        top=np.argsort(frame[:BLANK])[-top_k:];nxt={}
        def add(key,node,pb=neg,pn=neg):
            ob,on,_=nxt.get(key,(neg,neg,node))
            nxt[key]=(np.logaddexp(ob,pb),np.logaddexp(on,pn),node)
        for (done,partial),(pb,pn,node) in beams.items():
            total=np.logaddexp(pb,pn)
            add((done,partial),node,pb=total+frame[BLANK])
            last=ord(partial[-1])-33 if partial else (BOUND if done else -1)
            for token in top:
                token=int(token)
                if token==last: add((done,partial),node,pn=pn+frame[token])
                base=pb if token==last else total
                if not np.isfinite(base): continue
                if token==BOUND:
                    for word,freq in node.get("end",[]):
                        prev=done[-1] if done else "<s>"
                        add((done+(word,),""),trie,pn=base+frame[token]+prior(word,freq,prev))
                elif token in node:
                    part=partial+chr(33+token)
                    add((done,part),node[token],pn=base+frame[token])
        if not nxt: return [] if nbest>1 else ""
        beams=dict(sorted(nxt.items(),key=lambda kv:np.logaddexp(kv[1][0],kv[1][1]),reverse=True)[:beam_size])
    finals=[]
    for (done,partial),(pb,pn,node) in beams.items():
        score=np.logaddexp(pb,pn)
        if partial:
            for word,freq in node.get("end",[]):
                finals.append((score+prior(word,freq,done[-1] if done else "<s>"),done+(word,)))
        elif done: finals.append((score,done))
    if nbest>1:
        unique={}
        for score,tokens in finals:
            text=" ".join(tokens)
            unique[text]=max(float(score),unique.get(text,-float("inf")))
        return [{"text":text,"score":score} for text,score in
                sorted(unique.items(),key=lambda item:item[1],reverse=True)[:nbest]]
    return " ".join(max(finals,key=lambda x:x[0])[1]) if finals else ""

def evaluate(args):
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if ck["phones"]!=PHONES: raise ValueError("Phone inventory mismatch")
    items=read_data(args.data)
    split=ck["splits"].get(session_id(args.data))
    if split and {b for _,_,b in items} & set(split["train_blocks"]+split["val_blocks"]):
        raise ValueError("Evaluation overlaps training or validation blocks")
    sid=session_id(args.data)
    if sid not in ck["session_stats"]: raise ValueError("No training-only calibration for session "+sid)
    stats=ck["session_stats"][sid]
    mu,sd=stats["mean"].numpy(),stats["std"].numpy()
    items=[((x-mu)/sd,s,b) for x,s,b in items]
    model=GeneralDecoder(ck["features"],ck["hidden"],BLANK+1)
    model.load_state_dict(ck["model"]);model.eval()
    trie=build_trie(pronunciations());mean=ck["mean"].numpy();std=ck["std"].numpy()
    pred=[]
    with torch.no_grad():
        for i in range(0,len(items),args.batch_size):
            batch=items[i:i+args.batch_size]
            xs=[torch.from_numpy((x-mean)/std) for x,_,_ in batch]
            lens=torch.tensor([len(x) for x in xs])
            logits=model(pad_sequence(xs,batch_first=True),lens)
            for j,n in enumerate(lens):
                pred.append(lexicon_decode(logits[:int(n),j].numpy(),trie,ck["words"],ck["pairs"]))
    refs=[s for _,s,_ in items];shuffled=pred.copy();random.Random(42).shuffle(shuffled)
    report={"scope":"One participant, prompted imagined speech, phoneme CTC with lexicon beam",
        "checkpoint_epoch":ck["epoch"],"trials":len(items),"metrics":metrics(refs,pred),
        "shuffled_baseline":metrics(refs,shuffled),
        "examples":[{"reference":r,"prediction":p} for r,p in zip(refs,pred)]}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"evaluation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="examples"},indent=2),flush=True)

def predict(args):
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if ck["phones"]!=PHONES: raise ValueError("Phone inventory mismatch")
    if args.recording:
        d=loadmat(args.recording,variable_names=["sentenceFeatures"])
        trials=d["sentenceFeatures"].ravel()
        if not 0<=args.trial<len(trials): raise ValueError("Trial index outside recording")
        raw=np.asarray(trials[args.trial],dtype=np.float32)
    else:
        raw=np.asarray(np.load(args.features,allow_pickle=False),dtype=np.float32)
    if raw.ndim!=2 or raw.shape[1]!=ck["features"]: raise ValueError("Feature shape mismatch")
    n=len(raw)//8
    x=raw[:n*8].reshape(n,8,-1).mean(1)
    x=np.sign(x)*np.log1p(np.abs(x))
    sid=args.session or (session_id(args.recording) if args.recording else None)
    if sid not in ck["session_stats"]: raise ValueError("Provide a calibrated session with --session")
    stats=ck["session_stats"][sid]
    x=(x-stats["mean"].numpy())/stats["std"].numpy()
    x=torch.from_numpy((x-ck["mean"].numpy())/ck["std"].numpy())[None]
    model=GeneralDecoder(ck["features"],ck["hidden"],BLANK+1)
    model.load_state_dict(ck["model"]);model.eval()
    with torch.no_grad():
        logits=model(x,torch.tensor([n]))[:,0].numpy()
    print(json.dumps({"text":lexicon_decode(logits,build_trie(pronunciations()),ck["words"],ck["pairs"])},indent=2))

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    tr=sub.add_parser("train");tr.add_argument("--data",type=Path,nargs="+",required=True)
    tr.add_argument("--out",type=Path,required=True);tr.add_argument("--epochs",type=int,default=60)
    tr.add_argument("--hidden",type=int,default=128);tr.add_argument("--seed",type=int,default=42)
    ev=sub.add_parser("evaluate");ev.add_argument("--data",type=Path,required=True)
    ev.add_argument("--checkpoint",type=Path,required=True);ev.add_argument("--out",type=Path,required=True)
    pr=sub.add_parser("predict");pr.add_argument("--checkpoint",type=Path,required=True)
    src=pr.add_mutually_exclusive_group(required=True)
    src.add_argument("--recording",type=Path);src.add_argument("--features",type=Path)
    pr.add_argument("--trial",type=int,default=0);pr.add_argument("--session");pr.add_argument("--threads",type=int,default=4)
    for parser in (tr,ev):
        parser.add_argument("--batch-size",type=int,default=12);parser.add_argument("--threads",type=int,default=4)
    args=p.parse_args();torch.set_num_threads(args.threads)
    if args.command=="train": train(args)
    elif args.command=="evaluate": evaluate(args)
    else: predict(args)

if __name__=="__main__": main()
