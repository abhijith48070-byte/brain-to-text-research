"""Generate BIT phoneme-beam candidates and rescore them with a local Qwen LM.

References are used only to report evaluation metrics. Qwen ranks candidates
produced by the neural decoder; it does not generate new sentences.
"""
import argparse
import json
from pathlib import Path
import random
import torch
import torch.nn.functional as F
from bit_transfer import (load_adapter, read, normalize, cache_prefix, pack, session_id)
from phoneme_decoder import pronunciations, build_trie, lexicon_decode
from decoder import metrics, edit

def generate(args):
    model,ck=load_adapter(args.base,args.adapter)
    from bit_transfer import apply_adapter
    apply_adapter(model,ck)
    sid=session_id(args.data)
    if sid not in ck["session_stats"]: raise ValueError("Missing session calibration")
    pron=pronunciations();rows=read(args.data,pron)
    split=ck["splits"][sid]
    if {r[2] for r in rows} & set(split["train_blocks"]+split["val_blocks"]):
        raise ValueError("Evaluation overlaps training or validation")
    stats=ck["session_stats"][sid]
    rows=normalize(rows,stats["mean"].numpy(),stats["std"].numpy())
    cache=cache_prefix(model,rows,args.cache_batch)
    trie=build_trie(pron);results=[]
    with torch.no_grad():
        for i in range(0,len(cache),args.batch_size):
            batch=cache[i:i+args.batch_size]
            x,m,t,l,_,_=pack(batch)
            logits=model.finish(x,m,t)
            for j,n in enumerate(l):
                candidates=lexicon_decode(logits[:int(n),j].numpy(),trie,ck["words"],ck["pairs"],
                    beam_size=args.beam,top_k=8,nbest=args.nbest)
                if not candidates: candidates=[{"text":"","score":0.}]
                results.append({"reference":batch[j][2],"candidates":candidates})
            print("Decoded",min(i+len(batch),len(cache)),"/",len(cache),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({"beam":args.beam,"nbest":args.nbest,"examples":results},indent=2))

def score(args):
    from transformers import AutoTokenizer,AutoModelForCausalLM
    data=json.loads(args.candidates.read_text())
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float32).eval()
    entries=[c for row in data["examples"] for c in row["candidates"]]
    bos=tokenizer.eos_token_id
    with torch.inference_mode():
        for start in range(0,len(entries),args.batch_size):
            group=entries[start:start+args.batch_size]
            ids=[[bos]+tokenizer.encode(c["text"],add_special_tokens=False) for c in group]
            maxlen=max(map(len,ids))
            if maxlen==1:
                for c in group: c.update(lm_logprob=0.,combined_score=c["score"])
                continue
            tokens=torch.full((len(ids),maxlen),bos,dtype=torch.long)
            mask=torch.zeros_like(tokens)
            labels=torch.full((len(ids),maxlen-1),-100,dtype=torch.long)
            for j,seq in enumerate(ids):
                tokens[j,:len(seq)]=torch.tensor(seq)
                mask[j,:len(seq)]=1
                if len(seq)>1: labels[j,:len(seq)-1]=torch.tensor(seq[1:])
            logits=model(input_ids=tokens,attention_mask=mask).logits[:,:-1,:].contiguous()
            losses=F.cross_entropy(logits.reshape(-1,logits.size(-1)),labels.reshape(-1),
                                   reduction="none",ignore_index=-100).reshape(len(ids),-1)
            for c,seq,loss in zip(group,ids,losses):
                lp=-float(loss.sum())
                c["lm_logprob"]=lp
                c["combined_score"]=c["score"]+args.alpha*(lp+args.length_bonus*(len(seq)-1))
    refs=[];neural=[];reranked=[];oracle=[];examples=[]
    for row in data["examples"]:
        cs=row["candidates"];ref=row["reference"]
        a=cs[0]["text"];b=max(cs,key=lambda c:c["combined_score"])["text"]
        o=min(cs,key=lambda c:edit(ref.split(),c["text"].split()))["text"]
        refs.append(ref);neural.append(a);reranked.append(b);oracle.append(o)
        examples.append({"reference":ref,"neural":a,"reranked":b,"candidate_count":len(cs)})
    shuffled=reranked.copy();random.Random(42).shuffle(shuffled)
    report={"model":"Qwen/Qwen2.5-0.5B","revision":"060db6499f32faf8b98477b0a26969ef7d8b9987",
        "alpha":args.alpha,"length_bonus":args.length_bonus,"beam":data["beam"],"nbest":data["nbest"],
        "trials":len(refs),"neural_metrics":metrics(refs,neural),"reranked_metrics":metrics(refs,reranked),
        "oracle_metrics":metrics(refs,oracle),"shuffled_reranked":metrics(refs,shuffled),
        "mean_candidates":sum(len(r["candidates"]) for r in data["examples"])/len(refs),
        "examples":examples}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="examples"},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    g=sub.add_parser("generate")
    for key in ("base","adapter","data","out"):g.add_argument("--"+key,type=Path,required=True)
    g.add_argument("--beam",type=int,default=48);g.add_argument("--nbest",type=int,default=8)
    g.add_argument("--cache-batch",type=int,default=4);g.add_argument("--batch-size",type=int,default=8)
    s=sub.add_parser("score")
    for key in ("model","candidates","out"):s.add_argument("--"+key,type=Path,required=True)
    s.add_argument("--alpha",type=float,default=.3);s.add_argument("--length-bonus",type=float,default=2.5)
    s.add_argument("--batch-size",type=int,default=8)
    for parser in (g,s):parser.add_argument("--threads",type=int,default=4)
    args=p.parse_args();torch.set_num_threads(args.threads)
    if args.command=="generate":generate(args)
    else:score(args)

if __name__=="__main__":main()
