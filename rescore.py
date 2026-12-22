"""CTC prefix beam decoding with a training-text bigram language model."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from decoder import Decoder, read_trials, metrics
from word_decoder import decode_words

def language_model(sentences,vocab):
    ids={w:i for i,w in enumerate(vocab)}
    counts=Counter(); pairs=Counter()
    for s in sentences:
        prev=-1
        for word in s.split():
            t=ids[word]; counts[prev]+=1; pairs[prev,t]+=1; prev=t
    # Add-one smoothing over the training vocabulary.
    return {(p,t):np.log((pairs[p,t]+1)/(counts[p]+len(vocab)))
            for p in range(-1,len(vocab)) for t in range(len(vocab))}

def beam_decode(logp, vocab, lm, weight=.3, beam_size=16, top_k=8):
    blank=len(vocab)
    neg=-float("inf")
    beams={(): (0.,neg)}
    for frame in logp:
        top=np.argsort(frame[:blank])[-top_k:]
        nxt={}
        def add(prefix, pb=neg, pn=neg):
            oldb,oldn=nxt.get(prefix,(neg,neg))
            nxt[prefix]=(np.logaddexp(oldb,pb),np.logaddexp(oldn,pn))
        for prefix,(pb,pn) in beams.items():
            total=np.logaddexp(pb,pn)
            add(prefix,pb=total+frame[blank])
            for token in top:
                token=int(token)
                if prefix and token==prefix[-1]:
                    # A repeated symbol without a blank collapses to the same prefix.
                    add(prefix,pn=pn+frame[token])
                    base=pb
                else:
                    base=total
                if np.isfinite(base):
                    prev=prefix[-1] if prefix else -1
                    add(prefix+(token,),pn=base+frame[token]+weight*lm[prev,token])
        beams=dict(sorted(nxt.items(),key=lambda kv:np.logaddexp(*kv[1]),reverse=True)[:beam_size])
    best=max(beams,key=lambda p:np.logaddexp(*beams[p]))
    return " ".join(vocab[i] for i in best)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--checkpoint",type=Path,default=Path("results/word/decoder.pt"))
    p.add_argument("--out",type=Path,default=Path("results/word/rescore.json"))
    p.add_argument("--weight",type=float,default=.3)
    a=p.parse_args(); torch.set_num_threads(4)
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    vocab=ck["vocab"]
    train=read_trials(a.data/"t12.2023.11.28_imagined_50words.mat")
    test=read_trials(a.data/"t12.2023.11.28_imagined_50words_eval.mat")
    lm=language_model([s for _,s,_ in train],vocab)
    model=Decoder(ck["features"],classes=len(vocab)+1)
    model.load_state_dict(ck["model"]); model.eval()
    greedy=[]; rescored=[]
    with torch.no_grad():
        for start in range(0,len(test),16):
            xs=[(x-ck["mean"].numpy())/ck["std"].numpy() for x,_,_ in test[start:start+16]]
            lens=torch.tensor([len(x) for x in xs])
            logits=model(pad_sequence([torch.from_numpy(x) for x in xs],batch_first=True),lens)
            greedy.extend(decode_words(logits,lens,vocab))
            for j,n in enumerate(lens):
                rescored.append(beam_decode(logits[:int(n),j].numpy(),vocab,lm,a.weight))
    refs=[s for _,s,_ in test]
    report={"weight":a.weight,"beam_size":16,"top_k":8,"greedy":metrics(refs,greedy),
            "bigram_beam":metrics(refs,rescored),
            "examples":[{"reference":r,"greedy":g,"bigram":b} for r,g,b in list(zip(refs,greedy,rescored))[:20]]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ["greedy","bigram_beam"]},indent=2))
if __name__=="__main__":
    main()
