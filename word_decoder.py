"""Word-level CTC baseline for the restricted 50-word sentence task."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from decoder import Decoder, read_trials, metrics

def pack(items, mean, std, vocab):
    xs = [torch.from_numpy((x-mean)/std) for x,_,_ in items]
    ids = {w:i for i,w in enumerate(vocab)}
    ys = [torch.tensor([ids[w] for w in s.split()],dtype=torch.long) for _,s,_ in items]
    return pad_sequence(xs,batch_first=True),torch.tensor([len(x) for x in xs]),torch.cat(ys),torch.tensor([len(y) for y in ys])

def decode_words(logp,lengths,vocab):
    paths = logp.argmax(-1).T.cpu().numpy()
    result = []
    for path,n in zip(paths,lengths):
        words,prev = [],-1
        for t in path[:int(n)]:
            if t != prev and t != len(vocab):
                words.append(vocab[t])
            prev=t
        result.append(" ".join(words))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,default=Path("results/word"))
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    train=read_trials(a.data/"t12.2023.11.28_imagined_50words.mat")
    test=read_trials(a.data/"t12.2023.11.28_imagined_50words_eval.mat")
    assert set(b for _,_,b in train).isdisjoint(set(b for _,_,b in test))
    vocab=sorted(set(w for _,s,_ in train for w in s.split()))
    x=np.concatenate([x for x,_,_ in train]); mean=x.mean(0); std=x.std(0).clip(1e-4); del x
    model=Decoder(train[0][0].shape[1],classes=len(vocab)+1)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    criterion=nn.CTCLoss(blank=len(vocab),zero_infinity=False)
    history=[]
    for epoch in range(a.epochs):
        model.train()
        order=list(range(len(train))); random.shuffle(order); losses=[]
        for i in range(0,len(order),16):
            items=[train[j] for j in order[i:i+16]]
            x,l,y,yl=pack(items,mean,std,vocab)
            opt.zero_grad(); loss=criterion(model(x,l),y,l,yl)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        if (epoch+1)%10==0: print("epoch",epoch+1,"loss",history[-1],flush=True)
    model.eval(); pred=[]
    with torch.no_grad():
        for i in range(0,len(test),16):
            # Inference uses only features. Targets are not passed to the model.
            xs=[torch.from_numpy((x-mean)/std) for x,_,_ in test[i:i+16]]
            l=torch.tensor([len(x) for x in xs])
            pred.extend(decode_words(model(pad_sequence(xs,batch_first=True),l),l,vocab))
    ref=[s for _,s,_ in test]
    shuffled=pred.copy(); random.Random(a.seed).shuffle(shuffled)
    report={"scope":"T12, same session, 50-word vocabulary, word CTC, greedy decoding",
            "seed":a.seed,"epochs":a.epochs,"train_trials":len(train),"test_trials":len(test),
            "train_blocks":sorted(set(b for _,_,b in train)),"test_blocks":sorted(set(b for _,_,b in test)),
            "metrics":metrics(ref,pred),"shuffled_prediction_baseline":metrics(ref,shuffled),
            "training_loss":history,"examples":[{"reference":r,"prediction":p} for r,p in list(zip(ref,pred))[:20]]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,indent=2))
    torch.save({"model":model.state_dict(),"mean":torch.from_numpy(mean),"std":torch.from_numpy(std),
                "features":train[0][0].shape[1],"vocab":vocab},a.out/"decoder.pt")
    print(json.dumps(report["metrics"],indent=2),flush=True)

if __name__=="__main__":
    main()
