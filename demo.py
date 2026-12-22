"""Decode one held-out recording and optionally request an email draft."""
import argparse
import json
import os
from pathlib import Path
import urllib.request
import numpy as np
import torch
from scipy.io import loadmat
from decoder import Decoder, greedy, normalize, matlab_string

def decode(checkpoint, recording, trial):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    vocab = ck.get("vocab")
    model = Decoder(ck["features"], classes=len(vocab)+1) if vocab else Decoder(ck["features"])
    model.load_state_dict(ck["model"])
    model.eval()
    d = loadmat(recording, variable_names=["sentenceFeatures", "sentenceText"])
    samples = d["sentenceFeatures"].ravel()
    if not 0 <= trial < len(samples):
        raise ValueError(f"Trial must be between 0 and {len(samples)-1}")
    x = np.asarray(samples[trial],dtype=np.float32)
    n = len(x)//4
    x = x[:n*4].reshape(n,4,-1).mean(1)
    x = np.sign(x)*np.log1p(np.abs(x))
    x = (torch.from_numpy(x)-ck["mean"])/ck["std"]
    with torch.no_grad():
        logits = model(x[None],torch.tensor([len(x)]))
        if vocab:
            from word_decoder import decode_words
            pred = decode_words(logits,[len(x)],vocab)[0]
        else:
            pred = greedy(logits,[len(x)])[0]
    reference = normalize(matlab_string(d["sentenceText"].ravel()[trial]))
    return pred,reference

def draft_email(instruction, context, model):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY to use the optional drafting service.")
    prompt = ("Draft an email only if the instruction clearly requests one. "
              "Use only details supplied. Mark missing recipient or details with [placeholder]. "
              "If the instruction is unclear or unrelated to email, ask for clarification. "
              "Do not send anything.\nInstruction: "+instruction+"\nContext: "+context)
    data = json.dumps({"model":model,"input":prompt}).encode()
    req = urllib.request.Request("https://api.openai.com/v1/responses",data=data,
            headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=60) as response:
        body = json.load(response)
    return "\n".join(c["text"] for o in body.get("output",[]) for c in o.get("content",[])
                     if c.get("type")=="output_text")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",default="results/decoder.pt")
    p.add_argument("--recording",default="data/t12.2023.11.28_imagined_50words_eval.mat")
    p.add_argument("--trial",type=int,default=0)
    p.add_argument("--instruction",help="Use an explicitly typed example instead of a neural recording")
    p.add_argument("--draft",action="store_true",help="Send the decoded or supplied text to the OpenAI API")
    p.add_argument("--context",default="")
    p.add_argument("--model",default="gpt-4.1-mini")
    a = p.parse_args()
    if a.instruction is None:
        torch.set_num_threads(4)
        pred,ref = decode(a.checkpoint,a.recording,a.trial)
        print("Decoded:",pred)
        print("Reference (evaluation only):",ref)
    else:
        pred = a.instruction
        print("Supplied example:",pred)
    if a.draft:
        print("Draft:",draft_email(pred,a.context,a.model))
    else:
        print("No API call made. Use --draft to request a draft.")
