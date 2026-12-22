"""Configurable phoneme lexicon beam search, adapted from phoneme_decoder."""
import numpy as np
from functools import lru_cache
from wordfreq import zipf_frequency, top_n_list
from phoneme_decoder import BOUND, BLANK

def tuned_decode(logp, trie, words, pairs, beam_size=48, top_k=8, nbest=8, prior_weight=.25, word_bonus=0., counts=None, trigram_weight=0.):
    neg=-float("inf")
    # State: completed words, current phone prefix, trie node.
    beams={((),""):(0.,neg,trie)}
    start_count = sum(v for k, v in pairs.items() if k.startswith("<s> "))
    @lru_cache(maxsize=50000)
    def prior(word, freq, context):
        prev = context[-1] if context else "<s>"
        # Smoothed training bigram adjustment to the general word prior.
        general=(freq-4.5)*np.log(10)
        count=words.get(prev,0) if prev!="<s>" else start_count
        pair=pairs.get(prev+" "+word,0)
        value = prior_weight*general + word_bonus
        if count and pair:
            value += .6*prior_weight*np.log1p(pair)
        if counts and trigram_weight:
            prev2 = context[-2] if len(context) > 1 else "<s>"
            pg = max(1e-8, 10 ** (freq - 7))
            pb = (counts["bi"].get(prev+" "+word, 0) + 5*pg) / (counts["uni"].get(prev, 0) + 5)
            pt = (counts["tri"].get(prev2+" "+prev+" "+word, 0) + 5*pb) / (counts["ctx"].get(prev2+" "+prev, 0) + 5)
            value += trigram_weight * np.clip(np.log(max(pt, 1e-12) / pg), -6., 6.)
        return value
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
                        add((done+(word,),""),trie,pn=base+frame[token]+prior(word,freq,done[-2:]))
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
                finals.append((score+prior(word,freq,done[-2:]),done+(word,)))
        elif done: finals.append((score,done))
    if nbest>1:
        unique={}
        for score,tokens in finals:
            text=" ".join(tokens)
            unique[text]=max(float(score),unique.get(text,-float("inf")))
        return [{"text":text,"score":score} for text,score in
                sorted(unique.items(),key=lambda item:item[1],reverse=True)[:nbest]]
    return " ".join(max(finals,key=lambda x:x[0])[1]) if finals else ""
