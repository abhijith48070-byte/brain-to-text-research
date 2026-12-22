"""Fetch the pinned public BIT initialization and optional Qwen text model."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

BIT_URL="https://huggingface.co/XinjieZhang/MAS-BIT/resolve/main/init.safetensors"
BIT_SHA="0bdc7d5b64ea50cd5a20ed677696167c12a46a6ddb5b897787e78e9a28ae07a7"
QWEN_REV="060db6499f32faf8b98477b0a26969ef7d8b9987"
QWEN_15B_REV="8faed761d45a263340a0528343f099c05c9a4323"

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("weights"))
    p.add_argument("--qwen",action="store_true")
    p.add_argument("--qwen-15b",action="store_true")
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    dest=args.out/"bit-init.safetensors"
    if not dest.exists() or digest(dest)!=BIT_SHA:
        tmp=dest.with_suffix(".part")
        urllib.request.urlretrieve(BIT_URL,tmp)
        if digest(tmp)!=BIT_SHA: raise ValueError("BIT checksum mismatch")
        tmp.replace(dest)
    print("Verified",dest)
    if args.qwen:
        from huggingface_hub import snapshot_download
        snapshot_download("Qwen/Qwen2.5-0.5B",revision=QWEN_REV,local_dir=args.out/"qwen-0.5b",
            allow_patterns=["config.json","generation_config.json","model.safetensors","tokenizer.json",
                "tokenizer_config.json","vocab.json","merges.txt","special_tokens_map.json","LICENSE"])
        print("Downloaded Qwen",QWEN_REV)
    if args.qwen_15b:
        from huggingface_hub import snapshot_download
        snapshot_download("Qwen/Qwen2.5-1.5B",revision=QWEN_15B_REV,local_dir=args.out/"qwen-1.5b",
            allow_patterns=["config.json","generation_config.json","model.safetensors","tokenizer.json",
                "tokenizer_config.json","vocab.json","merges.txt","special_tokens_map.json","LICENSE"])
        print("Downloaded Qwen",QWEN_15B_REV)

if __name__=="__main__":main()
