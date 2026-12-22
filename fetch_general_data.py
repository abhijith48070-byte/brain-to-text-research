"""Download the public Stanford sessions used by the general-text experiment."""
import argparse
from pathlib import Path
import urllib.request
from fetch_data import BASE, digest

FILES = {
    "t15.2024.03.03_attempted_50words.mat": "dfdc3a05d3bb054eb0479dec416d039969777f362ac76bfcc5f2971d3f401f73",
    "t15.2024.03.03_imagined_50words_eval.mat": "d3be69b263171f63e15eadaafe36cd0518cd0796a8b41314ecd301ded7ab50c1",
    "t15.2024.12.15_imagined_125kwords_eval.mat": "07e1e9f9bff838d8a333e70f61058e1f69877afa3e92ebb288f71d9ae3fe2811",
    "t15.2024.03.03_imagined_50words.mat": "ef636e754336702cfb40da63af1ae1b877abc04bc4b2061bc7c8b28e3e922671",
    "t15.2024.12.15_imagined_125kwords.mat": "c7edde7ad1d628864fb75b3404bc47baca9f95e7f47210c1f27dfffd009247ac",
    "t15.2025.01.05_imagined_125kwords.mat": "68fc4b80007813e1deaa57cc44bae98ee17a7ea19ad35a6f712b1c285a0772c5",
    "t15.2025.01.05_imagined_125kwords_eval.mat": "398b2535a60d9789cd3b8075fe3c5245e68b1b1d592fe216a74b8c6fb83a89e7",
}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("data"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for name,sha in FILES.items():
        dest=args.out/name
        if dest.exists() and digest(dest)==sha:
            print("Verified",name)
            continue
        tmp=dest.with_suffix(".part")
        print("Downloading",name,flush=True)
        urllib.request.urlretrieve(BASE+"/sentenceData/"+name,tmp)
        if digest(tmp)!=sha:
            tmp.unlink()
            raise ValueError("Checksum mismatch: "+name)
        tmp.replace(dest)

if __name__=="__main__":
    main()
