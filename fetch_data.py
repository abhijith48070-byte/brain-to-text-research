"""Download the exact public files used by these experiments."""
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/raei/Kunz-2025-InnerSpeechMotorCortexImplicationsSpeechNeuroprostheses/resolve/main"
FILES = {
 "isolatedVerbalBehaviors/t12.2023.08.15_attempted_raw.mat": "c840210c5ede4777ea81e5a80dbf41cd2512b27a7e60ebd1a11140efb719356f",
 "isolatedVerbalBehaviors/t12.2023.08.15_imagined1stMotor_raw.mat": "5c7bb2df5c62e0321d771508f34861f173e6b1fef7cd86956bdef0165d474413",
 "isolatedVerbalBehaviors/t12.2023.08.15_reading_raw.mat": "c1c81914518ed37cc4058362e0e690dfd95765d218990dd79f976e5cd7316af5",
 "sentenceData/t12.2023.11.28_attempted_50words.mat": "5293bdfd362d2a0be40fd3be55f7a7974bccf1f8d32ef50938f66c53452052e5",
 "sentenceData/t12.2023.11.28_imagined_50words.mat": "59dcf9c82261b51d5dbd41aa33eaee86a5a2b1e510bd0d8f0112a6db0c1ffdae",
 "sentenceData/t12.2023.11.28_imagined_50words_eval.mat": "1801e81cc8e6db0518707366ca913d64c7312bc6d22b4eb27300aa55f4aa3ee3",
}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv)>1 else Path("data")
    out.mkdir(parents=True,exist_ok=True)
    for name,sha in FILES.items():
        dest = out / Path(name).name
        if dest.exists() and digest(dest)==sha:
            print("Verified",dest)
            continue
        tmp = dest.with_suffix(".part")
        print("Downloading",name,flush=True)
        urllib.request.urlretrieve(BASE+"/"+name,tmp)
        if digest(tmp)!=sha:
            tmp.unlink()
            raise ValueError("Checksum mismatch for "+name)
        tmp.replace(dest)
