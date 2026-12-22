"""Export measured evaluation results for the offline dashboard."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument("--results",type=Path,default=Path("results/general/evaluation.json"))
p.add_argument("--out",type=Path,default=Path("dashboard/general-results.js"))
p.add_argument("--phoneme",type=Path,default=Path("results/phoneme/evaluation.json"))
a=p.parse_args()
data=json.loads(a.results.read_text())
if a.phoneme.exists():
    phoneme=json.loads(a.phoneme.read_text())
    if [v["reference"] for v in data["examples"]] != [v["reference"] for v in phoneme["examples"]]:
        raise ValueError("Evaluation trials do not match.")
    data["phoneme_metrics"]=phoneme["metrics"]
    for arow,brow in zip(data["examples"],phoneme["examples"]):
        arow["phoneme"]=brow["prediction"]
a.out.write_text("window.GENERAL_RESULTS = "+json.dumps(data,ensure_ascii=True,separators=(",",":"))+";\n")
print("Exported",len(data["examples"]),"evaluation trials.")
