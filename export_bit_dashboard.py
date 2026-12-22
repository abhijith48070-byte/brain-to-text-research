"""Export BIT and Qwen evaluation summaries for the offline dashboard."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
sets={}
for key,label in [("dec","December · 125k vocabulary"),("mar","March · 50-word task"),("jan","January · 125k vocabulary")]:
    folder=root/"results/bit"/key
    bit=json.loads((folder/"evaluation.json").read_text())
    qwen=json.loads((folder/"qwen.json").read_text())
    old_path=(root/"results/phoneme/evaluation.json" if key=="jan"
              else root/"results/fresh_baseline"/key/"evaluation.json")
    old=json.loads(old_path.read_text())
    a,b=bit["examples"],qwen["examples"]
    if [r["reference"] for r in a]!=[r["reference"] for r in b]:
        raise ValueError("Trial order mismatch")
    sets[key]={"label":label,"trials":bit["trials"],"metrics":{
        "previous":old["metrics"]["word_error_rate"],
        "pretrained":bit["pretrained_metrics"]["word_error_rate"],
        "adapted":bit["metrics"]["word_error_rate"],
        "beam":qwen["neural_metrics"]["word_error_rate"],
        "qwen":qwen["reranked_metrics"]["word_error_rate"],
        "oracle":qwen["oracle_metrics"]["word_error_rate"],
        "shuffled":qwen["shuffled_reranked"]["word_error_rate"]},
        "examples":[{"reference":x["reference"],"pretrained":x["pretrained"],
            "adapted":x["prediction"],"beam":y["neural"],"qwen":y["reranked"],
            "candidates":y["candidate_count"]} for x,y in zip(a,b)]}
(root/"dashboard/bit-results.js").write_text("window.BIT_RESULTS = "+
    json.dumps(sets,ensure_ascii=True,separators=(",",":"))+";\n")
print("Exported BIT and Qwen results.")
