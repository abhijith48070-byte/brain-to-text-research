"""Export frozen-model comparisons for the offline dashboard."""
import json
from pathlib import Path
from compare_transfer import compare

root=Path(__file__).resolve().parent
sets={}
for key,label in [("dec","December · open vocabulary"),("mar","March · 50-word task")]:
    old=json.loads((root/"results/fresh_baseline"/key/"evaluation.json").read_text())
    new=json.loads((root/"results/transfer_phoneme"/key/"evaluation.json").read_text())
    stats=compare(old,new)
    rows=[{"reference":a["reference"],"previous":a["prediction"],"transfer":b["prediction"]}
          for a,b in zip(old["examples"],new["examples"])]
    sets[key]={"label":label,"stats":stats,"examples":rows}
(root/"dashboard/transfer-results.js").write_text("window.TRANSFER_RESULTS = "+
    json.dumps(sets,ensure_ascii=True,separators=(",",":"))+";\n")
print("Exported transfer comparisons.")
