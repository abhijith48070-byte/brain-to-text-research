"""Build the offline refinement results dashboard."""
import argparse
from html import escape
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, default=Path("results/refined_resume/evaluation.json"))
    p.add_argument("--out", type=Path, default=Path("dashboard/refined.html"))
    args = p.parse_args()
    data = json.loads(args.report.read_text())
    pct = lambda x: f"{100*x:.1f}%"
    rows = []
    for session, result in data["sessions"].items():
        s = result
        rows.append(f"<tr><td>{escape(session)}</td><td>{s['trials']}</td>"
                    f"<td>{pct(s['metrics']['word_error_rate'])}</td>"
                    f"<td>{pct(s['oracle']['word_error_rate'])}</td></tr>")
    examples = "".join(f"<tr><td>{escape(r['reference'])}</td><td>{escape(r['prediction'])}</td></tr>"
                       for r in data["examples"][:5])
    selected = data["selected"]
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Brain-to-text refinement</title>
<style>
body{{font:16px system-ui,sans-serif;background:#101827;color:#e5edf7;max-width:960px;margin:40px auto;padding:0 20px}}
h1,h2{{color:#a5d8ff}} .card{{background:#1d293b;border-radius:12px;padding:20px;margin:18px 0}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #40516b}}
strong{{font-size:2.5rem;color:#7ce3c4}}p{{line-height:1.5}}small{{color:#b9c8db}}
</style><h1>Brain-to-text refinement</h1>
<div class="card"><small>Selected decoder · pooled word error</small><br>
<strong>{pct(selected['metrics']['word_error_rate'])}</strong>
<p>{selected['trials']} previously evaluated recordings. Lower is better.</p></div>
<div class="card"><h2>Session results</h2><table><tr><th>Session</th><th>Trials</th><th>Word error</th><th>Candidate oracle</th></tr>
{''.join(rows)}</table></div>
<div class="card"><h2>Controls</h2>
<p>Without Qwen: {pct(data['without_qwen']['metrics']['word_error_rate'])}</p>
<p>Shuffled predictions: {pct(selected['shuffled']['word_error_rate'])}</p>
<p>Best candidate with reference available: {pct(selected['oracle']['word_error_rate'])}</p></div>
<div class="card"><h2>First five examples</h2><table><tr><th>Reference</th><th>Prediction</th></tr>{examples}</table></div>
<p><small>Exploratory offline results from one participant. Settings were selected on validation blocks. Evaluation blocks were used in earlier experiments.</small></p>
</html>"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html)


if __name__ == "__main__":
    main()
