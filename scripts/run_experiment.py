"""Run the naive-vs-audited comparison over datasets and seeds; write reports/results.json."""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leakguard.experiment import run  # noqa: E402

rows = [run(name, seed) for name in ("breast_cancer", "synthetic_churn") for seed in range(5)]
summary = {}
for name in ("breast_cancer", "synthetic_churn"):
    rs = [r for r in rows if r["dataset"] == name]
    m = lambda path: round(statistics.mean(eval("r" + path) for r in rs), 4)  # noqa: E731
    summary[name] = {
        "naive_reported_auc": m("['naive']['reported_auc']"), "naive_production_auc": m("['naive']['production_auc']"),
        "audited_reported_auc": m("['audited']['reported_auc']"),
        "audited_production_auc": m("['audited']['production_auc']"),
        "leak_found": f"{sum(r['audit']['leak_column_found'] for r in rs)}/{len(rs)}",
        "false_leak_columns": sum(len(r['audit']['other_columns_flagged_as_leak']) for r in rs),
        "overlap_found": f"{sum(r['audit']['overlap_found'] for r in rs)}/{len(rs)}",
        "missing_columns_found": f"{sum(r['audit']['missing_columns_found'] for r in rs)}/{len(rs)}",
        "label_noise_precision": round(statistics.mean(r['audit']['label_noise_precision'] or 0 for r in rs), 3),
        "label_noise_recall": round(statistics.mean(r['audit']['label_noise_recall'] for r in rs), 3),
    }
Path("reports").mkdir(exist_ok=True)
Path("reports/results.json").write_text(json.dumps({"summary": summary, "runs": rows}, indent=2))
print(json.dumps(summary, indent=2))
