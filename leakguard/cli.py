"""Audit a CSV:  python -m leakguard.cli data.csv --target label [--out report.md]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .audit import audit, to_dicts

ICON = {"high": "HIGH", "medium": "MED", "low": "LOW"}


def markdown(findings, name, n_rows, n_cols) -> str:
    lines = [f"# Data audit: {name}", "", f"{n_rows} rows, {n_cols} columns, {len(findings)} findings.", ""]
    if not findings:
        lines.append("No problems found by the checks in this tool.")
    for f in findings:
        lines += [f"## [{ICON[f.severity]}] {f.check}", "", f.message, "", f"**Fix:** {f.fix}", ""]
        ev = {k: v for k, v in f.evidence.items() if k != "suspect_index"}
        lines += ["```json", json.dumps(ev, indent=1)[:800], "```", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--target", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    fs = audit(df, a.target)
    md = markdown(fs, Path(a.csv).name, len(df), df.shape[1])
    if a.out:
        Path(a.out).write_text(md)
        Path(a.out).with_suffix(".json").write_text(json.dumps(to_dicts(fs), indent=2))
    print(md)


if __name__ == "__main__":
    main()
