#!/usr/bin/env python3
"""Aggregate evaluation runs into report figures, tables and a dataset.

    python run_analysis.py results/final_aabb results/final_visual results/final_aabb_noplan results/final_visual_noplan
"""
import argparse
from pathlib import Path

from bimanual_grasp.analysis.aggregate import load_runs
from bimanual_grasp.analysis.export_dataset import export
from bimanual_grasp.analysis.figures import make_all
from bimanual_grasp.config import RESULTS_ROOT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories (results/<...>)")
    ap.add_argument("--labels", nargs="*", help="labels for the runs (default: method[_noplan] from run_config)")
    ap.add_argument("--out", default=str(RESULTS_ROOT / "analysis"))
    a = ap.parse_args()
    df = load_runs([Path(r) for r in a.runs], a.labels)
    out = Path(a.out)
    figs = make_all(df, out)
    data = export(df, out / "dataset")
    print(f"[analysis] {len(df)} trials from {df.run.nunique()} runs")
    for f in figs + data:
        print("  ", f)


if __name__ == "__main__":
    main()
