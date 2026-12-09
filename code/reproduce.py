# -*- coding: utf-8 -*-
"""Regenerate the statistical analysis and every table of the article and
of Additional file 1 from the files of this repository.

    python code/reproduce.py            # full: analysis + tables (several minutes)
    python code/reproduce.py --tables   # tables only, from the stored analysis outputs

The analysis scripts expect the working layout used during the study
(results/<tag>/derm_<tag>.json, results/revision/...). This script builds
that layout in ./_work from the folders of the repository, runs the
scripts there and leaves the output in ./_work/paper_out:

    tab_*.tex          the tables of the article
    supp_tables.tex    Tables S1-S13 of Additional file 1
    numbers_rev.tex    every number quoted in the text (\\defnum{key}{value})
    figures/           the figures that are generated from predictions

Requirements: Python >= 3.10, numpy, pandas, scipy, scikit-learn, matplotlib.
No image and no GPU is needed."""
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
WORK = os.path.join(ROOT, "_work")
tables_only = "--tables" in sys.argv

if os.path.isdir(WORK):
    shutil.rmtree(WORK)
RES = os.path.join(WORK, "results")
REV = os.path.join(RES, "revision")
EXP = os.path.join(WORK, "exp")
OUT = os.path.join(WORK, "paper_out")
for d in (REV, EXP, os.path.join(OUT, "figures")):
    os.makedirs(d)

n = 0
for f in sorted(os.listdir(os.path.join(ROOT, "predictions"))):
    if f.startswith("derm_") and f.endswith(".json"):
        tag = f[5:-5]
        os.makedirs(os.path.join(RES, tag))
        shutil.copy(os.path.join(ROOT, "predictions", f), os.path.join(RES, tag, f))
        n += 1
print("prediction files:", n)
shutil.copy(os.path.join(ROOT, "splits", "split_assignments.csv"), REV)
for f in ("abhishek2025_pairs_partition.csv", "abhishek2025_missed_duplicates.csv",
          "dupscreen.json", "repo.json", "numbers_rev_round1.tex"):
    shutil.copy(os.path.join(ROOT, "analysis", f), REV)
for f in ("complexity.json", "analysis.json"):
    shutil.copy(os.path.join(ROOT, "analysis", f), RES)
if tables_only:
    for f in ("rev_analysis.json", "rev2_analysis.json"):
        shutil.copy(os.path.join(ROOT, "analysis", f), REV)
for f in ("rev_analysis.py", "rev2_analysis.py", "rev_make_assets.py"):
    shutil.copy(os.path.join(ROOT, "code", f), EXP)

env = dict(os.environ, DERM_PAPER="paper_out", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
steps = ["rev_make_assets.py"] if tables_only else ["rev_analysis.py", "rev2_analysis.py", "rev_make_assets.py"]
for s in steps:
    print("==>", s, flush=True)
    r = subprocess.run([sys.executable, s], cwd=EXP, env=env)
    if r.returncode:
        sys.exit("FAILED: " + s)

if not tables_only:                       # compare with the stored analysis outputs
    import json
    def close(a, b, path=""):
        if isinstance(a, dict) and isinstance(b, dict):
            bad = [path + "/" + str(k) for k in set(a) ^ set(b)]
            for k in set(a) & set(b):
                bad += close(a[k], b[k], path + "/" + str(k))
            return bad
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return [path + " (length)"]
            return [x for i, (u, v) in enumerate(zip(a, b)) for x in close(u, v, f"{path}[{i}]")]
        if isinstance(a, float) or isinstance(b, float):
            try:
                if a != a and b != b:                       # both NaN
                    return []
                return [] if abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a))) else [path]
            except (TypeError, ValueError):
                return [path]
        return [] if a == b else [path]
    for f in ("rev_analysis.json", "rev2_analysis.json"):
        new = json.load(open(os.path.join(REV, f)))
        ref = json.load(open(os.path.join(ROOT, "analysis", f)))
        bad = close(new, ref)
        print(f, "- identical to the stored output" if not bad else f"- {len(bad)} DIFFERENCES, e.g. {bad[:5]}")
print("output written to", OUT)
