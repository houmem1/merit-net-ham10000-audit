# A leakage-audited, lesion-grouped paired evaluation of multi-scale attention pooling and class-balanced evidential learning (HAM10000)

Splits, configurations, per-fold predictions, code and analysis outputs for
the article

> H. Slimi, A. Ben Aissa, M. Sayadi. *A leakage-audited, lesion-grouped
> paired evaluation of multi-scale attention pooling and class-balanced
> evidential learning for skin-lesion classification on HAM10000.* BMC
> Medical Imaging (under review; earlier versions were entitled "MERIT-Net
> under a leakage-audited, lesion-grouped protocol: ...").

Every number and table of the article and of Additional file 1 is generated
from the files in this repository by `code/rev_analysis.py`,
`code/rev2_analysis.py` and `code/rev_make_assets.py`; one command runs the
three of them (see "Reproducing the analysis").

* Repository: https://github.com/houmem1/merit-net-ham10000-audit
* Archive (all versions; resolves to the latest release): https://doi.org/10.5281/zenodo.24540670
* Release v1.1.0 corresponds to the second revision of the article; release v1.0.0
  (first revision): https://doi.org/10.5281/zenodo.24540671

## Contents

| Folder | Content |
|---|---|
| `splits/split_assignments.csv` | One row per HAM10000 image: `image_id`, `lesion_id`, `dx`, `y`, `dx_type` (reference standard), `partition` (`test`, `cv1`..`cv5`). This is the frozen lesion-grouped protocol (also Additional file 2 of the article). |
| `splits/kaggle_split.json` | The same split as index lists (`te_idx`, `folds_va`), as consumed by the training code. Indices refer to the images sorted by `image_id`. |
| `splits/split_imagelevel.json`, `split_imageclean.json` | Image-level control split (leaky arm) and its clean arm (pool images sharing a lesion with the test set removed). |
| `configs/configs.json` | Configuration of every run (23 matched-budget, 7 performance-oriented, 7 revision experiments) with the label used in the article. |
| `predictions/derm_<tag>.json` | For every run: configuration, test labels, per-fold validation / test / PH2 class probabilities and uncertainties, per-fold and ensemble metrics, training curves. `derm-<tag>.log` is the training log. |
| `analysis/rev_analysis.json` | Output of the statistical analysis (fold-matched ensembles, lesion-cluster bootstrap CIs, paired contrasts, McNemar tests, Holm adjustment, recalibration controls, referral counts, melanoma-vs-nevus audit, PH2, duplicate sensitivity analysis, leakage control). |
| `analysis/rev2_analysis.json` | Output of the second-revision analysis (`code/rev2_analysis.py`): audit of the number of folds on both sides of every contrast, factorial contrasts on five and on three folds, class-balanced cross-entropy against the fifteen seed-42 evidential configurations, and the sensitivity of all quantities fitted to out-of-fold scores (recalibration, referral thresholds, fusion weights, decision thresholds) to the 22 records of the 11 published cross-fold same-lesion pairs. Also: Holm adjustment of the secondary family recomputed on its 39 distinct contrasts (v1.0.0 had adjusted over 41 p-values, one contrast being entered twice and one in both directions; the adjusted values change by at most 0.053 and none crosses 0.05), the encoder-by-objective interaction contrast (five and three folds), and the paired contrast of the EfficientNet-B3 variant of the evaluated combination against EfficientNet-B3 with cross-entropy. |
| `analysis/numbers_rev_round1.tex` | The numbers of the first revision; `rev_make_assets.py` asserts that none of them has changed, apart from the Holm-adjusted p-values of the secondary family (recomputed on its 39 distinct contrasts, see below) and the count of that family. |
| `analysis/analysis.json`, `complexity.json`, `repo.json` | Auxiliary inputs of `rev_make_assets.py` (first-stage summary, parameter/FLOP counts, repository addresses). |
| `analysis/rev2_refs_crossref.json` | Crossref records of the references added in the second revision (`code/rev2_add_refs.py`). |
| `analysis/dupscreen.json` | Cross-partition perceptual-hash screen (pHash and dHash, eight dihedral transforms). |
| `analysis/abhishek2025_*.csv` | The 18 same-lesion pairs with different lesion identifiers published by Abhishek et al. (Sci Data 2025), and their location in our partitions. |
| `code/` | Training code (`kernel_body.py`, run with `local_run.py` or pushed to Kaggle with `push_run.py`), campaign orchestration, and the analysis / asset scripts. |

## Run tags

* Matched budget (23): `main` = MERIT-Net (MSAP encoder + CB-EDL), `merit-ce`
  = MSAP encoder + CE, `cnx-ce`, `cnx-cbedl` (2x2 factorial, 5 folds);
  `r50-ce`, `dense121-ce`, `effb3-ce`, `deit3s-ce`, `swinv2t-ce`; `cnx-wce`,
  `cnx-focal`, `cnx-cbce`, `cnx-edl`; ablations `m-gap`, `m-attplain`,
  `m-single`, `m-fusemean`, `m-lam0`, `m-lam01`, `m-beta9999`, `m-edl`,
  `m-effb3`, `m-224` (3 folds).
* Performance-oriented, exploratory (7, 5 folds): `boost` = P1, `boost2` =
  P2, `boost3` = P3, `boost4` = P4, `boost5` = P5, `screen1` = B1,
  `screen2` = B2.
* Revision experiments (7, 3 folds): `ctl-imgsplit`, `ctl-imgclean`,
  `m-edl-lam01`, `cnx-cbedl-lam01`, `main-s43`, `m-lam01-s43`,
  `merit-ce-s43`.

## Reproducing the analysis

No image and no GPU is needed.

```bash
pip install numpy pandas scipy scikit-learn matplotlib
python code/reproduce.py            # analysis + tables (several minutes)
python code/reproduce.py --tables   # tables only, from the stored analysis outputs
```

`reproduce.py` builds the working layout expected by the scripts in `_work/`,
runs `rev_analysis.py`, `rev2_analysis.py` and `rev_make_assets.py` there,
compares the regenerated `rev_analysis.json` and `rev2_analysis.json` with the
stored ones, and writes to `_work/paper_out/`:

* `tab_*.tex` - the tables of the article;
* `supp_tables.tex` - Tables S1-S13 of Additional file 1;
* `numbers_rev.tex` - every number quoted in the text (`\defnum{key}{value}`);
* `figures/` - the figures that are generated from predictions.

## Reproducing the training

The images are **not** redistributed here. Obtain HAM10000 from
https://doi.org/10.7910/DVN/DBW86T and PH2 from
https://www.fc.up.pt/addi/ph2%20database.html, build the resized caches with
`code/local_prep.py`, then run e.g.

```bash
python code/local_run.py main '{"folds_run": 5, "split_file": "splits/kaggle_split.json"}'
```

Requirements: Python 3.11, PyTorch 2.x, timm 1.0, scikit-learn, OpenCV.

## Licences

Code: MIT (see `LICENSE`). Splits, predictions and analysis outputs: CC BY
4.0. HAM10000 and PH2 remain under the licences of their providers; the
split file contains only the public image and lesion identifiers and
diagnoses of the HAM10000 metadata.
