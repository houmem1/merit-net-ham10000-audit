# -*- coding: utf-8 -*-
"""Revision assets: numbers_rev.tex, tab_*.tex, new/updated figures and the
supplementary tables, ALL generated from results/revision/rev_analysis.json
(+ split_assignments.csv, dupscreen.json). No number is typed by hand."""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
REV = os.path.join(RES, "revision")
PAPER = os.path.join(HERE, "..", os.environ.get("DERM_PAPER", "paper_rev"))
FIG = os.path.join(PAPER, "figures")
R = json.load(open(os.path.join(REV, "rev_analysis.json")))
_r2 = os.path.join(REV, "rev2_analysis.json")       # second-round add-on
R2 = json.load(open(_r2)) if os.path.exists(_r2) else None
lab = pd.read_csv(os.path.join(REV, "split_assignments.csv"))
dupscreen = json.load(open(os.path.join(REV, "dupscreen.json")))
pairs = pd.read_csv(os.path.join(REV, "abhishek2025_pairs_partition.csv"))
S3, S5 = R["summary3"], R["summary5"]

NUM = {}
def put(k, v):
    NUM[k] = str(v)

def pc(x, d=1):
    return f"{100 * x:.{d}f}"
def f3(x):
    return f"{x:.3f}"
def cir(c, d=1):                       # percentage CI
    return f"{100 * c[0]:.{d}f}--{100 * c[1]:.{d}f}"
def ci3(c):
    return f"{c[0]:.3f}--{c[1]:.3f}"
def sg(x, d=1):                        # signed percentage points
    v = 100 * x
    if abs(v) < 0.05:
        v = 0.0
    return f"${'+' if v >= 0 else '-'}{abs(v):.{d}f}$"
def sgci(c, d=1):
    return f"{sg(c[0], d)} to {sg(c[1], d)}"
def sg3(x):
    return f"${'+' if x >= 0 else '-'}{abs(x):.3f}$"
def pv(p):
    if p >= 0.9995:
        return "1.00"
    if p >= 0.01:
        return f"{p:.2f}" if p >= 0.095 else f"{p:.3f}"
    if p >= 0.001:
        return f"{p:.4f}"
    e = int(np.floor(np.log10(p)))
    m = p / 10 ** e
    if round(m, 1) >= 10:
        m, e = 1.0, e + 1
    return f"${m:.1f}\\times10^{{{e}}}$"

NAMES = {
    "main": "MERIT-Net (MSAP + CB-EDL)", "merit-ce": "MSAP encoder + CE",
    "cnx-ce": "ConvNeXt-T + CE", "cnx-cbedl": "ConvNeXt-T + CB-EDL",
    "r50-ce": "ResNet-50 + CE", "effb3-ce": "EfficientNet-B3 + CE",
    "dense121-ce": "DenseNet-121 + CE", "deit3s-ce": "DeiT3-S + CE",
    "swinv2t-ce": "SwinV2-T + CE", "cnx-wce": "ConvNeXt-T + weighted CE",
    "cnx-focal": "ConvNeXt-T + focal", "cnx-cbce": "ConvNeXt-T + CB-CE",
    "cnx-edl": "ConvNeXt-T + EDL (unweighted)",
    "m-gap": "mean pooling", "m-attplain": "ungated attention",
    "m-single": "single scale (stride 32)",
    "m-fusemean": "mean scale fusion",
    "m-lam0": r"$\lambda_{\max}{=}0$", "m-lam01": r"$\lambda_{\max}{=}0.1$",
    "m-beta9999": r"$\beta_{\mathrm{eff}}{=}0.9999$",
    "m-edl": "unweighted EDL", "m-effb3": "EfficientNet-B3 backbone",
    "m-224": r"$224^2$ input",
    "cnx-cbedl-lam01": r"ConvNeXt-T + CB-EDL, $\lambda_{\max}{=}0.1$",
    "m-edl-lam01": r"MERIT, unweighted EDL, $\lambda_{\max}{=}0.1$",
}
CPX = json.load(open(os.path.join(RES, "complexity.json")))
PAR = {"main": "merit_cnx", "merit-ce": "merit_cnx", "cnx-ce": "plain_cnx",
       "cnx-cbedl": "plain_cnx", "r50-ce": "r50", "effb3-ce": "effb3",
       "dense121-ce": "dense121", "deit3s-ce": "deit3s",
       "swinv2t-ce": "swinv2t"}
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
DF = 3

# ------------------------------------------------------------ numbers
for pre, S in (("s3", S3), ("s5", S5)):
    for t, s in S.items():
        k = f"{pre}.{t}."
        put(k + "bal", pc(s["bal_acc"])); put(k + "acc", pc(s["acc"]))
        put(k + "melrec", pc(s["mel_recall"]))
        put(k + "dfrec", pc(s["per_class_recall"][DF]))
        put(k + "ece", f3(s["ece15"])); put(k + "nll", f3(s["nll"]))
        put(k + "aucmelnv", f3(s["auc_melnv"]))
        put(k + "folds", f"{pc(s['fold_bal_mean'])}$\\pm${pc(s['fold_bal_sd'])}")
        if "bal_acc_ci" in s:
            put(k + "balci", cir(s["bal_acc_ci"]))
            put(k + "accci", cir(s["acc_ci"]))
            put(k + "ph2", f3(s["ph2_auc"]))
            put(k + "ph2ci", ci3(s["ph2_auc_ci"]))

PRIM_ID = ["att_ce", "att_edl", "obj_msap", "obj_plain", "kl01", "kl0",
           "gap01"]
def put_contrast(cid, c):
    k = f"c.{cid}."
    put(k + "dbal", sg(c["d_bal"])); put(k + "dbalci", sgci(c["d_bal_ci"]))
    put(k + "dbalabs", f"{abs(100 * c['d_bal']):.1f}")
    put(k + "dacc", sg(c["d_acc"])); put(k + "daccci", sgci(c["d_acc_ci"]))
    put(k + "daccabs", f"{abs(100 * c['d_acc']):.1f}")
    put(k + "aonly", c["a_only"]); put(k + "bonly", c["b_only"])
    put(k + "p", pv(c["p"])); put(k + "pholm", pv(c["p_holm"]))
for cid, c in zip(PRIM_ID, R["contrasts_primary"]):
    put_contrast(cid, c)
SEC = {}
HD = R2["secondary_holm_distinct"] if R2 and "secondary_holm_distinct" in R2 else None
if HD:      # Holm recomputed on the distinct contrasts (second revision)
    for c in R["contrasts_secondary"]:
        c["p_holm"] = HD["p_holm"][f"{c['a']}__{c['b']}"]
for c in R["contrasts_secondary"]:
    cid = f"{c['a']}__{c['b']}"
    SEC[cid] = c
    put_contrast(cid, c)
put("misc.n_secondary", HD["n_distinct"] if HD else len(SEC))
if HD:
    put("holm.n_entries", HD["n_entries"]); put("holm.n_distinct", HD["n_distinct"])
    put("holm.max_change", f"{HD['max_abs_change']:.3f}")
    put("holm.n_cross", HD["n_crossing_005"])
    assert HD["n_crossing_005"] == 0
put("misc.nboot", f"{R['_nboot']:,}".replace(",", "{,}"))

for key, r in R["calibration"].items():
    k = f"cal.{key}."
    for st in ("raw", "temp", "prior"):
        if st in r:
            put(k + st + ".ece", f3(r[st]["ece15"]))
            put(k + st + ".ececi", ci3(r[st]["ece15_ci"]))
            put(k + st + ".nll", f3(r[st]["nll"]))
            put(k + st + ".aurc", f3(r[st]["aurc_conf"]))
            put(k + st + ".acc", pc(r[st]["acc"]))
    put(k + "T", f"{np.mean(r['temp']['T']):.2f}")
    put(k + "auroc_conf", f3(r["auroc_conf_error"]))
    if "aurc_u" in r:
        put(k + "aurcu", f3(r["aurc_u"]))
        put(k + "aurcuci", ci3(r["aurc_u_ci"]))
        put(k + "ucorr", f3(r["mean_u_correct"]))
        put(k + "uerr", f3(r["mean_u_error"]))
        put(k + "auroc_u", f3(r["auroc_u_error"]))
ap = R["aurc_paired"]
put("aurc.u_vs_conf", sg3(ap["main_u_minus_main_conf"]["est"]))
put("aurc.u_vs_confci", f"{sg3(ap['main_u_minus_main_conf']['ci'][0])} to "
    f"{sg3(ap['main_u_minus_main_conf']['ci'][1])}")
put("aurc.T_vs_ce", sg3(ap["main_Tconf_minus_meritce_conf"]["est"]))
put("aurc.T_vs_ceci",
    f"{sg3(ap['main_Tconf_minus_meritce_conf']['ci'][0])} to "
    f"{sg3(ap['main_Tconf_minus_meritce_conf']['ci'][1])}")

RF = R["referral"]
for lv, row in RF["levels"].items():
    for nm, r in row.items():
        k = f"ref.{lv}.{nm}."
        put(k + "kept", r["n_kept"]); put(k + "acc", pc(r["acc_kept"]))
        put(k + "melref", r["mel_referred"]); put(k + "tp", r["mel_kept_tp"])
        put(k + "fn", r["mel_kept_fn"]); put(k + "meltot", r["mel_total"])
d80 = RF["diff80_meritU_minus_msapceConf"]
put("ref.d80.fn", int(d80["mel_fn_kept"]["est"]))
put("ref.d80.fnci", f"{int(d80['mel_fn_kept']['ci'][0])} to "
    f"{int(d80['mel_fn_kept']['ci'][1])}")
put("ref.d80.acc", sg(d80["acc_kept"]["est"]))
put("ref.d80.accci", sgci(d80["acc_kept"]["ci"]))
for nm, r in RF["val_locked"].items():
    k = f"vl.{nm}."
    put(k + "cov", pc(r["coverage"])); put(k + "kept", r["n_kept"])
    put(k + "acc", pc(r["acc_kept"])); put(k + "melref", r["mel_referred"])
    put(k + "tp", r["mel_kept_tp"]); put(k + "fn", r["mel_kept_fn"])
    put(k + "tau", f3(r["tau"]))

for t, b in R["boost"].items():
    k = f"b.{t}."
    put(k + "bal", pc(b["bal_acc"])); put(k + "balci", cir(b["bal_acc_ci"]))
    put(k + "acc", pc(b["acc"])); put(k + "accci", cir(b["acc_ci"]))
    put(k + "auc", f3(b["auc"])); put(k + "ph2", f3(b["ph2_auc"]))
    put(k + "ph2ci", ci3(b["ph2_auc_ci"]))
for t, m in R["malignant"].items():
    put(f"mal.{t}.auc", f3(m["auc"])); put(f"mal.{t}.aucci", ci3(m["auc_ci"]))

MN = R["melnv"]
put("mn.n", f"{MN['n']:,}".replace(",", "{,}")); put("mn.n_mel", MN["n_mel"])
put("mn.n_nv", f"{MN['n_nv']:,}".replace(",", "{,}"))
put("mn.n_mel_les", MN["n_mel_lesions"])
put("mn.prev", pc(MN["n_mel"] / MN["n"]))
SID = ["p4", "p24", "p42m", "fus", "merit", "msapce", "cnxce", "p5"]
MSYS = dict(zip(SID, MN["systems"]))
def youden(s):
    return [p for p in s["points"] if p["point"] == "valYouden"][0]
for sid, s in MSYS.items():
    yp = youden(s); k = f"mn.{sid}."
    put(k + "auc", f3(s["auc"])); put(k + "aucci", ci3(s["auc_ci"]))
    put(k + "thr", f3(yp["thr"])); put(k + "nval", f"{s['n_val']:,}".replace(",", "{,}"))
    put(k + "valauc", f3(s["val_auc"]))
    for f in ("tp", "fn", "tn", "fp"):
        put(k + f, f"{yp[f]:,}".replace(",", "{,}"))
    for f in ("sens", "spec", "acc", "bal"):
        put(k + f, pc(yp[f])); put(k + f + "ci", cir(yp[f + "_ci"]))
    p2 = yp["ph2"]
    put(k + "ph2tp", p2["tp"]); put(k + "ph2nmel", p2["n_mel"])
    put(k + "ph2tn", p2["tn"]); put(k + "ph2nnv", p2["n_nv"])
    put(k + "ph2sens", pc(p2["sens"])); put(k + "ph2sensci", cir(p2["sens_ci"]))
    put(k + "ph2spec", pc(p2["spec"])); put(k + "ph2specci", cir(p2["spec_ci"]))
    put(k + "ph2auc", f3(s["ph2_auc"]))
    put(k + "ph2specdrop", f"{100 * (yp['spec'] - p2['spec']):.0f}")
fus = MSYS["fus"]
for t, w in zip(fus["tags"], fus["weights"]):
    put(f"mn.w.{t}", f"{w:.3f}")

pd_ = R["ph2_diffs"]
put("ph2.m-edl_main", sg3(pd_["m-edl - main"]["est"]))
put("ph2.m-edl_mainci", f"{sg3(pd_['m-edl - main']['ci'][0])} to "
    f"{sg3(pd_['m-edl - main']['ci'][1])}")
put("ph2.m-edl_meritce", sg3(pd_["m-edl - merit-ce"]["est"]))
put("ph2.m-edl_meritceci", f"{sg3(pd_['m-edl - merit-ce']['ci'][0])} to "
    f"{sg3(pd_['m-edl - merit-ce']['ci'][1])}")

# ---- data description
cnt = lab.groupby("lesion_id").size()
te = lab[lab.partition == "test"]
put("data.n_les", f"{lab.lesion_id.nunique():,}".replace(",", "{,}"))
put("data.multi_les", f"{100 * (cnt > 1).mean():.1f}")
put("data.multi_img", f"{100 * cnt[cnt > 1].sum() / len(lab):.1f}")
put("data.n_test", f"{len(te):,}".replace(",", "{,}"))
put("data.n_test_les", f"{te.lesion_id.nunique():,}".replace(",", "{,}"))
put("data.n_trv", f"{len(lab) - len(te):,}".replace(",", "{,}"))
put("data.img_per_les", f"{len(te) / te.lesion_id.nunique():.2f}")
dt = te.dx_type.value_counts(normalize=True)
put("data.te_histo", f"{100 * dt['histo']:.1f}")
put("data.te_follow", f"{100 * dt['follow_up']:.1f}")
put("data.te_cons", f"{100 * dt['consensus']:.1f}")
put("data.te_conf", f"{100 * dt['confocal']:.1f}")
nvt = te[te.dx == "nv"].dx_type.value_counts()
put("data.te_nv_histo", int(nvt["histo"]))
put("data.te_nv_follow", int(nvt["follow_up"]))
put("data.te_nv_cons", int(nvt["consensus"]))
for c in ("mel", "bcc", "akiec"):
    assert (te[te.dx == c].dx_type == "histo").all(), c
put("data.mal_prev", f"{100 * te.dx.isin(['mel', 'bcc', 'akiec']).mean():.1f}")

sp = pairs.span.value_counts()
put("dup.n_tt", int(sp.get("TEST-TRAIN", 0)))
put("dup.n_cv", int(sp.get("cv-cv", 0)))
put("dup.n_same", int(sp.get("same cv", 0)))
dxs = R["dup_sensitivity"]["dx_excluded"]
words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
full = {"nv": ("nevus", "nevi"), "bkl": ("benign keratosis", "benign keratoses")}
parts = []
for d in sorted(set(dxs), key=lambda x: -dxs.count(x)):
    n = dxs.count(d)
    parts.append(f"{words[n]} {full[d][0] if n == 1 else full[d][1]}")
put("dup.dx_tt", " and ".join(parts))
put("dup.hash_min", int(dupscreen["min_dist_quantiles"]["0"]))
assert dupscreen["n_exact"] == 0
assert not any(max(c["phash"], c["dhash"]) <= 3 for c in dupscreen["candidates"])
put("dup.max_dbal", f"{100 * R['dup_sensitivity']['max_abs_d_bal']:.2f}")
put("dup.max_dacc", f"{100 * R['dup_sensitivity']['max_abs_d_acc']:.2f}")
rs = R["random_split_exposure"]
put("rnd.n", rs["n"]); put("rnd.mean", f"{100 * rs['mean']:.1f}")
put("rnd.sd", f"{100 * rs['sd']:.1f}")

CT = R.get("image_level_control")
if CT:
    g = CT["grouped_ref"]
    put("ctl.grp.bal", pc(g["bal_acc"])); put("ctl.grp.balci", cir(g["bal_acc_ci"]))
    put("ctl.grp.acc", pc(g["acc"])); put("ctl.grp.accci", cir(g["acc_ci"]))
    put("ctl.n_test", f"{CT['n_test']:,}".replace(",", "{,}"))
    put("ctl.n_exposed", CT["n_exposed"])
    put("ctl.frac_exposed", f"{100 * CT['frac_exposed']:.1f}")
    for arm in ("leaky", "clean"):
        if arm not in CT:
            continue
        for sub in ("all", "exposed", "unexposed"):
            r = CT[arm][sub]
            k = f"ctl.{'' if arm == 'leaky' else 'clean.'}{sub}."
            put(k + "bal", pc(r["bal_acc"])); put(k + "balci", cir(r["bal_acc_ci"]))
            put(k + "acc", pc(r["acc"])); put(k + "accci", cir(r["acc_ci"]))
            put(k + "n", f"{r['n']:,}".replace(",", "{,}"))
    if "clean" in CT:
        put("clean.n_drop", CT["n_dropped"])
        put("clean.n_pool", f"{CT['clean']['n_trainval']:,}".replace(",", "{,}"))
        for f in ("bal", "acc"):
            d = CT[f"leaky_minus_clean_{f}"]
            for s_ in ("exposed", "unexposed", "did", "all"):
                put(f"ctl.d.{f}.{s_}", sg(d[s_]))
                put(f"ctl.d.{f}.{s_}abs", f"{abs(100 * d[s_]):.1f}")
                put(f"ctl.d.{f}.{s_}ciabs", cir(d[s_ + "_ci"]))
                put(f"ctl.d.{f}.{s_}ci", sgci(d[s_ + "_ci"]))
        for s_ in ("exposed", "unexposed"):
            m = CT[f"mcnemar_{s_}"]
            put(f"ctl.mc.{s_}.leaky", m["a_only"])
            put(f"ctl.mc.{s_}.clean", m["b_only"])
            put(f"ctl.mc.{s_}.p", pv(m["p"]))
if "interaction_weights_kl" in R:
    iw = R["interaction_weights_kl"]
    put("klw.inter", sg(iw["est"])); put("klw.interci", sgci(iw["ci"]))
if "seed_replication" in R:
    sr = R["seed_replication"]
    for t, d in sr["seed_diff"].items():
        for f in ("bal", "acc"):
            put(f"seed.{t}.d{f}", sg(d[f]["est"]))
            put(f"seed.{t}.d{f}ci", sgci(d[f]["ci"]))
    put("seed.maxabs", f"{max(abs(100 * d['bal']['est']) for d in sr['seed_diff'].values()):.1f}")
    for cid, d in sr["pooled"].items():
        for f in ("bal", "acc"):
            put(f"pool.{cid}.d{f}", sg(d[f]["est"]))
            put(f"pool.{cid}.d{f}ci", sgci(d[f]["ci"]))
            put(f"pool.{cid}.d{f}abs", f"{abs(100 * d[f]['est']):.1f}")

REPO = os.path.join(REV, "repo.json")
if os.path.exists(REPO):
    rp = json.load(open(REPO))
    put("repo.url", r"\url{%s}" % rp["url"])
    put("repo.doi", r"\url{%s}" % rp["doi"] if rp.get("doi") else "pending")
    if rp.get("checked"):
        put("repo.checked", rp["checked"])
    if rp.get("concept_doi"):
        put("repo.concept", r"\url{%s}" % rp["concept_doi"])

# ---- second-round numbers (rev2_analysis.json)
def f4(x):
    return f"{x:.4f}"
if R2:
    fa = R2["fold_audit"]["counts"]
    assert R2["fold_audit"]["n_mixed"] == 0
    assert set(fa["primary"]) == {"5", "3"} and set(fa["secondary"]) == {"3"}
    put("audit.n_prim5", fa["primary"]["5"]); put("audit.n_prim3", fa["primary"]["3"])
    put("audit.n_sec3", fa["secondary"]["3"])
    assert fa["secondary"]["3"] == HD["n_distinct"]
    for nf_ in ("5", "3"):
        I_ = R2["interaction"][nf_]
        put(f"int{nf_}.dbal", sg(I_["d_bal"])); put(f"int{nf_}.dbalci", sgci(I_["d_bal_ci"]))
        put(f"int{nf_}.dacc", sg(I_["d_acc"])); put(f"int{nf_}.daccci", sgci(I_["d_acc_ci"]))
    E3 = R2["effb3_combination_vs_ce"]
    assert (E3["a"], E3["b"], E3["nf"]) == ("m-effb3", "effb3-ce", 3)
    put("effb3x.dbal", sg(E3["d_bal"])); put("effb3x.dbalci", sgci(E3["d_bal_ci"]))
    put("effb3x.dacc", sg(E3["d_acc"])); put("effb3x.daccci", sgci(E3["d_acc_ci"]))
    X = R2["crossfold_sensitivity"]
    put("xf.n_pairs", X["n_pairs"]); put("xf.n_rec", X["n_records"])
    put("xf.n_pool", f"{X['n_pool']:,}".replace(",", "{,}"))
    put("xf.n_nv", X["by_dx"]["nv"]); put("xf.n_bkl", X["by_dx"]["bkl"])
    assert set(X["by_dx"]) == {"nv", "bkl"} and X["n_melnv"] == X["by_dx"]["nv"]
    put("xf.n_f123", X["n_records_folds123"])
    put("xf.fold_min", min(X["by_fold"].values()))
    put("xf.fold_max", max(X["by_fold"].values()))
    XC = X["calibration"]
    # maxima of the differences between the values as displayed in Table S10
    # (four decimals), so that text and table agree
    r4 = lambda v: round(v, 4)
    put("xf.max_dT", f4(max(abs(r4(a) - r4(b)) for r in XC.values() for a, b in zip(r["T_full"], r["T_excl"]))))
    de, dn = [], []
    for r in XC.values():
        for st in ("temp", "prior"):
            if st + "_full" in r:
                de.append(abs(r4(r[st + "_full"]["ece"]) - r4(r[st + "_excl"]["ece"])))
                dn.append(abs(r4(r[st + "_full"]["nll"]) - r4(r[st + "_excl"]["nll"])))
    put("xf.max_dece", f4(max(de))); put("xf.max_dnll", f4(max(dn)))
    m5 = XC["main@5"]
    put("xf.main.T_full", f"{np.mean(m5['T_full']):.3f}")
    put("xf.main.T_excl", f"{np.mean(m5['T_excl']):.3f}")
    put("xf.main.ece_full", f4(m5["temp_full"]["ece"]))
    put("xf.main.ece_excl", f4(m5["temp_excl"]["ece"]))
    # the prior weight of MERIT-Net stays at the lower bound of the search
    assert max(m5["c_full"] + m5["c_excl"]) < 1e-5
    XR = X["referral"]
    put("xf.ref.max_dtau", f4(max(abs(r["full"]["tau"] - r["excl"]["tau"]) for r in XR.values())))
    put("xf.ref.max_dkept", max(abs(r["full"]["n_kept"] - r["excl"]["n_kept"]) for r in XR.values()))
    for r in XR.values():                   # melanoma counts are unchanged
        for f in ("mel_referred", "mel_kept_tp", "mel_kept_fn"):
            assert r["full"][f] == r["excl"][f]
    XM = X["melnv"]
    assert XM["same_draw"] and XM["max_abs_dw"] == 0.0
    put("xf.mn.n_full", f"{XM['n_val_full']:,}".replace(",", "{,}"))
    put("xf.mn.n_excl", f"{XM['n_val_excl']:,}".replace(",", "{,}"))
    put("xf.mn.max_dthr", f4(max(abs(s["full"]["thr"] - s["excl"]["thr"]) for s in XM["systems"].values())))
    for s in XM["systems"].values():        # confusion counts are unchanged
        for f in ("tp", "fn", "tn", "fp"):
            assert s["full"][f] == s["excl"][f]
    put("xf.mn.n_sys", len(XM["systems"]))
    CB = R2["cbce_vs_edl"]
    for b, c in CB.items():
        put(f"cbce.{b}.dbal", sg(c["d_bal"])); put(f"cbce.{b}.dbalci", sgci(c["d_bal_ci"]))
        put(f"cbce.{b}.dacc", sg(c["d_acc"])); put(f"cbce.{b}.daccci", sgci(c["d_acc_ci"]))
    put("cbce.n", len(CB))
    put("cbce.min", sg(min(c["d_bal"] for c in CB.values())))
    put("cbce.max", sg(max(c["d_bal"] for c in CB.values())))
    put("cbce.minlo", sg(min(c["d_bal_ci"][0] for c in CB.values())))
    put("cbce.n_acc_incl0", sum(1 for c in CB.values() if c["d_acc_ci"][0] <= 0 <= c["d_acc_ci"][1]))
    assert all(c["d_bal"] > 0 for c in CB.values())
    _incl = [b for b, c in CB.items() if c["d_bal_ci"][0] <= 0]
    assert _incl == ["m-effb3"], _incl          # the text names this exception
    put("cbce.n_excl", len(CB) - len(_incl))
    put("cbce.minlo_excl", sg(min(c["d_bal_ci"][0] for b, c in CB.items() if b not in _incl)))
    F35 = R2["factorial_3v5"]
    for cid, r in F35.items():
        for nf_ in ("f3", "f5"):
            put(f"{nf_}.{cid}.dbal", sg(r[nf_]["d_bal"])); put(f"{nf_}.{cid}.dbalci", sgci(r[nf_]["d_bal_ci"]))
            put(f"{nf_}.{cid}.dacc", sg(r[nf_]["d_acc"])); put(f"{nf_}.{cid}.daccci", sgci(r[nf_]["d_acc_ci"]))
RR = r"\rr" if R2 else r"\rev"            # mark-up of second-round caption text

# ------------------------------------------------------------ tables
def W(name, txt):
    with open(os.path.join(PAPER, name), "w", encoding="utf-8") as f:
        f.write("% GENERATED by rev_make_assets.py - do not edit\n" + txt)

def bci(s, k="bal_acc"):
    return f"{pc(s[k])} [{cir(s[k + '_ci'])}]"

# ---- tab_split
img = pd.crosstab(lab.dx, lab.partition)
les = pd.crosstab(lab.dx, lab.partition, values=lab.lesion_id, aggfunc="nunique").fillna(0).astype(int)
trv = lab[lab.partition != "test"]
rows = []
for c in ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]:
    rows.append(f"{c} & {img.loc[c, 'test']} & {les.loc[c, 'test']} & "
                f"{(trv.dx == c).sum()} & {trv[trv.dx == c].lesion_id.nunique()} & "
                + " & ".join(f"{img.loc[c, f'cv{k}']} / {les.loc[c, f'cv{k}']}" for k in range(1, 6)) + r" \\")
rows.append(r"\midrule" + "\n" + f"Total & {len(te)} & {te.lesion_id.nunique()} & {len(trv)} & "
            f"{trv.lesion_id.nunique()} & " + " & ".join(
                f"{(lab.partition == f'cv{k}').sum()} / {lab[lab.partition == f'cv{k}'].lesion_id.nunique()}"
                for k in range(1, 6)) + r" \\")
W("tab_split.tex", r"""\begin{table}[!t]
\caption{\rev{Images and lesions by diagnosis and partition under the frozen
lesion-grouped protocol (lesion membership from the official
\texttt{lesion\_id}). No lesion appears in more than one partition. CV
columns give images / lesions of each validation fold.}}
\label{tab:split}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccccc}
\toprule
 & \multicolumn{2}{c}{Test} & \multicolumn{2}{c}{Train/validation pool} & \multicolumn{5}{c}{Validation folds (images / lesions)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-10}
Diagnosis & images & lesions & images & lesions & CV1 & CV2 & CV3 & CV4 & CV5 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---- tab_ctl
def th(n):
    return f"{n:,}".replace(",", "{,}")
if CT:
    g = CT["grouped_ref"]
    rows = [f"Lesion-grouped protocol (reference) & {th(g['n_trainval'])} & all test images & "
            f"{th(R['_n_test'])} & {pc(g['bal_acc'])} [{cir(g['bal_acc_ci'])}] & {pc(g['acc'])} [{cir(g['acc_ci'])}] \\\\"]
    for arm, lbl in (("leaky", "Image-level split, pool as drawn (leaky arm)"),
                     ("clean", "Image-level split, lesion-sharing images removed (clean arm)")):
        if arm not in CT:
            continue
        rows.append(r"\midrule")
        for sub, sl in (("all", "all test images"), ("exposed", "exposed test images"),
                        ("unexposed", "unexposed test images")):
            r = CT[arm][sub]
            first = f"{lbl} & {th(CT[arm]['n_trainval'])}" if sub == "all" else " & "
            rows.append(first + f" & {sl} & {th(r['n'])} & {pc(r['bal_acc'])} [{cir(r['bal_acc_ci'])}] & "
                        f"{pc(r['acc'])} [{cir(r['acc_ci'])}] \\\\")
    if "clean" in CT:
        db, da = CT["leaky_minus_clean_bal"], CT["leaky_minus_clean_acc"]
        rows.append(r"\midrule")
        for s_, sl in (("all", "all test images"), ("exposed", "exposed test images"),
                       ("unexposed", "unexposed test images"), ("did", "exposed $-$ unexposed (difference between subgroup contrasts)")):
            rows.append(("Leaky $-$ clean (paired difference)" if s_ == "all" else "") + f" & & {sl} & & "
                        f"{sg(db[s_])} [{sgci(db[s_ + '_ci'])}] & {sg(da[s_])} [{sgci(da[s_ + '_ci'])}] \\\\")
    W("tab_ctl.tex", r"""\begin{table}[!t]
\caption{\rev{Controlled comparison of training pools with and without
lesion-sharing images (plain ConvNeXt-T\,+\,CE, identical recipe\rr{; every
row is a three-fold ensemble, folds 1--3, seed 42}). ``Exposed''
test images are those whose lesion also has an image in the leaky
training pool. In the clean arm the lesion-sharing pool images are
removed, so the same test images are evaluated without within-lesion
leakage\rr{; this removal also makes the pool smaller and changes its
composition. ``Leaky $-$ clean'' rows are paired differences on identical
test images under this removal strategy; the last row is the difference
between the two subgroup contrasts}. Brackets: 95\% lesion-cluster
bootstrap CI.}}
\label{tab:ctl}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrlrcc}
\toprule
Training condition & Pool (images) & Test subset & $n$ & BalAcc (\%) & Acc (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---- tab_enc
def enc_row(t, S, name=None):
    s = S[t]
    par = CPX[PAR[t]]["params_M"]
    return (f"{name or NAMES[t]} & {par} & {pc(s['fold_bal_mean'])}$\\pm${pc(s['fold_bal_sd'])} & "
            f"{bci(s)} & {bci(s, 'acc')} & {pc(s['f1_macro'])} & {f3(s['auc_macro'])} & "
            f"{pc(s['mel_recall'])} & {f3(s['auc_mel'])} & {f3(s['ph2_auc'])} [{ci3(s['ph2_auc_ci'])}] \\\\")
ORDER = ["main", "merit-ce", "cnx-cbedl", "cnx-ce", "swinv2t-ce", "deit3s-ce", "effb3-ce", "dense121-ce", "r50-ce"]
W("tab_enc.tex", r"""\begin{sidewaystable}[!p]
\caption{\rev{Encoders under the matched recipe on the frozen lesion-grouped
test set (2{,}014 images, 1{,}495 lesions), fold-matched. Upper block:
three-fold ensembles (folds 1--3) of all nine configurations; lower block:
five-fold ensembles of the $2{\times}2$ factorial. ``Folds'' = mean $\pm$ SD
of single-fold models; ensemble = probability averaging; brackets = 95\%
lesion-cluster bootstrap CI (\PHtwo: image bootstrap). BalAcc = balanced
accuracy; MelRec = melanoma recall; AUC$_{\mathrm{mel}}$ = melanoma
one-vs-rest AUC. \rr{All models use seed 42. Rows of the upper block are
compared only with each other, and likewise for the lower block: no
three-fold ensemble is compared with a five-fold ensemble.}}}
\label{tab:enc}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccccc}
\toprule
Model & Params (M) & BalAcc folds (\%) & BalAcc ens. (\%) & Acc ens. (\%) &
F1$_{\mathrm{macro}}$ (\%) & AUC$_{\mathrm{macro}}$ & MelRec (\%) &
AUC$_{\mathrm{mel}}$ & \PHtwo{} AUC \\
\midrule
\multicolumn{10}{l}{\emph{Three-fold ensembles (all configurations)}} \\
""" + "\n".join(enc_row(t, S3) for t in ORDER) + r"""
\midrule
\multicolumn{10}{l}{\emph{Five-fold ensembles (factorial only)}} \\
""" + "\n".join(enc_row(t, S5) for t in ORDER[:4]) + r"""
\bottomrule
\end{tabular}}
\end{sidewaystable}
""")

# ---- tab_prim
PL = [
    (r"MSAP\,+\,CE $-$ ConvNeXt-T\,+\,CE", "MSAP encoder, under CE"),
    (r"MERIT-Net $-$ ConvNeXt-T\,+\,CB-EDL", "MSAP encoder, under CB-EDL"),
    (r"MERIT-Net $-$ MSAP\,+\,CE", "CB-EDL objective, MSAP encoder"),
    (r"ConvNeXt-T\,+\,CB-EDL $-$ ConvNeXt-T\,+\,CE", "CB-EDL objective, plain encoder"),
    (r"MERIT $\lambda_{\max}{=}0.1$ $-$ MERIT-Net ($\lambda_{\max}{=}1$)", "KL ceiling 0.1 vs 1"),
    (r"MERIT $\lambda_{\max}{=}0$ $-$ MERIT-Net ($\lambda_{\max}{=}1$)", "KL ceiling 0 vs 1"),
    (r"MERIT $\lambda_{\max}{=}0.1$ $-$ MSAP\,+\,CE", "Remaining gap to CE"),
]
rows = []
for (ab, q), c in zip(PL, R["contrasts_primary"]):
    rows.append(f"{q} & {ab} & {c['nf']} & {sg(c['d_bal'])} [{sgci(c['d_bal_ci'])}] & {sg(c['d_acc'])} [{sgci(c['d_acc_ci'])}] & "
                f"{c['a_only']} & {c['b_only']} & {pv(c['p'])} & {pv(c['p_holm'])} \\\\")
W("tab_prim.tex", r"""\begin{sidewaystable}[!p]
\caption{\rev{Primary paired contrasts on fold-matched ensembles (same test
images\rr{, same seed (42) and the same number of fold models in A and B: the
``Folds'' column gives that number --- five-fold ensembles for the four
factorial contrasts, three-fold ensembles (folds 1--3) for the three
KL-ceiling contrasts}). $\Delta$ = A $-$ B in percentage points with 95\% lesion-cluster
bootstrap CI\rr{; the interpretation in the text rests on these estimates and
intervals}. ``Only A'' / ``only B'' = number of test images classified
correctly by exactly one of the two models; $p$ = exact two-sided McNemar
test (a test of overall accuracy\rr{ computed on images, which treats images of
one lesion as independent; it is retained as a descriptive summary});
Holm adjustment within the seven primary contrasts.}}
\label{tab:prim}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
Question & Contrast (A $-$ B) & Folds & $\Delta$BalAcc [95\% CI] & $\Delta$Acc [95\% CI] & Only A & Only B & $p$ & $p_{\mathrm{Holm}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{sidewaystable}
""")

# ---- tab_obj
OBJ = ["cnx-ce", "cnx-wce", "cnx-focal", "cnx-cbce", "cnx-edl", "cnx-cbedl"]
if "cnx-cbedl-lam01" in S3:
    OBJ.append("cnx-cbedl-lam01")
rows = []
for t in OBJ:
    s = S3[t]
    if t == "cnx-ce":
        d = "reference"
    else:
        c = SEC[f"{t}__cnx-ce"]
        d = f"{sg(c['d_bal'])} [{sgci(c['d_bal_ci'])}]"
    rows.append(f"{NAMES[t]} & {pc(s['fold_bal_mean'])}$\\pm${pc(s['fold_bal_sd'])} & {bci(s)} & {pc(s['acc'])} & "
                f"{pc(s['mel_recall'])} & {pc(s['per_class_recall'][DF])} & {f3(s['ece15'])} & {f3(s['nll'])} & {d} \\\\")
W("tab_obj.tex", r"""\begin{table}[!t]
\caption{\rev{Imbalance objectives on the plain ConvNeXt-T encoder
(three-fold ensembles, shared recipe). DfRec = dermatofibroma (rarest
class, 22 test images) recall. Last column: paired difference in balanced
accuracy to cross-entropy with 95\% lesion-cluster CI. \rr{All seven rows are
three-fold ensembles (folds 1--3, seed 42).}}}
\label{tab:obj}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
Objective & BalAcc folds (\%) & BalAcc ens. (\%) & Acc (\%) & MelRec (\%) & DfRec (\%) & ECE & NLL & $\Delta$BalAcc vs CE \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---- tab_abl
CALK = R["calibration"]
ABL = [("main", "full model (three-fold ensemble)", "1", "0.999"),
       ("m-gap", None, "1", "0.999"), ("m-attplain", None, "1", "0.999"),
       ("m-single", None, "1", "0.999"), ("m-fusemean", None, "1", "0.999"),
       ("m-lam0", "KL term removed", "0", "0.999"),
       ("m-lam01", "reduced KL ceiling", "0.1", "0.999"),
       ("m-beta9999", "stronger class weights", "1", "0.9999"),
       ("m-edl", "unweighted EDL", "1", "-- (none)"),
       ("m-effb3", None, "1", "0.999"), ("m-224", None, "1", "0.999")]
A_old = json.load(open(os.path.join(RES, "analysis.json")))
rows = []
for t, nm, lam, be in ABL:
    s = S3[t]
    nm = nm or NAMES[t]
    if t == "main":
        d, p = "reference", "--"
        au = CALK["main@3"]["aurc_u"]
    else:
        c = SEC[f"{t}__main"] if f"{t}__main" in SEC else None
        if c is None:
            c = [x for x, i in zip(R["contrasts_primary"], PRIM_ID) if i in ("kl01", "kl0") and x["a"] == t][0]
        d = f"{sg(c['d_bal'])} [{sgci(c['d_bal_ci'])}]"
        p = f"{sg(c['d_acc'])}; {pv(c['p_holm'])}"
        au = CALK[f"{t}@3"]["aurc_u"] if f"{t}@3" in CALK else A_old[t]["aurc_u"]
    rows.append(f"{nm} & {lam} & {be} & {pc(s['fold_bal_mean'])}$\\pm${pc(s['fold_bal_sd'])} & {pc(s['bal_acc'])} & "
                f"{pc(s['acc'])} & {pc(s['mel_recall'])} & {d} & {p} & {f3(s['ece15'])} & {f3(au)} & {f3(s['ph2_auc'])} \\\\")
W("tab_abl.tex", r"""\begin{sidewaystable}[!p]
\caption{\rev{MERIT-Net ablations, all on the same three folds (three-fold
ensembles); the first row is the full model on those folds.
$\Delta$BalAcc = variant $-$ full model with 95\% lesion-cluster CI;
$\Delta$Acc; $p_{\mathrm{Holm}}$ = Holm-adjusted exact McNemar test. ECE of
the raw Dirichlet mean; AURC$_u$ uses the vacuity $u$. \rr{All eleven rows are
three-fold ensembles (folds 1--3, seed 42); the McNemar $p$ values are
descriptive (image-level test) and are adjusted within the family to
which the contrast belongs (the two KL-ceiling rows within the seven
primary contrasts, all other rows within the secondary family).}}}
\label{tab:abl}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccccccc}
\toprule
Variant & $\lambda_{\max}$ & $\beta_{\mathrm{eff}}$ & BalAcc folds (\%) & BalAcc ens. (\%) & Acc (\%) & MelRec (\%) &
$\Delta$BalAcc vs full & $\Delta$Acc; $p_{\mathrm{Holm}}$ & ECE & AURC$_u$ & \PHtwo{} AUC \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{sidewaystable}
""")

# ---- tab_klw
def klw_row(lbl, t):
    if t not in S3:
        return None
    s = S3[t]
    return (f"{lbl} & {pc(s['fold_bal_mean'])}$\\pm${pc(s['fold_bal_sd'])} & {bci(s)} & {bci(s, 'acc')} & "
            f"{pc(s['mel_recall'])} & {pc(s['per_class_recall'][DF])} & {f3(s['ece15'])} \\\\")
blocks = [
    (r"\emph{MSAP encoder, seed 42: class weights $\times$ KL ceiling}",
     [(r"unweighted EDL, $\lambda_{\max}{=}1$", "m-edl"),
      (r"unweighted EDL, $\lambda_{\max}{=}0.1$", "m-edl-lam01"),
      (r"CB-EDL, $\lambda_{\max}{=}1$ (MERIT-Net)", "main"),
      (r"CB-EDL, $\lambda_{\max}{=}0.1$", "m-lam01"),
      (r"cross-entropy (MSAP\,+\,CE)", "merit-ce")]),
    (r"\emph{Plain ConvNeXt-T encoder, seed 42}",
     [(r"CB-EDL, $\lambda_{\max}{=}1$", "cnx-cbedl"),
      (r"CB-EDL, $\lambda_{\max}{=}0.1$", "cnx-cbedl-lam01"),
      (r"cross-entropy", "cnx-ce")]),
    (r"\emph{MSAP encoder, seed 43 (replication)}",
     [(r"CB-EDL, $\lambda_{\max}{=}1$", "main-s43"),
      (r"CB-EDL, $\lambda_{\max}{=}0.1$", "m-lam01-s43"),
      (r"cross-entropy (MSAP\,+\,CE)", "merit-ce-s43")])]
rows = []
for hdr, items in blocks:
    rr = [klw_row(l, t) for l, t in items]
    rr = [x for x in rr if x]
    if len(rr) == len(items):
        rows += ([r"\midrule"] if rows else []) + [f"\\multicolumn{{7}}{{l}}{{{hdr}}} \\\\"] + rr
W("tab_klw.tex", r"""\begin{table}[!t]
\caption{\rev{Class weights, KL ceiling and reproducibility (three-fold
ensembles on the shared folds, matched recipe; brackets = 95\%
lesion-cluster CI). The unweighted $\lambda_{\max}{=}0.1$ cell, the plain
ConvNeXt-T $\lambda_{\max}{=}0.1$ run and the seed-43 runs are the
additional experiments described in the Methods. \rr{All eleven rows are three-fold ensembles (folds 1--3); the
seed is given in the block headings, and the paired contrasts between these
rows are listed in Table~\ref{tab:edlmap}.}}}
\label{tab:klw}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Configuration & BalAcc folds (\%) & BalAcc ens. (\%) & Acc ens. (\%) & MelRec (\%) & DfRec (\%) & ECE \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---- tab_edlmap (second round): every comparison that involves CB-EDL,
#      with the folds and seeds of both sides
if R2 and "seed_replication" in R:
    PRIMD = dict(zip(PRIM_ID, R["contrasts_primary"]))
    POOLD = R["seed_replication"]["pooled"]
    def em_c(c):
        return f"{sg(c['d_bal'])} [{sgci(c['d_bal_ci'])}] & {sg(c['d_acc'])} [{sgci(c['d_acc_ci'])}]"
    def em_p(d):
        return (f"{sg(d['bal']['est'])} [{sgci(d['bal']['ci'])}] & "
                f"{sg(d['acc']['est'])} [{sgci(d['acc']['ci'])}]")
    def em_row(enc, c, seed, mark=""):
        assert c["nf"] in (3, 5)
        return f" & {enc} & {c['nf']} / {c['nf']} & {seed} / {seed} & {em_c(c)}{mark} \\\\"
    def em_pool(d):
        return r" & MSAP & 3 / 3 & mean of seeds 42 and 43 & " + em_p(d) + r" \\"
    for a_, b_ in (("main", "merit-ce"), ("m-lam01", "main"), ("m-lam01", "merit-ce")):
        for sfx in ("", "-s43"):                 # same folds on both sides
            assert len(json.load(open(os.path.join(RES, a_ + sfx, f"derm_{a_ + sfx}.json")))["arrays"]) >= 3
    EM = [
        (r"\emph{(i) CB-EDL with $\lambda_{\max}{=}1$ $-$ cross-entropy (same encoder)}", [
            em_row("MSAP", PRIMD["obj_msap"], 42),
            em_row("MSAP", SEC["main__merit-ce"], 42),
            em_row("MSAP", SEC["main-s43__merit-ce-s43"], 43),
            em_pool(POOLD["obj"]),
            em_row("plain", PRIMD["obj_plain"], 42),
            em_row("plain", SEC["cnx-cbedl__cnx-ce"], 42)]),
        (r"\emph{(ii) CB-EDL with $\lambda_{\max}{=}0.1$ $-$ CB-EDL with $\lambda_{\max}{=}1$ (same encoder)}", [
            em_row("MSAP", PRIMD["kl01"], 42),
            em_row("MSAP", SEC["m-lam01-s43__main-s43"], 43),
            em_pool(POOLD["kl01"]),
            em_row("plain", SEC["cnx-cbedl-lam01__cnx-cbedl"], 42)]),
        (r"\emph{(iii) CB-EDL with $\lambda_{\max}{=}0.1$ $-$ cross-entropy (same encoder)}", [
            em_row("MSAP", PRIMD["gap01"], 42),
            em_row("MSAP", SEC["m-lam01-s43__merit-ce-s43"], 43),
            em_pool(POOLD["gap01"]),
            em_row("plain", SEC["cnx-cbedl-lam01__cnx-ce"], 42)]),
    ]
    rows = []
    for hdr, rr_ in EM:
        rows += ([r"\midrule"] if rows else []) + [f"\\multicolumn{{6}}{{l}}{{{hdr}}} \\\\"] + rr_
    W("tab_edlmap.tex", r"""\begin{table}[!t]
\caption{\rr{Map of the comparisons between the class-balanced evidential
objective (CB-EDL) and cross-entropy, and between KL ceilings. $\Delta$ = A $-$ B in percentage points with 95\% lesion-cluster
bootstrap CI, on the same 2{,}014 test images. In every row the two
ensembles have the same number of fold models and the same seed; no row
compares a five-fold with a three-fold ensemble, or two different seeds.
The $\lambda_{\max}{=}0.1$ models and all seed-43 models were trained on
folds 1--3 only, so every contrast that involves them uses three-fold
ensembles (folds 1--3) on both sides. In every per-seed row, model B was trained with the same seed
as model A. ``Mean of
seeds 42 and 43'' is the mean of the two per-seed paired differences,
computed within each bootstrap replicate.}}
\label{tab:edlmap}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccc}
\toprule
 & Encoder & Folds (A / B) & Seed (A / B) & $\Delta$BalAcc [95\% CI] & $\Delta$Acc [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
    # per-seed and pooled accuracy gaps used in the text
    put("c.s43gap.dacc", sg(SEC["m-lam01-s43__merit-ce-s43"]["d_acc"]))
    put("c.s43gap.daccci", sgci(SEC["m-lam01-s43__merit-ce-s43"]["d_acc_ci"]))
    put("c.s43obj.dacc", sg(SEC["main-s43__merit-ce-s43"]["d_acc"]))
    put("c.s43obj.daccci", sgci(SEC["main-s43__merit-ce-s43"]["d_acc_ci"]))

# ---- tab_cal
rows = []
for key, nm in (("main@5", "MERIT-Net (5 folds)"), ("cnx-cbedl@5", "ConvNeXt-T + CB-EDL (5)"),
                ("cnx-edl@3", "ConvNeXt-T + EDL (3)"), ("m-lam01@3", r"MERIT $\lambda_{\max}{=}0.1$ (3)"),
                ("merit-ce@5", "MSAP encoder + CE (5)"), ("cnx-ce@5", "ConvNeXt-T + CE (5)")):
    r = CALK[key]
    pr = (f"{f3(r['prior']['ece15'])} / {f3(r['prior']['nll'])}" if "prior" in r else "--")
    au = (f"{f3(r['aurc_u'])} [{ci3(r['aurc_u_ci'])}]" if "aurc_u" in r else "--")
    rows.append(f"{nm} & {pc(r['raw']['acc'])} & {f3(r['raw']['ece15'])} [{ci3(r['raw']['ece15_ci'])}] / {f3(r['raw']['nll'])} & "
                f"{f3(r['temp']['ece15'])} / {f3(r['temp']['nll'])} & {pr} & {au} & "
                f"{f3(r['raw']['aurc_conf'])} [{ci3(r['raw']['aurc_conf_ci'])}] & {f3(r['temp']['aurc_conf'])} \\\\")
W("tab_cal.tex", r"""\begin{sidewaystable}[!p]
\caption{\rev{Calibration and selective prediction before and after post-hoc
recalibration (test ensembles; number of folds in parentheses).
ECE / NLL of the raw probabilities, after temperature scaling and after
the prior-weight correction (evidential models only), each fitted on
validation predictions. AURC$_u$ ranks by the vacuity $u$;
AURC$_{\mathrm{conf}}$ by $1-\max_k \hat p_k$ (raw, and after temperature
scaling). Lower is better; brackets = 95\% lesion-cluster CI. \rr{The four
factorial models are five-fold ensembles and the two other models
three-fold ensembles (seed 42); rows with different numbers of folds are
given for description and are not compared with each other. The paired
AURC differences quoted in the text use five-fold ensembles on both
sides.}}}
\label{tab:cal}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Model & Acc (\%) & Raw ECE [CI] / NLL & Temp.\ ECE / NLL & Prior-corr.\ ECE / NLL & AURC$_u$ [CI] & AURC$_{\mathrm{conf}}$ raw [CI] & AURC$_{\mathrm{conf}}$ temp. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{sidewaystable}
""")

# ---- tab_ref
rows = []
for lv in ("95", "90", "80", "70", "50"):
    for nm, lbl in (("merit_u", "MERIT-Net, $u$"), ("msapce_conf", r"MSAP\,+\,CE, confidence")):
        r = RF["levels"][lv][nm]
        rows.append(f"{lv}\\% (test-indexed) & {lbl} & {r['n_kept']} & {pc(r['acc_kept'])} & "
                    f"{r['mel_referred']} & {r['mel_kept_tp']} & {r['mel_kept_fn']} \\\\")
rows.append(r"\midrule")
for tgt in ("90", "80"):
    for nm, lbl in ((f"merit_u_{tgt}", "MERIT-Net, $u$"), (f"msapce_conf_{tgt}", r"MSAP\,+\,CE, confidence")):
        r = RF["val_locked"][nm]
        rows.append(f"val.-locked, target {tgt}\\% (realised {pc(r['coverage'])}\\%) & {lbl} & {r['n_kept']} & "
                    f"{pc(r['acc_kept'])} & {r['mel_referred']} & {r['mel_kept_tp']} & {r['mel_kept_fn']} \\\\")
W("tab_ref.tex", r"""\begin{table}[p]
\caption{\rev{Referral in counts (five-fold ensembles; """ + str(RF["levels"]["80"]["merit_u"]["mel_total"]) + r""" melanoma images
among the 2{,}014 test images). Upper block: cut-offs indexed on the test
scores (fixed test coverage). Lower block: threshold fixed on pooled
out-of-fold validation scores and applied unchanged to the test ensemble.
``Kept'' = automatically decided images; melanomas are either referred,
kept and correctly called melanoma, or kept and missed. \rr{Both models are
five-fold ensembles (seed 42) in every row.}}}
\label{tab:ref}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Coverage & Model, score & Kept ($n$) & Acc.\ on kept (\%) & Melanomas referred & Melanomas kept, correct & Melanomas kept, missed \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---- tab_boost
BR = [("boost", "P1", r"MSAP encoder (ConvNeXt-S) + CE, $320^2$", "7-class"),
      ("boost2", "P2", r"EfficientNetV2-S + CE, $320^2$", "7-class"),
      ("boost3", "P3", r"DeiT3-S + CE, mixup, $320^2$", "7-class"),
      ("boost4", "P4", r"EfficientNetV2-S + CE, mixup, $384^2$", "7-class"),
      ("boost5", "P5", r"MSAP encoder (ConvNeXt-S) + CE, mixup, $384^2$", "7-class"),
      ("screen1", "B1", r"EfficientNetV2-S, binary target, mixup, $384^2$", "malignant vs benign"),
      ("screen2", "B2", r"MSAP encoder (ConvNeXt-S), binary target, mixup, $384^2$", "malignant vs benign")]
rows = []
for t, pid, desc, task in BR:
    b = R["boost"][t]
    rows.append(f"{pid} & {desc} & {task} & {pc(b['fold_bal_mean'])}$\\pm${pc(b['fold_bal_sd'])} & "
                f"{pc(b['bal_acc'])} [{cir(b['bal_acc_ci'])}] & {pc(b['acc'])} [{cir(b['acc_ci'])}] & "
                f"{f3(b['auc'])} & {f3(b['ph2_auc'])} [{ci3(b['ph2_auc_ci'])}] \\\\")
W("tab_boost.tex", r"""\begin{sidewaystable}[!p]
\caption{\rev{Performance-oriented configurations (exploratory stage;
five-fold ensembles on the same frozen lesion-grouped folds, 16 epochs,
four-view TTA). None uses the evidential head; P1 and P5 use the MSAP
encoder. For the binary rows, balanced accuracy and accuracy refer to the
malignant-versus-benign task and AUC is the malignant AUC; for 7-class
rows AUC is macro one-vs-rest. Brackets = 95\% CI (lesion-cluster
bootstrap; \PHtwo: image bootstrap of the melanoma-vs-nevus AUC). \rr{All seven
rows are five-fold ensembles (seed 42); they are not compared by paired
contrasts with the three-fold ensembles of the matched campaign.}}}
\label{tab:boost}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
ID & Configuration & Task & BalAcc folds (\%) & BalAcc ens. (\%) & Acc ens. (\%) & AUC & \PHtwo{} AUC \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{sidewaystable}
""")

# ---- tab_melnv
ML = [("fus", "Weighted fusion of 7 systems"), ("p4", "P4 (EfficientNetV2-S, $384^2$)"),
      ("p5", "P5 (MSAP encoder, ConvNeXt-S, $384^2$)"),
      ("msapce", "MSAP encoder + CE (matched budget)"),
      ("cnxce", "ConvNeXt-T + CE (matched budget)"),
      ("merit", "MERIT-Net (matched budget)")]
rows = []
for sid, nm in ML:
    s = MSYS[sid]; yp = youden(s)
    rows.append(f"{nm} & {yp['thr']:.3f} & {yp['tp']} / {yp['fn']} & {yp['tn']} / {yp['fp']} & "
                f"{pc(yp['sens'])} [{cir(yp['sens_ci'])}] & {pc(yp['spec'])} [{cir(yp['spec_ci'])}] & "
                f"{pc(yp['acc'])} [{cir(yp['acc_ci'])}] & {f3(s['auc'])} [{ci3(s['auc_ci'])}] \\\\")
W("tab_melnv.tex", r"""\begin{sidewaystable}[!p]
\caption{\rev{Melanoma-versus-nevus task on the restricted test subset
(""" + f"{MN['n']:,}".replace(",", "{,}") + r""" images: """ + str(MN["n_mel"]) + r""" melanomas, """ + f"{MN['n_nv']:,}".replace(",", "{,}") + r""" nevi; exploratory).
For each system the threshold is the Youden point of its pooled
out-of-fold validation score, applied unchanged to the test score
(five-fold ensemble). TP / FN = melanomas detected / missed; TN / FP = nevi
correctly / wrongly classified. Brackets = 95\% lesion-cluster bootstrap
CI. \rr{All six systems are five-fold ensembles (seed 42). The fusion and P4
rows are the validation-Youden points of two of the four candidate systems
that were examined during the exploratory stage; all 28 candidate operating
points (four systems $\times$ seven validation-defined thresholds) are listed
in Additional file~1 (Table~S7). The other four rows --- P5, the two
matched-budget cross-entropy models and MERIT-Net --- were not candidates:
they were computed afterwards, at this single rule, as single-model
reference points.}}}
\label{tab:melnv}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
System & Threshold & TP / FN & TN / FP & Sensitivity (\%) & Specificity (\%) & Accuracy (\%) & AUC \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{sidewaystable}
""")

# ------------------------------------------------------------ figures
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200})
C1, C2, C3, C4 = "#4878a8", "#c44e52", "#55a868", "#8172b2"

# ---- fig_forest
items = [(q, c) for (ab, q), c in zip(PL, R["contrasts_primary"])]
extra = [("main__cnx-cbce", "MERIT-Net vs ConvNeXt-T + CB-CE"),
         ("cnx-cbce__cnx-ce", "CB-CE vs CE (ConvNeXt-T)"),
         ("m-gap__main", "mean pooling vs gated attention (MERIT)"),
         ("m-single__main", "single scale vs three scales (MERIT)"),
         ("cnx-ce__r50-ce", "ConvNeXt-T vs ResNet-50 (CE)")]
for cid, lbl in (("cnx-cbedl-lam01__cnx-cbedl", "KL ceiling 0.1 vs 1 (ConvNeXt-T CB-EDL)"),
                 ("m-lam01-s43__main-s43", "KL ceiling 0.1 vs 1 (MERIT, seed 43)")):
    if cid in SEC:
        extra.append((cid, lbl))
items += [(lbl, SEC[cid]) for cid, lbl in extra]
fig, ax = plt.subplots(figsize=(6.6, 0.33 * len(items) + 0.9))
for i, (lbl, c) in enumerate(items):
    yv = len(items) - 1 - i
    col = C1 if i < 7 else "#666666"
    lo, hi = 100 * c["d_bal_ci"][0], 100 * c["d_bal_ci"][1]
    ax.plot([lo, hi], [yv, yv], color=col, lw=1.6)
    ax.plot(100 * c["d_bal"], yv, "o", color=col, ms=4)
    ax.text(1.02, yv, f"{c['nf']} folds", transform=ax.get_yaxis_transform(), va="center", fontsize=6.5)
ax.axvline(0, color="k", lw=0.7, ls=":")
ax.axhline(len(items) - 7.5, color="gray", lw=0.5)
ax.set_yticks(range(len(items))); ax.set_yticklabels([l for l, _ in items][::-1], fontsize=7)
ax.set_xlabel("difference in balanced accuracy, A − B (percentage points)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_forest.pdf")); plt.close(fig)

# ---- fig_ctl
if CT:
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    groups = [("exposed", "exposed test images"), ("unexposed", "unexposed test images")]
    arms = [("leaky", "leaky arm", C2)] + ([("clean", "clean arm", C1)] if "clean" in CT else [])
    wd = 0.36
    for ai, (arm, al, col) in enumerate(arms):
        xs = np.arange(len(groups)) + (ai - (len(arms) - 1) / 2) * wd
        vals = [100 * CT[arm][g_]["bal_acc"] for g_, _ in groups]
        lo = [100 * (CT[arm][g_]["bal_acc"] - CT[arm][g_]["bal_acc_ci"][0]) for g_, _ in groups]
        hi = [100 * (CT[arm][g_]["bal_acc_ci"][1] - CT[arm][g_]["bal_acc"]) for g_, _ in groups]
        ax.bar(xs, vals, width=wd, color=col, label=al, yerr=[lo, hi], capsize=2, error_kw=dict(lw=0.8))
        for x_, v in zip(xs, vals):
            ax.text(x_, 41, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color="white")
    gref = CT["grouped_ref"]
    ax.axhline(100 * gref["bal_acc"], color="k", ls="--", lw=0.9,
               label=f"lesion-grouped protocol ({100 * gref['bal_acc']:.1f})")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{l}\n(n = {CT['leaky'][g_]['n']})" for g_, l in groups])
    ax.set_ylabel("balanced accuracy (%)"); ax.set_ylim(40, 100)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ctl.pdf")); plt.close(fig)

# ---- fig_reliability
RL = R["reliability"]
fig, ax = plt.subplots(figsize=(3.4, 3.0))
for key, lbl, col, mk in (("main_raw", f"MERIT-Net raw (ECE {CALK['main@5']['raw']['ece15']:.3f})", C1, "o"),
                          ("main_temp", f"MERIT-Net temp.-scaled ({CALK['main@5']['temp']['ece15']:.3f})", C4, "^"),
                          ("main_prior", f"MERIT-Net prior-corrected ({CALK['main@5']['prior']['ece15']:.3f})", C3, "D"),
                          ("meritce_raw", f"MSAP + CE raw ({CALK['merit-ce@5']['raw']['ece15']:.3f})", C2, "s")):
    ax.plot(RL[key]["conf"], RL[key]["acc"], marker=mk, ms=3, lw=1.0, color=col, label=lbl)
ax.plot([0, 1], [0, 1], ls=":", color="gray", lw=0.8)
ax.set_xlabel("confidence"); ax.set_ylabel("observed accuracy")
ax.legend(frameon=False, fontsize=5.8, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_reliability.pdf")); plt.close(fig)

# ---- fig_melnv (same data as before, descriptive labels)
MEL, NV = 4, 5
def load(t):
    return json.load(open(os.path.join(RES, t, f"derm_{t}.json")))
Dm = {t: load(t) for t in set(fus["tags"] + ["boost4", "main"])}
y7 = np.array(Dm["boost4"]["test_y"]); mask = np.isin(y7, (MEL, NV))
ym = (y7[mask] == MEL).astype(int)
def tscore(t):
    P = np.mean([np.array(a["test_p"]) for a in Dm[t]["arrays"]], 0)
    P = P / P.sum(1, keepdims=True)
    return (P[:, MEL] / (P[:, MEL] + P[:, NV] + 1e-12))[mask]
s_f = sum(w * tscore(t) for w, t in zip(fus["weights"], fus["tags"]))
assert abs(roc_auc_score(ym, s_f) - fus["auc"]) < 1e-9
fig, ax = plt.subplots(figsize=(3.5, 3.1))
for lbl, s_, col in ((f"weighted fusion, 7 systems (AUC {roc_auc_score(ym, s_f):.3f})", s_f, C1),
                     (f"P4 EfficientNetV2-S 384² (AUC {roc_auc_score(ym, tscore('boost4')):.3f})", tscore("boost4"), C3),
                     (f"MSAP + CE, matched (AUC {roc_auc_score(ym, tscore('merit-ce')):.3f})", tscore("merit-ce"), C2),
                     (f"MERIT-Net, matched (AUC {roc_auc_score(ym, tscore('main')):.3f})", tscore("main"), C4)):
    fpr, tpr, _ = roc_curve(ym, s_)
    ax.plot(fpr, tpr, lw=1.1, color=col, label=lbl)
yp = youden(fus)
ax.plot(1 - yp["spec"], yp["sens"], "o", ms=5, color=C1, mec="black", mew=0.5, zorder=5,
        label=f"locked threshold (sens {100 * yp['sens']:.1f}, spec {100 * yp['spec']:.1f})")
ax.axhline(0.9, color="gray", ls=":", lw=0.6); ax.axvline(0.1, color="gray", ls=":", lw=0.6)
ax.plot([0, 1], [0, 1], ls=":", color="gray", lw=0.6)
ax.set_xlabel("1 − specificity"); ax.set_ylabel("sensitivity")
ax.legend(frameon=False, fontsize=5.6, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_melnv.pdf")); plt.close(fig)

# ---- fig_riskcov (five-fold ensembles; same scores and AURC as tab_cal)
def rc_curve(t, evidential):
    d = load(t); arr = d["arrays"][:5]; assert len(arr) == 5
    P = np.mean([np.array(a["test_p"]) for a in arr], 0); P = P / P.sum(1, keepdims=True)
    yy = np.array(d["test_y"]); pred = P.argmax(1)
    u = np.mean([np.array(a["test_u"]) for a in arr], 0) if evidential else 1 - P.max(1)
    order = np.argsort(u, kind="stable")
    err = (pred[order] != yy[order]).astype(float)
    n = len(err); cum = np.cumsum(err) / np.arange(1, n + 1); cov = np.arange(1, n + 1) / n
    return cov, cum, float(np.trapezoid(cum, cov))
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for t, evid, lbl, col, ls in (("main", True, "MERIT-Net (MSAP + CB-EDL), $u$", C1, "-"),
                              ("merit-ce", False, "MSAP encoder + CE, confidence", C2, "--"),
                              ("cnx-ce", False, "ConvNeXt-T + CE, confidence", C3, "-."),
                              ("cnx-cbedl", True, "ConvNeXt-T + CB-EDL, $u$", C4, ":")):
    cov, risk, a_ = rc_curve(t, evid)
    ref_ = CALK[f"{t}@5"]["aurc_u"] if evid else CALK[f"{t}@5"]["raw"]["aurc_conf"]
    assert abs(a_ - ref_) < 1e-9, (t, a_, ref_)
    ax.plot(cov, 100 * risk, color=col, ls=ls, lw=1.2, label=f"{lbl} (AURC {a_:.3f})")
ax.set_xlabel("coverage"); ax.set_ylabel("selective risk (%)")
ax.set_xlim(0.1, 1.0)
ax.legend(frameon=False, fontsize=5.6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_riskcov.pdf")); plt.close(fig)

# ------------------------------------------------------------ supplement
def tabular(cols, head, rows, cap, lab_, size=r"\scriptsize"):
    return (r"\begin{table}[!ht]" + "\n" + r"\caption{" + cap + "}\n\\label{" + lab_ + "}\n\\centering\n" + size + "\n"
            r"\resizebox{\textwidth}{!}{%" + "\n\\begin{tabular}{" + cols + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
SUP = []
# S1 reference standard by dx in test and train/val
dxo = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
rows = []
for part, sub in (("Test", te), ("Train/validation", trv)):
    ct = pd.crosstab(sub.dx, sub.dx_type).reindex(dxo).fillna(0).astype(int)
    for c in dxo:
        rows.append(f"{part} & {c} & {len(sub[sub.dx == c])} & {sub[sub.dx == c].lesion_id.nunique()} & "
                    + " & ".join(str(ct.loc[c, k]) if k in ct.columns else "0" for k in ("histo", "follow_up", "consensus", "confocal")) + r" \\")
    rows.append(r"\midrule")
SUP.append(tabular("llcccccc", "Partition & Diagnosis & Images & Lesions & Histopathology & Follow-up & Consensus & Confocal",
                   rows[:-1], "Images, lesions and reference standard (number of images per ground-truth type, from the HAM10000 metadata) by diagnosis and partition.", "tab:s1"))
# S2 duplicates
rows = [f"{r.img_a} & {r.les_a} & {r.dx_a} & {r.part_a} & {r.img_b} & {r.les_b} & {r.dx_b} & {r.part_b} & "
        f"{ {'TEST-TRAIN': 'test / train-val', 'cv-cv': 'two CV folds', 'same cv': 'same fold'}[r.span] }".replace("_", r"\_") + r" \\"
        for r in pairs.itertuples()]
SUP.append(tabular("lllllllll", "Image A & Lesion A & Dx & Partition & Image B & Lesion B & Dx & Partition & Span", rows,
                   "The 18 same-lesion image pairs with different lesion identifiers published by Abhishek et al. (2025), located in the partitions of this study.", "tab:s2"))
DS = R["dup_sensitivity"]
rows = []
for key in [f"{t}@3" for t in ORDER] + [f"{t}@5" for t in ORDER[:4]] + ["cnx-cbce@3", "cnx-wce@3", "m-lam01@3", "m-lam0@3"]:
    r = DS["rows"][key]; t, nf = key.split("@")
    rows.append(f"{NAMES.get(t, t) if t not in ('m-lam01', 'm-lam0') else 'MERIT ' + NAMES[t]} & {nf} & {pc(r['bal_full'], 2)} & {pc(r['bal_excl'], 2)} & {pc(r['acc_full'], 2)} & {pc(r['acc_excl'], 2)}" + r" \\")
SUP.append(tabular("lccccc", r"Model & Folds & BalAcc, all 2{,}014 (\%) & BalAcc, 2{,}009 (\%) & Acc, all (\%) & Acc, 2{,}009 (\%)", rows,
                   f"Sensitivity analysis: results with and without the {DS['n_excluded']} test images that form a published same-lesion pair with a training/validation image (the 17 ensembles that enter the primary contrasts and the main comparisons). The Folds column gives the number of fold models averaged in each ensemble (seed 42).", "tab:s2b"))
rows = [f"{PL[i][1]} & {sg(c['d_bal'])} & {c['a_only']} & {c['b_only']} & {pv(c['p'])}" + r" \\" for i, c in enumerate(DS["contrasts"])]
SUP.append(tabular("lcccc", r"Primary contrast & $\Delta$BalAcc & Only A & Only B & McNemar $p$", rows,
                   f"Primary contrasts recomputed after excluding the {DS['n_excluded']} affected test images (compare with Table 4 of the article). As there, the first four contrasts compare five-fold ensembles and the last three compare three-fold ensembles (folds 1--3), with the same folds and seed (42) on both sides; McNemar $p$-values are descriptive.", "tab:s2c"))
# S3 secondary contrasts
def nm(t):
    base = t.replace("-s43", "")
    n_ = NAMES.get(base, base)
    if base.startswith("m-") and base != "m-edl-lam01":
        n_ = "MERIT, " + n_
    return n_ + (" (seed 43)" if t.endswith("-s43") else "")
seen, rows = set(), []
for c in R["contrasts_secondary"]:
    k = frozenset((c["a"], c["b"]))
    if k in seen:
        continue
    seen.add(k)
    rows.append(f"{nm(c['a'])} & {nm(c['b'])} & {c['nf']} & {sg(c['d_bal'])} [{sgci(c['d_bal_ci'])}] & {sg(c['d_acc'])} [{sgci(c['d_acc_ci'])}] & "
                f"{c['a_only']} & {c['b_only']} & {pv(c['p'])} & {pv(c['p_holm'])}" + r" \\")
SUP.append(tabular("llccccccc", r"A & B & Folds & $\Delta$BalAcc (A $-$ B) [95\% CI] & $\Delta$Acc [95\% CI] & Only A & Only B & $p$ & $p_{\mathrm{Holm}}$", rows,
                   f"The {len(rows)} secondary paired contrasts (fold-matched three-fold ensembles; lesion-cluster bootstrap CIs; exact McNemar test; Holm adjustment over the {len(rows)} contrasts of this family). Descriptive. Both sides of every contrast are three-fold ensembles (folds 1--3) trained with the same seed (42, or 43 where stated). The McNemar test is computed on images and treats images of one lesion as independent; the interpretation rests on the estimates and their intervals.", "tab:s3", r"\tiny"))
assert not HD or len(rows) == HD["n_distinct"]
# S4 per-class recall
rows = []
for t in ORDER + ["cnx-wce", "cnx-focal", "cnx-cbce", "cnx-edl", "m-gap", "m-attplain", "m-single", "m-fusemean", "m-lam0", "m-lam01", "m-beta9999", "m-edl", "m-effb3", "m-224"] + [x for x in ("m-edl-lam01", "cnx-cbedl-lam01", "main-s43", "m-lam01-s43", "merit-ce-s43") if x in S3]:
    rows.append(f"{nm(t)} & " + " & ".join(pc(x) for x in S3[t]["per_class_recall"]) + f" & {pc(S3[t]['bal_acc'])}" + r" \\")
SUP.append(tabular("lcccccccc", "Configuration & " + " & ".join(CLASSES) + " & BalAcc", rows,
                   r"Per-class recall (\%) of the three-fold ensembles on the frozen test set (test images per class: akiec 68, bcc 100, bkl 205, df 22, mel 222, nv 1{,}363, vasc 34). All ensembles average the fold models of folds 1--3 trained with seed 42, except the three rows marked seed 43.", "tab:s4"))
# S5 all melnv systems x points
rows = []
SN = {"p4": "P4", "p24": "P2 + P4 (equal weights)", "p42m": "P4 + P2 + MSAP+CE (equal weights)", "fus": "Weighted fusion (7 systems)"}
for sid in ("p4", "p24", "p42m", "fus"):
    s = MSYS[sid]
    for p in s["points"]:
        pn = p["point"].replace("valSpec", "val. specificity $\\ge$ ").replace("valYouden", "val. Youden")
        rows.append(f"{SN[sid]} & {pn} & {p['thr']:.4f} & {p['tp']} / {p['fn']} & {p['tn']} / {p['fp']} & {pc(p['sens'])} & {pc(p['spec'])} & {pc(p['acc'])} & {f3(s['auc'])}" + r" \\")
    rows.append(r"\midrule")
SUP.append(tabular("llccccccc", r"System & Validation-defined operating point & Threshold & TP / FN & TN / FP & Sens (\%) & Spec (\%) & Acc (\%) & AUC", rows[:-1],
                   "All melanoma-versus-nevus systems and operating points that were evaluated on the test subset during the exploratory stage (4 systems $\\times$ 7 validation-defined thresholds; five-fold ensembles, seed 42). These 28 points are the candidates among which the reported operating point was chosen; the article reports the validation-Youden point. The fusion and P4 rows of Table 12 of the article are the ``val. Youden'' rows of this table. The other rows of Table 12 (P5, the two matched-budget cross-entropy models and MERIT-Net) were not candidates: they were evaluated afterwards, at the validation-Youden rule only, as single-model reference points.", "tab:s5"))
# S6 PH2
rows = []
for t in ORDER + ["cnx-wce", "cnx-focal", "cnx-cbce", "cnx-edl", "m-gap", "m-attplain", "m-single", "m-fusemean", "m-lam0", "m-lam01", "m-beta9999", "m-edl", "m-effb3", "m-224"]:
    rows.append(f"{nm(t)} & 3 & {f3(S3[t]['ph2_auc'])} & {ci3(S3[t]['ph2_auc_ci'])}" + r" \\")
rows.append(r"\midrule")
for t in ORDER[:4]:
    rows.append(f"{nm(t)} & 5 & {f3(S5[t]['ph2_auc'])} & {ci3(S5[t]['ph2_auc_ci'])}" + r" \\")
rows.append(r"\midrule")
for t, pid, desc, task in BR:
    b = R["boost"][t]
    rows.append(f"{pid}: {desc} & 5 & {f3(b['ph2_auc'])} & {ci3(b['ph2_auc_ci'])}" + r" \\")
rows.append(r"\midrule")
for sid, n_ in (("fus", "Weighted fusion of 7 systems (mel-vs-nv score)"),):
    rows.append(f"{n_} & 5 & {f3(MSYS[sid]['ph2_auc'])} & --" + r" \\")
SUP.append(tabular("lccc", r"Model & Folds & \PHtwo{} AUC & 95\% CI", rows,
                   r"Zero-shot \PHtwo{} melanoma-versus-nevus AUC of the fold ensembles (200 images, 40 melanomas; bootstrap over images; all models trained with seed 42). The Folds column gives the number of fold models averaged in each ensemble; the values are descriptive and ensembles with different numbers of folds are not compared.", "tab:s6"))
# ---- second-round supplementary tables (S9-S13)
if R2:
    # S9 factorial contrasts on five and on three folds
    QN = {"att_ce": "MSAP encoder, under CE", "att_edl": "MSAP encoder, under CB-EDL",
          "obj_msap": "CB-EDL objective, MSAP encoder", "obj_plain": "CB-EDL objective, plain encoder"}
    rows = []
    for cid, r in R2["factorial_3v5"].items():
        rows.append(f"{QN[cid]} & {sg(r['f5']['d_bal'])} [{sgci(r['f5']['d_bal_ci'])}] & {sg(r['f5']['d_acc'])} [{sgci(r['f5']['d_acc_ci'])}] & "
                    f"{sg(r['f3']['d_bal'])} [{sgci(r['f3']['d_bal_ci'])}] & {sg(r['f3']['d_acc'])} [{sgci(r['f3']['d_acc_ci'])}]" + r" \\")
    SUP.append(tabular("lcccc", r"Factorial contrast & $\Delta$BalAcc, 5 vs 5 folds & $\Delta$Acc, 5 vs 5 folds & $\Delta$BalAcc, 3 vs 3 folds & $\Delta$Acc, 3 vs 3 folds", rows,
                       r"The four factorial contrasts computed twice, on five-fold ensembles (primary analysis, Table 4 of the article) and on three-fold ensembles (folds 1--3) of the same four models (seed 42). Both sides of a contrast always have the same number of folds. Differences in percentage points with 95\% lesion-cluster bootstrap CIs.", "tab:s9"))
    # S10 recalibration parameters with / without the affected out-of-fold records
    CN = {"main@5": "MERIT-Net (5 folds)", "cnx-cbedl@5": "ConvNeXt-T + CB-EDL (5)", "cnx-edl@3": "ConvNeXt-T + EDL (3)",
          "m-lam01@3": r"MERIT $\lambda_{\max}{=}0.1$ (3)", "merit-ce@5": "MSAP encoder + CE (5)", "cnx-ce@5": "ConvNeXt-T + CE (5)"}
    def gm(v):
        return f"{float(np.exp(np.mean(np.log(v)))):.2g}" if max(v) < 1e-3 else f"{np.mean(v):.4f}"
    rows = []
    for key, r in X["calibration"].items():
        pri = (f"{gm(r['c_full'])} / {gm(r['c_excl'])} & {f4(r['prior_full']['ece'])} / {f4(r['prior_excl']['ece'])}"
               if "c_full" in r else "-- & --")
        rows.append(f"{CN[key]} & {sum(r['n_removed_per_fold'])} & {np.mean(r['T_full']):.4f} / {np.mean(r['T_excl']):.4f} & {f4(r['max_abs_dT'])} & "
                    f"{f4(r['temp_full']['ece'])} / {f4(r['temp_excl']['ece'])} & {f4(r['temp_full']['nll'])} / {f4(r['temp_excl']['nll'])} & {pri}" + r" \\")
    SUP.append(tabular("lccccccc", r"Model (folds) & Records removed & Mean $T$ (all / excl.) & Max $|\Delta T|$ per fold & Test ECE, temp.\ (all / excl.) & Test NLL, temp.\ (all / excl.) & Mean prior weight $c$ (all / excl.) & Test ECE, prior-corr.\ (all / excl.)", rows,
                       f"Sensitivity of the recalibration parameters to cross-fold overlap. Temperature $T$ and prior weight $c$ were refitted for every fold model after removing, from its out-of-fold validation predictions, the records of the {X['n_records']} images that belong to the {X['n_pairs']} published same-lesion pairs spanning two cross-validation folds (the partner image was in the training folds of the model that scored them); ``all'' = all validation records, as in the article. The refitted parameters were applied to the unchanged test predictions. The number of fold models of each ensemble is given in parentheses after its name (seed 42); the largest changes quoted in the article are differences between the values as displayed here.", "tab:s10"))
    # S11 referral thresholds
    RN = {"merit_u_90": ("MERIT-Net, $u$", "90"), "msapce_conf_90": (r"MSAP\,+\,CE, confidence", "90"),
          "merit_u_80": ("MERIT-Net, $u$", "80"), "msapce_conf_80": (r"MSAP\,+\,CE, confidence", "80")}
    rows = []
    for key, r in X["referral"].items():
        a, b = r["full"], r["excl"]
        rows.append(f"{RN[key][0]} & {RN[key][1]}\\% & {a['tau']:.5f} / {b['tau']:.5f} & {a['n_kept']} / {b['n_kept']} & "
                    f"{a['mel_referred']} / {b['mel_referred']} & {a['mel_kept_tp']} / {b['mel_kept_tp']} & {a['mel_kept_fn']} / {b['mel_kept_fn']}" + r" \\")
    SUP.append(tabular("lcccccc", r"Model, score & Target coverage & Threshold $\tau$ (all / excl.) & Test images kept & Melanomas referred & Melanomas kept, correct & Melanomas kept, missed", rows,
                       f"Sensitivity of the validation-locked referral thresholds to cross-fold overlap: thresholds refitted on the pooled out-of-fold validation scores without the {X['n_records']} affected records, and the resulting test counts (five-fold ensembles, seed 42; all / excl.).", "tab:s11"))
    # S12 melanoma-vs-nevus thresholds and fusion weights
    MNN = {"fus": "Weighted fusion of 7 systems", "p4": "P4", "p5": "P5", "msapce": "MSAP encoder + CE (matched budget)",
           "cnxce": "ConvNeXt-T + CE (matched budget)", "merit": "MERIT-Net (matched budget)"}
    rows = []
    for key, r in XM["systems"].items():
        a, b = r["full"], r["excl"]
        rows.append(f"{MNN[key]} & {a['thr']:.4f} / {b['thr']:.4f} & {a['tp']} / {a['fn']} / {a['tn']} / {a['fp']} & "
                    f"{b['tp']} / {b['fn']} / {b['tn']} / {b['fp']} & {f4(r['auc_full'])} / {f4(r['auc_excl'])}" + r" \\")
    wf = ", ".join(f"{w:.3f}" for w in XM["weights_full"]); wx = ", ".join(f"{w:.3f}" for w in XM["weights_excl"])
    SUP.append(tabular("lcccc", r"System & Youden threshold (all / excl.) & TP / FN / TN / FP (all) & TP / FN / TN / FP (excl.) & Test AUC (all / excl.)", rows,
                       f"Sensitivity of the melanoma-versus-nevus operating points to cross-fold overlap (five-fold ensembles, seed 42, as in Table 12 of the article). Of the {X['n_records']} affected out-of-fold records, {X['n_melnv']} are nevi and enter the pooled melanoma/nevus validation set ({XM['n_val_full']:,} records; {XM['n_val_excl']:,} after exclusion)".replace(",", "{,}", 2)
                       + f"; the others are benign keratoses. Fusion weights (P1--P5, MSAP\\,+\\,CE, ConvNeXt-T\\,+\\,CE) selected among the same 3{{,}}000 random draws: all records {wf}; after exclusion {wx} (the same draw is selected).", "tab:s12"))
    # S13 CB-CE against the evidential variants
    EN = {"cnx-cbedl": r"ConvNeXt-T + CB-EDL, $\lambda_{\max}{=}1$", "cnx-cbedl-lam01": r"ConvNeXt-T + CB-EDL, $\lambda_{\max}{=}0.1$",
          "cnx-edl": r"ConvNeXt-T + EDL (unweighted), $\lambda_{\max}{=}1$", "main": r"MERIT-Net (MSAP + CB-EDL, $\lambda_{\max}{=}1$)",
          "m-lam01": r"MSAP + CB-EDL, $\lambda_{\max}{=}0.1$", "m-lam0": r"MSAP + CB-EDL, $\lambda_{\max}{=}0$",
          "m-edl-lam01": r"MSAP + EDL (unweighted), $\lambda_{\max}{=}0.1$",
          "m-edl": r"MSAP + EDL (unweighted), $\lambda_{\max}{=}1$",
          "m-beta9999": r"MERIT-Net, $\beta_{\mathrm{eff}}{=}0.9999$",
          "m-gap": "MERIT-Net, mean pooling", "m-attplain": "MERIT-Net, ungated attention",
          "m-single": "MERIT-Net, single scale", "m-fusemean": "MERIT-Net, mean scale fusion",
          "m-effb3": "MERIT-Net, EfficientNet-B3 backbone", "m-224": r"MERIT-Net, $224^2$ input"}
    rows = [f"{EN[b]} & 3 / 3 & {sg(c['d_bal'])} [{sgci(c['d_bal_ci'])}] & {sg(c['d_acc'])} [{sgci(c['d_acc_ci'])}]" + r" \\" for b, c in CB.items()]
    SUP.append(tabular("lccc", r"Evidential model (B) & Folds (A / B) & $\Delta$BalAcc (A $-$ B) [95\% CI] & $\Delta$Acc (A $-$ B) [95\% CI]", rows,
                       r"Paired contrasts of plain ConvNeXt-T with class-balanced cross-entropy (A) against all fifteen seed-42 configurations that have an evidential head (B): three-fold ensembles (folds 1--3, seed 42) on both sides, same test images, lesion-cluster bootstrap CIs. Descriptive (no test, no multiplicity adjustment).", "tab:s13"))

with open(os.path.join(PAPER, "supp_tables.tex"), "w", encoding="utf-8") as f:
    f.write("% GENERATED by rev_make_assets.py\n" + "\n\\clearpage\n".join(SUP))

# ------------------------------------------------------------ write numbers
_old = os.path.join(REV, "numbers_rev_round1.tex")
if R2 and os.path.exists(_old):
    old = dict(re.findall(r"\\defnum\{([^}]+)\}\{(.*)\}", open(_old, encoding="utf-8").read()))
    old.pop("resp.abs_words", None)          # the abstract was rewritten
    changed = [k for k, v in old.items() if str(NUM.get(k)) != v]
    allowed = {f"c.{cid}.pholm" for cid in SEC} | {"misc.n_secondary"}
    assert not (set(changed) - allowed), ("numbers of the first revision changed", sorted(set(changed) - allowed)[:10])
    put("resp2.n_old", f"{len(old) - len(changed):,}".replace(",", "{,}"))
    put("resp2.n_holm_changed", len([k for k in changed if k.endswith(".pholm")]))
    print("first-revision numbers:", len(old), "| changed (Holm values of the secondary family, count of its contrasts):", len(changed))
with open(os.path.join(PAPER, "numbers_rev.tex"), "w", encoding="utf-8") as f:
    f.write("% GENERATED by rev_make_assets.py\n")
    for k, v in NUM.items():
        f.write(f"\\defnum{{{k}}}{{{v}}}\n")
if not os.path.exists(os.path.join(PAPER, "main.tex")):
    print("numbers:", len(NUM), "| tables and figures written to", os.path.abspath(PAPER))
    sys.exit(0)
used = set()
for fn in ("main.tex", "results.tex"):
    used |= set(re.findall(r"\\N\{([^}]+)\}", open(os.path.join(PAPER, fn), encoding="utf-8").read()))
mt = open(os.path.join(PAPER, "main.tex"), encoding="utf-8").read()
ab = mt[mt.index(r"\section*{Abstract}"):mt.index(r"\paragraph{Keywords:}")]
ab = re.sub(r"\\N\{([^}]+)\}", lambda m: str(NUM[m.group(1)]), ab)   # real values
ab = ab.replace("{,}", ",").replace("\\%", "%")
ab = re.sub(r"\\(begin|end)\{(revised|rrev)\}|\\section\*\{Abstract\}", " ", ab)
ab = re.sub(r"\\[a-zA-Z]+\*?|[{}$\\]", " ", ab).replace("---", " ")
nw = len([w for w in ab.split() if re.search(r"[A-Za-z0-9]", w)])
NUM["resp.abs_words"] = str(nw)
with open(os.path.join(PAPER, "numbers_rev.tex"), "a", encoding="utf-8") as f:
    f.write(f"\\defnum{{resp.abs_words}}{{{nw}}}\n")
print("abstract words:", nw)
for fn in ("response.tex", "response2.tex", "narrative_rev.tex"):
    if os.path.exists(os.path.join(PAPER, fn)):
        used |= set(re.findall(r"\\N\{([^}]+)\}", open(os.path.join(PAPER, fn), encoding="utf-8").read()))
nar = os.path.join(PAPER, "narrative_rev.tex")
defined = set(NUM)
if os.path.exists(nar):
    defined |= set(re.findall(r"\\defnum\{([^}]+)\}", open(nar, encoding="utf-8").read()))
missing = sorted(used - defined)
print("numbers:", len(NUM), "| used in text:", len(used), "| MISSING:", missing)
