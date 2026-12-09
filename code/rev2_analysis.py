# -*- coding: utf-8 -*-
"""Second-round revision analysis (BMC Medical Imaging). Add-on to
rev_analysis.py: nothing in rev_analysis.json is changed. Everything is
recomputed from the stored per-fold predictions.

  A. fold-count audit of every paired contrast (no 5-fold vs 3-fold pair);
     the four factorial contrasts side by side on 5 and on 3 folds;
  B. sensitivity of every quantity FITTED ON OUT-OF-FOLD VALIDATION SCORES
     (temperature, prior weight, referral thresholds, fusion weights,
     Youden thresholds) to the out-of-fold records of the images that form
     a published same-lesion pair spanning two CV folds;
  C. paired contrasts of class-balanced cross-entropy against the
     evidential variants (three-fold ensembles, lesion-cluster bootstrap).

-> results/revision/rev2_analysis.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
REV = os.path.join(RES, "revision")
K, MEL, NV = 7, 4, 5
NBOOT = 2000

def load(t):
    return json.load(open(os.path.join(RES, t, f"derm_{t}.json")))

R1 = json.load(open(os.path.join(REV, "rev_analysis.json")))
TAGS = ["main", "merit-ce", "cnx-cbedl", "cnx-ce", "cnx-edl", "m-lam01",
        "m-lam0", "m-edl-lam01", "cnx-cbce", "cnx-cbedl-lam01", "boost",
        "boost2", "boost3", "boost4", "boost5",
        "m-edl", "m-beta9999", "m-gap", "m-attplain", "m-single", "m-fusemean",
        "m-effb3", "m-224", "effb3-ce"]
D = {t: load(t) for t in TAGS}
lab = pd.read_csv(os.path.join(REV, "split_assignments.csv"))
ref = D["main"]
te_idx = np.array(ref["te_idx"]); trv_idx = np.array(ref["trv_idx"])
y = np.array(ref["test_y"]); N = len(y)
for t, d in D.items():
    assert d["te_idx"] == ref["te_idx"] and d["trv_idx"] == ref["trv_idx"], t
g_te = lab.lesion_id.values[te_idx]
ytr_full = lab.y.values[trv_idx]
img_pool = lab.image_id.values[trv_idx]
part_pool = lab.partition.values[trv_idx]

def ens_p(t, nf=None, key="test_p"):
    arr = D[t]["arrays"][:nf] if nf else D[t]["arrays"]
    P = np.mean([np.array(a[key]) for a in arr], 0)
    return P / P.sum(1, keepdims=True)

def ens_u(t, nf=None, key="test_u"):
    arr = D[t]["arrays"][:nf] if nf else D[t]["arrays"]
    return np.mean([np.array(a[key]) for a in arr], 0)

def bal_acc(yy, pred, k=K):
    cnt = np.bincount(yy, minlength=k).astype(float)
    hit = np.bincount(yy, weights=(pred == yy).astype(float), minlength=k)
    m = cnt > 0
    return float((hit[m] / cnt[m]).mean())

def ci(vals):
    v = np.asarray(vals, float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def cluster_boot(groups, rng, n=NBOOT):
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    return [np.concatenate([members[i] for i in rng.randint(0, len(uniq), len(uniq))])
            for _ in range(n)]

def ece15(yy, p, M=15):
    conf = p.max(1); corr = (p.argmax(1) == yy)
    bins = np.linspace(0, 1, M + 1); e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (conf > a) & (conf <= b)
        if m.sum():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)

def nll(yy, p):
    return float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)).mean())

OUT = {}

# ====================================================== A. fold-count audit
nf_avail = {}
for c in R1["contrasts_primary"] + R1["contrasts_secondary"]:
    for t in (c["a"], c["b"]):
        if t not in nf_avail:
            nf_avail[t] = len(load(t)["arrays"])
    assert nf_avail[c["a"]] >= c["nf"] and nf_avail[c["b"]] >= c["nf"], c
cnt = {}
for fam, cs in (("primary", R1["contrasts_primary"]),
                ("secondary", R1["contrasts_secondary"])):
    seen_ = set()
    for c in cs:
        # two secondary contrasts are listed twice (one identically, one
        # with A and B exchanged): count each unordered pair once
        if frozenset((c["a"], c["b"])) in seen_:
            continue
        seen_.add(frozenset((c["a"], c["b"])))
        cnt.setdefault(fam, {}).setdefault(str(c["nf"]), 0)
        cnt[fam][str(c["nf"])] += 1
OUT["fold_audit"] = dict(
    counts=cnt, n_mixed=0,
    note="every contrast is computed by contrast(a, b, nf): both ensembles "
         "average the first nf fold models of their configuration")
sec = {(c["a"], c["b"]): c for c in R1["contrasts_secondary"]}
FACT = [("att_ce", "merit-ce", "cnx-ce"), ("att_edl", "main", "cnx-cbedl"),
        ("obj_msap", "main", "merit-ce"), ("obj_plain", "cnx-cbedl", "cnx-ce")]
OUT["factorial_3v5"] = {}
for (cid, a, b), c5 in zip(FACT, R1["contrasts_primary"][:4]):
    assert (c5["a"], c5["b"], c5["nf"]) == (a, b, 5)
    c3 = sec[(a, b)]; assert c3["nf"] == 3
    OUT["factorial_3v5"][cid] = dict(
        a=a, b=b,
        f5={k: c5[k] for k in ("d_bal", "d_bal_ci", "d_acc", "d_acc_ci")},
        f3={k: c3[k] for k in ("d_bal", "d_bal_ci", "d_acc", "d_acc_ci")},
        same_sign_bal=bool(np.sign(c5["d_bal"]) == np.sign(c3["d_bal"])),
        same_sign_acc=bool(np.sign(c5["d_acc"]) == np.sign(c3["d_acc"])))
print("fold audit:", json.dumps(OUT["fold_audit"]["counts"]))
for cid, r in OUT["factorial_3v5"].items():
    print(f"  {cid:<10} 5f dBal {100*r['f5']['d_bal']:+.1f} dAcc {100*r['f5']['d_acc']:+.1f}"
          f" | 3f dBal {100*r['f3']['d_bal']:+.1f} "
          f"[{100*r['f3']['d_bal_ci'][0]:+.1f},{100*r['f3']['d_bal_ci'][1]:+.1f}] "
          f"dAcc {100*r['f3']['d_acc']:+.1f} "
          f"[{100*r['f3']['d_acc_ci'][0]:+.1f},{100*r['f3']['d_acc_ci'][1]:+.1f}]")

# ====================================== B. cross-fold overlap sensitivity
pairs = pd.read_csv(os.path.join(REV, "abhishek2025_pairs_partition.csv"))
cvp = pairs[pairs.span == "cv-cv"]
aff_imgs = list(cvp.img_a) + list(cvp.img_b)
aff_pos = np.where(np.isin(img_pool, aff_imgs))[0]
assert len(aff_pos) == 2 * len(cvp) == len(set(aff_imgs))
for r in cvp.itertuples():                       # partner is in another fold
    assert r.part_a != r.part_b and r.part_a.startswith("cv") and r.part_b.startswith("cv")
aff_dx = lab.dx.values[trv_idx][aff_pos]
aff_fold = part_pool[aff_pos]
XF = dict(n_pairs=int(len(cvp)), n_records=int(len(aff_pos)),
          n_pool=int(len(trv_idx)),
          by_dx={k: int(v) for k, v in zip(*np.unique(aff_dx, return_counts=True))},
          by_fold={k: int(v) for k, v in zip(*np.unique(aff_fold, return_counts=True))},
          n_melnv=int(np.isin(ytr_full[aff_pos], (MEL, NV)).sum()))
XF["n_records_folds123"] = int(sum(v for k, v in XF["by_fold"].items()
                                   if k in ("cv1", "cv2", "cv3")))
print("affected OOF records:", json.dumps(XF))

def fit_T(logp, yy):
    def f(lt):
        z = logp / np.exp(lt); z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(yy)), yy].mean()
    return float(np.exp(minimize_scalar(f, bounds=(-4, 4), method="bounded").x))

def apply_T(logp, T):
    z = logp / T; z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def alpha_of(a, key_p, key_u):
    p = np.array(a[key_p]); p = p / p.sum(1, keepdims=True)
    return p * (K / np.clip(np.array(a[key_u]), 1e-6, None))[:, None]

def fit_prior(alpha, yy):
    e = np.clip(alpha - 1.0, 0, None)
    def f(lc):
        c = np.exp(lc)
        p = (e + c) / (e.sum(1, keepdims=True) + K * c)
        return -np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)).mean()
    return float(np.exp(minimize_scalar(f, bounds=(-12, 3), method="bounded").x))

# ---- B1. recalibration parameters
CAL = {}
for t, nf, edl in (("main", 5, True), ("cnx-cbedl", 5, True),
                   ("cnx-edl", 3, True), ("m-lam01", 3, True),
                   ("merit-ce", 5, False), ("cnx-ce", 5, False)):
    Tf, Tx, cf, cx, nrm = [], [], [], [], []
    Pt_f, Pt_x, Pc_f, Pc_x = [], [], [], []
    for a in D[t]["arrays"][:nf]:
        va = np.array(a["va_idx"]); keep = ~np.isin(va, aff_pos)
        nrm.append(int((~keep).sum()))
        pv = np.array(a["val_p"]); pv = pv / pv.sum(1, keepdims=True)
        lv = np.log(np.clip(pv, 1e-12, 1)); yv = ytr_full[va]
        T1, T2 = fit_T(lv, yv), fit_T(lv[keep], yv[keep])
        Tf.append(T1); Tx.append(T2)
        pt = np.array(a["test_p"]); pt = pt / pt.sum(1, keepdims=True)
        lt = np.log(np.clip(pt, 1e-12, 1))
        Pt_f.append(apply_T(lt, T1)); Pt_x.append(apply_T(lt, T2))
        if edl:
            av = alpha_of(a, "val_p", "val_u")
            c1, c2 = fit_prior(av, yv), fit_prior(av[keep], yv[keep])
            cf.append(c1); cx.append(c2)
            e = np.clip(alpha_of(a, "test_p", "test_u") - 1.0, 0, None)
            Pc_f.append((e + c1) / (e.sum(1, keepdims=True) + K * c1))
            Pc_x.append((e + c2) / (e.sum(1, keepdims=True) + K * c2))
    r = dict(nf=nf, n_removed_per_fold=nrm, T_full=Tf, T_excl=Tx,
             max_abs_dT=float(np.max(np.abs(np.array(Tf) - np.array(Tx)))),
             temp_full=dict(ece=ece15(y, np.mean(Pt_f, 0)), nll=nll(y, np.mean(Pt_f, 0))),
             temp_excl=dict(ece=ece15(y, np.mean(Pt_x, 0)), nll=nll(y, np.mean(Pt_x, 0))))
    stored = R1["calibration"][f"{t}@{nf}"]
    assert np.allclose(Tf, stored["temp"]["T"], rtol=1e-4), (t, Tf, stored["temp"]["T"])
    assert abs(r["temp_full"]["ece"] - stored["temp"]["ece15"]) < 2e-4, t
    if edl:
        r.update(c_full=cf, c_excl=cx,
                 max_abs_dc=float(np.max(np.abs(np.array(cf) - np.array(cx)))),
                 prior_full=dict(ece=ece15(y, np.mean(Pc_f, 0)), nll=nll(y, np.mean(Pc_f, 0))),
                 prior_excl=dict(ece=ece15(y, np.mean(Pc_x, 0)), nll=nll(y, np.mean(Pc_x, 0))))
        assert abs(r["prior_full"]["ece"] - stored["prior"]["ece15"]) < 2e-4, t
    CAL[f"{t}@{nf}"] = r
    print(f"cal {t}@{nf}: removed/fold {nrm} T {np.round(Tf, 4).tolist()} -> "
          f"{np.round(Tx, 4).tolist()} | ECE_T {r['temp_full']['ece']:.4f} -> "
          f"{r['temp_excl']['ece']:.4f} NLL_T {r['temp_full']['nll']:.4f} -> "
          f"{r['temp_excl']['nll']:.4f}"
          + (f" | c {np.array(cf)} -> {np.array(cx)} ECE_c {r['prior_full']['ece']:.4f}"
             f" -> {r['prior_excl']['ece']:.4f}" if edl else ""))
XF["calibration"] = CAL

# ---- B2. validation-locked referral thresholds (five-fold ensembles)
def pool_vec(t, fn):
    v = np.full(len(ytr_full), np.nan)
    for a in D[t]["arrays"]:
        v[np.array(a["va_idx"])] = fn(a)
    return v

def referral(t, score, tau):
    pred = ens_p(t, 5).argmax(1); keep = score <= tau; mel = y == MEL
    return dict(tau=float(tau), n_kept=int(keep.sum()), coverage=float(keep.mean()),
                acc_kept=float((pred[keep] == y[keep]).mean()),
                mel_referred=int((mel & ~keep).sum()),
                mel_kept_tp=int((mel & keep & (pred == MEL)).sum()),
                mel_kept_fn=int((mel & keep & (pred != MEL)).sum()))

keep_pool = ~np.isin(np.arange(len(ytr_full)), aff_pos)
vu = pool_vec("main", lambda a: np.array(a["val_u"]))
def _conf(a):
    pv = np.array(a["val_p"]); pv = pv / pv.sum(1, keepdims=True)
    return 1 - pv.max(1)
vc = pool_vec("merit-ce", _conf)
assert not np.isnan(vu).any() and not np.isnan(vc).any()
u_main = ens_u("main", 5); c_ce = 1 - ens_p("merit-ce", 5).max(1)
REFR = {}
for cov in (0.9, 0.8):
    for nm, t, v, sc in (("merit_u", "main", vu, u_main),
                         ("msapce_conf", "merit-ce", vc, c_ce)):
        full = referral(t, sc, np.quantile(v, cov))
        excl = referral(t, sc, np.quantile(v[keep_pool], cov))
        st = R1["referral"]["val_locked"][f"{nm}_{int(cov*100)}"]
        assert abs(full["tau"] - st["tau"]) < 1e-9 and full["mel_kept_fn"] == st["mel_kept_fn"], nm
        REFR[f"{nm}_{int(cov*100)}"] = dict(full=full, excl=excl)
        print(f"referral {nm} {int(cov*100)}%: tau {full['tau']:.5f} -> {excl['tau']:.5f} "
              f"kept {full['n_kept']} -> {excl['n_kept']} melFN {full['mel_kept_fn']} -> "
              f"{excl['mel_kept_fn']} melRef {full['mel_referred']} -> {excl['mel_referred']}")
XF["referral"] = REFR

# ---- B3. melanoma-vs-nevus: fusion weights and Youden thresholds
POOL = ["boost", "boost2", "boost3", "boost4", "boost5", "merit-ce", "cnx-ce"]
mask = np.isin(y, (MEL, NV)); ym = (y[mask] == MEL).astype(int)
Vm = np.isin(ytr_full, (MEL, NV))

def tscore(t):
    P = ens_p(t)
    return (P[:, MEL] / (P[:, MEL] + P[:, NV] + 1e-12))[mask]

def vvec(t):
    def f(a):
        P = np.array(a["val_p"]); P = P / P.sum(1, keepdims=True)
        return P[:, MEL] / (P[:, MEL] + P[:, NV] + 1e-12)
    return pool_vec(t, f)

def youden_thr(sv, yv):
    thrs = np.sort(np.unique(sv))
    bals = [((sv[yv == 1] >= t).mean() + (sv[yv == 0] < t).mean()) / 2 for t in thrs]
    return float(thrs[int(np.argmax(bals))])

def confusion(st, thr):
    pred = (st >= thr).astype(int)
    tp = int(((pred == 1) & (ym == 1)).sum()); fn = int(((pred == 0) & (ym == 1)).sum())
    tn = int(((pred == 0) & (ym == 0)).sum()); fp = int(((pred == 1) & (ym == 0)).sum())
    return dict(thr=float(thr), tp=tp, fn=fn, tn=tn, fp=fp, sens=tp / (tp + fn),
                spec=tn / (tn + fp), acc=(tp + tn) / len(ym))

V = np.stack([vvec(t) for t in POOL])
cm_full = Vm & ~np.isnan(V).any(0)
cm_excl = cm_full & keep_pool
def search(cm):
    rng0 = np.random.RandomState(0)          # same 3,000 draws as round 1
    yv = (ytr_full[cm] == MEL).astype(int); best = None
    for k in range(3000):
        w = rng0.dirichlet(np.ones(len(POOL)))
        a = roc_auc_score(yv, w @ V[:, cm])
        if best is None or a > best[0]:
            best = (a, w, k)
    return best
bf, bx = search(cm_full), search(cm_excl)
stored_fus = [s for s in R1["melnv"]["systems"] if s["name"].startswith("Weighted fusion")][0]
assert np.allclose(bf[1], stored_fus["weights"], atol=1e-9)
MNX = dict(n_val_full=int(cm_full.sum()), n_val_excl=int(cm_excl.sum()),
           weights_full=[float(x) for x in bf[1]], weights_excl=[float(x) for x in bx[1]],
           same_draw=bool(bf[2] == bx[2]), draw_full=int(bf[2]), draw_excl=int(bx[2]),
           max_abs_dw=float(np.max(np.abs(bf[1] - bx[1]))),
           val_auc_full=float(bf[0]), val_auc_excl=float(bx[0]), systems={})
def sysrow(name, tags, w_full, w_excl):
    Vs = np.stack([vvec(t) for t in tags])
    T_ = np.stack([tscore(t) for t in tags])
    cf_ = Vm & ~np.isnan(Vs).any(0); cx_ = cf_ & keep_pool
    thr_f = youden_thr(w_full @ Vs[:, cf_], (ytr_full[cf_] == MEL).astype(int))
    thr_x = youden_thr(w_excl @ Vs[:, cx_], (ytr_full[cx_] == MEL).astype(int))
    r = dict(full=confusion(w_full @ T_, thr_f), excl=confusion(w_excl @ T_, thr_x),
             auc_full=float(roc_auc_score(ym, w_full @ T_)),
             auc_excl=float(roc_auc_score(ym, w_excl @ T_)))
    MNX["systems"][name] = r
    print(f"melnv {name:<8} thr {thr_f:.4f} -> {thr_x:.4f} | TP/FN/TN/FP "
          f"{r['full']['tp']}/{r['full']['fn']}/{r['full']['tn']}/{r['full']['fp']} -> "
          f"{r['excl']['tp']}/{r['excl']['fn']}/{r['excl']['tn']}/{r['excl']['fp']} "
          f"AUC {r['auc_full']:.4f} -> {r['auc_excl']:.4f}")
    return r
one = np.ones(1)
rf = sysrow("fus", POOL, bf[1], bx[1])
for nm, t in (("p4", "boost4"), ("p5", "boost5"), ("msapce", "merit-ce"),
              ("cnxce", "cnx-ce"), ("merit", "main")):
    sysrow(nm, [t], one, one)
styp = [p for p in stored_fus["points"] if p["point"] == "valYouden"][0]
assert (rf["full"]["tp"], rf["full"]["fn"], rf["full"]["tn"], rf["full"]["fp"]) == \
    (styp["tp"], styp["fn"], styp["tn"], styp["fp"])
assert abs(rf["full"]["thr"] - styp["thr"]) < 1e-9
print("fusion weights full:", np.round(bf[1], 4).tolist(), "draw", bf[2])
print("fusion weights excl:", np.round(bx[1], 4).tolist(), "draw", bx[2],
      "max|dw|", MNX["max_abs_dw"])
XF["melnv"] = MNX
OUT["crossfold_sensitivity"] = XF

# ============================ C. CB-CE against the evidential variants
# same seed and same construction as rev_analysis.py -> identical replicates
BOOT = cluster_boot(g_te, np.random.RandomState(20261125))
def contrast(a, b, nf=3):
    pa, pb = ens_p(a, nf).argmax(1), ens_p(b, nf).argmax(1)
    db = [bal_acc(y[i], pa[i]) - bal_acc(y[i], pb[i]) for i in BOOT]
    da = [float((pa[i] == y[i]).mean() - (pb[i] == y[i]).mean()) for i in BOOT]
    return dict(a=a, b=b, nf=nf, d_bal=bal_acc(y, pa) - bal_acc(y, pb), d_bal_ci=ci(db),
                d_acc=float((pa == y).mean() - (pb == y).mean()), d_acc_ci=ci(da))
OUT["cbce_vs_edl"] = {}
# all fifteen seed-42 configurations that have an evidential head
for b in ("cnx-cbedl", "cnx-cbedl-lam01", "cnx-edl", "main", "m-lam01", "m-lam0",
          "m-edl", "m-edl-lam01", "m-beta9999", "m-gap", "m-attplain", "m-single",
          "m-fusemean", "m-effb3", "m-224"):
    c = contrast("cnx-cbce", b)
    OUT["cbce_vs_edl"][b] = c
    print(f"CB-CE - {b:<16} dBal {100*c['d_bal']:+.1f} [{100*c['d_bal_ci'][0]:+.1f},"
          f"{100*c['d_bal_ci'][1]:+.1f}] dAcc {100*c['d_acc']:+.1f} "
          f"[{100*c['d_acc_ci'][0]:+.1f},{100*c['d_acc_ci'][1]:+.1f}]")
# identity with the round-1 result of the same contrast (same replicates)
c0 = sec[("main", "cnx-cbce")]
assert abs(c0["d_bal"] + OUT["cbce_vs_edl"]["main"]["d_bal"]) < 1e-12
assert abs(c0["d_bal_ci"][0] + OUT["cbce_vs_edl"]["main"]["d_bal_ci"][1]) < 1e-12
assert abs(c0["d_bal_ci"][1] + OUT["cbce_vs_edl"]["main"]["d_bal_ci"][0]) < 1e-12
assert abs(c0["d_acc_ci"][0] + OUT["cbce_vs_edl"]["main"]["d_acc_ci"][1]) < 1e-12
OUT["cbce_vs_edl_all_ci_exclude_zero"] = bool(all(
    c["d_bal_ci"][0] > 0 for c in OUT["cbce_vs_edl"].values()))

# ============ D. Holm adjustment of the secondary family, distinct contrasts
# rev_analysis.py adjusted 41 p-values: MSAP+CE vs ConvNeXt-T+CE was entered
# twice, and ConvNeXt-T+CE vs ResNet-50+CE once in each direction (same
# discordant counts, same p). The family has 39 distinct contrasts; the
# adjustment is recomputed on those.
def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()
uniq, dups, seen_ = [], [], {}
for c in R1["contrasts_secondary"]:
    k = frozenset((c["a"], c["b"]))
    if k in seen_:
        c0 = seen_[k]
        assert c0["nf"] == c["nf"] and abs(c0["p"] - c["p"]) < 1e-15
        assert {c0["a_only"], c0["b_only"]} == {c["a_only"], c["b_only"]}
        dups.append(dict(a=c["a"], b=c["b"],
                         kind="identical" if (c0["a"], c0["b"]) == (c["a"], c["b"]) else "mirrored"))
        continue
    seen_[k] = c; uniq.append(c)
adj = holm([c["p"] for c in uniq])
new = {}
for c, h in zip(uniq, adj):
    new[f"{c['a']}__{c['b']}"] = h
    new[f"{c['b']}__{c['a']}"] = h
old = {f"{c['a']}__{c['b']}": c["p_holm"] for c in R1["contrasts_secondary"]}
chg = {k: abs(new[k] - old[k]) for k in old}
OUT["secondary_holm_distinct"] = dict(
    n_entries=len(R1["contrasts_secondary"]), n_distinct=len(uniq), duplicates=dups,
    p_holm={k: new[k] for k in old}, p_holm_previous=old,
    max_abs_change=float(max(chg.values())),
    max_ratio=float(max(old[k] / new[k] for k in old if new[k] > 0)),
    n_crossing_005=int(sum((old[k] < 0.05) != (new[k] < 0.05) for k in old)),
    n_below_005=int(sum(h < 0.05 for h in adj)))
print("secondary family:", len(R1["contrasts_secondary"]), "entries,", len(uniq), "distinct;",
      "duplicates", dups, "| max |change| of p_holm", f"{max(chg.values()):.4f}",
      "| crossing 0.05:", OUT["secondary_holm_distinct"]["n_crossing_005"])

# ===================== E. encoder x objective interaction (difference of
# differences): (MSAP+CB-EDL - plain+CB-EDL) - (MSAP+CE - plain+CE)
def interaction(nf):
    pr = {t: ens_p(t, nf).argmax(1) for t in ("main", "cnx-cbedl", "merit-ce", "cnx-ce")}
    def stat(i, fn):
        return (fn(pr["main"][i], i) - fn(pr["cnx-cbedl"][i], i)) - (fn(pr["merit-ce"][i], i) - fn(pr["cnx-ce"][i], i))
    fb = lambda p, i: bal_acc(y[i], p)
    fa = lambda p, i: float((p == y[i]).mean())
    allv = np.arange(N)
    return dict(nf=nf, d_bal=stat(allv, fb), d_bal_ci=ci([stat(i, fb) for i in BOOT]),
                d_acc=stat(allv, fa), d_acc_ci=ci([stat(i, fa) for i in BOOT]))
OUT["interaction"] = {str(nf): interaction(nf) for nf in (5, 3)}
for nf, r in OUT["interaction"].items():
    print(f"interaction MSAP x CB-EDL ({nf} folds): dBal {100*r['d_bal']:+.1f} "
          f"[{100*r['d_bal_ci'][0]:+.1f},{100*r['d_bal_ci'][1]:+.1f}] dAcc {100*r['d_acc']:+.1f} "
          f"[{100*r['d_acc_ci'][0]:+.1f},{100*r['d_acc_ci'][1]:+.1f}]")
# consistency with the stored factorial point estimates
_p = {(c["a"], c["b"]): c for c in R1["contrasts_primary"][:4]}
assert abs(OUT["interaction"]["5"]["d_bal"] - (_p[("main", "cnx-cbedl")]["d_bal"] - _p[("merit-ce", "cnx-ce")]["d_bal"])) < 1e-12

# ============ F. EfficientNet-B3 backbone: the evaluated combination (MSAP head
# + CB-EDL) against plain cross-entropy on the same backbone, folds 1-3, seed 42.
# Descriptive: the two models differ in the head, the objective and the class
# weights at once, and no MSAP + CE model was trained on this backbone.
OUT["effb3_combination_vs_ce"] = contrast("m-effb3", "effb3-ce")
_e = OUT["effb3_combination_vs_ce"]
print(f"m-effb3 - effb3-ce (3 folds): dBal {100*_e['d_bal']:+.1f} "
      f"[{100*_e['d_bal_ci'][0]:+.1f},{100*_e['d_bal_ci'][1]:+.1f}] dAcc {100*_e['d_acc']:+.1f} "
      f"[{100*_e['d_acc_ci'][0]:+.1f},{100*_e['d_acc_ci'][1]:+.1f}]")

json.dump(OUT, open(os.path.join(REV, "rev2_analysis.json"), "w"), indent=1)
print("rev2_analysis.json written")
