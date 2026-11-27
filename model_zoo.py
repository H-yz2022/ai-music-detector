r"""Trial and error on the classifier: settings, feature transforms and other classic models, all on the same songs.

The current default (per-family logistic regression + spacing bank, family_bank_test.py) was never tuned: the
logistic regression uses sklearn's default strength C=1 on the raw fakeprint values. Each variant here is one
transform of the two fakeprints plus one model:
  transforms  raw; sqrt (squashes the tallest peaks); log (log1p(20x)); pool3 (max over 3 neighbouring bins, a
              little shift tolerance); std (each bin standardized on the training songs); pca256 (256 components)
  models      lr (one boundary), family (one boundary per generator family; AI score = 1 - P(real)), with C;
              svm (linear SVM, one boundary), ridge (ridge classifier), lda (shrinkage LDA, on pca256 only)
              famens (average of family on raw and family on sqrt; added after round 2 showed sqrt alone
              loses ~7 points on fresh44 without the bank, at every C)
Songs, cut-offs and tests as family_bank_test.py (features_tm\, 16 AI families, live concerts held out):
  cv     5-fold cross-validation (real songs grouped by artist), cut-off 5% of real songs
  fresh  final model on all songs: fresh44 (Suno V5.5, MiniMax, Lyria 3, real), the 1,077 new real songs, live
         concerts, robustness songs (speed changes)
  logo   (--logo, slow) leave one generator family out
Each variant is also scored "+ bank" (classifier or spacing bank, as predict's default).
Screening rule fixed before the full run: a variant is worth the slow logo test if, with the bank, it catches at
least 1 point more AI than the current default (family C=1 raw) in cv or on fresh44, and flags at most 6% of
never-used real songs. (The first version used fresh44 only; a quick 3,000-song timing run showed fresh44 with the
bank saturating near 85% for nearly every variant, so cv was added before any full result existed.) A variant
replaces the default only if logo (never-seen families, with bank) is not more than 1 point worse.

  python -I model_zoo.py --variants family:raw:1 family:raw:0.1 ...     # results in reports\model_zoo.json
  python -I model_zoo.py --logo --variants family:sqrt:1
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import maximum_filter1d  # noqa: E402
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold  # noqa: E402

import temporal_test as tt  # noqa: E402
from family_bank_test import Bank, pct  # noqa: E402

tt.SKIP |= {"tstd0", "tstd1", "tco0", "tco1", "shape0", "shape1", "stereo"}
HERE = Path(__file__).resolve().parent
ROUND1 = ["family:raw:1", "family:raw:0.3", "family:raw:3", "family:raw:0.1", "family:sqrt:1", "family:log:1",
          "family:pool3:1", "family:std:0.01", "lr:raw:1", "lr:raw:0.1"]


class Transform:
    """Fitted on training rows only (std, pca256); applied the same way to every test set."""

    def __init__(self, name, n0):
        self.name, self.n0 = name, n0

    def fit(self, X):
        if self.name == "std":
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        if self.name == "pca256":
            from sklearn.decomposition import PCA
            self.pca = PCA(256, random_state=0, svd_solver="randomized").fit(X)
        return self

    def __call__(self, X):
        n = self.name
        if n == "raw":
            return X
        if n == "sqrt":
            return np.sqrt(np.clip(X, 0, None)).astype(np.float32)
        if n == "log":
            return np.log1p(20 * np.clip(X, 0, None)).astype(np.float32)
        if n == "pool3":  # within each band, so the two bands never mix
            return np.hstack([maximum_filter1d(X[:, :self.n0], 3, axis=1),
                              maximum_filter1d(X[:, self.n0:], 3, axis=1)]).astype(np.float32)
        if n == "std":
            return ((X - self.mu) / self.sd).astype(np.float32)
        if n == "pca256":
            return self.pca.transform(X).astype(np.float32)
        raise ValueError(n)


def weights(y, use):
    w = np.zeros(len(y))
    for cls in (False, True):
        sel = use & (y == cls)
        w[sel] = use.sum() / (2 * sel.sum())
    return w


def fit_score(kind, C, X, y, fam, use):
    """Fit on rows `use` (balanced real vs AI); returns features -> AI score (higher = more AI-like)."""
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.svm import LinearSVC
    w = weights(y, use)  # rows not used get weight 0: no copy of the big matrix
    idx = np.flatnonzero(use)
    t = time.time()
    if kind == "lr":
        m = LogisticRegression(C=C, max_iter=5000).fit(X, y, sample_weight=w)
        f = lambda Z: m.predict_proba(Z)[:, 1]  # noqa: E731
    elif kind == "family":
        m = LogisticRegression(C=C, max_iter=5000).fit(X, np.where(use, fam, "real"), sample_weight=w)
        r = list(m.classes_).index("real")
        f = lambda Z: 1 - m.predict_proba(Z)[:, r]  # noqa: E731
    elif kind == "famens":  # average of per-family LR on raw and on sqrt features (use with transform raw)
        fy = np.where(use, fam, "real")
        m1 = LogisticRegression(C=C, max_iter=5000).fit(X, fy, sample_weight=w)
        S = np.sqrt(np.clip(X, 0, None)).astype(np.float32)
        m2 = LogisticRegression(C=C, max_iter=5000).fit(S, fy, sample_weight=w)
        del S
        r1, r2 = list(m1.classes_).index("real"), list(m2.classes_).index("real")
        f = lambda Z: 1 - 0.5 * (m1.predict_proba(Z)[:, r1]  # noqa: E731
                                 + m2.predict_proba(np.sqrt(np.clip(Z, 0, None)).astype(np.float32))[:, r2])
    elif kind == "svm":
        m = LinearSVC(C=C, max_iter=20000).fit(X[idx], y[idx], sample_weight=w[idx])
        f = m.decision_function
    elif kind == "ridge":
        m = RidgeClassifier(alpha=1.0 / C).fit(X[idx], y[idx], sample_weight=w[idx])
        f = m.decision_function
    elif kind == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X[idx], y[idx])
        f = m.decision_function
    else:
        raise ValueError(kind)
    print(f"      fit {kind} C={C:g}: {(time.time() - t) / 60:.1f} min", flush=True)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=ROUND1, help="kind:transform:C")
    ap.add_argument("--logo", action="store_true", help="also leave one family out (slow)")
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "reports" / "model_zoo.json"))
    args = ap.parse_args()
    out = Path(args.out)
    results = json.loads(out.read_text()) if out.exists() and not args.quick else {}
    print("Loading ...", flush=True)
    d, held, fr = tt.load(HERE / "features_tm", args.quick)
    for p in sorted((HERE / "features_tm" / "newreal").glob("*.npz")):
        x = np.load(p)
        ok = x["src_sr"] >= 44100
        held[p.stem] = {k: x[k][ok] for k in ("fp0", "fp1")}
    src = fr["sources"].astype(str)
    for s in sorted(set(src)):
        held[f"fresh44 {s}"] = {k: fr[k][src == s] for k in ("fp0", "fp1")}
    r = np.load(HERE / "features_hq" / "unseen" / "robust.npz")
    rreal = np.char.startswith(r["sources"].astype(str), "real")
    for c, cond in enumerate(r["conditions"].astype(str)):
        if cond.startswith("speed") or cond == "clean":
            for who, m in (("AI", ~rreal), ("real", rreal)):
                held[f"robust {cond} | {who}"] = {"fp0": r["fp0"][c][m].astype(np.float32),
                                                  "fp1": r["fp1"][c][m].astype(np.float32)}
    labels, groups, fam = d["sources"], d["groups"], d["fam"]
    real, y = labels == "real", labels != "real"
    n0 = d["fp0"].shape[1]
    X0 = np.hstack([d["fp0"], d["fp1"]]).astype(np.float32)
    d["fp1"] = d["fp1"].astype(np.float32)
    del d["fp0"]
    Xh0 = {h: np.hstack([v["fp0"], v["fp1"]]).astype(np.float32) for h, v in held.items()}
    f5 = np.asarray(joblib.load(HERE / "model_twoband.joblib")["bands"][1]["freqs"], dtype=np.float64)
    bank = Bank(f5, {"train": d["fp1"]} | {h: v["fp1"].astype(np.float32) for h, v in held.items()})
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X0, labels, groups))
    t0 = time.time()

    for v in args.variants:
        kind, tname, C = v.split(":")
        C = float(C)
        res = results.setdefault(v, {})
        if "cv" not in res or "fresh" not in res:
            print(f"\n===== {v} ({(time.time() - t0) / 60:.0f} min) =====", flush=True)
            oof, boof = np.zeros(len(y)), np.zeros(len(y))
            for k, (_, te) in enumerate(folds, 1):
                use = np.ones(len(y), bool)
                use[te] = False
                tr = Transform(tname, n0).fit(X0[use])
                X = tr(X0)
                oof[te] = fit_score(kind, C, X, y, fam, use)(X[te])
                del X
                sp = bank.spacings(d["fp1"], fam, use & y)
                boof[te] = bank.share(sp, use & real, "train")[te]
            ref = np.sort(oof[real])
            comb = np.maximum(pct(ref, oof), boof)
            cut, jcut = float(np.quantile(oof[real], 0.95)), float(np.quantile(comb[real], 0.95))
            rows = {g: fam == g for g in sorted(set(fam[y]))} | {"ALL AI": y}
            res["cv"] = {g: [float(np.mean(oof[m] > cut)), float(np.mean(comb[m] > jcut))] for g, m in rows.items()}
            tr = Transform(tname, n0).fit(X0)
            X = tr(X0)
            score = fit_score(kind, C, X, y, fam, np.ones(len(y), bool))
            del X
            sp = bank.spacings(d["fp1"], fam, y)
            res["fresh"] = {}
            for h in held:
                p = score(tr(Xh0[h]))
                bs = np.max([pct(np.sort(bank.scores(s)["train"][real]), bank.scores(s)[h]) for s in sp], 0)
                res["fresh"][h] = [float(np.mean(p > cut)), float(np.mean(np.maximum(pct(ref, p), bs) > jcut)),
                                   int(len(p))]
            if not args.quick:
                out.write_text(json.dumps(results, indent=1))
        if args.logo and "logo" not in res:
            print(f"\n===== {v}: leave one family out =====", flush=True)
            fams = sorted(set(fam[y]))
            real_idx = np.flatnonzero(real)
            fold = np.empty(len(real_idx), int)
            for k, (_, te) in enumerate(GroupKFold(len(fams)).split(real_idx, groups=groups[real])):
                fold[te] = k
            rng = np.random.default_rng(0)
            res["logo"], fa = {}, []
            for i, g in enumerate(fams):
                cal = rng.permutation(real_idx[fold == i])
                set_cut, check = cal[: len(cal) // 2], cal[len(cal) // 2:]
                use = fam != g
                use[cal] = False
                tr = Transform(tname, n0).fit(X0[use])
                X = tr(X0)
                score = fit_score(kind, C, X, y, fam, use)
                gi = np.flatnonzero(fam == g)
                ps, pg, pc = score(X[set_cut]), score(X[gi]), score(X[check])
                del X
                ps_sorted = np.sort(ps)
                sp = bank.spacings(d["fp1"], fam, use & y)
                ref_rows = real.copy()
                ref_rows[check] = False
                bshare = bank.share(sp, ref_rows, "train")
                comb = lambda pr, ii: np.maximum(pct(ps_sorted, pr), bshare[ii])  # noqa: E731
                c1, c2 = np.quantile(ps, 0.95), np.quantile(comb(ps, set_cut), 0.95)
                res["logo"][g] = [float(np.mean(pg > c1)), float(np.mean(comb(pg, gi) > c2)), int(len(gi))]
                fa.append([float(np.mean(pc > c1)), float(np.mean(comb(pc, check) > c2))])
                print(f"    left out {g:12s} {100 * res['logo'][g][0]:5.1f}% / with bank {100 * res['logo'][g][1]:5.1f}%",
                      flush=True)
            n = np.array([x[2] for x in res["logo"].values()])
            res["logo"]["ALL AI"] = [float(n @ [x[j] for x in res["logo"].values()] / n.sum()) for j in (0, 1)]
            res["logo"]["REAL flagged"] = [float(np.mean([a[0] for a in fa])), float(np.mean([a[1] for a in fa]))]
            if not args.quick:
                out.write_text(json.dumps(results, indent=1))
    summary(results)


def summary(results):
    def pooled(fs, names, j):
        n = np.array([fs[x][2] for x in names])
        return float(n @ [fs[x][j] for x in names] / n.sum())
    cols = ["cv AI", "cv AI+b", "f44 AI", "f44 AI+b", "MiniMax+b", "Lyria3+b", "real", "real+b", "speed+b", "logo+b"]
    print("\n" + f"{'variant':20s}" + "".join(f"{c:>10s}" for c in cols))
    base = None
    for v, res in results.items():
        if "fresh" not in res:
            continue
        fs = res["fresh"]
        ai = [x for x in fs if x.startswith("fresh44") and "real" not in x]
        nr = [x for x in fs if x.startswith("fresh44 real") or x in ("community", "jamendo", "mixtapes")]
        sp = [f"robust speed {s} | AI" for s in ("-3%", "-1%", "+1%", "+3%")]
        row = [res["cv"]["ALL AI"][0], res["cv"]["ALL AI"][1], pooled(fs, ai, 0), pooled(fs, ai, 1),
               fs["fresh44 minimax3"][1], fs["fresh44 lyria3"][1], pooled(fs, nr, 0), pooled(fs, nr, 1),
               float(np.mean([fs[x][1] for x in sp])), res.get("logo", {}).get("ALL AI", [None, None])[1]]
        if v == "family:raw:1":
            base = row
        print(f"{v:20s}" + "".join(f"{100 * x:9.1f}%" if x is not None else f"{'-':>10s}" for x in row)
              + ("  <- screen: try logo" if base and v != "family:raw:1" and row[7] <= 0.06
                 and (row[3] - base[3] >= 0.01 or row[1] - base[1] >= 0.01) else ""))


if __name__ == "__main__":
    main()
