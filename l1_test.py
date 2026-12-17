r"""Variable selection with L1 (lasso): does the classifier need all 11,254 frequency bins?

The default classifier (logistic regression, one class per generator family) uses an L2 penalty: it keeps every bin
and only shrinks the weights. An L1 penalty sets weights to exactly zero, so it selects bins. Here the same model
(softmax over 16 families + real, real and AI songs balanced) is fitted with an L1 penalty at four strengths, as a
share of the smallest penalty that removes every bin (lambda_max): 10%, 3%, 1%, 0.3%. A bin counts as selected if
any class gives it a non-zero weight. For each strength:
  L1 only     the L1 model itself
  L1 + refit  the default L2 model (C=1) fitted again on the selected bins only (L1 also shrinks the weights it
              keeps, the refit undoes that)
  random      the default L2 model on the same NUMBER of bins picked at random (control: if random does as well,
              the bins L1 picked are not special; the information is spread over many bins)
The bins are selected again inside every fold / left-out family, from that fold's training songs only. Selecting
once on all songs and then cross-validating would leak the test songs into the selection.

Songs, folds, cut-offs (5% of real songs) and the spacing bank as model_zoo.py; the default's numbers ("all bins")
are its family:raw:1 entry (reports\model_zoo.json).
  cv     5-fold cross-validation (real songs grouped by artist)
  fresh  fresh44, the 1,077 new real songs, live concerts, robustness songs
  logo   leave one generator family out (L1 + refit and random)
Also: how stable the selection is (overlap of the selected bins between folds, against the overlap expected by
chance) and how the selected bins split over the two bands.

Rule fixed before any score was computed: L1 + refit at some strength can replace the full model if it uses at most
half of the bins and, against the full model, it
  (1) catches at most 1 point less AI in cv, on fresh44 and with a family left out, each with the bank;
  (2) the same for the classifier alone in cv and with a family left out (the bank hides classifier losses);
  (3) flags at most 6% of the never-used real songs with the bank, and at most 0.5 points more.
If several strengths pass, the one with the fewest bins is the candidate (and would then need new songs to confirm,
since these sets have been used many times). If none passes, all bins stay.

The L1 solver is proximal gradient descent (FISTA with restarts) on the stored float32 matrix: sklearn's liblinear
would copy the matrix to several GB.

  python -I l1_test.py --counts     # selected bins and run time per strength only, no scores
  python -I l1_test.py              # reports\l1_test.json (resumes per fold)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold  # noqa: E402

import temporal_test as tt  # noqa: E402
from family_bank_test import Bank, pct  # noqa: E402
from model_zoo import weights  # noqa: E402

tt.SKIP |= {"tstd0", "tstd1", "tco0", "tco1", "shape0", "shape1", "stereo"}
HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "l1_test.json"
PART = HERE / "features_tm" / "l1_parts"  # per-fold scores, deleted at the end
STRENGTHS = (0.10, 0.03, 0.01, 0.003)
METHODS = ("L1 only", "L1 + refit", "random")


def softmax(z):
    z = z - z.max(1, keepdims=True)
    np.exp(z, out=z)
    return z / z.sum(1, keepdims=True)


class L1Path:
    """Softmax regression with an L1 penalty on the weights (not on the intercepts), along a path of strengths:
    minimise sum_i w_i * log-loss_i / sum(w) + lam * sum|W|. Features are centred inside the products.
    Works on a small set of bins at a time (those that can matter at this strength), then checks the optimality
    conditions on ALL bins and adds the ones that break them, until none do: same answer as using every bin."""

    def __init__(self, X, target, w):
        self.X, self.classes = X, sorted(set(target[w > 0]))
        self.Y = (target[:, None] == np.array(self.classes)[None, :]).astype(np.float32)
        self.w = (w / w.sum()).astype(np.float32)[:, None]
        self.mu = (X.T @ self.w[:, 0]).astype(np.float32)
        self.b = np.log((self.Y * self.w).sum(0) + 1e-12).astype(np.float32)
        self.W = np.zeros((X.shape[1], len(self.classes)), np.float32)
        self.G = self.full_grad()
        self.lam_max = self.lam = float(np.abs(self.G).max())
        self.step = 0.01

    def full_grad(self):
        on = np.flatnonzero((self.W != 0).any(1))
        R = (softmax(self.X[:, on] @ self.W[on] - self.mu[on] @ self.W[on] + self.b) - self.Y) * self.w
        return self.X.T @ R - np.outer(self.mu, R.sum(0))

    def solve(self, bins, lam, max_iter, tol):
        """FISTA with restarts on the columns `bins` only, from the current weights. The step size adapts: it grows
        slowly and is halved whenever the loss curves more than the step allows."""
        X, mu = self.X[:, bins], self.mu[bins]

        def forward(W):
            return X @ W - mu @ W

        def grad(F, b):
            P = softmax(F + b)
            R = (P - self.Y) * self.w
            s = R.sum(0)
            return X.T @ R - np.outer(mu, s), s, P

        def prox(Z, c, G, g, step):
            V = Z - np.float32(step) * G
            return np.sign(V) * np.maximum(np.abs(V) - np.float32(step * lam), 0), c - np.float32(step) * g
        W, b = self.W[bins], self.b
        FW = forward(W)
        Z, c, FZ, t, viol = W, b, FW, 1.0, np.inf
        for it in range(1, max_iter + 1):
            G, g, P = grad(FZ, c)
            while True:
                Wn, bn = prox(Z, c, G, g, self.step)
                Fn = forward(Wn)
                d = (Fn - FZ + (bn - c)).astype(np.float64)
                pd = (P * d).sum(1)
                curve = 2 * float(self.w[:, 0] @ (np.log1p((P * np.expm1(d)).sum(1)) - pd))  # loss above its tangent
                size = float(np.sum((Wn - Z).astype(np.float64) ** 2) + np.sum((bn - c).astype(np.float64) ** 2))
                if curve * self.step <= size * 1.001 + 1e-14 or self.step < 1e-3:
                    break
                self.step *= 0.5
            if np.sum((Z - Wn) * (Wn - W)) + np.sum((c - bn) * (bn - b)) > 0:  # momentum points uphill: restart
                t = 1.0
            tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            m = np.float32((t - 1) / tn)
            Z, c, FZ = Wn + m * (Wn - W), bn + m * (bn - b), Fn + m * (Fn - FW)
            W, b, FW, t = Wn, bn, Fn, tn
            self.step *= 1.03
            if it % 25 == 0:
                FW = forward(W)
                G, g, _ = grad(FW, b)
                on = W != 0
                viol = max(float(np.abs(G + lam * np.sign(W))[on].max()) if on.any() else 0.0,
                           float(np.maximum(np.abs(G[~on]) - lam, 0).max()) if (~on).any() else 0.0,
                           float(np.abs(g).max())) / lam
                if viol < tol:
                    break
        self.W = np.zeros_like(self.W)
        self.W[bins], self.b = W, b
        return it, viol

    def fit(self, share, max_iter=4000, tol=0.02):
        """Continue from the last solution to strength share * lam_max; stops when the optimality conditions hold to
        within tol * lam on all bins. Returns (weights, intercepts for uncentred features, iterations, violation / lam)."""
        target, total = share * self.lam_max, 0
        while self.lam > target * 1.0001:  # halve the strength step by step, each start close to its answer
            lam = max(target, self.lam * 0.55)
            last = lam <= target * 1.0001
            bins = (np.abs(self.G).max(1) > 0.85 * lam) | (self.W != 0).any(1)
            for _ in range(10):
                it, viol = self.solve(np.flatnonzero(bins), lam, max_iter if last else 300, tol if last else 0.1)
                total += it
                self.G = self.full_grad()
                bad = ~bins & (np.abs(self.G).max(1) > lam * (1 + (tol if last else 0.1)))
                if not bad.any():
                    break
                bins |= bad
            self.lam = lam
        return self.W, self.b - self.mu @ self.W, total, viol


def refit(X, keep, target, w):
    """The default model (L2, C=1) on the bins `keep`: features -> AI score."""
    m = LogisticRegression(C=1.0, max_iter=5000).fit(X[:, keep], target, sample_weight=w)
    r = list(m.classes_).index("real")
    return lambda Z: 1 - m.predict_proba(Z[:, keep])[:, r]


def models(X, y, fam, use, seed, methods=METHODS):
    """{(method, strength): score function} and {strength: selected bins}, fitted on rows `use`."""
    target, w = np.where(use, fam, "real"), weights(y, use)
    path, out, kept = L1Path(X, target, w), {}, {}
    rng = np.random.default_rng(seed)
    for s in STRENGTHS:
        t = time.time()
        W, b, it, viol = path.fit(s)
        keep = np.flatnonzero((W != 0).any(1))
        kept[s] = keep
        if "L1 only" in methods:
            out["L1 only", s] = lambda Z, W=W.copy(), b=b.copy(), r=path.classes.index("real"): \
                1 - softmax(Z @ W + b)[:, r]
        t1 = time.time()
        out["L1 + refit", s] = refit(X, keep, target, w)
        if "random" in methods:
            out["random", s] = refit(X, np.sort(rng.choice(X.shape[1], len(keep), replace=False)), target, w)
        print(f"      {100 * s:4.1f}%: {len(keep):5d} bins, {it} steps (off by {100 * viol:.1f}%), "
              f"{(t1 - t) / 60:.1f} + {(time.time() - t1) / 60:.1f} min", flush=True)
    return out, kept


def load_songs(quick):
    d, held, fr = tt.load(HERE / "features_tm", quick)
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
        for who, m in (("AI", ~rreal), ("real", rreal)):
            held[f"robust {cond} | {who}"] = {k: r[k][c][m].astype(np.float32) for k in ("fp0", "fp1")}
    meta = {k: d[k] for k in ("sources", "groups", "fam")}
    n0 = d["fp0"].shape[1]
    X = np.empty((len(meta["fam"]), n0 + d["fp1"].shape[1]), np.float32)
    X[:, :n0] = d.pop("fp0")
    X[:, n0:] = d.pop("fp1")
    H = {h: np.hstack([v["fp0"], v["fp1"]]).astype(np.float32) for h, v in held.items()}
    return X, H, meta, n0


def overlap(sets, n):
    """Mean share of one fold's bins that another fold also picked, exactly and within 1 bin; and by chance."""
    ex, near, ch, chn = [], [], [], []
    for i, a in enumerate(sets):
        for j, b in enumerate(sets):
            if i != j:
                wide = np.unique(np.clip(np.concatenate([b - 1, b, b + 1]), 0, n - 1))
                ex.append(np.isin(a, b).mean()), near.append(np.isin(a, wide).mean())
                ch.append(len(b) / n), chn.append(len(wide) / n)
    return {"same bin": float(np.mean(ex)), "within 1 bin": float(np.mean(near)),
            "same bin by chance": float(np.mean(ch)), "within 1 bin by chance": float(np.mean(chn))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", action="store_true", help="bins and run time per strength only")
    ap.add_argument("--quick", type=int, default=0, help="code check on this many songs, no scores printed or saved")
    args = ap.parse_args()
    t0 = time.time()
    print("Loading ...", flush=True)
    X, H, meta, n0 = load_songs(args.quick)
    labels, groups, fam = meta["sources"], meta["groups"], meta["fam"]
    real, y = labels == "real", labels != "real"
    fams, every = sorted(set(fam[y])), np.ones(len(y), bool)
    print(f"{len(y)} songs x {X.shape[1]} bins ({(time.time() - t0) / 60:.0f} min)", flush=True)
    if args.counts:
        models(X, y, fam, every, 0)
        return
    part = PART if not args.quick else PART.with_name("l1_quick")
    part.mkdir(parents=True, exist_ok=True)
    f5 = np.asarray(joblib.load(HERE / "model_twoband.joblib")["bands"][1]["freqs"], dtype=np.float64)
    fp1 = X[:, n0:]
    bank = Bank(f5, {"train": fp1} | {h: v[:, n0:] for h, v in H.items()})
    keys = [(m, s) for s in STRENGTHS for m in METHODS]

    def stage(name, use, targets, methods=METHODS, seed=0):
        """Scores of every model on every target matrix, saved to disk so a stopped run can continue."""
        f = part / f"{name}.joblib"
        if f.exists():
            return joblib.load(f)
        print(f"  {name} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        ms, kept = models(X, y, fam, use, seed, methods)
        res = {"p": {k: {h: fn(Z()) for h, Z in targets.items()} for k, fn in ms.items()}, "kept": kept}
        joblib.dump(res, f)
        return res

    # cross-validation
    oof, boof, kept = {k: np.zeros(len(y)) for k in keys}, np.zeros(len(y)), {s: [] for s in STRENGTHS}
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, labels, groups), 1):
        use = every.copy()
        use[te] = False
        r = stage(f"fold{k}", use, {"te": lambda te=te: X[te]}, seed=k)
        for q in keys:
            oof[q][te] = r["p"][q]["te"]
        for s in STRENGTHS:
            kept[s].append(r["kept"][s])
        boof[te] = bank.share(bank.spacings(fp1, fam, use & y), use & real, "train")[te]
    full = stage("final", every, {h: (lambda h=h: H[h]) for h in H}, seed=99)
    sp = bank.spacings(fp1, fam, y)
    bheld = {h: np.max([pct(np.sort(bank.scores(s)["train"][real]), bank.scores(s)[h]) for s in sp], 0) for h in H}
    res = {"bins": X.shape[1], "models": {}, "selection": {}}
    for q in keys:
        ref = np.sort(oof[q][real])
        comb = np.maximum(pct(ref, oof[q]), boof)
        cut, jcut = float(np.quantile(oof[q][real], 0.95)), float(np.quantile(comb[real], 0.95))
        rows = {g: fam == g for g in fams} | {"ALL AI": y}
        res["models"][f"{q[0]} {100 * q[1]:g}%"] = {
            "bins": int(len(full["kept"][q[1]])),
            "cv": {g: [float(np.mean(oof[q][m] > cut)), float(np.mean(comb[m] > jcut))] for g, m in rows.items()},
            "fresh": {h: [float(np.mean(p > cut)), float(np.mean(np.maximum(pct(ref, p), bheld[h]) > jcut)),
                          int(len(p))] for h, p in full["p"][q].items()}}
    for s in STRENGTHS:
        a = full["kept"][s]
        res["selection"][f"{100 * s:g}%"] = {
            "bins, all songs": int(len(a)), "bins, per fold": [int(len(b)) for b in kept[s]],
            "share in the 1-8 kHz band": float(np.mean(a < n0)), "that band's share of all bins": n0 / X.shape[1],
            "overlap between folds": overlap(kept[s], X.shape[1])}

    # leave one family out (as model_zoo.py)
    lm = ("L1 + refit", "random")
    real_idx = np.flatnonzero(real)
    fold = np.empty(len(real_idx), int)
    for k, (_, te) in enumerate(GroupKFold(len(fams)).split(real_idx, groups=groups[real])):
        fold[te] = k
    rng = np.random.default_rng(0)
    logo, fa = {}, {}
    for i, g in enumerate(fams):
        cal = rng.permutation(real_idx[fold == i])
        set_cut, check = cal[: len(cal) // 2], cal[len(cal) // 2:]
        use = fam != g
        use[cal] = False
        gi = np.flatnonzero(fam == g)
        r = stage(f"logo_{g}", use, {"set": lambda: X[set_cut], "g": lambda: X[gi], "check": lambda: X[check]},
                  lm, seed=100 + i)
        ref_rows = real.copy()
        ref_rows[check] = False
        bs = bank.share(bank.spacings(fp1, fam, use & y), ref_rows, "train")
        for s in STRENGTHS:
            for m in lm:
                p = r["p"][m, s]
                ps = np.sort(p["set"])
                comb = lambda v, ii: np.maximum(pct(ps, v), bs[ii])  # noqa: E731
                c1, c2 = np.quantile(ps, 0.95), np.quantile(comb(p["set"], set_cut), 0.95)
                n = f"{m} {100 * s:g}%"
                logo.setdefault(n, {})[g] = [float(np.mean(p["g"] > c1)), float(np.mean(comb(p["g"], gi) > c2)), len(gi)]
                fa.setdefault(n, []).append([float(np.mean(p["check"] > c1)), float(np.mean(comb(p["check"], check) > c2))])
    for n, v in logo.items():
        c = np.array([x[2] for x in v.values()])
        v["ALL AI"] = [float(c @ [x[j] for x in v.values()] / c.sum()) for j in (0, 1)]
        v["REAL flagged"] = [float(np.mean([a[j] for a in fa[n]])) for j in (0, 1)]
        res["models"][n]["logo"] = v
    if args.quick:
        print(f"code check done ({(time.time() - t0) / 60:.0f} min); scores not shown")
        return
    report(res)
    OUT.write_text(json.dumps(res, indent=1))
    for f in part.glob("*.joblib"):
        f.unlink()
    part.rmdir()
    print(f"({(time.time() - t0) / 60:.0f} min)")


def row(r):
    fs = r["fresh"]

    def pooled(names, j):
        n = np.array([fs[x][2] for x in names])
        return float(n @ [fs[x][j] for x in names] / n.sum())
    ai = [x for x in fs if x.startswith("fresh44") and "real" not in x]
    nr = [x for x in fs if x.startswith("fresh44 real") or x in ("community", "jamendo", "mixtapes")]
    lo = r.get("logo", {}).get("ALL AI", [float("nan")] * 2)
    return {"cv": r["cv"]["ALL AI"][0], "cv+b": r["cv"]["ALL AI"][1], "f44": pooled(ai, 0), "f44+b": pooled(ai, 1),
            "logo": lo[0], "logo+b": lo[1], "real": pooled(nr, 0), "real+b": pooled(nr, 1),
            "concerts": fs["etree"][0]}


def report(res):
    zoo = json.loads((HERE / "reports" / "model_zoo.json").read_text())["family:raw:1"]
    base = row(zoo)
    print(f"\n{'':18s}{'bins':>7s}" + "".join(f"{c:>9s}" for c in base) + "   (+b = with the spacing bank)")
    print(f"{'all bins (L2)':18s}{res['bins']:7d}" + "".join(f"{100 * v:8.1f}%" for v in base.values()))
    passed = []
    for n, r in res["models"].items():
        a = row(r)
        print(f"{n:18s}{r['bins']:7d}" + "".join(f"{100 * v:8.1f}%" for v in a.values()))
        if n.startswith("L1 + refit"):
            ok = {"at most half of the bins": r["bins"] <= res["bins"] / 2,
                  "(1) with the bank": all(a[k] >= base[k] - 0.01 for k in ("cv+b", "f44+b", "logo+b")),
                  "(2) classifier alone": all(a[k] >= base[k] - 0.01 for k in ("cv", "logo")),
                  "(3) real songs": a["real+b"] <= 0.06 and a["real+b"] <= base["real+b"] + 0.005}
            r["checks"] = {k: bool(v) for k, v in ok.items()}
            if all(ok.values()):
                passed.append((r["bins"], n))
    res["baseline"] = base
    res["verdict"] = min(passed)[1] if passed else "all bins stay"
    print()
    for n, r in res["models"].items():
        if "checks" in r:
            print(f"{n}: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in r["checks"].items()))
    for s, v in res["selection"].items():
        o = v["overlap between folds"]
        print(f"selection at {s}: {v['bins, all songs']} bins, {100 * v['share in the 1-8 kHz band']:.0f}% in 1-8 kHz "
              f"({100 * v['that band' + chr(39) + 's share of all bins']:.0f}% of all bins); two folds agree on "
              f"{100 * o['same bin']:.0f}% (chance {100 * o['same bin by chance']:.0f}%), within 1 bin "
              f"{100 * o['within 1 bin']:.0f}% (chance {100 * o['within 1 bin by chance']:.0f}%)")
    print(f"Verdict: {res['verdict']}")


if __name__ == "__main__":
    main()
