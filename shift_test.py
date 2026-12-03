r"""Idea 3b: a classifier that a small speed change cannot fool (log-frequency fakeprint, best shift).

A speed change by a factor s moves every frequency f to s*f. On a log-frequency axis that is a plain shift by
log(s), the same at every frequency. So: put both fakeprints on one log-frequency grid (step 2.5e-4 in ln f, i.e.
0.025%; area-preserving resampling, so thin peaks keep their weight), train the usual per-family logistic regression
on it, and at test time score the song at every shift within +-3.5% (one grid step apart, both bands shifted
together) and keep the highest P(AI). A song played 3% faster then gets the score it would get at its real speed.
(Shifting the weights instead of the song gives the same numbers and needs no copies.) The price: real songs also
get their best shift, so they score higher too; the cut-off (5% of real songs, out of fold) absorbs that.

Compared, all with the spacing bank as today ("classifier or bank", one cut-off flagging 5% of real training songs):
  L0   log grid, no shift (does the resampling alone cost anything?)
  S3   log grid, best shift within +-3.5%  <- the candidate
  S7   best shift within +-7% (covers a one-semitone pitch shift, 5.9%; for information only)
and S3 without the bank. The default, B, is not re-run: its numbers are speed_test.py's (same songs, same folds,
same tests; reports\speed_test.json).

Tests as speed_test.py: 5-fold cv grouped by artist; the final model on fresh44, the 1,077 new real songs, live
concerts (etree, held out) and the robustness songs (speed +-1/3%, pitch +-1 st, tempo, MP3, Ogg, EQ, noise). Also,
for information only, fresh_test.py's songs (median over each song's windows, as predict) - that set has been used
once already.

Rule fixed before running (speed_test.py's rule): S3 + bank replaces B as the default if, on songs never trained on,
  (1) it catches at least 20 points more of the speed-changed AI songs (mean of -3, -1, +1, +3%),
  (2) it catches at most 1 point fewer of fresh44's AI songs,
  (3) it flags at most 6% of the never-used real songs (fresh44 real + new real) and at most 0.5 points more than B,
  (4) it catches at most 1 point fewer AI songs in cv.
If it passes (1) and (3) but not (2) or (4), it becomes an option, not the default.

  python -I shift_test.py      # ~1 h; reports\shift_test.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import temporal_test as tt  # noqa: E402
from family_bank_test import Bank, pct  # noqa: E402
from model_zoo import weights  # noqa: E402

HERE = Path(__file__).resolve().parent
STEP = 2.5e-4
R3, R7 = int(np.ceil(np.log(1.035) / STEP)), int(np.ceil(np.log(1.07) / STEP))
tt.SKIP = {"tstd0", "tstd1", "tco0", "tco1", "shape0", "shape1", "stereo"}


def log_matrix(f):
    """Sparse matrix taking a fakeprint on the uniform grid f to the log grid: mean value over each log bin
    (area-preserving: the difference of the running integral at the bin edges)."""
    h = f[1] - f[0]
    lo, hi = f[0] - h / 2, f[-1] + h / 2
    edges = lo * np.exp(np.arange(0, np.log(hi / lo), STEP))
    rows, cols, vals = [], [], []
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1]
        i0, i1 = int((a - lo) // h), min(len(f) - 1, int((b - lo) // h))
        for i in range(i0, i1 + 1):
            left, right = lo + i * h, lo + (i + 1) * h
            w = (min(b, right) - max(a, left)) / (b - a)
            if w > 0:
                rows.append(i), cols.append(k), vals.append(w)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(f), len(edges) - 1), dtype=np.float32)


class Logger:
    def __init__(self, n0, m0, m1):
        self.n0, self.m0, self.m1 = n0, m0, m1

    def __call__(self, X):
        """Linear [fp0 | fp1] rows -> log-grid [fp0 | fp1] rows."""
        X = np.asarray(X, np.float32)
        return np.hstack([X[:, :self.n0] @ self.m0, X[:, self.n0:] @ self.m1]).astype(np.float32)


def fit(XL, fam, y, use):
    m = LogisticRegression(C=1.0, max_iter=5000).fit(XL, np.where(use, fam, "real"), sample_weight=weights(y, use))
    return m


def shift_scores(m, XL, n0l):
    """P(AI) at shift 0, best over +-R3 and best over +-R7 log steps (both bands shifted together)."""
    W, b = m.coef_.astype(np.float32), m.intercept_.astype(np.float32)
    r = list(m.classes_).index("real")
    W0, W1 = W[:, :n0l], W[:, n0l:]
    out = np.zeros((3, len(XL)), np.float32)
    for t in range(-R7, R7 + 1):
        # score of the song moved by t steps = weights moved by -t steps
        Wt = np.zeros_like(W)
        for part, off in ((W0, 0), (W1, n0l)):
            n = part.shape[1]
            if t >= 0:
                Wt[:, off + t: off + n] = part[:, : n - t]
            else:
                Wt[:, off: off + n + t] = part[:, -t:]
        z = XL @ Wt.T + b
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        p = 1 - e[:, r] / e.sum(1)
        if t == 0:
            out[0] = p
        if abs(t) <= R3:
            np.maximum(out[1], p, out=out[1])
        np.maximum(out[2], p, out=out[2])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "reports" / "shift_test.json"))
    args = ap.parse_args()
    t0 = time.time()
    b = joblib.load(HERE / "model_twoband.joblib")
    f0 = np.asarray(b["bands"][0]["freqs"], np.float64)
    f1 = np.asarray(b["bands"][1]["freqs"], np.float64)
    m0, m1 = log_matrix(f0), log_matrix(f1)
    to_log = Logger(len(f0), m0, m1)
    n0l = m0.shape[1]
    print(f"log grid: {m0.shape[1]} + {m1.shape[1]} bins; shifts +-{R3} (3.5%) / +-{R7} (7%) steps", flush=True)

    print("Loading ...", flush=True)
    d, hold, fr = tt.load(HERE / "features_tm", args.quick)
    held = {"live concerts (etree)": hold["etree"]}
    src = fr["sources"].astype(str)
    for s in sorted(set(src)):
        held[f"fresh44 {s}"] = {k: fr[k][src == s] for k in ("fp0", "fp1")}
    for p in sorted((HERE / "features_tm" / "newreal").glob("*.npz")):
        x = np.load(p)
        ok = x["src_sr"] >= 44100
        held[f"new real {p.stem}"] = {k: x[k][ok] for k in ("fp0", "fp1")}
    r = np.load(HERE / "features_hq" / "unseen" / "robust.npz")
    rreal = np.char.startswith(r["sources"].astype(str), "real")
    for c, cond in enumerate(r["conditions"].astype(str)):
        for who, m in (("AI", ~rreal), ("real", rreal)):
            held[f"robust {cond} | {who}"] = {"fp0": r["fp0"][c][m], "fp1": r["fp1"][c][m]}
    song_of = {}
    for p in sorted((HERE / "features_tm" / "fresh_test").glob("*.npz")):  # windows; median per song later
        x = np.load(p)
        h = f"fresh_test {p.stem} (used once)"
        held[h] = {"fp0": x["fps"][:, :len(f0)], "fp1": x["fps"][:, len(f0):]}
        song_of[h] = np.repeat(np.arange(len(x["n_windows"])), x["n_windows"])
    del r, fr, hold

    hl, sets = {}, {}
    for h, v in held.items():
        hl[h] = to_log(np.hstack([v["fp0"], v["fp1"]]))
        sets[h] = np.asarray(v["fp1"], np.float32)
    labels, groups, fam = d["sources"], d["groups"], d["fam"]
    real, y = labels == "real", labels != "real"
    fp1 = d["fp1"].astype(np.float32)
    XL = np.vstack([to_log(np.hstack([d["fp0"][i:i + 2000], d["fp1"][i:i + 2000]]))
                    for i in range(0, len(y), 2000)])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(fp1, labels, groups))
    del d
    sets["train"] = fp1
    bank = Bank(f1, sets)
    print(f"{len(y)} training songs, {XL.shape[1]} log features ({XL.nbytes / 1e9:.1f} GB); "
          f"{(time.time() - t0) / 60:.0f} min", flush=True)

    oof, boof = np.zeros((3, len(y)), np.float32), np.zeros(len(y))
    for k, (_, te) in enumerate(folds, 1):
        print(f"fold {k} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        use = np.ones(len(y), bool)
        use[te] = False
        m = fit(XL, fam, y, use)
        oof[:, te] = shift_scores(m, XL[te], n0l)
        sp = bank.spacings(fp1, fam, use & y)
        boof[te] = bank.share(sp, use & real, "train")[te]
    names = ("L0", "S3", "S7")
    refs = [np.sort(oof[j][real]) for j in range(3)]
    comb = [np.maximum(pct(refs[j], oof[j]), boof) for j in range(3)]
    cuts = [float(np.quantile(c[real], 0.95)) for c in comb]
    cut_alone = float(np.quantile(oof[1][real], 0.95))

    def flags(scores, bsh):
        out = {n: np.maximum(pct(refs[j], scores[j]), bsh) > cuts[j] for j, n in enumerate(names)}
        out["S3 alone"] = scores[1] > cut_alone
        return out
    cols = list(names) + ["S3 alone"]
    res = {"cv": {}, "fresh": {}, "cut-offs": dict(zip(names, cuts), **{"S3 alone": cut_alone})}
    fl = flags(oof, boof)
    for g in sorted(set(fam[y])) + ["ALL AI", "REAL"]:
        m = y if g == "ALL AI" else real if g == "REAL" else fam == g
        res["cv"][g] = [float(fl[c][m].mean()) for c in cols]

    print(f"final model ({(time.time() - t0) / 60:.0f} min)", flush=True)
    m = fit(XL, fam, y, np.ones(len(y), bool))
    sp = bank.spacings(fp1, fam, y)
    for h, xl in hl.items():
        sc, bsh = shift_scores(m, xl, n0l), bank.share(sp, real, h)
        if h in song_of:  # predict: median over a song's windows, of the classifier and of the bank share
            g = song_of[h]
            sc = np.array([[np.median(s[g == i]) for i in range(g.max() + 1)] for s in sc])
            bsh = np.array([np.median(bsh[g == i]) for i in range(g.max() + 1)])
        f_ = flags(sc, bsh)
        res["fresh"][h] = [float(f_[c].mean()) for c in cols] + [int(len(bsh))]

    fr_ = res["fresh"]

    def pooled(names_, j):
        n = np.array([fr_[x][-1] for x in names_])
        return float(n @ [fr_[x][j] for x in names_] / n.sum())
    ai44 = [h for h in fr_ if h.startswith("fresh44") and "real" not in h]
    real_new = [h for h in fr_ if h.startswith("fresh44 real") or h.startswith("new real")]
    speed = [f"robust speed {s} | AI" for s in ("-3%", "-1%", "+1%", "+3%")]
    pitch = [f"robust pitch {s} st | AI" for s in ("-1", "+1")]
    summ = {"B (speed_test.json)": json.loads((HERE / "reports" / "speed_test.json").read_text())["summary"]["B"]}
    for j, c in enumerate(cols):
        summ[c] = {"cv AI": res["cv"]["ALL AI"][j], "cv real": res["cv"]["REAL"][j],
                   "fresh44 AI": pooled(ai44, j), "never-used real": pooled(real_new, j),
                   "live concerts": fr_["live concerts (etree)"][j],
                   "speed AI (mean)": float(np.mean([fr_[x][j] for x in speed])),
                   "pitch AI (mean)": float(np.mean([fr_[x][j] for x in pitch])),
                   "speed real (mean)": float(np.mean([fr_[x.replace("| AI", "| real")][j] for x in speed]))}
    res["summary"] = summ
    a, c = summ["B (speed_test.json)"], summ["S3"]
    checks = {"(1) speed +20": c["speed AI (mean)"] >= a["speed AI (mean)"] + 0.20,
              "(2) fresh44 -1 at most": c["fresh44 AI"] >= a["fresh44 AI"] - 0.01,
              "(3) real <= 6% and +0.5 at most": c["never-used real"] <= 0.06
              and c["never-used real"] <= a["never-used real"] + 0.005,
              "(4) cv -1 at most": c["cv AI"] >= a["cv AI"] - 0.01}
    res["checks"] = checks
    res["verdict"] = "default" if all(checks.values()) else \
        "option" if checks["(1) speed +20"] and checks["(3) real <= 6% and +0.5 at most"] else "not used"

    print(f"\n{'':40s}" + "".join(f"{c:>10s}" for c in cols))
    for g, v in res["cv"].items():
        print(f"cv {g:37s}" + "".join(f"{100 * x:9.1f}%" for x in v))
    for h, v in fr_.items():
        print(f"{h:40s}" + "".join(f"{100 * x:9.1f}%" for x in v[:-1]) + f"  ({v[-1]})")
    print()
    for k in summ["S3"]:
        print(f"{k:24s}" + "".join(f"{100 * summ[n].get(k, float('nan')):9.1f}%" for n in summ) + "   (" +
              ", ".join(summ) + ")")
    print("\nS3 + bank: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in checks.items())
          + f" -> {res['verdict']}")
    print(f"({(time.time() - t0) / 60:.0f} min)")
    if not args.quick:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
