r"""Speed-proof classifier by training on speed-changed copies (data augmentation).

A 1% speed change breaks the default detector B (per-family LR + spacing bank): about 2% of speed-changed AI songs
are caught (robust_test.py). Two fixes that act at scoring time failed (speed_test.py: undo the speed change;
shift_test.py: best shift), because real songs then also get "corrected" and the cut-off rises. This test lets the
model learn instead: every training song gets one extra copy at a random speed, so the classifier sees each
family's comb at many positions, and sees real songs at many speeds too.

A speed change by s moves every frequency f to s*f. So a copy is made from the stored fakeprints with no audio:
copy(f) = original(f / s) (linear interpolation, 0 outside the band, each band scaled back to a maximum of 1 as
fakeprint.py does). Checked before writing this test on the 220 robustness songs, which exist both clean and
really speed-changed (-3, -1, +1, +3%): the simulated copy matches the real speed-changed fakeprint far better than
the unchanged one (median correlation 0.34-0.66 against 0.00-0.10).

Speeds: log-uniform between -3.5% and +3.5% (covers the +-3% of the robustness test), one copy per song, seed 0.
Copies get the label of their song (family or real); real vs AI balanced as usual. The spacing bank stays as it is.

Compared, both "classifier or bank", one cut-off flagging 5% of the real training songs (out of fold):
  B   today's default: per-family LR (raw, C=1) on the songs as they are (re-fitted here as a check)
  A   the same LR trained on the songs + their speed-changed copies   <- the candidate
and both classifiers alone, for information.
Tests as speed_test.py: 5-fold cv grouped by artist (copies only of the training songs of each fold); the final
models on fresh44, the 1,077 new real songs, live concerts (etree, held out) and the robustness songs (every
condition: speed +-1/3%, pitch +-1 st, tempo, MP3, Ogg, EQ, noise). For information only: cv songs with a simulated
speed change of -3, -1, +1, +3% (the bank scored on the simulated copies too).

Rule fixed before running (speed_test.py's rule): A + bank replaces B as the default if, on songs never trained on,
  (1) it catches at least 20 points more of the speed-changed AI songs (mean of -3, -1, +1, +3%),
  (2) it catches at most 1 point fewer of fresh44's AI songs,
  (3) it flags at most 6% of the never-used real songs (fresh44 real + new real) and at most 0.5 points more than B,
  (4) it catches at most 1 point fewer AI songs in cv.
If it passes (1) and (3) but not (2) or (4), it becomes an option, not the default. B's numbers are the ones
re-fitted here (they should match speed_test.json's B).

  python -I speedaug_test.py --quick 3000     # code check, no scores shown or saved
  python -I speedaug_test.py                  # ~1.5-2 h; reports\speedaug_test.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import temporal_test as tt  # noqa: E402
from family_bank_test import Bank, pct  # noqa: E402
from model_zoo import fit_score  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "speedaug_test.json"
SPAN = 0.035
SIM = (0.97, 0.99, 1.01, 1.03)
tt.SKIP |= {"tstd0", "tstd1", "tco0", "tco1", "shape0", "shape1", "stereo"}


def speed_copy(fp, f, s):
    """Rows of one band's fakeprints as they would look after a speed change by s (one factor per row)."""
    out = np.zeros(fp.shape, np.float32)
    for i in range(len(fp)):
        row = np.interp(f / s[i], f, fp[i], left=0.0, right=0.0)
        top = row.max()
        out[i] = row / top if top > 0 else row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    b = joblib.load(HERE / "model_twoband.joblib")
    f0 = np.asarray(b["bands"][0]["freqs"], np.float64)
    f1 = np.asarray(b["bands"][1]["freqs"], np.float64)
    n0 = len(f0)

    print("Loading ...", flush=True)
    d, hold, fr = tt.load(HERE / "features_tm", args.quick)
    held = {"live concerts (etree)": {k: hold["etree"][k] for k in ("fp0", "fp1")}}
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
            held[f"robust {cond} | {who}"] = {k: r[k][c][m] for k in ("fp0", "fp1")}
    del r, fr, hold

    labels, groups, fam = d["sources"], d["groups"], d["fam"]
    real, y = labels == "real", labels != "real"
    n = len(y)
    # rows 0..n-1: the songs; rows n..2n-1: one speed-changed copy of each
    speeds = np.exp(np.random.default_rng(0).uniform(np.log(1 - SPAN), np.log(1 + SPAN), n))
    X = np.empty((2 * n, n0 + len(f1)), np.float32)
    X[:n, :n0], X[:n, n0:] = d.pop("fp0"), d.pop("fp1")
    X[n:, :n0] = speed_copy(X[:n, :n0], f0, speeds)
    X[n:, n0:] = speed_copy(X[:n, n0:], f1, speeds)
    X0 = X[:n]
    y2, fam2 = np.r_[y, y], np.r_[fam, fam]
    fp1 = X0[:, n0:].copy()
    sets = {"train": fp1}
    hx = {}
    for h, v in held.items():
        hx[h] = np.hstack([v["fp0"], v["fp1"]]).astype(np.float32)
        sets[h] = hx[h][:, n0:]
    bank = Bank(f1, sets)
    print(f"{n} training songs + {n} speed-changed copies ({X.nbytes / 1e9:.1f} GB); "
          f"{(time.time() - t0) / 60:.0f} min", flush=True)

    def sim_rows(rows, s):
        """Training rows `rows`, all changed by speed s."""
        ss = np.full(len(rows), s)
        return np.hstack([speed_copy(X0[rows, :n0], f0, ss), speed_copy(X0[rows, n0:], f1, ss)])

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X0, labels, groups))
    names = ("B", "A")
    oof, boof = np.zeros((2, n)), np.zeros(n)
    soof, sboof = np.zeros((2, len(SIM), n)), np.zeros((len(SIM), n))
    for k, (_, te) in enumerate(folds, 1):
        print(f"fold {k} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        use = np.ones(n, bool)
        use[te] = False
        fs = [fit_score("family", 1.0, X0, y, fam, use), fit_score("family", 1.0, X, y2, fam2, np.r_[use, use])]
        sp = bank.spacings(fp1, fam, use & y)
        boof[te] = bank.share(sp, use & real, "train")[te]
        for j, f in enumerate(fs):
            oof[j, te] = f(X0[te])
        for i, s in enumerate(SIM):
            Z = sim_rows(te, s)
            bank.sets["sim"] = Z[:, n0:]
            sboof[i, te] = np.max([pct(np.sort(bank.scores(q)["train"][use & real]), bank.scores(q)["sim"])
                                   for q in sp], 0)
            for q in list(bank.cache):
                bank.cache[q].pop("sim", None)
            for j, f in enumerate(fs):
                soof[j, i, te] = f(Z)
        del bank.sets["sim"]

    refs = [np.sort(oof[j][real]) for j in range(2)]
    comb = [np.maximum(pct(refs[j], oof[j]), boof) for j in range(2)]
    cuts = [float(np.quantile(c[real], 0.95)) for c in comb]
    alone = [float(np.quantile(oof[j][real], 0.95)) for j in range(2)]
    cols = ("B", "A", "B alone", "A alone")

    def flags(p, bsh):
        """p: (2, rows) classifier scores; bsh: bank shares -> {column: flagged}."""
        out = {nm: np.maximum(pct(refs[j], p[j]), bsh) > cuts[j] for j, nm in enumerate(names)}
        out |= {f"{nm} alone": p[j] > alone[j] for j, nm in enumerate(names)}
        return out
    res = {"cv": {}, "cv simulated speed": {}, "fresh": {}, "cut-offs": {"with bank": cuts, "alone": alone},
           "speeds": [1 - SPAN, 1 + SPAN]}
    fl = flags(oof, boof)
    for g in sorted(set(fam[y])) + ["ALL AI", "REAL"]:
        m = y if g == "ALL AI" else real if g == "REAL" else fam == g
        res["cv"][g] = [float(fl[c][m].mean()) for c in cols]
    for i, s in enumerate(SIM):
        fl = flags(soof[:, i], sboof[i])
        res["cv simulated speed"][f"{100 * (s - 1):+.0f}%"] = {
            "AI": [float(fl[c][y].mean()) for c in cols], "real": [float(fl[c][real].mean()) for c in cols]}

    print(f"final models ({(time.time() - t0) / 60:.0f} min)", flush=True)
    every = np.ones(n, bool)
    fs = [fit_score("family", 1.0, X0, y, fam, every), fit_score("family", 1.0, X, y2, fam2, np.r_[every, every])]
    sp = bank.spacings(fp1, fam, y)
    for h, xh in hx.items():
        f_ = flags(np.array([f(xh) for f in fs]), bank.share(sp, real, h))
        res["fresh"][h] = [float(f_[c].mean()) for c in cols] + [int(len(xh))]

    fr_ = res["fresh"]

    def pooled(hs, j):
        m = np.array([fr_[x][-1] for x in hs])
        return float(m @ [fr_[x][j] for x in hs] / m.sum())
    ai44 = [h for h in fr_ if h.startswith("fresh44") and "real" not in h]
    real_new = [h for h in fr_ if h.startswith("fresh44 real") or h.startswith("new real")]
    speed = [f"robust speed {s} | AI" for s in ("-3%", "-1%", "+1%", "+3%")]
    pitch = [f"robust pitch {s} st | AI" for s in ("-1", "+1")]
    summ = {}
    for j, c in enumerate(cols):
        summ[c] = {"cv AI": res["cv"]["ALL AI"][j], "cv real": res["cv"]["REAL"][j],
                   "fresh44 AI": pooled(ai44, j), "never-used real": pooled(real_new, j),
                   "live concerts": fr_["live concerts (etree)"][j],
                   "speed AI (mean)": float(np.mean([fr_[x][j] for x in speed])),
                   "speed real (mean)": float(np.mean([fr_[x.replace("| AI", "| real")][j] for x in speed])),
                   "pitch AI (mean)": float(np.mean([fr_[x][j] for x in pitch])),
                   "cv simulated speed AI (mean)": float(np.mean([v["AI"][j] for v in
                                                                  res["cv simulated speed"].values()])),
                   "cv simulated speed real (mean)": float(np.mean([v["real"][j] for v in
                                                                    res["cv simulated speed"].values()]))}
    res["summary"] = summ
    a, c = summ["B"], summ["A"]
    checks = {"(1) speed +20": c["speed AI (mean)"] >= a["speed AI (mean)"] + 0.20,
              "(2) fresh44 -1 at most": c["fresh44 AI"] >= a["fresh44 AI"] - 0.01,
              "(3) real <= 6% and +0.5 at most": c["never-used real"] <= 0.06
              and c["never-used real"] <= a["never-used real"] + 0.005,
              "(4) cv -1 at most": c["cv AI"] >= a["cv AI"] - 0.01}
    res["checks"] = checks
    res["verdict"] = "default" if all(checks.values()) else \
        "option" if checks["(1) speed +20"] and checks["(3) real <= 6% and +0.5 at most"] else "not used"
    if args.quick:
        print(f"code check done ({(time.time() - t0) / 60:.0f} min); scores not shown")
        return

    print(f"\n{'':40s}" + "".join(f"{c:>10s}" for c in cols))
    for g, v in res["cv"].items():
        print(f"cv {g:37s}" + "".join(f"{100 * x:9.1f}%" for x in v))
    for s, v in res["cv simulated speed"].items():
        for who in ("AI", "real"):
            print(f"cv simulated {s} {who:22s}" + "".join(f"{100 * x:9.1f}%" for x in v[who]))
    for h, v in fr_.items():
        print(f"{h:40s}" + "".join(f"{100 * x:9.1f}%" for x in v[:-1]) + f"  ({v[-1]})")
    print()
    for k in summ["A"]:
        print(f"{k:32s}" + "".join(f"{100 * summ[nm][k]:9.1f}%" for nm in cols))
    print("\nA + bank: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in checks.items())
          + f" -> {res['verdict']}")
    print(f"({(time.time() - t0) / 60:.0f} min)")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
