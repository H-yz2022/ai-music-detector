r"""Speed-proof check: undo a small speed change before scoring.

A speed change by a factor s moves every frequency f to s*f, so the comb that AI generators leave moves from the
generator's spacing to s times it. The classifier (which learned exact peak positions) and the spacing bank (which
only looks within +-0.3% of each known spacing) both miss it: about 5% of AI songs played 1% faster are caught.

The fix tried here: every song already has its strongest comb (precise_comb: best spacing and how clearly it
repeats, per band). If that comb is clear (above the 5%-of-real-songs comb cut-off of its band) and its spacing is
within 7% of a known generator spacing (the bank; also half or double it) but not within 0.3% (then nothing moved),
take s = found / known, stretch both fakeprints back by 1/s, and score the corrected fakeprints with the same
classifier and bank. 7% also covers a pitch shift of one semitone (5.9%). Songs with no clear comb are unchanged.

Rules compared (all "classifier or bank", cut-offs flagging 5% of real training songs):
  B         today's default, on the fakeprints as they are
  B speed   the same, on the corrected fakeprints (real songs' references corrected the same way), one cut-off
  B split   corrected songs: the classifier alone on the corrected fakeprints, with a cut-off from the corrected
            real songs only; all other songs: B, with a cut-off from the other real songs (5% of each group
            flagged). Added after a quick 2,000-song run: one shared cut-off rose for everyone (about 5% of real
            songs have a clear comb near a known spacing; once "corrected" they score higher), costing about 4
            points on AI songs with no speed change; and the bank cannot be used inside the corrected group, since
            correcting a real song lines its comb up with the bank exactly (its bank share hits 1.0 for over 5% of
            the corrected real training songs, so no cut-off works).
Model: per-family logistic regression, raw, C=1 (the default). Tests as model_zoo.py: 5-fold cv (groups by artist),
then the final model on fresh44, the 1,077 new real songs, live concerts (etree, held out) and the robustness songs
(every condition: speed +-1/3%, pitch +-1 st, tempo, MP3, Ogg, EQ, noise). The rescaling uses the shipped bank's
spacings (architecture constants such as 44,100 / 256, so nothing is learned from the test songs).

Rule fixed before running (the same for "B speed" and "B split"): it replaces B as the default if, on songs never trained on,
  (1) it catches at least 20 points more of the speed-changed AI songs (mean of -3, -1, +1, +3%),
  (2) it catches at most 1 point fewer of fresh44's AI songs,
  (3) it flags at most 6% of the never-used real songs (fresh44 real + new real) and at most 0.5 points more than B,
  (4) it catches at most 1 point fewer AI songs in cv.
If it passes (1) and (3) but not (2) or (4), it becomes an option (`predict --speed`), not the default.

  python -I speed_test.py      # reports\speed_test.json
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
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import fakeprint as fpm  # noqa: E402
import temporal_test as tt  # noqa: E402
from family_bank_test import Bank, pct  # noqa: E402
from model_zoo import fit_score  # noqa: E402

HERE = Path(__file__).resolve().parent
WIDE, NARROW = 0.07, 0.003
tt.SKIP = {"tstd0", "tstd1", "tco0", "tco1", "shape0", "shape1", "stereo"}


def speed_of(x, cuts, bank_sp):
    """Speed factor per song (1 = left as it is) from its strongest comb, as in the docstring."""
    r0, r1 = x["sharp0"] / cuts[0], x["sharp1"] / cuts[1]
    found = np.where(r0 >= r1, x["spacing0"], x["spacing1"])
    clear = np.maximum(r0, r1) >= 1
    ref = np.array([k * s for s in bank_sp for k in (0.5, 1.0, 2.0)])
    s = np.ones(len(found))
    for i in np.flatnonzero(clear & np.isfinite(found) & (found > 0)):
        r = found[i] / ref
        j = int(np.argmin(np.abs(np.log(r))))
        if NARROW < abs(r[j] - 1) <= WIDE:
            s[i] = r[j]
    return s


def rescale(fp, f, s):
    """Stretch each row back: corrected(f) = observed(s * f)."""
    out = fp.astype(np.float32, copy=True)
    for i in np.flatnonzero(s != 1):
        out[i] = np.interp(s[i] * f, f, fp[i])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "reports" / "speed_test.json"))
    args = ap.parse_args()
    t0 = time.time()
    b = joblib.load(HERE / "model_twoband.joblib")
    f0 = np.asarray(b["bands"][0]["freqs"], np.float64)
    f1 = np.asarray(b["bands"][1]["freqs"], np.float64)
    cuts, bank_sp = b["comb_cutoffs"], [float(x) for x in b["bank"]["spacings"]]
    keys = ("fp0", "fp1", "sharp0", "sharp1", "spacing0", "spacing1")

    print("Loading ...", flush=True)
    d, hold, fr = tt.load(HERE / "features_tm", args.quick)
    held = {"live concerts (etree)": {k: hold["etree"][k] for k in keys}}
    src = fr["sources"].astype(str)
    for s in sorted(set(src)):
        held[f"fresh44 {s}"] = {k: fr[k][src == s] for k in keys}
    for p in sorted((HERE / "features_tm" / "newreal").glob("*.npz")):
        x = np.load(p)
        ok = x["src_sr"] >= 44100
        held[f"new real {p.stem}"] = {k: x[k][ok] for k in keys}
    r = np.load(HERE / "features_hq" / "unseen" / "robust.npz")
    rreal = np.char.startswith(r["sources"].astype(str), "real")
    for c, cond in enumerate(r["conditions"].astype(str)):
        for who, m in (("AI", ~rreal), ("real", rreal)):
            held[f"robust {cond} | {who}"] = {k: (r[k][c][m].astype(np.float32) if k.startswith("fp") else r[k][c][m])
                                              for k in keys}
    del r, fr, hold

    labels, groups, fam = d["sources"], d["groups"], d["fam"]
    real, y = labels == "real", labels != "real"
    s_tr = speed_of(d, cuts, bank_sp)
    moved = np.flatnonzero(s_tr != 1)
    print(f"{len(y)} training songs; corrected (clear comb near a known spacing): real "
          f"{100 * np.mean(s_tr[real] != 1):.1f}%, AI {100 * np.mean(s_tr[y] != 1):.1f}%", flush=True)
    X0 = np.hstack([d["fp0"], d["fp1"]]).astype(np.float32)
    Xm = np.hstack([rescale(d["fp0"][moved], f0, s_tr[moved]), rescale(d["fp1"][moved], f1, s_tr[moved])])
    fp1, fp1c = d["fp1"].astype(np.float32), None
    fp1c = fp1.copy()
    fp1c[moved] = Xm[:, len(f0):]
    del d
    sets = {"train": fp1, "train speed": fp1c}
    hx, hs, hm = {}, {}, {}
    for h, v in held.items():
        s = speed_of(v, cuts, bank_sp)
        c0, c1 = rescale(v["fp0"], f0, s), rescale(v["fp1"], f1, s)
        hx[h] = (np.hstack([v["fp0"], v["fp1"]]).astype(np.float32), np.hstack([c0, c1]))
        sets[h], sets[h + " speed"], hs[h] = v["fp1"].astype(np.float32), c1, float(np.mean(s != 1))
        hm[h] = s != 1
    bank = Bank(f1, sets)

    def corrected(Xrows, rows):
        """X0 rows `rows` with the corrected rows swapped in."""
        out = Xrows.copy()
        pos = {j: k for k, j in enumerate(moved)}
        for a, i in enumerate(rows):
            if i in pos:
                out[a] = Xm[pos[i]]
        return out

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X0, labels, groups))
    oof, oofc, boof, boofc = (np.zeros(len(y)) for _ in range(4))
    for k, (_, te) in enumerate(folds, 1):
        print(f"fold {k} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        use = np.ones(len(y), bool)
        use[te] = False
        f = fit_score("family", 1.0, X0, y, fam, use)
        oof[te], oofc[te] = f(X0[te]), f(corrected(X0[te], te))
        sp = bank.spacings(fp1, fam, use & y)
        boof[te] = bank.share(sp, use & real, "train")[te]
        boofc[te] = np.max([pct(np.sort(bank.scores(s)["train speed"][use & real]),
                                bank.scores(s)["train speed"][te]) for s in sp], 0)

    def rule(p, bsh, ref):
        return np.maximum(pct(ref, p), bsh)
    ref, refc = np.sort(oof[real]), np.sort(oofc[real])
    comb, combc = rule(oof, boof, ref), rule(oofc, boofc, refc)
    cut, cutc = float(np.quantile(comb[real], 0.95)), float(np.quantile(combc[real], 0.95))
    mv = s_tr != 1
    cut_u, cut_m = float(np.quantile(comb[real & ~mv], 0.95)), float(np.quantile(oofc[real & mv], 0.95))
    print(f"cut-offs: B {cut:.4f}, B speed {cutc:.4f}, B split {cut_u:.4f} / corrected P(AI) > {cut_m:.4f} "
          f"({int((real & mv).sum())} corrected real training songs)", flush=True)

    def split(c_base, p_corr, m):
        return np.where(m, p_corr > cut_m, c_base > cut_u)
    res = {"cv": {}, "fresh": {}, "corrected share": hs,
           "train corrected share": {"real": float(np.mean(s_tr[real] != 1)), "AI": float(np.mean(s_tr[y] != 1))}}
    for g in sorted(set(fam[y])) + ["ALL AI", "REAL"]:
        m = y if g == "ALL AI" else real if g == "REAL" else fam == g
        res["cv"][g] = [float(np.mean(comb[m] > cut)), float(np.mean(combc[m] > cutc)),
                        float(np.mean(split(comb, oofc, mv)[m]))]

    print(f"final model ({(time.time() - t0) / 60:.0f} min)", flush=True)
    f = fit_score("family", 1.0, X0, y, fam, np.ones(len(y), bool))
    sp = bank.spacings(fp1, fam, y)
    for h, (xa, xc) in hx.items():
        ba = bank.share(sp, real, h)
        bc = np.max([pct(np.sort(bank.scores(s)["train speed"][real]), bank.scores(s)[h + " speed"]) for s in sp], 0)
        pc = f(xc)
        ca, cc = rule(f(xa), ba, ref), rule(pc, bc, refc)
        res["fresh"][h] = [float(np.mean(ca > cut)), float(np.mean(cc > cutc)),
                           float(np.mean(split(ca, pc, hm[h]))), int(len(xa))]

    fr_ = res["fresh"]

    def pooled(names, j):
        n = np.array([fr_[x][-1] for x in names])
        return float(n @ [fr_[x][j] for x in names] / n.sum())
    ai44 = [h for h in fr_ if h.startswith("fresh44") and "real" not in h]
    real_new = [h for h in fr_ if h.startswith("fresh44 real") or h.startswith("new real")]
    speed = [f"robust speed {s} | AI" for s in ("-3%", "-1%", "+1%", "+3%")]
    pitch = [f"robust pitch {s} st | AI" for s in ("-1", "+1")]
    summ = {}
    for j, name in ((0, "B"), (1, "B speed"), (2, "B split")):
        summ[name] = {"cv AI": res["cv"]["ALL AI"][j], "cv real": res["cv"]["REAL"][j],
                      "fresh44 AI": pooled(ai44, j), "never-used real": pooled(real_new, j),
                      "live concerts": fr_["live concerts (etree)"][j],
                      "speed AI (mean)": float(np.mean([fr_[x][j] for x in speed])),
                      "pitch AI (mean)": float(np.mean([fr_[x][j] for x in pitch])),
                      "speed real (mean)": float(np.mean([fr_[x.replace("| AI", "| real")][j] for x in speed]))}
    res["summary"] = summ
    a = summ["B"]
    res["checks"], res["verdict"] = {}, {}
    for name in ("B speed", "B split"):
        c = summ[name]
        checks = {"(1) speed +20": c["speed AI (mean)"] >= a["speed AI (mean)"] + 0.20,
                  "(2) fresh44 -1 at most": c["fresh44 AI"] >= a["fresh44 AI"] - 0.01,
                  "(3) real <= 6% and +0.5 at most": c["never-used real"] <= 0.06
                  and c["never-used real"] <= a["never-used real"] + 0.005,
                  "(4) cv -1 at most": c["cv AI"] >= a["cv AI"] - 0.01}
        res["checks"][name] = checks
        res["verdict"][name] = "default" if all(checks.values()) else \
            "option" if checks["(1) speed +20"] and checks["(3) real <= 6% and +0.5 at most"] else "not used"

    print(f"\n{'':34s}{'B':>8s}{'B speed':>9s}{'B split':>9s}  corrected")
    for g, v in res["cv"].items():
        print(f"cv {g:31s}{100 * v[0]:7.1f}%{100 * v[1]:8.1f}%{100 * v[2]:8.1f}%")
    for h, v in fr_.items():
        print(f"{h:34s}{100 * v[0]:7.1f}%{100 * v[1]:8.1f}%{100 * v[2]:8.1f}%  {100 * hs[h]:5.1f}%  ({v[3]})")
    print()
    for k in summ["B"]:
        print(f"{k:34s}" + "".join(f"{100 * summ[n][k]:8.1f}%" for n in ("B", "B speed", "B split")))
    for name in ("B speed", "B split"):
        print(f"\n{name}: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in res["checks"][name].items())
              + f" -> {res['verdict'][name]}")
    print(f"({(time.time() - t0) / 60:.0f} min)")
    if not args.quick:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
