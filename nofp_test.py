r"""Can AI music be detected WITHOUT the fakeprint? Four other views of a song, four kinds of model, no download.

temporal_test.py only ever ADDED features to the fakeprint. Here they are used alone (features_tm\, 100 Hz bands):
  stereo  side minus mid level (how wide the song is at each frequency), 150 values
  shape   mean level relative to the song's 5-8 kHz level (the mix), 150 values
  motion  how much each band moves over time (spread, and frame-to-frame change), 300 values
  all     the three together, 600 values
Two traps are removed first:
  - mono files are left out of training and tests. AudioLDM, MusicGen and SongGen only make mono files (and stop at
    9 kHz), so the stereo features would "catch" them by file type. 13 families stay.
  - only 0-15 kHz is used. Most AI files stop at 16 kHz and most real ones at 18 kHz (an encoder setting).
Models: LR per family (as the default classifier), LightGBM, a small neural network (settings of nonlinear_test.py),
and a one-class model that only learns real songs and flags what looks unusual (the idea of MusicDET,
arXiv:2605.18072, in a much simpler form: 40 principal components + a Gaussian mixture with 8 parts).
Baseline on exactly the same songs: the fakeprint with LR per family (the shipped classifier, without the bank).

Tests as family_bank_test.py, every cut-off at 5% of real training songs:
  cv     5-fold cross-validation, real songs grouped by artist
  logo   one generator family left out (half of a held-out real fold sets the cut-off)
  fresh  never trained on: Suno V5.5, MiniMax, Lyria 3; 1,077 + fresh44 real songs; live concerts
"helper": the higher of two ranks among real songs (fakeprint, other model), one 5% cut-off for both.

Rules fixed before running:
  ALONE   a model can stand on its own if it catches at least as many never-seen-family songs (logo) as the
          fakeprint and flags at most 6% of the new real songs.
  HELPER  it is worth adding if fakeprint + model catches at least 2 points more than the fakeprint alone in logo
          and flags at most 6% of the new real songs.
16 combinations are tried on songs that were used before, so anything that passes still needs a fresh test.

  python -I nofp_test.py            # scores in features_tm\nofp\ (resumes), then reports\nofp_test.json
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold  # noqa: E402

import temporal_test as tt  # noqa: E402
from nonlinear_test import pct, train  # noqa: E402

HERE = Path(__file__).resolve().parent
SCORES = HERE / "features_tm" / "nofp"
SETS = ["stereo", "shape", "motion", "all"]
MODELS = ["family", "lgbm", "mlp", "oneclass"]
NAMES = {"family": "LR per family", "lgbm": "LightGBM", "mlp": "neural net", "oneclass": "real songs only"}
MONO_ONLY = ("audioldm", "musicgen", "songgen")
BANDS = 150  # 100 Hz each: 0-15 kHz


def features(x, which):
    if which == "fakeprint":
        return np.hstack([x["fp0"], x["fp1"]]).astype(np.float32)
    st = x["stereo"][:, :BANDS]
    sh = x["shape1"][:, :BANDS]
    sh = sh - sh[:, 50:80].mean(1, keepdims=True)
    half = x["tco1"].shape[1] // 2
    mo = np.hstack([x["tco1"][:, :BANDS], x["tco1"][:, half:half + BANDS]])
    return {"stereo": st, "shape": sh, "motion": mo, "all": np.hstack([st, sh, mo])}[which].astype(np.float32)


def load(which):
    """Training songs (X, labels, groups, family) and test sets {name: X}; stereo files only."""
    fp = which == "fakeprint"
    tt.SKIP.clear()
    tt.SKIP.update({"tstd0", "tstd1", "tco0", "shape0"} | ({"tco1", "shape1"} if fp else {"fp0", "fp1"}))
    d, held, fr = tt.load(HERE / "features_tm", 0)
    for p in sorted((HERE / "features_tm" / "newreal").glob("*.npz")):
        z = np.load(p)
        ok = z["src_sr"] >= 44100
        held[f"new real {p.stem}"] = {k: z[k][ok] for k in (("fp0", "fp1") if fp else ("tco1", "shape1")) + ("stereo",)}
    src = fr["sources"].astype(str)
    for s in sorted(set(src)):
        held[("new real " if s.startswith("real") else "new AI ") + s] = {
            k: v[src == s] for k, v in fr.items() if getattr(v, "ndim", 0) and len(v) == len(src)}

    def is_stereo(x):
        return x["stereo"].max(1) > -59.9
    keep = is_stereo(d) & ~np.isin(d["fam"], MONO_ONLY)
    X = features({k: v[keep] for k, v in d.items() if k in ("fp0", "fp1", "stereo", "shape1", "tco1")}, which)
    return (X, d["sources"][keep], d["groups"][keep], d["fam"][keep],
            {h: features({k: v[is_stereo(x)] for k, v in x.items() if k in ("fp0", "fp1", "stereo", "shape1", "tco1")},
                         which) for h, x in held.items()})


def fit(kind, X, y, fam, use, scale):
    """Fit on rows `use`; returns features -> score (higher = more AI-like)."""
    if not scale:
        return train(kind, X, y, fam, use)
    mu, sd = X[use].mean(0), X[use].std(0) + 1e-6
    Z = (X - mu) / sd
    if kind == "oneclass":
        from sklearn.decomposition import PCA
        from sklearn.mixture import GaussianMixture
        R = Z[use & ~y]
        pca = PCA(min(40, R.shape[1]), random_state=0).fit(R)
        gm = GaussianMixture(8, reg_covar=1e-3, random_state=0).fit(pca.transform(R))
        return lambda V: -gm.score_samples(pca.transform((V - mu) / sd))
    f = train(kind, Z, y, fam, use)
    return lambda V: f(((V - mu) / sd).astype(np.float32))


def splits(y, labels, groups, fam):
    """The same logo splits for every model: family -> (training rows, cut-off songs, check songs, left-out songs)."""
    real = ~y
    fams = sorted(set(fam[y]))
    real_idx = np.flatnonzero(real)
    fold = np.empty(len(real_idx), int)
    for k, (_, te) in enumerate(GroupKFold(len(fams)).split(real_idx, groups=groups[real])):
        fold[te] = k
    rng = np.random.default_rng(0)
    out = {}
    for i, g in enumerate(fams):
        cal = rng.permutation(real_idx[fold == i])
        a, b = cal[: len(cal) // 2], cal[len(cal) // 2:]
        use = fam != g
        use[cal] = False
        out[g] = (use, a, b, np.flatnonzero(fam == g))
    return out


def run(which, kinds):
    todo = [k for k in kinds if not (SCORES / f"{which}_{k}.joblib").exists()]
    if not todo:
        return
    print(f"\n=== {which}", flush=True)
    X, labels, groups, fam, H = load(which)
    y = labels != "real"
    print(f"  {len(y)} stereo songs x {X.shape[1]} values: {int((~y).sum())} real, {int(y.sum())} AI, "
          f"{len(set(fam[y]))} families; tests: " + ", ".join(f"{h} {len(v)}" for h, v in H.items()), flush=True)
    for kind in todo:
        t, scale = time.time(), which != "fakeprint"
        oof = np.zeros(len(y))
        for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, labels, groups):
            use = np.ones(len(y), bool)
            use[te] = False
            oof[te] = fit(kind, X, y, fam, use, scale)(X[te])
        f = fit(kind, X, y, fam, np.ones(len(y), bool), scale)
        fresh = {h: f(v) for h, v in H.items()}
        logo = {}
        for g, (use, a, b, gi) in splits(y, labels, groups, fam).items():
            f = fit(kind, X, y, fam, use, scale)
            logo[g] = {"cut": f(X[a]), "check": f(X[b]), "ai": f(X[gi])}
        joblib.dump({"y": y, "fam": fam, "labels": labels, "oof": oof, "fresh": fresh, "logo": logo},
                    SCORES / f"{which}_{kind}.joblib")
        print(f"  {which} / {kind}: {(time.time() - t) / 60:.1f} min", flush=True)


def flags(s, base=None):
    """Share flagged per group at 5% of real songs; with `base`, the higher of the two ranks."""
    def ranks(part, ref):  # part, ref: functions of one score dict
        r = pct(ref(s), part(s))
        return r if base is None else np.maximum(r, pct(ref(base), part(base)))
    y, fam = s["y"], s["fam"]
    ref = lambda d: d["oof"][~y]  # noqa: E731
    r = ranks(lambda d: d["oof"], ref)
    cut = np.quantile(r[~y], 0.95)
    out = {"cv": {g: float(np.mean(r[fam == g] > cut)) for g in sorted(set(fam[y]))} | {"ALL AI": float(np.mean(r[y] > cut))}}
    fr = {h: ranks(lambda d, h=h: d["fresh"][h], ref) > cut for h in s["fresh"]}
    out["fresh"] = {h: float(v.mean()) for h, v in fr.items()}
    out["fresh"]["ALL new real"] = float(np.concatenate([v for h, v in fr.items() if h.startswith("new real")]).mean())
    lo, chk = {}, []
    for g in s["logo"]:
        ref_g = lambda d, g=g: d["logo"][g]["cut"]  # noqa: E731
        q = {p: ranks(lambda d, p=p, g=g: d["logo"][g][p], ref_g) for p in ("cut", "check", "ai")}
        c = np.quantile(q["cut"], 0.95)
        lo[g] = float(np.mean(q["ai"] > c))
        chk.append(float(np.mean(q["check"] > c)))
    n = {g: len(s["logo"][g]["ai"]) for g in lo}
    lo["ALL AI"] = sum(lo[g] * n[g] for g in n) / sum(n.values())
    lo["REAL flagged"] = float(np.mean(chk))
    out["logo"] = lo
    return out


def report():
    base = joblib.load(SCORES / "fakeprint_family.joblib")
    res = {"fakeprint": flags(base)}
    for w in SETS:
        for k in MODELS:
            s = joblib.load(SCORES / f"{w}_{k}.joblib")
            assert (s["labels"] == base["labels"]).all()
            res[f"{w} / {k}"] = flags(s)
            res[f"fakeprint + {w} / {k}"] = flags(s, base)
    b = res["fakeprint"]
    cols = [("cv", "ALL AI"), ("logo", "ALL AI"), ("logo", "REAL flagged"), ("fresh", "ALL new real"),
            ("fresh", "etree"), ("fresh", "new AI suno_v5.5"), ("fresh", "new AI minimax3"), ("fresh", "new AI lyria3"),
            ("logo", "lyria"), ("logo", "mubert"), ("logo", "mureka"), ("logo", "udio")]
    heads = ["cv", "unseen", "(real)", "newreal", "concert", "Suno5.5", "MiniMax", "Lyria3", "u:lyria", "u:muber", "u:murek", "u:udio"]
    print(f"\n{'':34s}" + "".join(f"{h:>8s}" for h in heads))
    for n, r in res.items():
        extra = ""
        if n != "fakeprint":
            ok_real = r["fresh"]["ALL new real"] <= 0.06
            need = b["logo"]["ALL AI"] + (0.02 if n.startswith("fakeprint") else 0)
            r["passes"] = bool(ok_real and r["logo"]["ALL AI"] >= need)
            extra = "  PASS" if r["passes"] else ""
        print(f"{n:34s}" + "".join(f"{100 * r[a][c]:7.1f}%" for a, c in cols) + extra)
    (HERE / "reports" / "nofp_test.json").write_text(json.dumps(res, indent=1))


def main():
    SCORES.mkdir(parents=True, exist_ok=True)
    for w in SETS:
        run(w, MODELS)
    run("fakeprint", ["family"])
    report()


if __name__ == "__main__":
    main()
