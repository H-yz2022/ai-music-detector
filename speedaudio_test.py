r"""Speed-proof classifier, last try: train on songs whose AUDIO was speed-changed.

speedaug_test.py trained on copies made by stretching the stored fakeprints. Those copies were not close enough to a
real speed change (stretching a fakeprint smooths its thin peaks): the model learned to catch the copies (19%) but not
real speed changes (2.7%). Here every training song is read again, the same picks as temporal_build.py (FMA small,
Echoes, more44, more_real), its audio is speed-changed (resampled by 1/s and played at the same rate, so pitch and tempo
both move, as in robust_test.py and fresh2_test.py), and both fakeprints are made from that audio exactly as for any
song. One copy per song, s log-uniform within +-3.5% as in speedaug_test.py (taken from a hash of the file's bytes,
so a re-run gives the same s; rounded to 0.1%).

Compared, both "classifier or bank" (spacing bank refit per fold, as speedaug_test.py), one cut-off flagging 5% of
the real training songs (out of fold):
  B   per-family LR (raw, C=1) on the songs as they are (re-fitted here)
  A   the same LR trained on the songs + their speed-changed audio copies   <- the candidate
and both classifiers alone, for information.
cv: speedaug_test.py's 5 folds grouped by artist; copies of songs whose artist is in the test fold are never trained
on. Those out-of-fold copies are scored too (information: real speed changes of the training families).
Final models on fresh44, the new real songs, live concerts (etree, held out), the robustness songs (every condition),
and fresh2_test.py's 940 songs with their speed-changed copies (-3, -1, +1, +3%). fresh2's songs were used once before
(fresh2_test.py) but nothing here is fitted on them.

Rule fixed before any copy was read (speedaug_test.py's rule, with (1) made stricter): A + bank replaces B as the
default if
  (1) it catches at least 20 points more of the speed-changed AI songs than B, on the robustness songs (mean of
      -3, -1, +1, +3%) AND on fresh2's speed-changed AI songs (pooled),
  (2) it catches at most 1 point fewer of fresh44's AI songs,
  (3) it flags at most 6% of the never-used real songs (fresh44 real + new real) and at most 0.5 points more than B,
  (4) it catches at most 1 point fewer AI songs in cv.
If it passes (1) and (3) but not (2) or (4), it becomes an option, not the default.

  python -I speedaudio_test.py --check 6 --out-dir <scratch>   # code check: s = 1 must give the stored fakeprints
  python -I speedaudio_test.py --build --workers 10             # ~19 GB streamed, no audio kept: features_tm\speedaudio\
  python -I speedaudio_test.py --test --quick 3000              # code check, no scores shown or saved
  python -I speedaudio_test.py --test                           # reports\speedaudio_test.json
"""
import argparse
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
CDIR = HERE / "features_tm" / "speedaudio"
OUT = HERE / "reports" / "speedaudio_test.json"
SPAN = 0.035
BUILD_SETS = ["fma_small", "echoes", "more44", "more_real"]
FRESH2 = HERE / "features_tm" / "fresh2"
FRESH2_AI = ("mureka_o1", "sonauto", "yue2", "suno_v55")


# ---------- build: the copies ----------

def speed_of(blob):
    """The song's speed factor: from a hash of its bytes (same song, same s); SPEEDAUDIO_S forces one value."""
    forced = os.environ.get("SPEEDAUDIO_S")
    if forced:
        return float(forced)
    u = int.from_bytes(hashlib.sha256(blob[: 1 << 20]).digest()[:8], "little") / 2 ** 64
    return float(np.exp(np.log(1 - SPAN) + u * (np.log(1 + SPAN) - np.log(1 - SPAN))))


def song_features_speed(blob, bands):
    """fresh44_test.song_features on the speed-changed audio: (dict, "") or (None, reason)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    import detect
    import fakeprint as fpm
    import fresh44_test as f44
    with sf.SoundFile(io.BytesIO(blob)) as snd:
        sr = snd.samplerate
        data = snd.read(int(sr * f44.SECONDS), dtype="float64", always_2d=True)
    if len(data) < sr * 10:  # same rule as build_fakeprints.py
        return None, "shorter than 10 s"
    down = int(round(1000 * speed_of(blob)))
    if down != 1000:  # longer by 1/s at the same rate: every frequency times s, tempo too
        g = math.gcd(1000, down)
        data = resample_poly(data, 1000 // g, down // g, axis=0)
    out = {"src_sr": sr, "speed": down / 1000}
    for k, b in enumerate(bands):
        freqs, spec = detect.formatted_spectrum(data, sr, b["sr"], b["mp3_level"], f44.SECONDS)
        f, fp = fpm.fakeprint(freqs, spec, b["fmin"], b["fmax"])
        out[f"fp{k}"] = fp.astype(np.float32)
        out[f"sharp{k}"], out[f"spacing{k}"] = fpm.precise_comb(f, fp)
    return out, ""


def init_worker():
    """Worker start: hide decoder warnings, and make every build script's workers use song_features_speed."""
    import fresh44_test as f44
    import more44_test
    import more_real
    import temporal_build as tb
    f44.quiet_worker()
    for m in (f44, more44_test, more_real):
        m.song_features = song_features_speed
    tb.song_features_tm = song_features_speed


def build(sets, out_dir, n, workers):
    """temporal_build.py's song picks and streaming, with song_features_speed instead of its features."""
    import temporal_build as tb
    tb.init_worker = init_worker  # pool initializer of zip_set, and (via tb.main) of the other scripts' pools
    tb.song_features_tm = song_features_speed
    sys.argv = ["temporal_build.py", "--sets", *sets, "--out-dir", str(out_dir), "--workers", str(workers)]
    if n:
        sys.argv += ["--n", str(n)]
    tb.main()


def check(n, scratch, workers):
    """Code check on the first n songs of FMA small and Echoes: s = 1 must give the stored fakeprints; then the copies."""
    import joblib
    import speedaug_test as sa
    b = joblib.load(HERE / "model_twoband.joblib")
    freqs = [np.asarray(x["freqs"], np.float64) for x in b["bands"]]
    os.environ["SPEEDAUDIO_S"] = "1"
    build(["fma_small", "echoes"], scratch / "s1", n, workers)
    del os.environ["SPEEDAUDIO_S"]
    t0 = time.time()
    build(["fma_small", "echoes"], scratch / "copy", n, workers)
    print(f"\ncopies: {(time.time() - t0) / (2 * n):.1f} s per song with {workers} workers (incl. zip index)")
    for which in ("fma_small", "echoes"):
        one = np.load(scratch / "s1" / which / "part_00.npz")
        cp = np.load(scratch / "copy" / which / "part_00.npz")
        ref = np.load(HERE / "features_tm" / which / "part_00.npz")
        at = {nm: i for i, nm in enumerate(ref["names"].astype(str))}
        for i, nm in enumerate(one["names"].astype(str)):
            j = at[nm]
            d = max(float(np.abs(one[f"fp{k}"][i] - ref[f"fp{k}"][j]).max()) for k in (0, 1))
            s = float(cp["speed"][i])
            line = f"  {which} {nm[-40:]:40s} s=1: max |diff| {d:.5f};  copy s={s:.3f}:"
            for k in (0, 1):
                orig = ref[f"fp{k}"][j][None]
                sim = sa.speed_copy(orig, freqs[k], np.array([s]))[0]
                line += (f" band{k} corr with original {np.corrcoef(cp[f'fp{k}'][i], orig[0])[0, 1]:.2f},"
                         f" with stretched fakeprint {np.corrcoef(cp[f'fp{k}'][i], sim)[0, 1]:.2f};")
            print(line)


# ---------- test ----------

def load_copies(cdir, quick):
    """The copies, filtered as temporal_test.load filters the songs (etree held out); keys fp0, fp1, sources, groups,
    speed, fam. Sets not built yet are left out (code check)."""
    import temporal_test as tt
    from cutoff_test import artists_of
    from more44_test import FAMILY
    rows = []
    for which, lq, hq in (("fma_small", "features/fma_small.npz", "features_hq/fma_small.npz"),
                          ("echoes", "features/unseen/echoes.npz", "features_hq/echoes.npz")):
        allowed = set(np.load(HERE / lq)["names"].astype(str)) & set(np.load(HERE / hq)["names"].astype(str))
        parts = sorted((cdir / which).glob("part_*.npz"))
        if not parts:
            continue
        d = tt.read(parts)
        keep = np.isin(d["names"].astype(str), list(allowed))
        d = {k: v[keep] for k, v in d.items()}
        names, labels = d["names"].astype(str), d["sources"].astype(str)
        art = artists_of(names, labels, str(HERE / "features" / "fma_artists.csv"))
        d["groups"] = np.array([f"artist{a}" if a is not None else nm for a, nm in zip(art, names)], dtype=object)
        rows.append(d)
    if sorted((cdir / "more44").glob("*.npz")):
        rows.append(tt.read(sorted((cdir / "more44").glob("*.npz"))))
    for p in sorted((cdir / "more_real").glob("*.npz")):
        if p.stem == "etree":  # live concerts: held out, as in temporal_test.load
            continue
        d = tt.npz(p)
        ok = d["src_sr"] >= 44100
        rows.append({k: v[ok] for k, v in d.items() if getattr(v, "ndim", 0) and len(v) == len(ok)})
    c = {k: np.concatenate([np.asarray(r[k]) for r in rows]) for k in ("fp0", "fp1", "sources", "groups", "speed")}
    c["sources"] = c["sources"].astype(str)
    c["groups"] = np.array([str(g) for g in c["groups"]], dtype=object)
    if quick and len(c["sources"]) > quick:
        keep = np.sort(np.random.default_rng(0).choice(len(c["sources"]), quick, replace=False))
        c = {k: v[keep] for k, v in c.items()}
    c["fam"] = np.array([FAMILY.get(s, s) for s in c["sources"]])
    return c


def test(quick, cdir):
    import joblib
    from sklearn.model_selection import StratifiedGroupKFold
    import temporal_test as tt
    from family_bank_test import Bank, pct
    from model_zoo import fit_score
    tt.SKIP |= {"tstd0", "tstd1", "tco0", "tco1", "shape0", "shape1", "stereo"}
    t0 = time.time()
    b = joblib.load(HERE / "model_twoband.joblib")
    f1 = np.asarray(b["bands"][1]["freqs"], np.float64)
    n0 = len(b["bands"][0]["freqs"])

    print("Loading ...", flush=True)
    d, hold, fr = tt.load(HERE / "features_tm", quick)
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
    for c_, cond in enumerate(r["conditions"].astype(str)):
        for who, m in (("AI", ~rreal), ("real", rreal)):
            held[f"robust {cond} | {who}"] = {k: r[k][c_][m] for k in ("fp0", "fp1")}
    for s in FRESH2_AI + ("jamendo2",):
        z = np.load(FRESH2 / f"{s}.npz")
        held[f"fresh2 {s}"] = {"fp0": z["fp0"], "fp1": z["fp1"]}
        held[f"fresh2 {s} speed"] = {"fp0": z["fp0_s"], "fp1": z["fp1_s"]}
    del r, fr, hold

    labels, groups, fam = d["sources"], d["groups"], d["fam"]
    real, y = labels == "real", labels != "real"
    n = len(y)
    c = load_copies(cdir, quick)
    nc = len(c["sources"])
    yc, realc, famc = c["sources"] != "real", c["sources"] == "real", c["fam"]
    cg = c["groups"]
    X = np.empty((n + nc, n0 + len(f1)), np.float32)  # rows 0..n-1: the songs; then the copies
    X[:n, :n0], X[:n, n0:] = d.pop("fp0"), d.pop("fp1")
    X[n:, :n0], X[n:, n0:] = c.pop("fp0"), c.pop("fp1")
    X0, Xc = X[:n], X[n:]
    y2, fam2 = np.r_[y, yc], np.r_[fam, famc]
    fp1 = X0[:, n0:].copy()
    sets = {"train": fp1, "copy": Xc[:, n0:]}
    hx = {}
    for h, v in held.items():
        hx[h] = np.hstack([v["fp0"], v["fp1"]]).astype(np.float32)
        sets[h] = hx[h][:, n0:]
    bank = Bank(f1, sets)
    print(f"{n} training songs ({int(real.sum())} real) + {nc} speed-changed copies ({int(realc.sum())} real, speeds "
          f"{c['speed'].min():.3f}-{c['speed'].max():.3f}); {X.nbytes / 1e9:.1f} GB; {(time.time() - t0) / 60:.0f} min",
          flush=True)

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X0, labels, groups))
    names = ("B", "A")
    oof, boof = np.zeros((2, n)), np.zeros(n)
    coof, cboof, cfold = np.zeros((2, nc)), np.zeros(nc), np.full(nc, -1)
    for k, (_, te) in enumerate(folds, 1):
        print(f"fold {k} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        use = np.ones(n, bool)
        use[te] = False
        out_groups = {str(g) for g in groups[te]}
        cte = np.array([g in out_groups for g in cg])  # copies of test-fold artists: never trained on in this fold
        cfold[cte] = k
        fs = [fit_score("family", 1.0, X0, y, fam, use), fit_score("family", 1.0, X, y2, fam2, np.r_[use, ~cte])]
        sp = bank.spacings(fp1, fam, use & y)
        boof[te] = bank.share(sp, use & real, "train")[te]
        cboof[cte] = bank.share(sp, use & real, "copy")[cte]
        for j, f in enumerate(fs):
            oof[j, te] = f(X0[te])
            if cte.any():
                coof[j, cte] = f(Xc[cte])

    refs = [np.sort(oof[j][real]) for j in range(2)]
    comb = [np.maximum(pct(refs[j], oof[j]), boof) for j in range(2)]
    cuts = [float(np.quantile(v[real], 0.95)) for v in comb]
    alone = [float(np.quantile(oof[j][real], 0.95)) for j in range(2)]
    cols = ("B", "A", "B alone", "A alone")

    def flags(p, bsh):
        """p: (2, rows) classifier scores; bsh: bank shares -> {column: flagged}."""
        out = {nm: np.maximum(pct(refs[j], p[j]), bsh) > cuts[j] for j, nm in enumerate(names)}
        out |= {f"{nm} alone": p[j] > alone[j] for j, nm in enumerate(names)}
        return out
    res = {"cv": {}, "cv copies (out of fold)": {}, "fresh": {}, "cut-offs": {"with bank": cuts, "alone": alone},
           "songs": {"training": n, "copies": nc}}
    fl = flags(oof, boof)
    for g in sorted(set(fam[y])) + ["ALL AI", "REAL"]:
        m = y if g == "ALL AI" else real if g == "REAL" else fam == g
        res["cv"][g] = [float(fl[c_][m].mean()) for c_ in cols]
    ok = cfold > 0
    fl = flags(coof[:, ok], cboof[ok])
    for g in sorted(set(famc[yc & ok])) + ["ALL AI", "REAL"]:
        m = (yc if g == "ALL AI" else realc if g == "REAL" else famc == g)[ok]
        res["cv copies (out of fold)"][g] = [float(fl[c_][m].mean()) for c_ in cols] + [int(m.sum())]

    print(f"final models ({(time.time() - t0) / 60:.0f} min)", flush=True)
    every = np.ones(n, bool)
    fs = [fit_score("family", 1.0, X0, y, fam, every), fit_score("family", 1.0, X, y2, fam2, np.ones(n + nc, bool))]
    sp = bank.spacings(fp1, fam, y)
    for h, xh in hx.items():
        f_ = flags(np.array([f(xh) for f in fs]), bank.share(sp, real, h))
        res["fresh"][h] = [float(f_[c_].mean()) for c_ in cols] + [int(len(xh))]

    fr_ = res["fresh"]

    def pooled(hs, j):
        m = np.array([fr_[x][-1] for x in hs])
        return float(m @ [fr_[x][j] for x in hs] / m.sum())
    ai44 = [h for h in fr_ if h.startswith("fresh44") and "real" not in h]
    real_new = [h for h in fr_ if h.startswith("fresh44 real") or h.startswith("new real")]
    speed = [f"robust speed {s} | AI" for s in ("-3%", "-1%", "+1%", "+3%")]
    pitch = [f"robust pitch {s} st | AI" for s in ("-1", "+1")]
    f2 = [f"fresh2 {s}" for s in FRESH2_AI]
    summ = {}
    for j, c_ in enumerate(cols):
        summ[c_] = {"cv AI": res["cv"]["ALL AI"][j], "cv real": res["cv"]["REAL"][j],
                    "cv copies AI": res["cv copies (out of fold)"]["ALL AI"][j],
                    "cv copies real": res["cv copies (out of fold)"]["REAL"][j],
                    "fresh44 AI": pooled(ai44, j), "never-used real": pooled(real_new, j),
                    "live concerts": fr_["live concerts (etree)"][j],
                    "speed AI (mean)": float(np.mean([fr_[x][j] for x in speed])),
                    "speed real (mean)": float(np.mean([fr_[x.replace("| AI", "| real")][j] for x in speed])),
                    "pitch AI (mean)": float(np.mean([fr_[x][j] for x in pitch])),
                    "fresh2 AI": pooled(f2, j), "fresh2 speed AI": pooled([x + " speed" for x in f2], j),
                    "fresh2 real": fr_["fresh2 jamendo2"][j], "fresh2 speed real": fr_["fresh2 jamendo2 speed"][j]}
    res["summary"] = summ
    a, c_ = summ["B"], summ["A"]
    checks = {"(1) speed +20 (robustness and fresh2)": c_["speed AI (mean)"] >= a["speed AI (mean)"] + 0.20
              and c_["fresh2 speed AI"] >= a["fresh2 speed AI"] + 0.20,
              "(2) fresh44 -1 at most": c_["fresh44 AI"] >= a["fresh44 AI"] - 0.01,
              "(3) real <= 6% and +0.5 at most": c_["never-used real"] <= 0.06
              and c_["never-used real"] <= a["never-used real"] + 0.005,
              "(4) cv -1 at most": c_["cv AI"] >= a["cv AI"] - 0.01}
    res["checks"] = checks
    res["verdict"] = "default" if all(checks.values()) else \
        "option" if checks["(1) speed +20 (robustness and fresh2)"] and checks["(3) real <= 6% and +0.5 at most"] \
        else "not used"
    if quick:
        print(f"code check done ({(time.time() - t0) / 60:.0f} min); scores not shown")
        return

    print(f"\n{'':40s}" + "".join(f"{x:>10s}" for x in cols))
    for g, v in res["cv"].items():
        print(f"cv {g:37s}" + "".join(f"{100 * x:9.1f}%" for x in v))
    for g, v in res["cv copies (out of fold)"].items():
        print(f"cv copy {g:32s}" + "".join(f"{100 * x:9.1f}%" for x in v[:-1]) + f"  ({v[-1]})")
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=int, default=0, help="code check on this many songs per zip set")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--sets", nargs="+", default=BUILD_SETS, choices=BUILD_SETS)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, default=CDIR)
    args = ap.parse_args()
    if args.check:
        check(args.check, args.out_dir, args.workers)
    if args.build:
        build(args.sets, args.out_dir, 0, args.workers)
    if args.test:
        test(args.quick, args.out_dir)
