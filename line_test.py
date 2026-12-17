r"""An extra line in `predict` about the song's comb (follow-up of base_test.py).

base_test.py: naming the decoder from the song's own base spacing is rarely wrong and says "unknown decoder" for new
generators, but names too few songs to replace "most like". And a speed-changed song shows its comb moved by exactly
the speed change (Suno at +1%: 202.00 Hz). So here the question is whether `predict` can add one line for every song
with a clear comb (whatever the verdict):
  "comb at b Hz: decoder like <group>"                     b matches a group's base (one bin at the top multiple)
  "comb at b Hz: like <group>, played x% faster/slower"    b / g within 0.2-3.5% of 1 for the nearest group base g
  "comb at b Hz: no known decoder"                         otherwise
b = the song's base spacing (base_test.base_of, computed only for songs with a clear comb); groups as base_test.py (from the training rows only: per fold in cv,
without the left-out family in leave-one-family-out). A clear comb = precise-comb sharpness >= N_L, the 99th
percentile of the real training songs (so about 1% of real training songs get a line). No classifier.

Right and wrong (fixed before any score was seen):
  - a group line is right if the group is the song's family's group and the song was not speed-changed; a speed line
    is right if the group is right and the speed is within 0.25 points of the true change (fresh2 copies: their own
    factor; robustness: -3, -1, +1, +3%); any other group or speed line is wrong;
  - "no known decoder" is right for a generator with no trained group mate (MiniMax, YuE2, a left-out family without
    mates), and neither right nor wrong for others;
  - for a real song, any line is wrong.
Rule: `predict` gets the line if
  (1) speed-changed AI songs of trained families (robustness Suno V5.5 and Udio at -3/-1/+1/+3%; fresh2 copies of
      Suno V5.5, Sonauto and Mureka O1; pooled): at least 30% get a right line, and at least 90% of the group or speed
      lines on them are right;
  (2) unchanged AI songs: at most 2% get a wrong line in cv and on new songs of trained families (which_test.KNOWN),
      and at most 10% in leave-one-family-out and on MiniMax + YuE2 (each pooled);
  (3) never-used real songs (fresh44 real, new real, fresh2 Jamendo, fresh2 Jamendo's speed copies, the robustness
      real songs at -3/-1/+1/+3%; pooled): at most 2% get any line.
All of these sets were used before (base_test.py and earlier), so a pass would still need a check on new songs before
the line ships. Information only: pitch, tempo, MP3, Ogg, EQ and noise conditions; MiniMax and YuE2 speed copies.

  python -I line_test.py --quick 300                                  # code check: no scores shown or saved
  python -I line_test.py --cache <scratch dir>                        # reports\line_test.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import base_test as bt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "line_test.json"
MIN_SPEED, MAX_SPEED, SPEED_TOL = 0.002, 0.035, 0.0025
REAL, NEVER = -2, -1
SPEEDS = {"speed -3%": 0.97, "speed -1%": 0.99, "speed +1%": 1.01, "speed +3%": 1.03}


def _sharp(fp):
    import fakeprint as fpm
    return float(fpm.precise_comb(bt._F, np.asarray(fp, np.float64))[0])


def _maybe(a):
    """(sharpness, s, base) of one fakeprint; the base only if the comb is clear enough for a line (faster)."""
    fp, NL = a
    sharp = _sharp(fp)
    return bt.base_of(bt._F, fp) if sharp >= NL else (sharp, float("nan"), float("nan"))


def lines(f, table, base, sharp, NL, gid):
    """(kind, group id, speed): kind 0 no line, 1 group, 2 group + speed, 3 no known decoder."""
    has = (sharp >= NL) & np.isfinite(base)
    g = bt.match(f, table, base, gid)
    kind = np.where(has, np.where(g >= 0, 1, 3), 0)
    sp = np.ones(len(base))
    bases = [(b, gid[fs[0]]) for b, fs in table if b is not None]
    if bases and has.any():
        r = base[:, None] / np.array([b for b, _ in bases])[None, :]
        near = np.abs(np.log(r)).argmin(1)
        rn = r[np.arange(len(base)), near]
        sl = has & (kind == 3) & (np.abs(rn - 1) >= MIN_SPEED) & (np.abs(rn - 1) <= MAX_SPEED)
        kind[sl] = 2
        g[sl] = np.array([bases[i][1] for i in near])[sl]
        sp[sl] = rn[sl]
    return kind, g, sp


def judge(kind, g, sp, T, S):
    """right, wrong per song; T = true group id (NEVER: no trained group mate, REAL: a real song), S = true speed."""
    real = T == REAL
    same = np.abs(S - 1) < 1e-9
    right = ~real & (((kind == 1) & (g == T) & same) | ((kind == 2) & (g == T) & (np.abs(sp - S) <= SPEED_TOL))
                     | ((kind == 3) & (T == NEVER)))
    wrong = (real & (kind > 0)) | (~real & ((kind == 1) | (kind == 2)) & ~right)
    return right, wrong


def score(kind, g, sp, T, S):
    right, wrong = judge(kind, g, sp, T, S)
    grp = (kind == 1) | (kind == 2)
    return {"line": float((kind > 0).mean()), "right": float(right.mean()), "wrong": float(wrong.mean()),
            "group or speed line": float(grp.mean()),
            "right among group or speed lines": float(right[grp].mean()) if grp.any() else None,
            "no known decoder": float((kind == 3).mean()),
            "speed error (points, median, right group)": float(np.median(np.abs(sp - S)[(kind == 2) & (g == T)]) * 100)
            if ((kind == 2) & (g == T)).any() else None,
            "_n": int(len(kind)), "_line": int((kind > 0).sum()), "_right": int(right.sum()),
            "_wrong": int(wrong.sum()), "_grp": int(grp.sum()), "_grp_right": int((right & grp).sum())}


def pooled(es):
    n = sum(e["_n"] for e in es)
    return {"n": n, "line": sum(e["_line"] for e in es) / n, "right": sum(e["_right"] for e in es) / n,
            "wrong": sum(e["_wrong"] for e in es) / n,
            "right among group or speed lines": sum(e["_grp_right"] for e in es) / max(sum(e["_grp"] for e in es), 1)}


def cached(cache, key, items, pool, fn):
    """fn over items in the pool, cached by set name and count."""
    p = cache / f"line_{key.replace(' ', '_').replace('|', '').replace('%', 'pc')}.npy" if cache else None
    if p is not None and p.exists():
        v = np.load(p)
        if len(v) == len(items):
            return v
    v = np.array(pool.map(fn, items, chunksize=16)) if len(items) else np.zeros((0, 3))
    if p is not None:
        np.save(p, v)
    return v


def main():
    import joblib
    from multiprocessing import Pool
    from sklearn.model_selection import StratifiedGroupKFold
    import which_test as wt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--cache", type=Path, default=None, help="folder for per-song results (scratch)")
    args = ap.parse_args()
    cache = None if args.quick else args.cache
    t0 = time.time()
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    print(f"line_test.py sha256 {sha}\nLoading ...", flush=True)
    X, labels, groups, fam, held = wt.load(0)
    b = joblib.load(HERE / "model_twoband.joblib")
    n0 = len(b["bands"][0]["freqs"])
    f1 = np.asarray(b["bands"][1]["freqs"], np.float64)
    fp1 = np.ascontiguousarray(X[:, n0:])
    del X
    held = {h: v[:, n0:] for h, v in held.items()}
    speed_of = {}  # held set -> true speed per song
    for s in ("mureka_o1", "sonauto", "suno_v55", "yue2", "jamendo2"):
        z = np.load(HERE / "features_tm" / "fresh2" / f"{s}.npz")
        speed_of[f"fresh2 {s} speed"] = z["speed"].astype(float)
        if s == "jamendo2":
            held["fresh2 jamendo2"], held["fresh2 jamendo2 speed"] = z["fp1"], z["fp1_s"]
    z = np.load(HERE / "features_tm" / "fresh44.npz")
    rm = np.char.startswith(z["sources"].astype(str), "real") & (z["src_sr"] >= 44100)
    held["fresh44 real songs"] = z["fp1"][rm]
    for p in sorted((HERE / "features_tm" / "newreal").glob("*.npz")):
        x = np.load(p)
        held[f"new real {p.stem}"] = x["fp1"][x["src_sr"] >= 44100]
    r = np.load(HERE / "features_hq" / "unseen" / "robust.npz")
    rr = np.char.startswith(r["sources"].astype(str), "real")
    for c_, cond in enumerate(r["conditions"].astype(str)):
        if cond in SPEEDS:
            held[f"robust {cond} | real"] = r["fp1"][c_][rr].astype(np.float32)
    for h in held:
        for cond, s in SPEEDS.items():
            if h.startswith(f"robust {cond} |"):
                speed_of[h] = np.full(len(held[h]), s)
    ai, real = labels != "real", labels == "real"
    n = len(labels)
    fams = sorted(set(fam[ai]))

    def is_real(h):
        return h.startswith(("fresh44 real", "new real", "fresh2 jamendo2")) or h.endswith("| real")

    def truth_of(h):
        """(true group id or REAL / NEVER, true speed) per song of a held set."""
        m = len(held[h])
        S = speed_of.get(h, np.ones(m))[:m]
        if is_real(h):
            return np.full(m, REAL), S
        fh = wt.family_of(h)
        return np.full(m, gid[fh] if fh else NEVER), S

    pool = Pool(args.workers, initializer=bt._init, initargs=(f1,))
    table = bt.table_of(f1, fp1, fam, ai, pool)
    gid = {f: i for i, (_, fs) in enumerate(table) for f in fs}
    label = [" / ".join(fs) + (f" ({s:.3f} Hz)" if s else " (no comb)") for s, fs in table]
    truth = np.array([gid.get(f, NEVER) for f in fam])

    done_ai, done_real = ai.copy(), real.copy()
    if args.quick:
        rng = np.random.default_rng(0)
        done_ai, done_real = np.zeros(n, bool), np.zeros(n, bool)
        done_ai[rng.choice(np.flatnonzero(ai), args.quick, replace=False)] = True
        done_real[rng.choice(np.flatnonzero(real), args.quick, replace=False)] = True
        held = {h: v[:15] for h, v in held.items()}
    print(f"sharpness of {int(done_real.sum())} real training songs ({(time.time() - t0) / 60:.0f} min)", flush=True)
    rs = cached(cache, "train_real", list(fp1[done_real]), pool, _sharp)
    NL = float(np.quantile(rs, 0.99))
    sharp, base = np.full(n, np.nan), np.full(n, np.nan)
    print(f"base spacings of {int(done_ai.sum())} AI training songs ({(time.time() - t0) / 60:.0f} min)", flush=True)
    v = cached(cache, "train_ai", [(x, NL) for x in fp1[done_ai]], pool, _maybe)
    sharp[done_ai], base[done_ai] = v[:, 0], v[:, 2]
    print(f"base spacings of {sum(len(v) for v in held.values())} held-out songs ({(time.time() - t0) / 60:.0f} min)",
          flush=True)
    hb = {h: cached(cache, h, [(r_, NL) for r_ in x], pool, _maybe) for h, x in held.items()}

    print(f"groups per fold and per left-out family ({(time.time() - t0) / 60:.0f} min)", flush=True)
    res = {"sha256": sha, "groups": label, "N_L": NL, "cv": {}, "logo": {}, "new": {}}
    k, g, sp = np.zeros(n, int), np.full(n, -1), np.ones(n)
    for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(fp1, labels, groups):
        use = np.ones(n, bool)
        use[te] = False
        te = te[done_ai[te]]
        k[te], g[te], sp[te] = lines(f1, bt.table_of(f1, fp1, fam, use & ai, pool), base[te], sharp[te], NL, gid)
    for f in fams + ["ALL AI"]:
        m = done_ai & (ai if f == "ALL AI" else fam == f)
        res["cv"][f] = score(k[m], g[m], sp[m], truth[m], np.ones(m.sum()))
    for f in (fams[:2] if args.quick else fams):
        rows = done_ai & (fam == f)
        T = truth[rows] if len(table[gid[f]][1]) > 1 else np.full(rows.sum(), NEVER)
        kl, gl, sl = lines(f1, bt.table_of(f1, fp1, fam, ai & (fam != f), pool), base[rows], sharp[rows], NL, gid)
        res["logo"][f] = score(kl, gl, sl, T, np.ones(rows.sum()))
    pool.close()
    pool.join()
    for h, v in hb.items():
        if not len(v):
            continue
        kh, gh, sh = lines(f1, table, v[:, 2], v[:, 0], NL, gid)
        T, S = truth_of(h)
        res["new"][h] = score(kh, gh, sh, T, S)
        res["new"][h]["lines given"] = {
            (label[int(gi)] if kk < 3 else "no known decoder") + (f" {100 * (s_ - 1):+.0f}%" if kk == 2 else ""): int(c)
            for (kk, gi, s_), c in zip(*np.unique(np.c_[kh, gh, np.round(sh, 2)][kh > 0], axis=0,
                                                   return_counts=True))} if (kh > 0).any() else {}

    # ---- rule ----
    nw = res["new"]
    spd = [h for h in nw if (h.startswith("robust speed") and ("| udio" in h or "| suno_v5.5" in h))
           or h in ("fresh2 suno_v55 speed", "fresh2 sonauto speed", "fresh2 mureka_o1 speed")]
    rl = [h for h in nw if is_real(h)]
    P = {"speed-changed AI (trained families)": pooled([nw[h] for h in spd]),
         "cv": pooled([res["cv"][f] for f in fams]),
         "new known (unchanged)": pooled([nw[h] for h in wt.KNOWN]),
         "leave one family out": pooled(list(res["logo"].values())),
         "MiniMax + YuE2": pooled([nw[h] for h in wt.UNSEEN]),
         "never-used real songs": pooled([nw[h] for h in rl])}
    checks = {"(1) speed: >= 30% right, >= 90% of group lines right":
              P["speed-changed AI (trained families)"]["right"] >= 0.30
              and P["speed-changed AI (trained families)"]["right among group or speed lines"] >= 0.90,
              "(2) wrong <= 2% (cv, new known), <= 10% (left out, MiniMax + YuE2)":
              P["cv"]["wrong"] <= 0.02 and P["new known (unchanged)"]["wrong"] <= 0.02
              and P["leave one family out"]["wrong"] <= 0.10 and P["MiniMax + YuE2"]["wrong"] <= 0.10,
              "(3) real songs: <= 2% get a line": P["never-used real songs"]["line"] <= 0.02}
    res |= {"pooled": P, "sets": {"speed": spd, "real": rl}, "checks": checks,
            "verdict": "add the line" if all(checks.values()) else "no line"}
    for part in (res["cv"], res["logo"], res["new"]):
        for e in part.values():
            for kk in [kk for kk in e if kk.startswith("_")]:
                del e[kk]
    if args.quick:
        print(f"code check done ({(time.time() - t0) / 60:.0f} min); {len(spd)} speed sets, {len(rl)} real sets; "
              "scores not shown")
        return

    def row(e):
        rg = e["right among group or speed lines"]
        se = e["speed error (points, median, right group)"]
        return (f"line {100 * e['line']:5.1f}%  right {100 * e['right']:5.1f}%  wrong {100 * e['wrong']:5.1f}%  "
                f"right|group line {'  -  ' if rg is None else f'{100 * rg:5.1f}%'}  "
                f"unknown {100 * e['no known decoder']:5.1f}%" + ("" if se is None else f"  speed err {se:.2f} pt"))
    print(f"\nN_L = {NL:.2f}; groups: {label}")
    for part in ("cv", "logo", "new"):
        print(f"\n{part}:")
        for kk, e in res[part].items():
            print(f"  {kk:32s}{row(e)}" + (f"  {e['lines given']}" if part == "new" and e["lines given"] else ""))
    print()
    for kk, e in P.items():
        print(f"{kk:38s} n={e['n']:5d}  line {100 * e['line']:5.1f}%  right {100 * e['right']:5.1f}%  "
              f"wrong {100 * e['wrong']:5.1f}%  right|group line {100 * e['right among group or speed lines']:5.1f}%")
    print("\n" + ", ".join(f"{kk} {'pass' if v else 'FAIL'}" for kk, v in checks.items()) + f" -> {res['verdict']}")
    print(f"({(time.time() - t0) / 60:.0f} min)")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
