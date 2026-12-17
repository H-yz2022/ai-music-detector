r"""Name the decoder from the song's own base comb spacing (follow-up of which_test.py and group_test.py).

group_test.py: naming by the spacing bank failed because the bank's spacings share multiples (a 50 Hz comb also
stands out at 100, 200 and 250 Hz). The bank's spacings are not even base spacings: on its family mean, MusicGen's
sharpest repeat is 250 Hz, five times its 50 Hz frame rate. Here every song gets its own base spacing:
  1. s = the precise comb's spacing on the 5-16 kHz fakeprint (as detection), with its sharpness;
  2. the base is the smallest s / k (k = 2, 3, ...; at least 20 Hz) whose multiples m * s / k with gcd(m, k) = 1
     also carry the comb (harmonic sum at exactly s / k, z-score >= 8 against 2,000 spacings on the precise comb's
     grid; 8 = the bank's "clear comb" level); else s. (Only the multiples sharing no factor with k are used: a
     coarser comb, e.g. 200 Hz tested at 50 Hz, has no peak at any of them.)
     Changed before any score was seen, on the training family means only: the first version compared against 201
     spacings within +-0.3%, where a real peak stays high over about 1 in 20 of them, so even a perfect comb only
     reached z of about 4-5 (MusicGen 250 -> 50 Hz: 4.2) and the cut of 5 could not work. On the wider grid true
     reductions score 8-18 (MusicGen 250 -> 50, ACE-Step 172.27 -> 86.13, DiffRhythm 43.07 -> 21.53) and Suno at
     50 Hz scores below 0.
Groups: each AI family's base on its mean fakeprint (training rows only; sharpness >= 8 as the bank, else no comb);
families whose bases agree within one bin at the top multiple (df / floor(16 kHz / base)) form one group.
A song is named "decoder like <group>" if its base is within that tolerance of a group's base and its sharpness is at
least N_D; a song with a comb that matches no group is "unknown decoder"; a song with no clear comb gets no name. N_D as
which_test.py's N: the lowest sharpness at which 95% of the cv AI songs named at or above it are right. No classifier.
cv: the groups come from the training folds (the same 5 folds); leave one family out: from the other families.
Right = the group of the song's family (groups from all training songs); a new version counts as its family; MiniMax
and YuE2 have no right name; a left-out family is right only if its group mates name it.

Rule fixed before any score was seen (group_test.py's rule): adopted if
  (1) cv: at least 50% of the AI songs get a name,
  (2) new songs of trained families (fresh44 Suno V5.5 and Lyria 3; fresh2 Mureka O1, Sonauto, Suno V5.5; robustness
      test Udio, pooled): at least 90% of the named ones are right, and at least 50% get a name,
  (3) never-seen generators: at most 20% get a wrong name, both in leave-one-family-out (pooled) and on
      MiniMax + YuE2 (pooled).
Then `predict` would add "decoder like <group> (comb at x Hz)" or "unknown decoder (comb at x Hz)" for songs it calls
AI. Otherwise "most like" stays. Information only: the names given to never-used real songs (fresh44) and to the
robustness conditions and speed-changed songs.

  python -I base_test.py --quick 300     # code check: groups shown, no scores shown or saved
  python -I base_test.py                 # reports\base_test.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # many worker processes
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "base_test.json"
MIN_BASE, Z_MIN, NC = 20.0, 8.0, 2000
_F = None


def between_z(f, x, b, k):
    """z-score of the harmonic sum of x at multiples m * b with gcd(m, k) = 1, at b exactly (within one step), among
    NC spacings on comb_sharpness's grid (steps of 1/4 bin at the top multiple)."""
    df = f[1] - f[0]
    m = np.arange(1, int(f[-1] // b) + 2)
    m = m[np.gcd(m, k) == 1]
    step = 0.25 * df / m[-1]
    cands = b + (np.arange(NC) - NC // 2) * step
    pos = cands[:, None] * m[None, :]
    inside = (pos >= f[0]) & (pos <= f[-1])
    if inside.sum(1).min() < 3:
        return 0.0
    h = np.where(inside, np.interp(pos, f, x), 0.0).sum(1) / inside.sum(1)
    near = np.abs(cands - b) <= 1.01 * step
    return float((h[near].max() - h.mean()) / (h.std() + 1e-12))


def base_of(f, fp):
    """(sharpness, spacing s, base spacing) of one fakeprint."""
    import fakeprint as fpm
    fp = np.asarray(fp, np.float64)
    sharp, s = fpm.precise_comb(f, fp)
    if not np.isfinite(s):
        return float(sharp), float("nan"), float("nan")
    x = fpm.remove_bumps(f, fp)
    for k in range(int(s // MIN_BASE), 1, -1):
        if between_z(f, x, s / k, k) >= Z_MIN:
            return float(sharp), float(s), float(s / k)
    return float(sharp), float(s), float(s)


def _init(f):
    global _F
    _F = f


def _one(fp):
    return base_of(_F, fp)


def bases(pool, fps):
    """(sharpness, s, base) arrays for the rows of fps."""
    r = np.array(pool.map(_one, list(fps), chunksize=16)) if len(fps) else np.zeros((0, 3))
    return r[:, 0], r[:, 1], r[:, 2]


def tol(f, b):
    """One bin at the top multiple of b."""
    return (f[1] - f[0]) / max(1, int(f[-1] // b))


def table_of(f, fp1, fam, rows, pool):
    """[[base or None, [families]]] from the AI songs in `rows` (family means in parallel)."""
    from family_bank_test import BANK_MIN
    out = []
    fams = sorted(set(fam[rows]))
    for g, (sharp, _, b) in zip(fams, pool.map(_one, [fp1[rows & (fam == g)].mean(0) for g in fams])):
        if sharp < BANK_MIN:
            out.append([None, [g]])
            continue
        for e in out:
            if e[0] is not None and abs(b - e[0]) <= tol(f, e[0]):
                e[1].append(g)
                break
        else:
            out.append([b, [g]])
    return out


def match(f, table, base, gid):
    """Full-table group id of the group whose base matches each song's base; -1 if none."""
    out = np.full(len(base), -1)
    for b, fs in table:
        if b is not None:
            m = np.isfinite(base) & (np.abs(base - b) <= tol(f, b)) & (out == -1)
            out[m] = gid[fs[0]]
    return out


def main():
    import joblib
    from multiprocessing import Pool
    from sklearn.model_selection import StratifiedGroupKFold
    import group_test as gt
    import which_test as wt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    print(f"base_test.py sha256 {sha}\nLoading ...", flush=True)
    X, labels, groups, fam, held = wt.load(0)
    b = joblib.load(HERE / "model_twoband.joblib")
    n0 = len(b["bands"][0]["freqs"])
    f1 = np.asarray(b["bands"][1]["freqs"], np.float64)
    fp1 = np.ascontiguousarray(X[:, n0:])
    del X
    z = np.load(HERE / "features_tm" / "fresh44.npz")
    rm = np.char.startswith(z["sources"].astype(str), "real") & (z["src_sr"] >= 44100)
    held = {h: v[:, n0:] for h, v in held.items()} | {"fresh44 real songs": z["fp1"][rm]}
    ai = labels != "real"
    n = len(labels)
    fams = sorted(set(fam[ai]))

    pool = Pool(args.workers, initializer=_init, initargs=(f1,))
    table = table_of(f1, fp1, fam, ai, pool)
    gid = {f: i for i, (_, fs) in enumerate(table) for f in fs}
    label = [" / ".join(fs) + (f" ({s:.3f} Hz)" if s else " (no comb)") for s, fs in table]
    truth = np.array([gid.get(f, -1) for f in fam])
    print(f"{int(ai.sum())} AI training songs; groups (base spacings) from all of them:")
    for lab in label:
        print(f"  {lab}")

    done = ai.copy()
    if args.quick:
        keep = np.random.default_rng(0).choice(np.flatnonzero(ai), args.quick, replace=False)
        done = np.zeros(n, bool)
        done[keep] = True
        held = {h: v[:20] for h, v in held.items()}
    sharp, sp, base = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    hb = {}
    print(f"base spacings of {int(done.sum())} training songs ({(time.time() - t0) / 60:.0f} min)", flush=True)
    sharp[done], sp[done], base[done] = bases(pool, fp1[done])
    print(f"base spacings of {sum(len(v) for v in held.values())} new songs ({(time.time() - t0) / 60:.0f} min)",
          flush=True)
    for h, v in held.items():
        hb[h] = bases(pool, v)
    print(f"groups per fold and per left-out family ({(time.time() - t0) / 60:.0f} min)", flush=True)

    # ---- cv ----
    g = np.full(n, -1)
    for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(fp1, labels, groups):
        use = np.ones(n, bool)
        use[te] = False
        te = te[done[te]]
        g[te] = match(f1, table_of(f1, fp1, fam, use & ai, pool), base[te], gid)
    right = (g >= 0) & (g == truth)
    ND = wt.name_cut(np.where(g >= 0, sharp, -1.0)[done], right[done])
    res = {"sha256": sha, "groups": label, "N_D": ND, "cv": {}, "logo": {}, "new": {}}

    def named_of(g_, sh_):
        return (g_ >= 0) & (sh_ >= ND)
    nmd = named_of(g, sharp)
    for f in fams + ["ALL AI"]:
        m = done & (ai if f == "ALL AI" else fam == f)
        res["cv"][f] = gt.score(g[m], nmd[m], truth[m])
        res["cv"][f]["unknown decoder"] = float(((g[m] < 0) & (sharp[m] >= ND)).mean())

    # ---- leave one family out ----
    for f in (fams[:2] if args.quick else fams):
        rows = done & (fam == f)
        gl = match(f1, table_of(f1, fp1, fam, ai & (fam != f), pool), base[rows], gid)
        res["logo"][f] = gt.score(gl, named_of(gl, sharp[rows]), truth[rows])
        un = (gl < 0) & (sharp[rows] >= ND)
        res["logo"][f]["unknown decoder"] = float(un.mean())
        res["logo"][f]["base at (unknown)"] = [f"{x:.2f} Hz {c}" for x, c in
                                               Counter(np.round(base[rows][un], 2)).most_common(3)]

    pool.close()
    pool.join()

    # ---- new songs ----
    for h, (sh, s_, bs) in hb.items():
        if not len(sh):
            continue
        fh = wt.family_of(h)
        gh = match(f1, table, bs, gid)
        nh = named_of(gh, sh)
        res["new"][h] = gt.score(gh, nh, np.full(len(sh), gid[fh] if fh else -1))
        un = (gh < 0) & (sh >= ND)
        res["new"][h] |= {"family": fh, "unknown decoder": float(un.mean()),
                          "named as": {label[i]: int(c) for i, c in Counter(gh[nh]).most_common(3)},
                          "base at (unknown)": [f"{x:.2f} Hz {c}" for x, c in
                                                Counter(np.round(bs[un], 2)).most_common(3)]}

    # ---- rule ----
    kn = gt.pooled([res["new"][h] for h in wt.KNOWN])
    lg = gt.pooled(list(res["logo"].values()))
    un = gt.pooled([res["new"][h] for h in wt.UNSEEN])
    cv = res["cv"]["ALL AI"]
    summ = {"cv named": cv["named"], "cv right among named": cv["right among named"],
            "new known: named": kn["named"], "new known: right among named": kn["right among named"],
            "never seen (logo): named wrong": lg["named wrong"],
            "never seen (MiniMax + YuE2): named wrong": un["named wrong"]}
    checks = {"(1) cv named >= 50%": summ["cv named"] >= wt.MIN_CV_NAMED,
              "(2) new known: >= 90% of named right, >= 50% named":
                  summ["new known: right among named"] >= wt.MIN_NEW_RIGHT
                  and summ["new known: named"] >= wt.MIN_NEW_NAMED,
              "(3) never seen: <= 20% named wrong": summ["never seen (logo): named wrong"] <= wt.MAX_UNSEEN
                  and summ["never seen (MiniMax + YuE2): named wrong"] <= wt.MAX_UNSEEN}
    res |= {"summary": summ, "checks": checks,
            "verdict": "decoder names when sure" if all(checks.values()) else "most like stays"}
    for part in (res["cv"], res["logo"], res["new"]):
        for e in part.values():
            for k in [k for k in e if k.startswith("_")]:
                del e[k]
    if args.quick:
        print(f"code check done ({(time.time() - t0) / 60:.0f} min); scores not shown")
        return

    def row(e):
        return (f"named {100 * e['named']:5.1f}%  right|named {100 * e['right among named']:5.1f}%  "
                f"wrong {100 * e['named wrong']:5.1f}%  unknown decoder {100 * e['unknown decoder']:5.1f}%")
    print(f"\nN_D = {ND:.2f}")
    for part in ("cv", "logo", "new"):
        print(f"\n{part}:")
        for k, e in res[part].items():
            extra = ""
            if part == "new":
                extra = f"  as {e['named as']}"
            if part != "cv" and e["base at (unknown)"]:
                extra += f"  unknown at {e['base at (unknown)']}"
            print(f"  {k:30s}{row(e)}{extra}")
    print()
    for k, x in summ.items():
        print(f"{k:42s}{100 * x:6.1f}%")
    print("\n" + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in checks.items()) + f" -> {res['verdict']}")
    print(f"({(time.time() - t0) / 60:.0f} min)")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
