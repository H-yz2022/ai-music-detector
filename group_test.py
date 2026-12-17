r"""Name the decoder group instead of the generator (follow-up of which_test.py).

which_test.py: the per-family classifier names a trained generator right 93% of the time, but newer versions only 58%
of the time, and a never-seen generator gets a confident wrong name. Many mistakes were between generators that share
a decoder comb (Suno and Brev, both at exactly 200.00 Hz). So here the name is a decoder group, not a product.

Groups, from the training songs only (the shipped spacing bank's own rule): each AI family's comb spacing is the
precise comb of its mean 5-16 kHz fakeprint, if sharp enough (>= 8, as the bank); families within 0.02 Hz of each other
form one group; a family with no clear comb is a group of its own. On all training songs this is the shipped bank:
acestep / stableaudio 172.27 Hz, brev / elevenlabs / suno 200.00 Hz, and one group each for the others.

Three ways to name a song's group:
  A  classifier: the per-family probabilities summed per group; named if the top group's share of P(AI) >= N_A.
  B  comb: the bank spacing at which the song's comb stands out most (share of real training songs below, as in the
     shipped bank); named if that share >= N_B. The spacings come from the training rows only (refit per fold; in
     leave-one-family-out without the left-out family), so a decoder it never saw has no spacing to match.
     Run 2 fix: a clear comb is above every real song (share 1.0) at its spacing and at its multiples, so several
     spacings tie; run 1 took the first in the list and named nothing (reports\group_test_run1.json). Ties now go to
     the spacing where the comb score itself is highest. Nothing else changed.
  C  B if B names the song, else A.
N_A, N_B as which_test.py's N: the lowest cut at which 95% of the cv AI songs named at or above it are right.
A name is right if it is the group of the song's family (groups from all training songs). A new version counts as its
family (Suno V5.5 -> the Suno group). MiniMax and YuE2 have no trained family, so any name is wrong for them; a
left-out family is right only if named by its group mates (so only acestep, stableaudio, brev, elevenlabs, suno can be).

Rule fixed before any score was seen (which_test.py's thresholds; (3) now counts wrong names, since a group mate can
name a left-out generator rightly). A way of naming is adopted if
  (1) cv: at least 50% of the AI songs get a name,
  (2) new songs of trained families (fresh44 Suno V5.5 and Lyria 3; fresh2 Mureka O1, Sonauto, Suno V5.5; robustness
      test Udio, pooled): at least 90% of the named ones are right, and at least 50% get a name,
  (3) never-seen generators: at most 20% get a wrong name, both in leave-one-family-out (pooled) and on
      MiniMax + YuE2 (pooled).
If more than one passes, the one that names the most of (2)'s songs. `predict` would then say "decoder like
<group>" when sure and "decoder unknown" below. If none passes, "most like" stays as it is.

  python -I group_test.py --quick 3000     # code check: no scores shown or saved
  python -I group_test.py                  # reports\group_test.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import which_test as wt  # noqa: E402  (sets OPENBLAS_NUM_THREADS)

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "group_test.json"
WAYS = ("A", "B", "C")


def groups_of(f1, fp1, fam, rows):
    """[[spacing or None, [families]]] from the AI songs in `rows`, as family_bank_test.Bank.spacings."""
    import fakeprint as fpm
    from family_bank_test import BANK_MIN
    out = []
    for g in sorted(set(fam[rows])):
        sharp, s0 = fpm.precise_comb(f1, fp1[rows & (fam == g)].mean(0))
        if sharp < BANK_MIN:
            out.append([None, [g]])
            continue
        for e in out:
            if e[0] is not None and abs(s0 - e[0]) < 0.02:
                e[1].append(g)
                break
        else:
            out.append([float(s0), [g]])
    return out


class Namer:
    """Group names with the full-data groups `table`; gid -1 = no group."""

    def __init__(self, table, bank):
        self.table, self.bank = table, bank
        self.gid = {f: i for i, (_, fs) in enumerate(table) for f in fs}
        self.label = [" / ".join(fs) + (f" ({s:.2f} Hz)" if s else " (no comb)") for s, fs in table]

    def by_classifier(self, classes, P):
        """(gid, q): top group of the summed family probabilities, and its share of P(AI)."""
        r = classes.index("real")
        G = np.zeros((len(P), len(self.table)))
        for j, c in enumerate(classes):
            if c != "real":
                G[:, self.gid[c]] += P[:, j]
        top = G.argmax(1)
        return top, G[np.arange(len(P)), top] / np.maximum(1 - P[:, r], 1e-12)

    def by_comb(self, groups, ref_real, target, rows=slice(None)):
        """(gid, share, spacing): the bank spacing (from `groups`) where the comb stands out most."""
        from family_bank_test import pct
        comb = [(s, fs) for s, fs in groups if s is not None]
        sh = np.array([pct(np.sort(self.bank.scores(s)["train"][ref_real]), self.bank.scores(s)[target][rows])
                       for s, _ in comb])
        z = np.array([self.bank.scores(s)[target][rows] for s, _ in comb])
        # ties (a clear comb is above every real song at its spacing and at its multiples: share 1.0 at several)
        # go to the spacing where the comb itself is strongest (run 1 took the first in the list)
        top = np.where(sh == sh.max(0), z, -np.inf).argmax(0)
        self.ties = getattr(self, "ties", []) + [(sh == sh.max(0)).sum(0)]
        gid = np.array([self.gid[comb[t][1][0]] for t in top])
        return gid, sh[top, np.arange(sh.shape[1])], np.array([comb[t][0] for t in top])


def score(name, named, truth):
    """Named share, right among named, wrong-named share (truth: gid per song, -1 = no right name)."""
    right = named & (name == truth)
    return {"named": float(named.mean()), "right among named": float(right.sum() / max(named.sum(), 1)),
            "named wrong": float((named & ~right).mean()), "_n": int(len(named)), "_named": int(named.sum()),
            "_right": int(right.sum()), "_wrong": int((named & ~right).sum())}


def pooled(es):
    n, nd, r, w = (sum(e[k] for e in es) for k in ("_n", "_named", "_right", "_wrong"))
    return {"named": nd / n, "right among named": r / max(nd, 1), "named wrong": w / n}


def main():
    from sklearn.model_selection import StratifiedGroupKFold
    from family_bank_test import Bank
    import joblib
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    print(f"group_test.py sha256 {sha}\nLoading ...", flush=True)
    X, labels, groups, fam, held = wt.load(args.quick)
    b = joblib.load(HERE / "model_twoband.joblib")
    n0 = len(b["bands"][0]["freqs"])
    f1 = np.asarray(b["bands"][1]["freqs"], np.float64)
    fp1 = X[:, n0:]
    real, ai = labels == "real", labels != "real"
    n = len(labels)
    classes = sorted(set(fam))
    fams = [c for c in classes if c != "real"]
    bank = Bank(f1, {"train": fp1, **{h: v[:, n0:] for h, v in held.items()}})
    table = groups_of(f1, fp1, fam, ai)
    nm = Namer(table, bank)
    truth = np.array([nm.gid.get(f, -1) for f in fam])
    print(f"{n} songs ({int(real.sum())} real); groups from all training songs:", flush=True)
    for lab in nm.label:
        print(f"  {lab}")

    # ---- cv ----
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, labels, groups))
    gA, qA = np.zeros(n, int), np.zeros(n)
    gB, qB = np.zeros(n, int), np.zeros(n)
    for k, (_, te) in enumerate(folds, 1):
        print(f"cv fold {k} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        use = np.ones(n, bool)
        use[te] = False
        cl, f = wt.fit(X, fam, use, real)
        gA[te], qA[te] = nm.by_classifier(cl, f(X[te]))
        gB[te], qB[te], _ = nm.by_comb(groups_of(f1, fp1, fam, use & ai), use & real, "train", te)
    NA = wt.name_cut(qA[ai], (gA == truth)[ai])
    NB = wt.name_cut(qB[ai], (gB == truth)[ai])
    tie_info = {"cv AI songs with share 1.0": float((qB[ai] == 1).mean()),
                "cv songs with 2+ tied spacings": float((np.concatenate(nm.ties) >= 2).mean())}
    print(f"  B ties: {tie_info}", flush=True)

    def ways(gA_, qA_, gB_, qB_):
        a, bb = qA_ >= NA, qB_ >= NB
        return {"A": (gA_, a), "B": (gB_, bb), "C": (np.where(bb, gB_, gA_), a | bb)}
    res = {"sha256": sha, "groups": nm.label, "N_A": NA, "N_B": NB, "B ties": tie_info, "cv": {}, "logo": {},
           "new": {}}
    for w, (g, m) in ways(gA, qA, gB, qB).items():
        res["cv"][w] = {f: score(g[fam == f], m[fam == f], truth[fam == f]) for f in fams}
        res["cv"][w]["ALL AI"] = score(g[ai], m[ai], truth[ai])

    # ---- leave one family out ----
    for f in (fams[:2] if args.quick else fams):
        print(f"leave out {f} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        rows = fam == f
        cl, fn = wt.fit(X, fam, ~rows, real)
        a = nm.by_classifier(cl, fn(X[rows]))
        bb = nm.by_comb(groups_of(f1, fp1, fam, ai & ~rows), real, "train", rows)
        res["logo"][f] = {w: score(g, m, truth[rows]) for w, (g, m) in ways(*a, *bb[:2]).items()}
        res["logo"][f]["comb at"] = sorted({f"{s:.2f}" for s in bb[2][bb[1] >= NB]})

    # ---- final model: new songs ----
    print(f"final model ({(time.time() - t0) / 60:.0f} min)", flush=True)
    cl, fn = wt.fit(X, fam, np.ones(n, bool), real)
    for h, xh in held.items():
        if not len(xh):
            continue
        fh = wt.family_of(h)
        tr = np.full(len(xh), nm.gid[fh] if fh else -1)
        a = nm.by_classifier(cl, fn(xh))
        bb = nm.by_comb(table, real, h)
        res["new"][h] = {w: score(g, m, tr) for w, (g, m) in ways(*a, *bb[:2]).items()}
        res["new"][h]["family"] = fh
        res["new"][h]["B named"] = {nm.label[i]: int(c) for i, c in zip(*np.unique(bb[0][bb[1] >= NB],
                                                                                    return_counts=True))}

    # ---- rule ----
    summ, checks = {}, {}
    for w in WAYS:
        kn = pooled([res["new"][h][w] for h in wt.KNOWN])
        lg = pooled([v[w] for v in res["logo"].values()])
        un = pooled([res["new"][h][w] for h in wt.UNSEEN])
        cv = res["cv"][w]["ALL AI"]
        summ[w] = {"cv named": cv["named"], "cv right among named": cv["right among named"],
                   "new known: named": kn["named"], "new known: right among named": kn["right among named"],
                   "never seen (logo): named wrong": lg["named wrong"],
                   "never seen (MiniMax + YuE2): named wrong": un["named wrong"]}
        s = summ[w]
        checks[w] = {"(1)": s["cv named"] >= wt.MIN_CV_NAMED,
                     "(2)": s["new known: right among named"] >= wt.MIN_NEW_RIGHT
                     and s["new known: named"] >= wt.MIN_NEW_NAMED,
                     "(3)": s["never seen (logo): named wrong"] <= wt.MAX_UNSEEN
                     and s["never seen (MiniMax + YuE2): named wrong"] <= wt.MAX_UNSEEN}
    passing = [w for w in WAYS if all(checks[w].values())]
    res |= {"summary": summ, "checks": checks,
            "verdict": max(passing, key=lambda w: summ[w]["new known: named"]) if passing else "none: most like stays"}
    for part in (res["cv"], res["logo"], res["new"]):
        for v in part.values():
            for e in v.values():
                if isinstance(e, dict):
                    for k in [k for k in e if k.startswith("_")]:
                        del e[k]
    if args.quick:
        print(f"code check done ({(time.time() - t0) / 60:.0f} min); scores not shown")
        return

    def row(e):
        return (f"named {100 * e['named']:5.1f}%  right|named {100 * e['right among named']:5.1f}%  "
                f"wrong {100 * e['named wrong']:5.1f}%")
    print(f"\nN_A = {NA:.3f}, N_B = {NB:.3f}")
    for part in ("cv", "logo", "new"):
        print(f"\n{part}:")
        for k, v in (res[part].items() if part != "cv" else
                     ((f, {w: res["cv"][w][f] for w in WAYS}) for f in fams + ["ALL AI"])):
            print(f"  {k:30s}" + "  |  ".join(f"{w}: {row(v[w])}" for w in WAYS)
                  + (f"  comb at {v['comb at']}" if part == "logo" else "")
                  + (f"  B named {v['B named']}" if part == "new" and not v["family"] else ""))
    print()
    for w in WAYS:
        print(f"{w}: " + ", ".join(f"{k} {100 * x:.1f}%" for k, x in summ[w].items())
              + "  -> " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in checks[w].items()))
    print(f"\nverdict: {res['verdict']}  ({(time.time() - t0) / 60:.0f} min)")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
