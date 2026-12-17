r"""Which generator made this song? (attribution)

The shipped model (model_twoband.joblib) is a logistic regression with one class per generator family plus "real".
For a song it calls AI, `predict` prints "most like <family>": the AI class with the highest probability. How often
that name is right was never measured. Here, on the stored fakeprints (no download):
  cv     the same 5 folds as speedaudio_test.py (grouped by artist): out-of-fold class probabilities for every
         training song; share named right per family, and the confusions.
  logo   leave one family out (16 fits): what the model says about a generator it never saw.
  final  trained on all songs, then new songs of trained families, mostly newer versions (fresh44 Suno V5.5 and
         Lyria 3; fresh2 Mureka O1, Sonauto and Suno V5.5; the robustness test's Udio songs), and new songs of
         never-seen generators (fresh44 MiniMax, fresh2 YuE2).
q = the top family's share of P(AI) = P(top family) / (1 - P(real)): how sure the name is.
For information only: the same LR with each AI family weighted equally (cv), the robustness conditions (MP3, Ogg, EQ,
noise, speed, pitch) and fresh2's speed-changed songs.

Rule fixed before any score was seen. N = the lowest q at which at least 95% of the cv AI songs with q >= N are named
right (pooled). `predict` would then say "made by <family>" when q >= N and "generator unknown" below, if
  (1) cv: at least 50% of the AI songs get a name,
  (2) new songs of trained families (pooled): at least 90% of the named ones are right, and at least 50% get a name,
  (3) never-seen generators: at most 20% get a name, both in leave-one-family-out (pooled over its songs) and on
      MiniMax + YuE2 (pooled).
Otherwise "most like <family>" stays as it is (a hint, not a claim). If only (3) fails: names can be trusted for known
generators, but a new generator would get a wrong name.
Every AI song counts (also the ones the detector misses); the shares among songs the classifier catches are shown too.

  python -I which_test.py --quick 3000     # code check: no scores shown or saved
  python -I which_test.py                  # reports\which_test.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "which_test.json"
FRESH2 = HERE / "features_tm" / "fresh2"
KNOWN = {"fresh44 suno_v5.5": "suno", "fresh44 lyria3": "lyria", "fresh2 mureka_o1": "mureka",
         "fresh2 sonauto": "sonauto", "fresh2 suno_v55": "suno", "robust clean | udio": "udio"}
UNSEEN = ("fresh44 minimax3", "fresh2 yue2")
TARGET, MIN_CV_NAMED, MIN_NEW_RIGHT, MIN_NEW_NAMED, MAX_UNSEEN = 0.95, 0.50, 0.90, 0.50, 0.20


def fit(X, fam, use, real, balanced=False):
    """Per-family LR as model_zoo.fit_score("family") (rows `use` only, real and AI weighted equally); balanced: each
    AI family also weighted equally. Returns (classes, X -> class probabilities)."""
    from sklearn.linear_model import LogisticRegression
    from model_zoo import weights
    w = weights(~real, use)
    if balanced:
        ai = use & ~real
        fams = sorted(set(fam[ai]))
        tot = w[ai].sum()
        for f in fams:
            m = ai & (fam == f)
            w[m] = tot / len(fams) / m.sum()
    t = time.time()
    m = LogisticRegression(C=1.0, max_iter=5000).fit(X, np.where(use, fam, "real"), sample_weight=w)
    print(f"      fit ({'families equal' if balanced else 'as shipped'}): {(time.time() - t) / 60:.1f} min", flush=True)
    return [str(c) for c in m.classes_], m.predict_proba


def name(classes, P):
    """Per row: the top AI family, q (its share of P(AI)) and P(AI)."""
    r = classes.index("real")
    Q = P.copy()
    Q[:, r] = -1
    top = Q.argmax(1)
    pai = 1 - P[:, r]
    q = P[np.arange(len(P)), top] / np.maximum(pai, 1e-12)
    return np.array(classes)[top], q, pai


def name_cut(q, right):
    """The lowest q at which at least TARGET of the songs with q >= it are named right (inf if none)."""
    o = np.argsort(-q)
    acc = np.cumsum(right[o]) / np.arange(1, len(o) + 1)
    ok = np.flatnonzero(acc >= TARGET)
    return float(q[o][ok[-1]]) if len(ok) else float("inf")


def family_of(h):
    """The trained family a held-out set belongs to, or None (never-seen generator)."""
    if h.replace(" speed", "") in KNOWN:
        return KNOWN[h.replace(" speed", "")]
    if h.startswith("robust"):
        return {"udio": "udio", "suno_v5.5": "suno"}.get(h.split("| ")[-1])
    return None


def top_wrong(true, pred, k=3):
    """Most common wrong names, as 'family share%'."""
    c = Counter(pred[pred != true])
    return [f"{f} {100 * v / len(true):.0f}%" for f, v in c.most_common(k)]


def load(quick):
    import temporal_test as tt
    tt.SKIP |= {"tstd0", "tstd1", "tco0", "tco1", "shape0", "shape1", "stereo"}
    d, hold, fr = tt.load(HERE / "features_tm", quick)
    held = {}
    src = fr["sources"].astype(str)
    for s in sorted(set(src)):
        if not s.startswith("real"):
            held[f"fresh44 {s}"] = np.hstack([fr["fp0"][src == s], fr["fp1"][src == s]])
    for s in ("mureka_o1", "sonauto", "suno_v55", "yue2"):
        z = np.load(FRESH2 / f"{s}.npz")
        held[f"fresh2 {s}"] = np.hstack([z["fp0"], z["fp1"]])
        held[f"fresh2 {s} speed"] = np.hstack([z["fp0_s"], z["fp1_s"]])
    r = np.load(HERE / "features_hq" / "unseen" / "robust.npz")
    rs = r["sources"].astype(str)
    for c_, cond in enumerate(r["conditions"].astype(str)):
        for s in ("udio", "suno_v5.5", "minimax3"):
            held[f"robust {cond} | {s}"] = np.hstack([r["fp0"][c_][rs == s], r["fp1"][c_][rs == s]])
    held = {h: v.astype(np.float32) for h, v in held.items()}
    X = np.hstack([d.pop("fp0"), d.pop("fp1")]).astype(np.float32)
    return X, d["sources"], d["groups"], d["fam"], held


def main():
    from sklearn.model_selection import StratifiedGroupKFold
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    print(f"which_test.py sha256 {sha}\nLoading ...", flush=True)
    X, labels, groups, fam, held = load(args.quick)
    real = labels == "real"
    ai = ~real
    n = len(labels)
    classes = sorted(set(fam))
    fams = [c for c in classes if c != "real"]
    print(f"{n} songs ({int(real.sum())} real), {len(fams)} AI families; {X.nbytes / 1e9:.1f} GB; "
          f"{(time.time() - t0) / 60:.0f} min", flush=True)

    # ---- cv ----
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, labels, groups))
    variants = ("as shipped", "families equal")
    P = {v: np.zeros((n, len(classes))) for v in variants}
    for k, (_, te) in enumerate(folds, 1):
        print(f"cv fold {k} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        use = np.ones(n, bool)
        use[te] = False
        for v in variants:
            cl, f = fit(X, fam, use, real, v == "families equal")
            P[v][np.ix_(te, [classes.index(c) for c in cl])] = f(X[te])
    res = {"sha256": sha, "songs": {"training": n, "real": int(real.sum())}, "cv": {}}
    cv = {}
    for v in variants:
        nm, q, pai = name(classes, P[v])
        right = nm == fam
        N = name_cut(q[ai], right[ai])
        caught = pai > np.quantile(pai[real], 0.95)  # classifier alone, 5% of real songs flagged
        named = q >= N
        per = {}
        for f in fams:
            m = fam == f
            per[f] = {"songs": int(m.sum()), "right (top name)": float(right[m].mean()),
                      "named": float(named[m].mean()),
                      "right among named": float(right[m & named].mean()) if (m & named).any() else None,
                      "caught by classifier": float(caught[m].mean()),
                      "right among caught": float(right[m & caught].mean()) if (m & caught).any() else None,
                      "wrong names": top_wrong(fam[m], nm[m])}
        res["cv"][v] = {"N": N, "per family": per,
                        "ALL AI": {"right (top name)": float(right[ai].mean()),
                                   "right (mean over families)": float(np.mean([per[f]["right (top name)"]
                                                                                for f in fams])),
                                   "named": float(named[ai].mean()),
                                   "right among named": float(right[ai & named].mean()),
                                   "right among caught": float(right[ai & caught].mean()),
                                   "named among caught": float(named[ai & caught].mean())}}
        cv[v] = (N, caught)
    N = cv["as shipped"][0]

    # ---- leave one family out ----
    res["logo"] = {}
    for f in (fams[:2] if args.quick else fams):
        print(f"leave out {f} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        cl, fn = fit(X, fam, fam != f, real)
        m = fam == f
        nm, q, _ = name(cl, fn(X[m]))
        res["logo"][f] = {"songs": int(m.sum()), "named": float((q >= N).mean()),
                          "named as": [f"{g} {100 * c / m.sum():.0f}%" for g, c in Counter(nm[q >= N]).most_common(3)],
                          "top name": [f"{g} {100 * c / m.sum():.0f}%" for g, c in Counter(nm).most_common(3)]}

    # ---- final model: new songs ----
    print(f"final model ({(time.time() - t0) / 60:.0f} min)", flush=True)
    cl, fn = fit(X, fam, np.ones(n, bool), real)
    res["new"] = {}
    for h, xh in held.items():
        if not len(xh):
            continue
        nm, q, _ = name(cl, fn(xh))
        named = q >= N
        true = family_of(h)
        e = {"songs": int(len(xh)), "named": float(named.mean()), "family": true,
             "top name": [f"{g} {100 * c / len(xh):.0f}%" for g, c in Counter(nm).most_common(3)]}
        if true:
            e["right (top name)"] = float((nm == true).mean())
            e["right among named"] = float((nm[named] == true).mean()) if named.any() else None
            e["_right_named"] = int((nm[named] == true).sum())
        e["_named"] = int(named.sum())
        res["new"][h] = e

    # ---- rule ----
    nw = res["new"]
    known_named = sum(nw[h]["_named"] for h in KNOWN)
    known_songs = sum(nw[h]["songs"] for h in KNOWN)
    lg = res["logo"]
    summ = {"N": N, "cv named": res["cv"]["as shipped"]["ALL AI"]["named"],
            "cv right among named": res["cv"]["as shipped"]["ALL AI"]["right among named"],
            "new known: right among named": sum(nw[h]["_right_named"] for h in KNOWN) / max(known_named, 1),
            "new known: named": known_named / known_songs,
            "new known: right (top name)": sum(nw[h]["right (top name)"] * nw[h]["songs"] for h in KNOWN) / known_songs,
            "never seen (logo): named": sum(v["named"] * v["songs"] for v in lg.values())
            / sum(v["songs"] for v in lg.values()),
            "never seen (MiniMax + YuE2): named": sum(nw[h]["_named"] for h in UNSEEN)
            / sum(nw[h]["songs"] for h in UNSEEN)}
    res["summary"] = summ
    checks = {"(1) cv named >= 50%": summ["cv named"] >= MIN_CV_NAMED,
              "(2) new known: >= 90% of named right, >= 50% named": summ["new known: right among named"]
              >= MIN_NEW_RIGHT and summ["new known: named"] >= MIN_NEW_NAMED,
              "(3) never seen: <= 20% named (logo and MiniMax + YuE2)": summ["never seen (logo): named"] <= MAX_UNSEEN
              and summ["never seen (MiniMax + YuE2): named"] <= MAX_UNSEEN}
    res["checks"] = checks
    res["verdict"] = "made by <family> when sure" if all(checks.values()) else "most like <family> stays"
    for e in nw.values():
        for k in [k for k in e if k.startswith("_")]:
            del e[k]
    if args.quick:
        print(f"code check done ({(time.time() - t0) / 60:.0f} min); scores not shown")
        return

    for v in variants:
        c = res["cv"][v]
        print(f"\ncv, {v}: N = {c['N']:.3f}")
        print(f"  {'family':12s}{'songs':>6s}{'right':>8s}{'named':>8s}{'r|named':>9s}{'caught':>8s}{'r|caught':>9s}"
              "  wrong names")
        for f, e in c["per family"].items():
            print(f"  {f:12s}{e['songs']:6d}" + "".join(
                "     -  " if e[k] is None else f"{100 * e[k]:7.1f}%" for k in
                ("right (top name)", "named", "right among named", "caught by classifier", "right among caught"))
                + "  " + ", ".join(e["wrong names"]))
        print("  ALL AI: " + ", ".join(f"{k} {100 * x:.1f}%" for k, x in c["ALL AI"].items()))
    print("\nleave one family out (named = q >= N):")
    for f, e in lg.items():
        print(f"  {f:12s}{e['songs']:6d}  named {100 * e['named']:5.1f}%  as {', '.join(e['named as']) or '-'};"
              f"  top name {', '.join(e['top name'])}")
    print("\nnew songs:")
    for h, e in nw.items():
        line = f"  {h:34s}{e['songs']:5d}  named {100 * e['named']:5.1f}%"
        if e["family"]:
            rn = e["right among named"]
            line += (f"  right {100 * e['right (top name)']:5.1f}%  right|named "
                     + ("  -  " if rn is None else f"{100 * rn:5.1f}%") + f"  ({e['family']})")
        print(line + f"  top name {', '.join(e['top name'])}")
    print()
    for k, x in summ.items():
        print(f"{k:40s}{x:8.3f}")
    print("\n" + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in checks.items()) + f" -> {res['verdict']}")
    print(f"({(time.time() - t0) / 60:.0f} min)")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
