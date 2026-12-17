r"""Can a song be flagged with ALL models together, the fakeprint and the 16 without it (nofp_test.py)? No new training.

Ways to combine, fixed before looking (every model's score is first turned into its rank among real songs):
  any        flagged if ANY of the 17 models passes its own 5% cut-off (the simple idea)
  highest    highest rank of the 17, one shared 5% cut-off
  average    average rank of the 17, one shared 5% cut-off
  fp + vote  higher of: the fakeprint's rank, the average rank of the 12 other trained models (the 4 real-songs-only
             models are left out); one shared 5% cut-off
Same songs, splits and HELPER rule as nofp_test.py: at least 2 points more unseen families caught than the fakeprint
alone, and at most 6% of the new real songs flagged. The songs were used before, so a pass still needs a fresh test.

Also, to compare fairly: every method again with its cut-off moved until it flags as many new real songs as the
fakeprint does. That cut-off uses the test songs, so it only describes; it cannot pass anything.

  python -I all_models_test.py      # ~1 min -> reports\all_models_test.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from nofp_test import MODELS, SCORES, SETS  # noqa: E402
from nonlinear_test import pct  # noqa: E402

NAMES = ["fakeprint_family"] + [f"{w}_{k}" for w in SETS for k in MODELS]
VOTE = [i for i, n in enumerate(NAMES) if i and not n.endswith("oneclass")]
COMBINE = {
    "fakeprint": lambda r: r[0],
    "highest": lambda r: r.max(0),
    "average": lambda r: r.mean(0),
    "fp + vote": lambda r: np.maximum(r[0], r[VOTE].mean(0)),
}
# the two best pairs of nofp_test.py, added after seeing the results, only for the same-false-alarms comparison
PAIRS = {f"fp + {k}": lambda r, i=NAMES.index(f"all_{k}"): np.maximum(r[0], r[i]) for k in ("lgbm", "mlp")}


def main():
    S = [joblib.load(SCORES / f"{n}.joblib") for n in NAMES]
    y, fam = S[0]["y"], S[0]["fam"]
    assert all((s["labels"] == S[0]["labels"]).all() for s in S)

    def ranks(part, ref):
        return np.stack([pct(ref(s), part(s)) for s in S])
    ref = lambda s: s["oof"][~y]  # noqa: E731
    oof = ranks(lambda s: s["oof"], ref)
    fresh = {h: ranks(lambda s, h=h: s["fresh"][h], ref) for h in S[0]["fresh"]}
    logo = {g: {p: ranks(lambda s, p=p, g=g: s["logo"][g][p], lambda s, g=g: s["logo"][g]["cut"])
                for p in ("cut", "check", "ai")} for g in S[0]["logo"]}

    def table(f, share):
        """Flag rates when `share` of the calibration real songs may be flagged; f=None is the simple 'any' rule."""
        def flag(r, cal):
            if f is None:
                return (r > np.quantile(cal, 1 - share, axis=1)[:, None]).any(0)
            return f(r) > np.quantile(f(cal), 1 - share)
        fr = {h: flag(r, oof[:, ~y]) for h, r in fresh.items()}
        cv = flag(oof, oof[:, ~y])
        lo = {g: flag(d["ai"], d["cut"]) for g, d in logo.items()}
        return {"cv AI": float(cv[y].mean()), "cv real": float(cv[~y].mean()),
                "unseen": float(np.concatenate(list(lo.values())).mean()),
                "unseen real": float(np.mean([flag(d["check"], d["cut"]).mean() for d in logo.values()])),
                "new real": float(np.concatenate([v for h, v in fr.items() if h.startswith("new real")]).mean()),
                "families": {g: float(v.mean()) for g, v in lo.items()}, "fresh": {h: float(v.mean()) for h, v in fr.items()}}

    res = {"5% cut-off": {"any": table(None, 0.05)} | {n: table(f, 0.05) for n, f in COMBINE.items()}, "same new real": {}}
    base = res["5% cut-off"]["fakeprint"]
    for n, r in res["5% cut-off"].items():
        r["passes"] = n != "fakeprint" and r["unseen"] >= base["unseen"] + 0.02 and r["new real"] <= 0.06
    for n, f in {"any": None, **COMBINE, **PAIRS}.items():
        shares = [s for s in np.arange(0.001, 0.0801, 0.001) if table(f, s)["new real"] <= base["new real"] + 1e-9]
        if shares:
            res["same new real"][n] = table(f, max(shares)) | {"share": float(max(shares))}
    for part, rows in res.items():
        print(f"\n{part:16s}{'cv AI':>8s}{'cv real':>8s}{'unseen':>8s}{'(real)':>8s}{'newreal':>8s}{'jamalt':>8s}{'concert':>8s}"
              f"{'Suno5.5':>8s}{'MiniMax':>8s}{'Lyria3':>8s}{'u:lyria':>8s}{'u:muber':>8s}{'u:murek':>8s}{'u:udio':>8s}")
        for n, r in rows.items():
            v = [r[k] for k in ("cv AI", "cv real", "unseen", "unseen real", "new real")]
            v += [r["fresh"][k] for k in ("new real real_jamendo", "etree", "new AI suno_v5.5", "new AI minimax3", "new AI lyria3")]
            v += [r["families"][g] for g in ("lyria", "mubert", "mureka", "udio")]
            print(f"{n:16s}" + "".join(f"{100 * a:7.1f}%" for a in v) + ("  PASS" if r.get("passes") else ""))
    (Path(__file__).resolve().parent / "reports" / "all_models_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
