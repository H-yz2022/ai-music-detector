r"""MuQ, a pretrained music model, instead of the fakeprint: does it catch AI generators it has never seen?

MuQ (OpenMuQ/MuQ-large-msd-iter, weights CC BY-NC 4.0: research only) learned music from 24 kHz audio without labels.
IncrementDET (arXiv:2611.32023) reads its hidden layers and puts a logistic regression on top; its best layers were
the first two, close to the sound itself. embed_test.py tried CLAP the same way (final summary only): no.

Each song: 30 s from 40% into the song, mono, the same MP3 step for every song (44.1 kHz, the fakeprint's setting),
24 kHz, same loudness. MuQ reads the middle 10 s (30 s would take 14 hours on this laptop; the paper used 5 s; changed
before any song was scored); hidden states 0-6, mean and standard deviation over time (7 x 2,048 numbers). The later
layers are skipped to halve the computing time. On top: logistic regression, one class per family (C = 0.1,
standardized, real and AI balanced). The layer is chosen inside each training set (best mean AUC over families,
5-fold cv grouped by artist), so a left-out family never influences it.

Songs (streamed, no audio kept; features_tm\muq\, resumes):
  pool      real: FMA small 800, Internet Archive netlabels 200
            AI:   8 comb families of Echoes, 100 each (ACE-Step, Brev, DiffRhythm, ElevenLabs, Producer, Stable Audio,
                  Suno, Udio); Mubert 149, Mureka v9 300, Lyria Pro 3 100
  held out  real: Internet Archive jamendo-albums / hiphopmixtapes / opensource_audio 150 each, jam-alt 79
            AI:   Lyria 3 51
  +1%       sped-up copies of 40 Suno, 40 ACE-Step, 40 ElevenLabs and 60 FMA songs (what breaks the fakeprint)
The picks of embed_test.py are reused (reports\embed_test_plan.json); the new ones are in reports\muq_test_plan.json.

Tests, cut-offs at 5% and 2% of the pool's real songs (out of fold):
  T1 cv per family    T2 one family left out    T3 held-out songs    T4 shipped detector (B) or MuQ    T5 +1% speed
Rules fixed before any song is scored:
  ALONE   MuQ can stand on its own if T2, averaged over the 11 families at the 5% cut-off, is at least the shipped
          detector's 62.3% on the same families (family_bank_test.json, logo with bank) and it flags at most 6% of
          the held-out real songs.
  HELPER  the same rule CLAP failed: T2 averaged over Lyria, Mubert and Mureka at the 2% cut-off at least 25%; B or
          MuQ (2%) flags at most 6.5% of the held-out real songs; Lyria 3 at the 2% cut-off at least 30%.
Anything that passes still needs a fresh test: the held-out songs were already used for CLAP.

  ..\.venv-muq\Scripts\python.exe -I muq_test.py --n 2 --out <scratch>   # code check
  ..\.venv-muq\Scripts\python.exe -I muq_test.py                         # ~5.4 GB streamed, several hours
  ..\.venv-muq\Scripts\python.exe -I muq_test.py --report
"""
import argparse
import json
import os
import random
import sys
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path, PurePosixPath

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1" if "--report" not in sys.argv else "6")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HOME", str(HERE.parent / ".hf-cache"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402

import embed_test as et  # noqa: E402

OUT = HERE / "features_tm" / "muq"
PLAN = HERE / "reports" / "muq_test_plan.json"
LAYERS = 7  # hidden states 0-6
MUQ_SECONDS = 10
COMB = ("acestep", "brev", "diffrhythm", "elevenlabs", "producer", "stableaudio", "suno", "udio")
NO_COMB = ("lyria", "mubert", "mureka")
POOL_REAL = ("fma_small", "fma_extra", "netlabels")
POOL_AI = COMB + ("mubert", "mureka", "lyria_pro3")
HELD_REAL, HELD_AI = et.HELD_REAL, et.HELD_AI
FAMILY = et.FAMILY | {g: g for g in COMB}
SPEED = {"suno": 40, "acestep": 40, "elevenlabs": 40, "fma_small": 60}
CHUNK = 100


def make_plan():
    import fresh44_test as f44
    from build_fakeprints import echoes_name
    plan = json.loads((HERE / "reports" / "embed_test_plan.json").read_text())
    rng = random.Random(1)
    with open(HERE / "features" / "fma_artists.csv") as fh:
        artist = {int(r.split(",")[0]): r.split(",")[1].strip() for r in fh.read().splitlines()[1:]}

    def where(url, i):
        return [url, i.header_offset, i.compress_size, i.compress_type, len(i.filename.encode())]
    have = {it["name"] for it in plan["fma_small"]}
    ents = sorted((i for i in zipfile.ZipFile(f44.RemoteFile(et.FMA_SMALL)).infolist() if i.filename.endswith(".mp3")
                   and f"fma/{PurePosixPath(i.filename).name}" not in have), key=lambda i: i.filename)
    plan["fma_extra"] = [{"name": f"fma/{PurePosixPath(i.filename).name}", "kind": "zip_clip",
                          "group": f"fma:{artist.get(int(PurePosixPath(i.filename).stem), i.filename)}",
                          "where": where(et.FMA_SMALL, i)} for i in rng.sample(ents, 500)]
    by = {}
    for i in zipfile.ZipFile(f44.RemoteFile(et.ECHOES)).infolist():
        if i.filename.lower().endswith(".mp3"):
            by.setdefault(PurePosixPath(echoes_name(i.filename)).parent.name.lower(), []).append(i)
    for g in COMB:
        plan[g] = [{"name": f"{g}/{PurePosixPath(i.filename).name}", "kind": "zip_song", "where": where(et.ECHOES, i)}
                   for i in rng.sample(sorted(by[g], key=lambda i: i.filename), 100)]
        for it in plan[g]:
            it["group"] = it["name"]
    for s, n in SPEED.items():
        for it in plan[s][:n]:
            it["speed"] = True
    return plan


BUNDLE = None


def scores_and_audio(data, sr):
    """The shipped detector's two scores (one 30 s window) and the audio MuQ gets (24 kHz mono, same MP3 step)."""
    import detect
    import fakeprint as fpm
    from audio_io import load_audio_bytes
    from fetch_data import to_format
    x, _, _, _ = detect.two_band_window(data, sr, BUNDLE)
    p = float(detect.ai_proba(BUNDLE["model"], x[None, :])[0])
    n0 = len(BUNDLE["bands"][0]["freqs"])
    share, _ = fpm.bank_score(np.asarray(BUNDLE["bands"][1]["freqs"], np.float64), x[None, n0:], BUNDLE["bank"])
    level = BUNDLE["bands"][1]["mp3_level"]
    a, _ = load_audio_bytes(to_format(data, sr, 44100, level), target_sr=24000, max_duration=et.SECONDS)
    a = a[0]
    mid = max(0, (len(a) - MUQ_SECONDS * 24000) // 2)
    a = a[mid: mid + MUQ_SECONDS * 24000]
    a = a * (0.07 / (np.sqrt(np.mean(a ** 2)) + 1e-9))
    return p, float(share[0]), np.clip(a, -1, 1).astype(np.float32)


def work(job):
    """Worker: [(name, group, sr, speed, p, bank share, 24 kHz audio)], error text, bytes read."""
    global BUNDLE
    import joblib
    from scipy.signal import resample_poly
    if BUNDLE is None:
        BUNDLE = joblib.load(et.MODEL)
    try:
        songs, got = et.songs_of(job)
    except Exception as exc:
        return [], f"{job['name']}: {type(exc).__name__}: {exc}"[:160], 0
    out, errs = [], []
    for name, data, sr in songs:
        if sr < 44100 or len(data) < sr * 20:
            errs.append(f"{name}: {sr} Hz, {len(data) / max(sr, 1):.1f} s")
            continue
        group = job["group"] if job["kind"] != "parquet" else name
        try:
            out.append((name, group, int(sr), 1.0, *scores_and_audio(data, sr)))
            if job.get("speed"):
                out.append((name, group, int(sr), 1.01, *scores_and_audio(resample_poly(data, 100, 101, axis=0), sr)))
        except Exception as exc:
            errs.append(f"{name}: {type(exc).__name__}: {exc}"[:160])
    return out, "; ".join(errs), got


class Muq:
    def __init__(self, threads):
        import torch
        from muq import MuQ
        torch.set_num_threads(threads)
        self.torch = torch
        self.model = MuQ.from_pretrained(et_model()).eval()
        # the last hidden state gets an extra normalisation, so run one layer more than needed and drop it
        enc = self.model.model.conformer
        enc.layers = enc.layers[:LAYERS]

    def __call__(self, a):
        with self.torch.no_grad():
            h = self.model(self.torch.from_numpy(a)[None], output_hidden_states=True).hidden_states[:LAYERS]
        return np.stack([np.concatenate([x[0].mean(0).numpy(), x[0].std(0).numpy()]) for x in h]).astype(np.float32)


def et_model():
    return "OpenMuQ/MuQ-large-msd-iter"


def download(plan, workers, threads):
    import fresh44_test as f44
    OUT.mkdir(parents=True, exist_ok=True)
    muq, t0, total, done = Muq(threads), time.time(), 0, 0
    n_all = sum(len(v) for v in plan.values())
    with ProcessPoolExecutor(workers, initializer=f44.quiet_worker) as pool:
        for source, items in plan.items():
            for c in range(0, len(items), CHUNK):
                f = OUT / f"{source}__{c // CHUNK:02d}.npz"
                part = items[c:c + CHUNK]
                done += len(part)
                if f.exists():
                    continue
                rows, errs, todo, futs = [], [], list(part), set()
                while todo or futs:  # only a few songs in memory at a time
                    while todo and len(futs) < workers + 3:
                        futs.add(pool.submit(work, todo.pop(0)))
                    ready, futs = wait(futs, return_when=FIRST_COMPLETED)
                    for fut in ready:
                        res, err, got = fut.result()
                        total += got
                        if err:
                            errs.append(err)
                        rows += [(*r[:6], muq(r[6])) for r in res]
                rows.sort(key=lambda r: (r[0], r[3]))
                if not rows:
                    print(f"{source}: nothing read (e.g. {errs[:1]})", flush=True)
                    continue
                cols = list(zip(*rows))
                np.savez(f, names=np.array(cols[0]), groups=np.array(cols[1]), sr=np.array(cols[2]),
                         speed=np.array(cols[3]), p=np.array(cols[4]), share=np.array(cols[5]),
                         muq=np.stack(cols[6]), skipped=np.array(errs, dtype=str))
                print(f"{source} {c // CHUNK}: {len(rows)} rows, {len(errs)} problems"
                      f"{' (e.g. ' + errs[0] + ')' if errs else ''}; {done}/{n_all} jobs, {total / 1e9:.2f} GB, "
                      f"{(time.time() - t0) / 60:.0f} min", flush=True)


# ---------- the tests ----------

class Family:
    """Logistic regression, one class per family; score = 1 - P(real)."""

    def __init__(self, X, fam):
        from sklearn.linear_model import LogisticRegression
        real = fam == "real"
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        w = np.where(real, 0.5 / real.sum(), 0.5 / (~real).sum()) * len(fam)
        self.m = LogisticRegression(C=0.1, max_iter=3000).fit((X - self.mu) / self.sd, fam, sample_weight=w)
        self.r = list(self.m.classes_).index("real")

    def __call__(self, X):
        return 1 - self.m.predict_proba((X - self.mu) / self.sd)[:, self.r]


def folds(fam, groups):
    from sklearn.model_selection import StratifiedGroupKFold
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(fam, fam, groups))


def oof(X, fam, groups):
    s = np.zeros(len(fam))
    for tr, te in folds(fam, groups):
        s[te] = Family(X[tr], fam[tr])(X[te])
    return s


def pick_layer(X, fam, groups):
    """Best layer by mean AUC over the families in this training set; returns (layer, its out-of-fold scores, AUCs)."""
    from sklearn.metrics import roc_auc_score
    real, best, aucs = fam == "real", None, []
    for k in range(X.shape[1]):
        s = oof(X[:, k], fam, groups)
        a = np.mean([roc_auc_score((fam == g)[real | (fam == g)], s[real | (fam == g)]) for g in sorted(set(fam)) if g != "real"])
        aucs.append(float(a))
        if best is None or a > best[0]:
            best = (a, k, s)
    return best[1], best[2], aucs


def report():
    import joblib
    b = joblib.load(et.MODEL)
    data = {}
    for p in sorted(OUT.glob("*.npz")):
        z = np.load(p)
        data.setdefault(p.stem.split("__")[0], []).append({k: z[k] for k in z.files if k != "skipped"})
    data = {s: {k: np.concatenate([d[k] for d in v]) for k in v[0]} for s, v in data.items()}
    fast = {s: {k: v[d["speed"] > 1] for k, v in d.items()} for s, d in data.items() if (d["speed"] > 1).any()}
    data = {s: {k: v[d["speed"] == 1] for k, v in d.items()} for s, d in data.items()}
    for s in ("netlabels", "ia_jamendo", "ia_mixtapes", "ia_community"):  # the plan has 30% spare items
        want = 200 if s == "netlabels" else 150
        data[s] = {k: v[:want] for k, v in data[s].items()}
    X = np.concatenate([data[s]["muq"] for s in POOL_REAL + POOL_AI])
    fam = np.concatenate([[FAMILY.get(s, "real")] * len(data[s]["names"]) for s in POOL_REAL + POOL_AI])
    names = np.concatenate([data[s]["names"] for s in POOL_REAL + POOL_AI])
    groups = np.concatenate([data[s]["groups"] for s in POOL_REAL + POOL_AI])
    real, fams = fam == "real", sorted(set(fam) - {"real"})
    res = {"songs": {s: len(d["names"]) for s, d in data.items()}}
    t0 = time.time()

    layer, s, aucs = pick_layer(X, fam, groups)
    c5, c2 = np.quantile(s[real], 0.95), np.quantile(s[real], 0.98)
    res["layer"], res["auc per layer"] = layer, aucs
    res["T1"] = {g: [float(np.mean(s[fam == g] > c)) for c in (c5, c2)] for g in fams}
    print(f"songs {res['songs']}\nlayer {layer}, AUC per layer {[round(a, 3) for a in aucs]} ({(time.time() - t0) / 60:.0f} min)", flush=True)

    shipped = json.loads((HERE / "reports" / "family_bank_test.json").read_text())["family"]["logo"]
    res["T2"] = {}
    for g in fams:
        k = fam != g
        la, sk, _ = pick_layer(X[k], fam[k], groups[k])
        st = Family(X[k][:, la], fam[k])(X[fam == g][:, la])
        res["T2"][g] = [float(np.mean(st > np.quantile(sk[real[k]], q))) for q in (0.95, 0.98)] + [int(la), shipped[g][1]]
        print(f"  left out {g:12s} 5%: {100 * res['T2'][g][0]:5.1f}%  2%: {100 * res['T2'][g][1]:5.1f}%  (layer {la}; "
              f"shipped {100 * shipped[g][1]:.1f}%; {(time.time() - t0) / 60:.0f} min)", flush=True)
    mean = {"all 5%": float(np.mean([res["T2"][g][0] for g in fams])), "shipped": float(np.mean([shipped[g][1] for g in fams])),
            "no comb 2%": float(np.mean([res["T2"][g][1] for g in NO_COMB])),
            "no comb 5%": float(np.mean([res["T2"][g][0] for g in NO_COMB]))}
    res["T2 mean"] = mean

    final = Family(X[:, layer], fam)
    rank = lambda ref, v: np.searchsorted(ref, v, side="right") / len(ref)  # noqa: E731

    def b_flag(d):
        return np.maximum(rank(b["real_scores"]["clf"], d["p"]),
                          rank(b["bank"]["real_bank"], d["share"])) > b["bank"]["clf_bank_cutoff"]
    res["T3/T4"], rows = {}, []
    for h in HELD_REAL + HELD_AI:
        d = data[h]
        sc, bf = final(d["muq"][:, layer]), b_flag(d)
        fl = np.stack([bf, sc > c5, sc > c2, bf | (sc > c2)])
        res["T3/T4"][h] = [float(v) for v in fl.mean(1)] + [len(sc)]
        if h in HELD_REAL:
            rows.append(fl)
    allr = np.concatenate(rows, 1).mean(1)
    res["T3/T4"]["all held-out real"] = [float(v) for v in allr] + [int(sum(r.shape[1] for r in rows))]

    # T5: sped-up copies scored by the fold model that did not train on the song
    where = {n: i for i, n in enumerate(names)}
    fs = {}
    for tr, te in folds(fam, groups):
        m = Family(X[tr][:, layer], fam[tr])
        te = set(te.tolist())
        for src, d in fast.items():
            ok = np.array([where.get(n, -1) in te for n in d["names"]])
            if ok.any():
                fs.setdefault(src, []).append(np.stack([m(d["muq"][ok][:, layer]) > c5, b_flag(d)[ok]]))
    res["T5"] = {}
    for src, v in fs.items():
        idx = [where[n] for n in fast[src]["names"] if n in where]
        v = np.concatenate(v, 1).mean(1)
        res["T5"][src] = {"MuQ normal": float(np.mean(s[idx] > c5)), "MuQ +1%": float(v[0]), "shipped +1%": float(v[1]), "songs": len(idx)}

    res["checks"] = {
        "ALONE unseen families >= shipped": mean["all 5%"] >= mean["shipped"],
        "ALONE held-out real <= 6%": bool(allr[1] <= 0.06),
        "HELPER no-comb left out >= 25% at 2%": mean["no comb 2%"] >= 0.25,
        "HELPER B or MuQ <= 6.5% of real": bool(allr[3] <= 0.065),
        "HELPER Lyria 3 >= 30% at 2%": res["T3/T4"]["lyria3"][2] >= 0.30}
    print("T1 cv 5% / 2%: " + ", ".join(f"{g} {100 * v[0]:.0f}/{100 * v[1]:.0f}" for g, v in res["T1"].items()))
    print("T2 mean:", {k: round(100 * v, 1) for k, v in mean.items()})
    print(f"{'held out':20s}{'B':>8s}{'MuQ 5%':>8s}{'MuQ 2%':>8s}{'B|MuQ2':>8s}{'songs':>7s}")
    for h, v in res["T3/T4"].items():
        print(f"{h:20s}" + "".join(f"{100 * a:7.1f}%" for a in v[:4]) + f"{v[4]:7d}")
    print("T5:", {k: {a: round(c, 2) for a, c in v.items()} for k, v in res["T5"].items()})
    for k, v in res["checks"].items():
        print(f"  {'pass' if v else 'FAIL'}  {k}")
    (HERE / "reports" / "muq_test.json").write_text(json.dumps(res, indent=1))


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--n", type=int, default=0, help="jobs per source, for a quick code check")
    ap.add_argument("--only", nargs="+", default=None, help="only these sources (code check)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out:
        OUT = Path(args.out)
    if args.report:
        return report()
    if not PLAN.exists():
        PLAN.write_text(json.dumps(make_plan(), indent=1))
    plan = json.loads(PLAN.read_text())
    print("plan: " + ", ".join(f"{s} {len(v)}" for s, v in plan.items()), flush=True)
    if args.only:
        plan = {s: plan[s] for s in args.only}
    if args.n:
        plan = {s: v[: args.n] for s, v in plan.items()}
    download(plan, args.workers, args.threads)
    if not args.n and not args.only:
        report()


if __name__ == "__main__":
    main()
