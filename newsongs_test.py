r"""The best helpers on NEW songs: fakeprint + MuQ, and fakeprint + stereo/shape/motion, scored once.

PROTOCOL (written, and the models and cut-offs saved with --freeze, before any of these songs was read)
Detectors
  B         the shipped detector (classifier + spacing bank, one 30 s window) at its shipped cut-off
  B + MuQ   THE MAIN ONE. Helper: MuQ layer 1 (picked in muq_test.py) + logistic regression per family, trained on
            all songs of muq_test.py, its held-out ones included. Flagged if the higher of B's rank and MuQ's rank
            among real songs passes one shared cut-off.
  fp + net  second helper, no download needed: the fakeprint classifier and the neural net on stereo + shape + motion
            of nofp_test.py, higher of two ranks. Mono files use the fakeprint only.
  MuQ       alone, for information.
Cut-offs: 5% of real songs that the fakeprint was not trained on (the 529 held-out real songs of muq_test.py, MuQ
  scores out of fold; for fp + net the new real songs of nofp_test.py). Earlier both were set on training sources,
  which let too many new real songs through.
Songs (30 s from 40% into the song; MUSDB: from 0:30 to 1:00)
  AI    ai-music/ai-music-deduplicated (MIT; songs people made on the apps): Mureka 150, Riffusion 150, Suno 100,
        Udio 100, from 10 random archives each. Riffusion is a family no model was trained on. No new Lyria songs:
        the only new set needs an access request.
  real  MTG-Jamendo 300: released 2012 or later, tagged pop / rock / hip-hop / r&b / soul / electronic etc., one per
        artist, not in jam-alt. MUSDB18-HQ 150 studio mixes (used once, in fresh_test.py, for the shipped detector
        only: new for both helpers).
Rule: a helper passes if (1) it flags at most 6% of the 450 new real songs, and (2) averaged over the four AI sources
  it catches at least 5 points more than B, and (3) no AI source drops by more than 5 points.
  With 450 real songs, a true 5% false-alarm rate shows up as 3.2% to 7.3% (95%).

  main venv:  python -I newsongs_test.py --freeze
  .venv-muq:  python -I newsongs_test.py --stream      # ~3 GB streamed, no audio kept (features_tm\newsongs\)
  main venv:  python -I newsongs_test.py --report      # reports\newsongs_test.json
"""
import argparse
import io
import json
import os
import random
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1" if "--stream" in sys.argv else "6")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

OUT = HERE / "features_tm" / "newsongs"
FROZEN = OUT / "frozen.joblib"
PLAN = HERE / "reports" / "newsongs_test_plan.json"
AIM = "https://huggingface.co/datasets/ai-music/ai-music-deduplicated/resolve/main/{0}/{0}_{1:06d}.tar"
AI = {"mureka": (49, 150), "riffusion": (14, 150), "suno": (65, 100), "udio": (33, 100)}  # archives, songs
MTG = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio/raw_30s_audio-{:02d}.tar"
MTG_DATA = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/"
GENRES = ("pop", "rock", "hiphop", "rap", "rnb", "soul", "electronic", "dance", "house", "indie", "poprock",
          "electropop", "popfolk", "alternative", "funk", "disco", "synthpop", "metal", "punkrock", "reggae", "country")
REAL = ("jamendo_new", "musdb")
TARS = 10
LAYER = 1


# ---------- the songs ----------

def walk(url, want):
    """Read a tar's headers one by one until want(name) has said yes often enough (it returns None to stop)."""
    import fresh44_test as f44
    off, out = 0, []
    while True:
        h, _ = f44.http_get(url, off, off + 511)
        if len(h) < 512 or h[257:262] != b"ustar":
            return out
        name = h[:100].rstrip(b"\0").decode("utf-8", "replace")
        size = int(h[124:136].rstrip(b"\0 ") or b"0", 8)
        ok = want(name)
        if ok is None:
            return out
        if ok:
            out.append((name, off + 512, size))
        off += 512 + (size + 511) // 512 * 512


def make_plan(seed=7):
    import fresh44_test as f44
    rng, plan = random.Random(seed), {}
    for fam, (n_tars, n) in AI.items():
        plan[fam] = []
        for t in rng.sample(range(n_tars), TARS):
            left = [n // TARS]

            def want(name, left=left):
                if not left[0]:
                    return None
                ok = name.endswith((".mp3", ".m4a"))
                left[0] -= ok
                return ok
            plan[fam] += [{"name": f"{fam}/{a}", "url": AIM.format(fam, t), "at": [o, s]} for a, o, s in walk(AIM.format(fam, t), want)]
        print(fam, len(plan[fam]), flush=True)
    text = {f: f44.http_get(MTG_DATA + f)[0].decode("utf-8").splitlines()[1:] for f in ("raw_30s.tsv", "raw.meta.tsv")}
    tags = {r.split("\t")[0]: {x.split("---")[1] for x in r.split("\t")[5:] if x.startswith("genre---")} for r in text["raw_30s.tsv"]}
    meta = {r.split("\t")[0]: r.split("\t") for r in text["raw.meta.tsv"]}

    def norm(s):
        return re.sub(r"[^a-z0-9]", "", s.lower())
    jam = " ".join(norm(i["name"]) for i in json.loads((HERE / "reports" / "embed_test_plan.json").read_text())["jamalt"])
    good = {}
    for k, g in tags.items():
        m = meta.get(k)
        if m and g & set(GENRES) and m[6] >= "2012" and not (len(norm(m[4])) > 3 and norm(m[4]) in jam):
            good[int(k.split("_")[1])] = m[1]
    print("MTG-Jamendo songs that fit:", len(good), flush=True)
    seen, plan["jamendo_new"] = set(), []
    for t in rng.sample(range(100), TARS):
        left = [300 // TARS]

        def want(name, left=left):
            if not left[0]:
                return None
            m = re.search(r"/(\d+)\.mp3$", name)
            if not m or int(m[1]) not in good or good[int(m[1])] in seen:
                return False
            seen.add(good[int(m[1])])
            left[0] -= 1
            return True
        plan["jamendo_new"] += [{"name": f"jamendo/{a}", "url": MTG.format(t), "at": [o, s]} for a, o, s in walk(MTG.format(t), want)]
    import zipfile
    import fresh_test as ft
    zi = [i for i in zipfile.ZipFile(f44.RemoteFile(ft.MUSDB)).infolist() if i.filename.endswith("/mixture.wav")]
    plan["musdb"] = [{"name": "musdb/" + i.filename.split("/")[-2], "zip": [i.header_offset, i.compress_size,
                      len(i.filename.encode())]} for i in sorted(zi, key=lambda i: i.filename)]
    print({s: len(v) for s, v in plan.items()}, flush=True)
    return plan


def read_song(job):
    """(30 s of audio: samples x channels, sample rate, bytes read)."""
    import embed_test as et
    import fresh44_test as f44
    import fresh_test as ft
    from more_real import mp3_sync
    if "zip" in job:
        data, sr, got = ft.zip_wav_start(*job["zip"], seconds=60.0)
        return data[int(30 * sr): int(60 * sr)], sr, got
    off, size = job["at"]
    if job["name"].endswith(".m4a"):
        import av
        blob, _ = f44.http_get(job["url"], off, off + size - 1)
        with av.open(io.BytesIO(blob)) as c:
            s = c.streams.audio[0]
            sr = s.rate
            rs = av.AudioResampler(format="fltp", layout=s.layout.name, rate=sr)
            parts = [f.to_ndarray() for fr in c.decode(s) for f in rs.resample(fr)]
        return et.middle(np.concatenate(parts, 1).T.astype(np.float64), sr), sr, len(blob)
    if size < 3_000_000:
        blob, _ = f44.http_get(job["url"], off, off + size - 1)
        data, sr = et.decode(blob)
        return et.middle(data, sr), sr, len(blob)
    a = off + int(size * et.OFFSET)
    blob, _ = f44.http_get(job["url"], a, min(off + size, a + 1_600_000) - 1)
    data, sr = et.decode(mp3_sync(blob))
    return data[: int(30 * sr)], sr, len(blob)


def work(job):
    import joblib
    import soundfile as sf
    import embed_test as et
    import muq_test as mt
    import temporal_build as tb
    if mt.BUNDLE is None:
        mt.BUNDLE = joblib.load(et.MODEL)
    try:
        data, sr, got = read_song(job)
        if sr < 44100 or len(data) < sr * 20:
            return job["name"], None, None, f"{sr} Hz, {len(data) / sr:.1f} s", got
        p, share, a = mt.scores_and_audio(data, sr)
        buf = io.BytesIO()
        sf.write(buf, data, sr, format="WAV", subtype="DOUBLE")
        tm, err = tb.song_features_tm(buf.getvalue(), mt.BUNDLE["bands"])
        if tm is None:
            return job["name"], None, None, err, got
        row = {"p": p, "bank_share": share, "sr": sr} | {k: tm[k] for k in ("fp0", "fp1", "stereo", "shape1", "tco1", "top")}
        return job["name"], row, a, "", got
    except Exception as exc:
        return job["name"], None, None, f"{type(exc).__name__}: {exc}"[:160], 0


def stream(n, out, workers=2):
    import fresh44_test as f44
    import muq_test as mt
    assert FROZEN.exists(), "run --freeze first"
    plan = json.loads(PLAN.read_text())
    out.mkdir(parents=True, exist_ok=True)
    muq, t0, total = mt.Muq(6), time.time(), 0
    with ProcessPoolExecutor(workers, initializer=f44.quiet_worker) as pool:
        for source, items in plan.items():
            if (out / f"{source}.npz").exists():
                continue
            todo, futs, rows, errs = list(items[:n] if n else items), set(), [], []
            while todo or futs:
                while todo and len(futs) < workers + 3:
                    futs.add(pool.submit(work, todo.pop(0)))
                ready, futs = wait(futs, return_when=FIRST_COMPLETED)
                for fut in ready:
                    name, row, a, err, got = fut.result()
                    total += got
                    if row is None:
                        errs.append(f"{name}: {err}")
                    else:
                        rows.append(row | {"name": name, "muq": muq(a)})
            rows.sort(key=lambda r: r["name"])
            if rows:
                np.savez(out / f"{source}.npz", skipped=np.array(errs, dtype=str), **{k: np.array([r[k] for r in rows]) for k in rows[0]})
            print(f"{source}: {len(rows)} songs, {len(errs)} problems {errs[:2]}; {total / 1e9:.2f} GB, "
                  f"{(time.time() - t0) / 60:.0f} min", flush=True)


# ---------- models and cut-offs, saved before the songs are read ----------

def rank(ref, v):
    return np.searchsorted(ref, v, side="right") / len(ref)


def b_rank(b, p, share):
    return np.maximum(rank(b["real_scores"]["clf"], p), rank(b["bank"]["real_bank"], share))


def freeze():
    import joblib
    import muq_test as mt
    import nofp_test as nf
    OUT.mkdir(parents=True, exist_ok=True)
    b = joblib.load(HERE / "model_twoband.joblib")
    parts = {}
    for p in sorted(mt.OUT.glob("*.npz")):
        z = np.load(p)
        parts.setdefault(p.stem.split("__")[0], []).append({k: z[k][z["speed"] == 1] for k in ("muq", "p", "share", "groups")})
    d = {s: {k: np.concatenate([x[k] for x in v]) for k in v[0]} for s, v in parts.items()}
    for s in ("netlabels", "ia_jamendo", "ia_mixtapes", "ia_community"):
        d[s] = {k: v[: 200 if s == "netlabels" else 150] for k, v in d[s].items()}
    src = np.concatenate([[s] * len(v["p"]) for s, v in d.items()])
    X, p, share, groups = (np.concatenate([v[k] for v in d.values()]) for k in ("muq", "p", "share", "groups"))
    X = X[:, LAYER]
    fam = np.array([mt.FAMILY.get(s, "real") for s in src])
    oof = mt.oof(X, fam, groups)
    ref = np.sort(oof[fam == "real"])
    cal = np.isin(src, mt.HELD_REAL)
    both = np.maximum(b_rank(b, p[cal], share[cal]), rank(ref, oof[cal]))
    out = {"muq": mt.Family(X, fam), "muq_ref": ref, "cut_b_muq": float(np.quantile(both, 0.95)),
           "cut_muq": float(np.quantile(rank(ref, oof[cal]), 0.95)), "cut_b": float(b["bank"]["clf_bank_cutoff"])}
    ai = fam != "real"
    print(f"MuQ trained on {len(fam)} songs ({int((~ai).sum())} real); cut-offs set on {int(cal.sum())} real songs: "
          f"B+MuQ rank > {out['cut_b_muq']:.4f}, MuQ rank > {out['cut_muq']:.4f}, B > {out['cut_b']:.4f}")
    f = np.maximum(b_rank(b, p, share), rank(ref, oof)) > out["cut_b_muq"]
    print("B+MuQ out of fold:", {g: round(float(f[fam == g].mean()), 3) for g in sorted(set(fam))})
    S = {n: joblib.load(nf.SCORES / f"{n}.joblib") for n in ("fakeprint_family", "all_mlp")}
    y = S["all_mlp"]["y"]
    hs = [h for h in S["all_mlp"]["fresh"] if h.startswith("new real")]
    refs = {n: np.sort(s["oof"][~y]) for n, s in S.items()}
    new = np.maximum(*(rank(refs[n], np.concatenate([S[n]["fresh"][h] for h in hs])) for n in S))
    out["net_refs"], out["cut_fp_net"] = refs, float(np.quantile(new, 0.95))
    for n, which, kind in (("fakeprint_family", "fakeprint", "family"), ("all_mlp", "all", "mlp")):
        Xn, labels, _, famn, _ = nf.load(which)
        yn, every = labels != "real", np.ones(len(labels), bool)
        scale = which != "fakeprint"
        mu, sd = (Xn.mean(0), Xn.std(0) + 1e-6) if scale else (0.0, 1.0)
        out[n] = {"mu": mu, "sd": sd, "f": nf.train(kind, ((Xn - mu) / sd).astype(np.float32), yn, famn, every)}
        del Xn
    try:
        joblib.dump(out, FROZEN)
    except Exception:  # train() returns a local function on some models: keep it with dill-style closure support
        import cloudpickle
        FROZEN.write_bytes(cloudpickle.dumps(out))
    import hashlib
    print(f"fp+net rank > {out['cut_fp_net']:.4f}; frozen {time.strftime('%Y-%m-%d %H:%M')}, sha256 "
          f"{hashlib.sha256(FROZEN.read_bytes()).hexdigest()[:16]}, script {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]}")


def report(out):
    import pickle
    import joblib
    import nofp_test as nf
    from fresh_test import wilson
    b = joblib.load(HERE / "model_twoband.joblib")
    try:
        fz = joblib.load(FROZEN)
    except Exception:
        fz = pickle.loads(FROZEN.read_bytes())
    res, flags = {}, {}
    for s in list(AI) + list(REAL):
        z = np.load(out / f"{s}.npz")
        d = {k: z[k] for k in z.files}
        rb, rm = b_rank(b, d["p"], d["bank_share"]), rank(fz["muq_ref"], fz["muq"](d["muq"][:, LAYER]))
        sc = {}
        for n, which in (("fakeprint_family", "fakeprint"), ("all_mlp", "all")):
            m = fz[n]
            sc[n] = rank(fz["net_refs"][n], m["f"](((nf.features(d, which) - m["mu"]) / m["sd"]).astype(np.float32)))
        stereo = d["stereo"].max(1) > -59.9
        net = np.where(stereo, np.maximum(sc["fakeprint_family"], sc["all_mlp"]), sc["fakeprint_family"])
        flags[s] = {"B": rb > fz["cut_b"], "B + MuQ": np.maximum(rb, rm) > fz["cut_b_muq"], "fp + net": net > fz["cut_fp_net"],
                    "MuQ": rm > fz["cut_muq"]}
        res[s] = {k: float(v.mean()) for k, v in flags[s].items()} | {"songs": len(rb), "mono": int((~stereo).sum()), "skipped": len(d["skipped"])}
    names = ["B", "B + MuQ", "fp + net", "MuQ"]
    allr = {k: np.concatenate([flags[s][k] for s in REAL]) for k in names}
    res["all real"] = {k: float(v.mean()) for k, v in allr.items()} | {"songs": len(allr["B"])}
    res["mean AI"] = {k: float(np.mean([res[s][k] for s in AI])) for k in names}
    res["real 95%"] = {k: [float(x) for x in wilson(int(v.sum()), len(v))] for k, v in allr.items()}
    res["checks"] = {}
    for h in ("B + MuQ", "fp + net"):
        res["checks"][h] = {"real <= 6%": res["all real"][h] <= 0.06, "AI +5 points": res["mean AI"][h] >= res["mean AI"]["B"] + 0.05,
                            "no AI source -5 points": all(res[s][h] >= res[s]["B"] - 0.05 for s in AI)}
    print(f"{'':14s}" + "".join(f"{n:>10s}" for n in names) + "   songs")
    for s in list(AI) + ["mean AI"] + list(REAL) + ["all real"]:
        print(f"{s:14s}" + "".join(f"{100 * res[s][n]:9.1f}%" for n in names) + f"{res[s].get('songs', ''):>8}")
    print("real, 95% range:", {k: [round(100 * x, 1) for x in v] for k, v in res["real 95%"].items()})
    for h, c in res["checks"].items():
        print(h, "PASS" if all(c.values()) else "FAIL", c)
    if out == OUT:
        (HERE / "reports" / "newsongs_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for o in ("--plan", "--freeze", "--stream", "--report"):
        ap.add_argument(o, action="store_true")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.plan:
        PLAN.write_text(json.dumps(make_plan(), indent=1))
    if a.freeze:
        freeze()
    if a.stream:
        stream(a.n, a.out)
    if a.report:
        report(a.out)
