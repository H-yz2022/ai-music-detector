r"""A second fresh test on never-used songs: the speed fix and a retrained MuQ helper, scored once.

PROTOCOL (written, and the models and cut-offs saved with --freeze, before any of these songs was read)
Detectors
  B          the shipped detector (classifier + spacing bank, one 30 s window) at its shipped cut-off
  A          the speed fix of speedaug_test.py: the same per-family LR trained on all songs + one speed-changed copy
             of each (random speed within +-3.5%, seed 0), with the shipped spacing bank. Cut-off: 5% of the real
             training songs flagged, classifier scores out of fold (5 folds grouped by artist, as speedaug_test.py).
             speedaug_test.py finished before any song here was read: A failed (really speed-changed AI songs 2.7%
             caught against B's 2.1%), so A is here for information only: does it fail on more songs too?
  B + MuQ2   B or MuQ (the higher of the two ranks among real songs). MuQ2 = MuQ layer 1 + LR per family as in
             newsongs_test.py, now trained on more songs: all songs of muq_test.py plus the 935 songs of
             newsongs_test.py (439 more real songs: MTG-Jamendo and MUSDB18-HQ studio mixes). Cut-off: 5% of the
             968 real songs that the fakeprint was never trained on (MuQ scores out of fold).
  MuQ2       alone, for information.
Songs (30 s from 40% into each song; none was ever read by this project)
  AI    mureka_o1   ai-music/ai-music-deduplicated, Mureka songs whose metadata says model "O1" (a newer Mureka
                    model), 150, from archives newsongs_test.py did not use
        sonauto     the same dataset's Sonauto subset (never used), 150
        yue2        cloudcastnepal-ai-labs/cloudcast-nepal-ai-music-300 (YuE2, FLAC, CC BY-NC 4.0), 100
        suno_v55    robertbschuette/suno-ai-music-dataset (Suno V5.5, May 2026, CC BY 4.0), 100
  real  jamendo2    MTG-Jamendo 450: 2012 or later, the same pop / rock / hip-hop / electronic ... tags as
                    newsongs_test.py, one per artist, artists not used there and not in jam-alt, from 15 archives
                    it did not use
  No Lyria songs: the only new set needs an access request.
Speed: every song is also read a second time with a speed change (the audio resampled by 1/s, played at the same
  rate), s cycling through 0.97, 0.99, 1.01, 1.03 over the shuffled songs. B and A score these copies (MuQ does not:
  time).
Rules
  helper  B + MuQ2 passes if (1) it flags at most 6% of the 450 new real songs, (2) averaged over the four AI sources
          it catches at least 5 points more than B, (3) no AI source drops by more than 5 points.
  speed   (information only, see A) A would confirm a speed fix if (1) it catches at least 20 points more of the speed-changed AI songs
          (pooled) than B, (2) at most 1 point fewer of the unchanged AI songs (pooled), (3) it flags at most 6% of
          the new real songs and at most 1 point more than B.
  With 450 real songs, a true 5% false-alarm rate shows up as 3.2% to 7.3% (95%).

  main venv:  python -I fresh2_test.py --plan            # walks archive headers, reads no audio
  main venv:  python -I fresh2_test.py --freeze          # models and cut-offs, before any song is read
  .venv-muq:  python -I fresh2_test.py --stream          # ~4 GB streamed, no audio kept (features_tm\fresh2\)
  main venv:  python -I fresh2_test.py --report          # reports\fresh2_test.json
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1" if "--stream" in sys.argv else "8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HOME", str(HERE.parent / ".hf-cache"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402

OUT = HERE / "features_tm" / "fresh2"
FROZEN = OUT / "frozen.joblib"
PLAN = HERE / "reports" / "fresh2_test_plan.json"
AIM = "https://huggingface.co/datasets/ai-music/ai-music-deduplicated/resolve/main/{0}/{0}_{1:06d}.tar"
HF = "https://huggingface.co/datasets/{}/resolve/main/{}"
YUE2, SUNO = "cloudcastnepal-ai-labs/cloudcast-nepal-ai-music-300", "robertbschuette/suno-ai-music-dataset"
AI = ("mureka_o1", "sonauto", "yue2", "suno_v55")
REAL = ("jamendo2",)
SPEEDS = (0.97, 0.99, 1.01, 1.03)
LAYER = 1


# ---------- the songs ----------

def walk_tar(url, visit, max_entries, chunk=16384):
    """Walk a tar's entries; visit(name, content of small entries or None, data offset, size) -> True / False /
    None (stop). Small entries (and the next header) come in the same request as their header."""
    import fresh44_test as f44
    off, buf, at = 0, b"", 0
    for _ in range(max_entries):
        if not (at <= off and off + 512 <= at + len(buf)):
            buf, _ = f44.http_get(url, off, off + chunk - 1)
            at = off
        h = buf[off - at: off - at + 512]
        if len(h) < 512 or h[257:262] != b"ustar":
            break
        name = h[:100].rstrip(b"\0").decode("utf-8", "replace")
        size = int(h[124:136].rstrip(b"\0 ") or b"0", 8)
        start, content = off + 512, None
        if size <= 65536:
            if start + size > at + len(buf):
                buf, _ = f44.http_get(url, off, off + max(chunk, size + 1024) - 1)
                at = off
            content = buf[start - at: start - at + size]
        if visit(name, content, start, size) is None:
            break
        off = start + (size + 511) // 512 * 512


def walk_pairs(url, decide, max_entries):
    """Walk a WebDataset tar (key.json + key.audio); decide(meta) -> True (take) / False / None (stop)."""
    pending, out = {}, []

    def visit(name, content, start, size):
        key, _, ext = name.rpartition(".")
        rec = pending.setdefault(key, {})
        if ext == "json":
            rec["meta"] = json.loads(content)
        elif ext in ("mp3", "ogg", "m4a", "flac"):
            rec["audio"] = (name, start, size)
        if "meta" in rec and "audio" in rec:
            ok = decide(rec.pop("meta"))
            if ok is None:
                return None
            if ok:
                out.append(rec["audio"])
            del pending[key]
        return True
    walk_tar(url, visit, max_entries)
    return out


def hf_files(repo, ext):
    import requests
    s = requests.get(f"https://huggingface.co/api/datasets/{repo}?blobs=true", timeout=60).json()["siblings"]
    return sorted((x["rfilename"], x["size"]) for x in s if x["rfilename"].lower().endswith(ext))


def make_plan(seed=11):
    import fresh44_test as f44
    import newsongs_test as ns
    rng, plan = random.Random(seed), {}
    used = json.loads(ns.PLAN.read_text())

    # Mureka "O1": 15 per archive from archives newsongs_test.py did not use, until 150
    taken = {int(x["url"].rsplit("_", 1)[1][:6]) for x in used["mureka"]}
    tars = [t for t in range(ns.AI["mureka"][0]) if t not in taken]
    rng.shuffle(tars)

    def o1(t):
        left = [15]

        def decide(meta):
            if not left[0]:
                return None
            ok = str(meta.get("model")) == "O1"
            left[0] -= ok
            return ok
        return [{"name": f"mureka_o1/{t}/{a}", "url": AIM.format("mureka", t), "at": [o, s]}
                for a, o, s in walk_pairs(AIM.format("mureka", t), decide, 1600)]
    plan["mureka_o1"] = []
    with ThreadPoolExecutor(12) as pool:
        for got in pool.map(o1, tars):  # archives in the shuffled order, so the pick does not depend on timing
            plan["mureka_o1"] += got
    plan["mureka_o1"] = plan["mureka_o1"][:150]

    # Sonauto: every 4th song, 75 from each of the two archives
    plan["sonauto"] = []
    for t in (0, 1):
        k = [0]

        def decide(meta, k=k):
            k[0] += 1
            if k[0] > 4 * 75:
                return None
            return k[0] % 4 == 0
        plan["sonauto"] += [{"name": f"sonauto/{t}/{a}", "url": AIM.format("sonauto", t), "at": [o, s]}
                            for a, o, s in walk_pairs(AIM.format("sonauto", t), decide, 3000)]

    # YuE2 and Suno V5.5: single files on Hugging Face
    for src, repo, ext, n in (("yue2", YUE2, ".flac", 100), ("suno_v55", SUNO, ".mp3", 100)):
        files = hf_files(repo, ext)
        plan[src] = [{"name": f"{src}/{f}", "url": HF.format(repo, f), "file": s}
                     for f, s in sorted(rng.sample(files, min(n, len(files))))]

    # MTG-Jamendo: new artists, from archives newsongs_test.py did not use
    text = {f: f44.http_get(ns.MTG_DATA + f)[0].decode("utf-8").splitlines()[1:] for f in ("raw_30s.tsv", "raw.meta.tsv")}
    tags = {r.split("\t")[0]: {x.split("---")[1] for x in r.split("\t")[5:] if x.startswith("genre---")} for r in text["raw_30s.tsv"]}
    meta = {r.split("\t")[0]: r.split("\t") for r in text["raw.meta.tsv"]}

    def norm(s):
        return re.sub(r"[^a-z0-9]", "", s.lower())
    jam = " ".join(norm(i["name"]) for i in json.loads((HERE / "reports" / "embed_test_plan.json").read_text())["jamalt"])
    artist = {int(k.split("_")[1]): m[1] for k, m in meta.items()}
    good = {}
    for k, g in tags.items():
        m = meta.get(k)
        if m and g & set(ns.GENRES) and m[6] >= "2012" and not (len(norm(m[4])) > 3 and norm(m[4]) in jam):
            good[int(k.split("_")[1])] = m[1]
    seen = {artist.get(int(re.search(r"/(\d+)\.mp3$", x["name"])[1])) for x in used["jamendo_new"]}
    taken = {int(x["url"].rsplit("-", 1)[1][:2]) for x in used["jamendo_new"]}
    def fits(t):
        """Up to 150 songs that fit, in archive order (one per artist is chosen below, in a fixed order)."""
        out = []

        def visit(name, content, start, size):
            if len(out) >= 150:
                return None
            m = re.search(r"/(\d+)\.mp3$", name)
            if m and int(m[1]) in good:
                out.append((name, start, size, good[int(m[1])]))
            return True
        walk_tar(ns.MTG.format(t), visit, 2000)
        return t, out
    plan["jamendo2"] = []
    with ThreadPoolExecutor(8) as pool:
        for t, cands in pool.map(fits, rng.sample([t for t in range(100) if t not in taken], 15)):
            k = 0
            for a, o, s, art in cands:
                if k < 30 and art not in seen:
                    seen.add(art)
                    k += 1
                    plan["jamendo2"].append({"name": f"jamendo/{a}", "url": ns.MTG.format(t), "at": [o, s]})

    # speed of each song's second reading
    items = [it for v in plan.values() for it in v]
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["speed"] = SPEEDS[i % len(SPEEDS)]
    print({s: len(v) for s, v in plan.items()}, flush=True)
    return plan


def read_song(job):
    """(30 s from 40% into the song: samples x channels, sample rate, bytes read)."""
    import embed_test as et
    import fresh44_test as f44
    from more_real import mp3_sync
    if "file" in job:
        url, off, size = job["url"], 0, job["file"]
    else:
        url, (off, size) = job["url"], job["at"]
    if job["name"].endswith(".mp3") and size >= 3_000_000:
        a = off + int(size * et.OFFSET)
        blob, _ = f44.http_get(url, a, min(off + size, a + 1_600_000) - 1)
        data, sr = et.decode(mp3_sync(blob))
        return data[: int(30 * sr)], sr, len(blob)
    blob, _ = f44.http_get(url, off, off + size - 1)
    data, sr = et.decode(blob)
    return et.middle(data, sr), sr, len(blob)


BUNDLE = None


def work(job):
    import joblib
    import soundfile as sf
    from scipy.signal import resample_poly
    import embed_test as et
    import muq_test as mt
    import temporal_build as tb
    if mt.BUNDLE is None:
        mt.BUNDLE = joblib.load(et.MODEL)
    try:
        data, sr, got = read_song(job)
        if sr < 44100 or len(data) < sr * 20:
            return job["name"], None, None, f"{sr} Hz, {len(data) / sr:.1f} s", got
        row = {"sr": sr, "speed": job["speed"]}
        for tag, x in (("", data), ("_s", resample_poly(data, 100, int(round(100 * job["speed"]))))):
            p, share, a = mt.scores_and_audio(x, sr)
            buf = io.BytesIO()
            sf.write(buf, x, sr, format="WAV", subtype="DOUBLE")
            tm, err = tb.song_features_tm(buf.getvalue(), mt.BUNDLE["bands"])
            if tm is None:
                return job["name"], None, None, err, got
            row |= {f"p{tag}": p, f"bank_share{tag}": share, f"fp0{tag}": tm["fp0"], f"fp1{tag}": tm["fp1"]}
            if not tag:
                audio = a
        return job["name"], row, audio, "", got
    except Exception as exc:
        return job["name"], None, None, f"{type(exc).__name__}: {exc}"[:160], 0


def stream(n, out, workers=3):
    import fresh44_test as f44
    import muq_test as mt
    assert FROZEN.exists(), "run --freeze first"
    plan = json.loads(PLAN.read_text())
    out.mkdir(parents=True, exist_ok=True)
    mt.LAYERS = LAYER + 1  # only hidden states 0..LAYER are needed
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
                        rows.append(row | {"name": name, "muq": muq(a)[LAYER]})
            rows.sort(key=lambda r: r["name"])
            if rows:
                np.savez(out / f"{source}.npz", skipped=np.array(errs, dtype=str),
                         **{k: np.array([r[k] for r in rows]) for k in rows[0]})
            print(f"{source}: {len(rows)} songs, {len(errs)} problems {errs[:2]}; {total / 1e9:.2f} GB, "
                  f"{(time.time() - t0) / 60:.0f} min", flush=True)


# ---------- models and cut-offs, saved before the songs are read ----------

def rank(ref, v):
    return np.searchsorted(ref, v, side="right") / len(ref)


def b_rank(b, p, share):
    return np.maximum(rank(b["real_scores"]["clf"], p), rank(b["bank"]["real_bank"], share))


def freeze():
    import joblib
    from sklearn.model_selection import StratifiedGroupKFold
    import fakeprint as fpm
    import muq_test as mt
    import newsongs_test as ns
    import speedaug_test as sa
    import temporal_test as tt
    from model_zoo import fit_score
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    b = joblib.load(HERE / "model_twoband.joblib")
    out = {"cut_b": float(b["bank"]["clf_bank_cutoff"])}

    # A: speed-augmented per-family LR, as speedaug_test.py
    f0 = np.asarray(b["bands"][0]["freqs"], np.float64)
    f1 = np.asarray(b["bands"][1]["freqs"], np.float64)
    n0 = len(f0)
    d, _, _ = tt.load(HERE / "features_tm", 0)
    labels, groups, fam = d["sources"], d["groups"], d["fam"]
    real, y = labels == "real", labels != "real"
    n = len(y)
    speeds = np.exp(np.random.default_rng(0).uniform(np.log(1 - sa.SPAN), np.log(1 + sa.SPAN), n))
    X = np.empty((2 * n, n0 + len(f1)), np.float32)
    X[:n, :n0], X[:n, n0:] = d.pop("fp0"), d.pop("fp1")
    X[n:, :n0] = sa.speed_copy(X[:n, :n0], f0, speeds)
    X[n:, n0:] = sa.speed_copy(X[:n, n0:], f1, speeds)
    X0 = X[:n]
    y2, fam2 = np.r_[y, y], np.r_[fam, fam]
    oof = np.zeros(n)
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X0, labels, groups), 1):
        print(f"A fold {k} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        use = np.ones(n, bool)
        use[te] = False
        oof[te] = fit_score("family", 1.0, X, y2, fam2, np.r_[use, use])(X0[te])
    share, _ = fpm.bank_score(f1, X0[real, n0:], b["bank"])
    ref_a = np.sort(oof[real])
    both = np.maximum(rank(ref_a, oof[real]), rank(b["bank"]["real_bank"], share))
    out["ref_a"], out["cut_a"] = ref_a, float(np.quantile(both, 0.95))
    from sklearn.linear_model import LogisticRegression
    from model_zoo import weights
    every = np.r_[np.ones(n, bool), np.ones(n, bool)]
    m = LogisticRegression(C=1.0, max_iter=5000).fit(X, np.where(every, fam2, "real"), sample_weight=weights(y2, every))
    out["a_model"] = m
    print(f"A: cut-off {out['cut_a']:.4f} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    del X, X0, d

    # MuQ2: muq_test.py's songs + newsongs_test.py's songs
    parts = {}
    for p in sorted(mt.OUT.glob("*.npz")):
        z = np.load(p)
        parts.setdefault(p.stem.split("__")[0], []).append({k: z[k][z["speed"] == 1] for k in ("muq", "p", "share", "groups")})
    dm = {s: {k: np.concatenate([x[k] for x in v]) for k in v[0]} for s, v in parts.items()}
    for s in ("netlabels", "ia_jamendo", "ia_mixtapes", "ia_community"):
        dm[s] = {k: v[: 200 if s == "netlabels" else 150] for k, v in dm[s].items()}
    newfam = {"mureka": "mureka", "riffusion": "producer", "suno": "suno", "udio": "udio", "jamendo_new": "real", "musdb": "real"}
    for s in newfam:
        z = np.load(ns.OUT / f"{s}.npz")
        dm["new_" + s] = {"muq": z["muq"], "p": z["p"], "share": z["bank_share"], "groups": z["name"]}
    src = np.concatenate([[s] * len(v["p"]) for s, v in dm.items()])
    Xm, p, sh, g = (np.concatenate([v[k] for v in dm.values()]) for k in ("muq", "p", "share", "groups"))
    Xm = Xm[:, LAYER]
    famm = np.array([newfam[s[4:]] if s.startswith("new_") else mt.FAMILY.get(s, "real") for s in src])
    oofm = mt.oof(Xm, famm, g)
    ref = np.sort(oofm[famm == "real"])
    cal = np.isin(src, list(mt.HELD_REAL) + ["new_jamendo_new", "new_musdb"])
    out |= {"muq": mt.Family(Xm, famm), "muq_ref": ref,
            "cut_b_muq": float(np.quantile(np.maximum(b_rank(b, p[cal], sh[cal]), rank(ref, oofm[cal])), 0.95)),
            "cut_muq": float(np.quantile(rank(ref, oofm[cal]), 0.95))}
    print(f"MuQ2 trained on {len(famm)} songs ({int((famm == 'real').sum())} real); cut-offs set on {int(cal.sum())} "
          f"real songs: B+MuQ2 rank > {out['cut_b_muq']:.4f}, MuQ2 rank > {out['cut_muq']:.4f}, B > {out['cut_b']:.4f}")
    joblib.dump(out, FROZEN)
    print(f"frozen {time.strftime('%Y-%m-%d %H:%M')}, sha256 {hashlib.sha256(FROZEN.read_bytes()).hexdigest()[:16]}, "
          f"script {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]} ({(time.time() - t0) / 60:.0f} min)")


def report(out):
    import joblib
    from fresh_test import wilson
    b = joblib.load(HERE / "model_twoband.joblib")
    fz = joblib.load(FROZEN)
    m = fz["a_model"]
    r = list(m.classes_).index("real")

    def a_rank(fp0, fp1, share):
        pa = 1 - m.predict_proba(np.hstack([fp0, fp1]).astype(np.float32))[:, r]
        return np.maximum(rank(fz["ref_a"], pa), rank(b["bank"]["real_bank"], share))
    res, flags = {}, {}
    for s in AI + REAL:
        z = np.load(out / f"{s}.npz")
        d = {k: z[k] for k in z.files}
        rb, rb_s = b_rank(b, d["p"], d["bank_share"]), b_rank(b, d["p_s"], d["bank_share_s"])
        ra, ra_s = a_rank(d["fp0"], d["fp1"], d["bank_share"]), a_rank(d["fp0_s"], d["fp1_s"], d["bank_share_s"])
        rm = rank(fz["muq_ref"], fz["muq"](d["muq"]))
        flags[s] = {"B": rb > fz["cut_b"], "A": ra > fz["cut_a"], "B + MuQ2": np.maximum(rb, rm) > fz["cut_b_muq"],
                    "MuQ2": rm > fz["cut_muq"], "B speed": rb_s > fz["cut_b"], "A speed": ra_s > fz["cut_a"]}
        res[s] = {k: float(v.mean()) for k, v in flags[s].items()} | {"songs": len(rb), "skipped": len(d["skipped"])}
    names = list(flags[AI[0]])
    pool = {who: {k: np.concatenate([flags[s][k] for s in src]) for k in names} for who, src in (("AI", AI), ("real", REAL))}
    res["all AI (pooled)"] = {k: float(v.mean()) for k, v in pool["AI"].items()}
    res["mean AI"] = {k: float(np.mean([res[s][k] for s in AI])) for k in names}
    res["all real"] = {k: float(v.mean()) for k, v in pool["real"].items()} | {"songs": len(pool["real"]["B"])}
    res["real 95%"] = {k: [float(x) for x in wilson(int(v.sum()), len(v))] for k, v in pool["real"].items()}
    ai, rl = res["all AI (pooled)"], res["all real"]
    res["checks"] = {
        "B + MuQ2": {"real <= 6%": rl["B + MuQ2"] <= 0.06, "AI +5 points": res["mean AI"]["B + MuQ2"] >= res["mean AI"]["B"] + 0.05,
                     "no AI source -5 points": all(res[s]["B + MuQ2"] >= res[s]["B"] - 0.05 for s in AI)},
        "A": {"speed AI +20 points": ai["A speed"] >= ai["B speed"] + 0.20, "AI -1 point at most": ai["A"] >= ai["B"] - 0.01,
              "real <= 6% and +1 point at most": rl["A"] <= 0.06 and rl["A"] <= rl["B"] + 0.01}}
    print(f"{'':18s}" + "".join(f"{n:>10s}" for n in names) + "   songs")
    for s in list(AI) + ["mean AI", "all AI (pooled)"] + list(REAL) + ["all real"]:
        print(f"{s:18s}" + "".join(f"{100 * res[s][n]:9.1f}%" for n in names) + f"{res[s].get('songs', ''):>8}")
    print("real, 95% range:", {k: [round(100 * x, 1) for x in v] for k, v in res["real 95%"].items()})
    for h, c in res["checks"].items():
        print(h, "PASS" if all(c.values()) else "FAIL", c)
    if out == OUT:
        (HERE / "reports" / "fresh2_test.json").write_text(json.dumps(res, indent=1))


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
