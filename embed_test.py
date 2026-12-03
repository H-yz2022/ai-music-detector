r"""No-comb generators (Lyria, Mubert, Mureka): can a pretrained music model see what the fakeprint cannot?

The fakeprint (average spectrum) catches generators by their comb. Lyria, Mubert and (mostly) Mureka leave none, and
no frame trace in time either (frame_probe.py, lossless_probe.py). This tries a different kind of feature: CLAP
(laion/larger_clap_music, Apache-2.0), a model trained on music and text that turns 10 s of audio into a 512-number
summary. Each song: 30 s from 40% into the song (the same place the real Internet Archive songs were always read),
three 10 s pieces, their CLAP vectors averaged; a logistic regression on top. Also, per song, the shipped detector's
own scores on the same 30 s (one window: classifier P(AI) and bank share), for the combined rule.

Songs (streamed, no audio kept; features_tm\embed\, resumes per source):
  training pool   real: FMA small 300 (30 s clips), Internet Archive netlabels 200
                  AI:   Mubert 149 (Echoes), Mureka v9 300 (MUSIC8K), Lyria Pro 3 100 (HAIM)
  held out        real: Internet Archive jamendo-albums / hiphopmixtapes / opensource_audio 150 each (newreal_test's
                        collections, items added before 2022), jam-alt 79
                  AI:   Lyria 3 51 (sleeping-ai/Lyria3; another Lyria version, never trained on)
Runs in its own environment (PyTorch CPU + transformers): D:\spotify music\.venv-clap.

Tests:
  T1  5-fold cv on the training pool, grouped by artist (AI songs: one group per song): catch per family at the
      cut-offs flagging 5% and 2% of real songs (out of fold).
  T2  leave one family out (Lyria, Mubert, Mureka): trained on the other two + real, catch on the left-out family
      at the 5% / 2% cut-offs from that training's own cv.
  T3  final model (whole pool) on the held-out songs: real songs flagged per source, Lyria 3 caught.
  T4  combined with the shipped detector: flagged if rule B (classifier or bank, its 5% cut-off, one 30 s window)
      OR CLAP above its 2% cut-off. Held-out real songs flagged, vs rule B alone.

RULE (fixed and committed before any song is scored): CLAP becomes a `predict` option (second check for no-comb
generators) if all three hold, else it stays research only:
  (1) T2: averaged over the three left-out families, CLAP at its 2% cut-off catches at least 25% (the fakeprint
      model catches about 12% of these families when they are left out);
  (2) T4: B or CLAP flags at most 6.5% of all held-out real songs;
  (3) T3: CLAP at its 2% cut-off catches at least 30% of Lyria 3 (the shipped detector: about 5%).
Making it the default would need another fresh test after that. Watch-out reported in any case: real songs flagged
per held-out collection (a genre shortcut would show as one collection far above the others).

  ..\.venv-clap\Scripts\python.exe -I embed_test.py --n 2 --out <scratch>   # quick code check
  ..\.venv-clap\Scripts\python.exe -I embed_test.py                         # stream + embed (~3 GB, ~1.5 h)
  ..\.venv-clap\Scripts\python.exe -I embed_test.py --report                # tests only -> reports\embed_test.json
"""
import argparse
import io
import json
import os
import random
import sys
import time
import urllib.parse
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "features_tm" / "embed"
MODEL = HERE / "model_twoband.joblib"
CLAP = "laion/larger_clap_music"
ECHOES = "https://huggingface.co/datasets/Octavian97/Echoes/resolve/main/Echoes.zip"
FMA_SMALL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
HAIM = "https://huggingface.co/datasets/mippia/HAIM/resolve/main/A2_fake_audio/lyria_pro3-00000-of-00001.parquet"
MUSIC8K = "https://huggingface.co/datasets/homura23/MUSIC8K/resolve/main/"
NOT_USED = ' AND format:"VBR MP3" AND addeddate:[* TO 2021-12-31] AND NOT collection:netlabels AND NOT collection:etree'
IA = {"netlabels": 'collection:netlabels AND mediatype:audio AND format:"VBR MP3"',
      "ia_jamendo": "collection:jamendo-albums" + NOT_USED,
      "ia_mixtapes": "collection:hiphopmixtapes" + NOT_USED,
      "ia_community": "collection:opensource_audio AND subject:music" + NOT_USED}
POOL_REAL, POOL_AI = ("fma_small", "netlabels"), ("mubert", "mureka", "lyria_pro3")
HELD_REAL, HELD_AI = ("ia_jamendo", "ia_mixtapes", "ia_community", "jamalt"), ("lyria3",)
FAMILY = {"mubert": "mubert", "mureka": "mureka", "lyria_pro3": "lyria", "lyria3": "lyria"}
SECONDS, OFFSET = 30.0, 0.4


# ---------- picking the songs ----------

def make_plan(seed=0):
    import fresh44_test as f44
    import more_real
    from build_fakeprints import echoes_name
    from more44_test import hf_tree
    rng = random.Random(seed)
    plan = {}
    with open(HERE / "features" / "fma_artists.csv") as fh:
        artist = {int(r.split(",")[0]): r.split(",")[1].strip() for r in fh.read().splitlines()[1:]}
    ents = [i for i in zipfile.ZipFile(f44.RemoteFile(FMA_SMALL)).infolist() if i.filename.endswith(".mp3")]
    plan["fma_small"] = [{"name": f"fma/{PurePosixPath(i.filename).name}", "kind": "zip_clip",
                          "group": f"fma:{artist.get(int(PurePosixPath(i.filename).stem), i.filename)}",
                          "where": [FMA_SMALL, i.header_offset, i.compress_size, i.compress_type, len(i.filename.encode())]}
                         for i in rng.sample(sorted(ents, key=lambda i: i.filename), 300)]
    more_real.TITLE_ARTIST = {"ia_jamendo"}
    for src, n in (("netlabels", 200), ("ia_jamendo", 150), ("ia_mixtapes", 150), ("ia_community", 150)):
        more_real.IA_SOURCES = {src: IA[src]}
        jobs, _ = more_real.ia_part(src, n, seed)
        plan[src] = [{"name": f"{src}/{j[1]}", "kind": "ia", "group": j[2], "where": j[1]} for j in jobs]
    by = {}
    for i in zipfile.ZipFile(f44.RemoteFile(ECHOES)).infolist():
        if i.filename.lower().endswith(".mp3"):
            by.setdefault(PurePosixPath(echoes_name(i.filename)).parent.name.lower(), []).append(i)
    plan["mubert"] = [{"name": f"mubert/{PurePosixPath(i.filename).name}", "kind": "zip_song",
                       "where": [ECHOES, i.header_offset, i.compress_size, i.compress_type, len(i.filename.encode())]}
                      for i in sorted(by["mubert"], key=lambda i: i.filename)]
    files = sorted(x["path"] for x in hf_tree("homura23/MUSIC8K", "mureka_v9") if x["path"].lower().endswith(".mp3"))
    plan["mureka"] = [{"name": f"mureka/{PurePosixPath(p).name}", "kind": "http", "where": MUSIC8K + urllib.parse.quote(p)}
                      for p in rng.sample(files, 300)]
    plan["lyria_pro3"] = [{"name": f"lyria_pro3/rg{rg}", "kind": "parquet", "where": [HAIM, rg]} for rg in range(5)]
    for src, repo, folder in (("lyria3", "sleeping-ai/Lyria3", ""), ("jamalt", "jamendolyrics/jam-alt", "subsets")):
        tag = "real_jamendo" if src == "jamalt" else src
        plan[src] = [{"name": f"{src}/{PurePosixPath(name).name}", "kind": "http", "where": where[1]}
                     for _, name, where in f44.hf_jobs(tag, repo, folder, 0, 0, seed)]
    for src, items in plan.items():
        for it in items:
            it.setdefault("group", it["name"])
    return plan


# ---------- reading 30 s from 40% into a song ----------

def middle(data, sr):
    """30 s starting at 40% of the song (or the whole song, if shorter than 30 s / 0.6)."""
    start = int(max(0, min(len(data) * OFFSET, len(data) - SECONDS * sr)))
    return data[start: start + int(SECONDS * sr)]


def decode(blob):
    import soundfile as sf
    chunks = []
    with sf.SoundFile(io.BytesIO(blob)) as snd:
        sr = snd.samplerate
        try:
            for b in snd.blocks(blocksize=sr, dtype="float64", always_2d=True):
                chunks.append(b)
        except Exception:  # cut-off file: keep what decoded
            pass
    return np.concatenate(chunks), sr


def http_middle(url):
    """30 s from 40% into a remote MP3, read with two range requests (no full download)."""
    import fresh44_test as f44
    from more_real import mp3_sync
    _, cr = f44.http_get(url, 0, 0)
    size = int(cr.split("/")[-1])
    if size < 3_000_000:  # small file: read it all
        blob, _ = f44.http_get(url)
        data, sr = decode(blob)
        return middle(data, sr), sr, len(blob)
    start = int(size * OFFSET)
    blob, _ = f44.http_get(url, start, min(size, start + 1_600_000) - 1)  # 30 s at up to ~400 kbps
    data, sr = decode(mp3_sync(blob))
    return data[: int(SECONDS * sr)], sr, len(blob)


def songs_of(job):
    """[(name, samples x channels, sr)], bytes read."""
    import fresh44_test as f44
    import more_real
    kind, where = job["kind"], job["where"]
    if kind == "zip_clip":  # FMA small: already a 30 s clip from the middle
        blob, got = f44.zip_member(*where)
        data, sr = decode(blob)
        return [(job["name"], data[: int(SECONDS * sr)], sr)], got
    if kind == "zip_song":
        blob, got = f44.zip_member(*where)
        data, sr = decode(blob)
        return [(job["name"], middle(data, sr), sr)], got
    if kind == "ia":
        more_real.OFFSET = OFFSET
        blob, fname, got = more_real.ia_song(where)
        data, sr = decode(blob)
        return [(job["name"], data[: int(SECONDS * sr)], sr)], got
    if kind == "http":
        data, sr, got = http_middle(where)
        return [(job["name"], data, sr)], got
    if kind == "parquet":
        import pyarrow.parquet as pq
        rf = f44.RemoteFile(where[0])
        t = pq.ParquetFile(rf).read_row_group(where[1], columns=["audio", "track_id"])
        out = []
        for audio, tid in zip(t.column("audio").to_pylist(), t.column("track_id").to_pylist()):
            try:
                data, sr = decode(audio["bytes"] if isinstance(audio, dict) else audio)
                out.append((f"lyria_pro3/{tid}", middle(data, sr), sr))
            except Exception:
                pass
        return out, rf.fetched
    raise ValueError(kind)


BUNDLE = None


def work(job):
    """Worker: read the songs of one job; per song the shipped detector's scores (one 30 s window) and the audio at
    48 kHz mono for CLAP. Returns ([(name, group, sr, p, bank_p, audio48)], error, bytes)."""
    global BUNDLE
    import joblib
    from scipy.signal import resample_poly
    import detect
    import fakeprint as fpm
    if BUNDLE is None:
        BUNDLE = joblib.load(MODEL)
    try:
        songs, got = songs_of(job)
    except Exception as exc:
        return [], f"{job['name']}: {type(exc).__name__}: {exc}"[:160], 0
    out, errs = [], []
    for name, data, sr in songs:
        if sr < 44100 or len(data) < sr * 20:
            errs.append(f"{name}: {sr} Hz, {len(data) / max(sr, 1):.1f} s")
            continue
        try:
            x, _, _, _ = detect.two_band_window(data, sr, BUNDLE)
            p = float(detect.ai_proba(BUNDLE["model"], x[None, :])[0])
            n0 = len(BUNDLE["bands"][0]["freqs"])
            share, _ = fpm.bank_score(np.asarray(BUNDLE["bands"][1]["freqs"], np.float64), x[None, n0:], BUNDLE["bank"])
            mono = data.mean(1)
            a48 = (mono if sr == 48000 else resample_poly(mono, 160, 147) if sr == 44100 else
                   resample_poly(mono, 48000, sr)).astype(np.float32)
            out.append((name, job["group"] if job["kind"] != "parquet" else name, int(sr), p, float(share[0]), a48))
        except Exception as exc:
            errs.append(f"{name}: {type(exc).__name__}: {exc}"[:160])
    return out, "; ".join(errs), got


# ---------- CLAP ----------

class Clap:
    def __init__(self):
        import torch
        from transformers import ClapModel, ClapProcessor
        torch.set_num_threads(4)
        self.torch = torch
        self.proc = ClapProcessor.from_pretrained(CLAP)
        self.model = ClapModel.from_pretrained(CLAP).eval()

    def __call__(self, clips):
        """512-number vector per 10 s clip (48 kHz mono float32 arrays)."""
        with self.torch.no_grad():
            try:
                inp = self.proc(audio=clips, sampling_rate=48000, return_tensors="pt")
            except TypeError:
                inp = self.proc(audios=clips, sampling_rate=48000, return_tensors="pt")
            e = self.model.get_audio_features(**inp)
            e = getattr(e, "pooler_output", e)
        return e.numpy().astype(np.float32)


def embed_song(clap, a48):
    # three 10 s pieces; a last piece of 9.5 s or more counts (FMA clips are 29.98 s long)
    clips = [a48[k * 480000:(k + 1) * 480000] for k in range(3) if len(a48) >= k * 480000 + 456000] or [a48]
    return clap(clips)


def download(plan, workers):
    import fresh44_test as f44
    OUT.mkdir(parents=True, exist_ok=True)
    clap = Clap()
    t0, total = time.time(), 0
    for source, items in plan.items():
        if (OUT / f"{source}.npz").exists():
            continue
        rows, errs = [], []
        with ProcessPoolExecutor(workers, initializer=f44.quiet_worker) as pool:
            futs = [pool.submit(work, it) for it in items]
            for k, fut in enumerate(as_completed(futs), 1):
                res, err, got = fut.result()
                total += got
                if err:
                    errs.append(err)
                for name, group, sr, p, share, a48 in res:
                    e = embed_song(clap, a48)
                    rows.append((name, group, sr, p, share, e.mean(0), len(e)))
                if k % 25 == 0:
                    print(f"  {source} {k}/{len(items)}, {total / 1e9:.2f} GB, {(time.time() - t0) / 60:.0f} min",
                          flush=True)
        if source in ("fma_small", "netlabels", "ia_jamendo", "ia_mixtapes", "ia_community"):
            want = {"fma_small": 300, "netlabels": 200}.get(source, 150)
            rows = sorted(rows)[:want] if len(rows) > want else rows  # ia_part tries 30% spare items
        rows.sort()
        if not rows:
            print(f"{source}: nothing read (e.g. {errs[:1]})", flush=True)
            continue
        np.savez_compressed(OUT / f"{source}.npz", names=np.array([r[0] for r in rows]),
                            groups=np.array([r[1] for r in rows]), sr=np.array([r[2] for r in rows]),
                            p=np.array([r[3] for r in rows]), bank_p=np.array([r[4] for r in rows]),
                            clap=np.stack([r[5] for r in rows]), n_clips=np.array([r[6] for r in rows]),
                            skipped=np.array(errs, dtype=str))
        print(f"{source}: {len(rows)} songs, {len(errs)} problems{' (e.g. ' + errs[0] + ')' if errs else ''}; "
              f"{total / 1e9:.2f} GB so far, {(time.time() - t0) / 60:.0f} min", flush=True)


# ---------- the tests ----------

def lr():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))


def oof_scores(X, y, groups, seed=0):
    from sklearn.model_selection import StratifiedGroupKFold
    s = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        s[te] = lr().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return s


def report():
    import joblib
    b = joblib.load(MODEL)
    data = {p.stem: dict(np.load(p)) for p in sorted(OUT.glob("*.npz"))}
    pool = [s for s in POOL_REAL + POOL_AI if s in data]
    X = np.vstack([data[s]["clap"] for s in pool])
    src = np.concatenate([[s] * len(data[s]["names"]) for s in pool])
    groups = np.concatenate([data[s]["groups"] for s in pool])
    y = ~np.isin(src, POOL_REAL)
    fam = np.array([FAMILY.get(s, "real") for s in src])
    res = {"songs": {s: int(len(d["names"])) for s, d in data.items()}, "T1": {}, "T2": {}, "T3": {}, "T4": {}}

    s = oof_scores(X, y, groups)
    c5, c2 = (float(np.quantile(s[~y], q)) for q in (0.95, 0.98))
    for g in ("lyria", "mubert", "mureka"):
        m = fam == g
        res["T1"][g] = {"5%": float(np.mean(s[m] > c5)), "2%": float(np.mean(s[m] > c2)), "songs": int(m.sum())}
    res["T1"]["real flagged"] = {"5%": float(np.mean(s[~y] > c5)), "2%": float(np.mean(s[~y] > c2))}

    for g in ("lyria", "mubert", "mureka"):
        keep = fam != g
        sk = oof_scores(X[keep], y[keep], groups[keep])
        k5, k2 = (float(np.quantile(sk[~y[keep]], q)) for q in (0.95, 0.98))
        m = lr().fit(X[keep], y[keep])
        st = m.predict_proba(X[fam == g])[:, 1]
        res["T2"][g] = {"5%": float(np.mean(st > k5)), "2%": float(np.mean(st > k2)), "songs": int((fam == g).sum())}
    res["T2"]["mean"] = {q: float(np.mean([res["T2"][g][q] for g in ("lyria", "mubert", "mureka")])) for q in ("5%", "2%")}

    final = lr().fit(X, y)
    rank = lambda p: np.searchsorted(b["real_scores"]["clf"], p, side="right") / len(b["real_scores"]["clf"])  # noqa
    tot = {"B": 0, "CLAP 5%": 0, "CLAP 2%": 0, "B or CLAP 2%": 0, "n": 0}
    for h in HELD_REAL + HELD_AI:
        if h not in data:
            continue
        d = data[h]
        sc = final.predict_proba(d["clap"])[:, 1]
        # bank_p holds the best share over the known spacings; it is ranked once more among the real training
        # songs (bank["real_bank"]), as train_twoband.py does (detect.py was missing this step before Dec 3, 2026)
        rb = b["bank"]["real_bank"]
        bflag = np.maximum(rank(d["p"]), np.searchsorted(rb, d["bank_p"], side="right") / len(rb))             > b["bank"]["clf_bank_cutoff"]
        row = {"songs": int(len(sc)), "B": float(bflag.mean()), "CLAP 5%": float(np.mean(sc > c5)),
               "CLAP 2%": float(np.mean(sc > c2)), "B or CLAP 2%": float(np.mean(bflag | (sc > c2)))}
        res["T3" if h in HELD_AI else "T4"][h] = row
        if h in HELD_REAL:
            for k in ("B", "CLAP 5%", "CLAP 2%", "B or CLAP 2%"):
                tot[k] += row[k] * row["songs"]
            tot["n"] += row["songs"]
    if tot["n"]:
        res["T4"]["all held-out real"] = {k: tot[k] / tot["n"] for k in ("B", "CLAP 5%", "CLAP 2%", "B or CLAP 2%")}
        res["T4"]["all held-out real"]["songs"] = tot["n"]
    ly = res["T3"].get("lyria3", {}).get("CLAP 2%", float("nan"))
    checks = {"(1) leave-one-out mean at 2% >= 25%": res["T2"]["mean"]["2%"] >= 0.25,
              "(2) B or CLAP <= 6.5% of held-out real": res["T4"].get("all held-out real", {}).get("B or CLAP 2%", 1) <= 0.065,
              "(3) Lyria 3 at 2% >= 30%": ly >= 0.30}
    res["checks"], res["verdict"] = checks, "predict option" if all(checks.values()) else "research only"

    print(f"\nSongs: {res['songs']}")
    print(f"T1 cv (real flagged {100 * res['T1']['real flagged']['5%']:.1f}% / {100 * res['T1']['real flagged']['2%']:.1f}%):")
    for g in ("lyria", "mubert", "mureka"):
        print(f"   {g:8s} caught {100 * res['T1'][g]['5%']:5.1f}% at 5%, {100 * res['T1'][g]['2%']:5.1f}% at 2%")
    print("T2 family left out:")
    for g in ("lyria", "mubert", "mureka", "mean"):
        print(f"   {g:8s} caught {100 * res['T2'][g]['5%']:5.1f}% at 5%, {100 * res['T2'][g]['2%']:5.1f}% at 2%")
    print(f"{'T3/T4 held out':22s}{'songs':>6s}{'B':>8s}{'CLAP5':>8s}{'CLAP2':>8s}{'B|CLAP2':>9s}")
    for part in ("T3", "T4"):
        for h, r in res[part].items():
            print(f"   {h:19s}{r['songs']:6d}" + "".join(f"{100 * r[k]:7.1f}%" for k in ("B", "CLAP 5%", "CLAP 2%"))
                  + f"{100 * r['B or CLAP 2%']:8.1f}%")
    print("\n" + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in checks.items()) + f" -> {res['verdict']}")
    (HERE / "reports" / "embed_test.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=0, help="jobs per source, for a quick code check")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out:
        OUT = Path(args.out)
    if args.report:
        report()
        return
    plan_file = HERE / "reports" / "embed_test_plan.json"
    plan = json.loads(plan_file.read_text()) if plan_file.exists() else make_plan()
    if not plan_file.exists():
        plan_file.write_text(json.dumps(plan, indent=1))
    print("plan: " + ", ".join(f"{s} {len(v)}" for s, v in plan.items()), flush=True)
    if args.plan_only:
        return
    if args.n:
        plan = {s: v[: args.n] for s, v in plan.items()}
    download(plan, args.workers)
    if not args.n:
        report()


if __name__ == "__main__":
    main()
