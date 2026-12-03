r"""Fresh test: songs from sources this project has never used, scored ONCE with the real predict pipeline.

PROTOCOL (fixed and committed before any song was scored; the results come in a later commit)
- Model: model_twoband.joblib as shipped (commit 6107d3d, sha256 aa4b99c5c0de640b...): the per-family classifier
  plus the spacing bank. Nothing is trained or tuned on these songs.
- Pipeline: exactly `predict`'s default for 44.1 kHz files, detect.two_band_scores(mode="windows", bank=True): the
  song is cut into 30 s windows (up to 8, the first 4 minutes), each window gets both fakeprints, the median score
  counts. The verdict is predict_two_band's: bank score = max(classifier's rank among real songs, bank share).
- Main number, per source: the share of songs flagged at the 5% cut-off of that rule (bank["clf_bank_cutoff"], the
  cut-off every earlier test used), with a 95% Wilson interval; real sources also pooled.
  Also reported: predict's three levels (likely real / unsure / likely AI: the bank score above 90% / 99% of real
  training songs) and the classifier alone (P(AI) > its 5% cut-off).
- What earlier tests predict (to compare with, not to tune on): never-used real songs flagged 5.2% (speed_test.json,
  rule B); a generator family left out of training caught 66.6% on average (model_zoo.json, family:raw:1 with bank,
  leave one family out); a new version of a known family: no earlier number.
- Songs with a sample rate under 44.1 kHz or under 10 s are skipped (predict would use the 16 kHz model / refuse);
  how many is reported.
- After this run the set is no longer fresh: any later model checked on it must say so.

SOURCES (never used by this project before; picked at random with seed 0, the picks saved in plan.json)
AI
- yue2: YuE2-3B (m-a-p), a generator family not in training. Mothersuperior/yue2-minted-corpus (CC BY-NC 4.0),
  48 kHz 24-bit FLAC, about 107 s each: 120 whole songs.
- acestep15: ACE-Step 1.5 Turbo, a newer version of a family in training (ACE-Step v1). jacobrrak/ace-step-multilingual
  (paper dataset, no license given), 30 s instrumental WAV at 48 kHz: 150 clips.
- yue2_web: YuE2 through a web service, MP3. auteo/yue2-music-samples (CC BY 4.0): all 10.
REAL
- musdb: MUSDB18-HQ mixtures (studio-mixed songs, lossless WAV; research use): all 150, the first 2 minutes.
  (ccMixter was planned as a second real source, 300 songs, but its server refuses script downloads (HTTP 403), so
  it was dropped before anything was scored. With 150 real songs, a 5% false-alarm rate has a 95% interval of
  about 2.7-9.3%.)
About 6.6 GB streamed. No audio is saved: per song only the window fakeprints, scores and (for idea 3) the
modulation spectrum of the first 30 s (frame_probe.py), plus the same after an MP3 round trip for lossless songs.
Features go to features_tm\fresh_test\ (resumes per source).

  python -I fresh_test.py --plan-only     # pick the songs (plan.json), no audio
  python -I fresh_test.py                 # stream, score, report (reports\fresh_test.json)
  python -I fresh_test.py --report        # the report only
"""
import argparse
import io
import json
import os
import random
import re
import struct
import sys
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "features_tm" / "fresh_test"
MODEL = HERE / "model_twoband.joblib"
MUSDB = "https://zenodo.org/api/records/3338373/files/musdb18hq.zip/content"
HF = "https://huggingface.co/datasets/{}/resolve/main/"
SOURCES = {"yue2": True, "acestep15": True, "yue2_web": False, "musdb": True}  # name: lossless?
REAL = ("musdb",)


# ---------- picking the songs ----------

def hf_files(repo, pattern):
    """Paths of all files in a Hugging Face dataset (all folders, every page of the listing) that match pattern."""
    import fresh44_test as f44
    url, out = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true", []
    while url:
        data, headers, _ = f44.fetch(url)
        out += json.loads(data)
        m = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link") or "")
        url = m.group(1) if m else None
    return sorted(x["path"] for x in out if x.get("type") == "file" and re.search(pattern, x["path"]))


def make_plan(plan_file, seed=0):
    import fresh44_test as f44
    rng = random.Random(seed)
    plan = {}
    files = hf_files("Mothersuperior/yue2-minted-corpus", r"^tracks/[^/]+/audio\.flac$")
    plan["yue2"] = [{"name": f"yue2/{PurePosixPath(p).parent.name}", "url": HF.format("Mothersuperior/yue2-minted-corpus")
                     + p} for p in rng.sample(files, 120)]
    files = hf_files("jacobrrak/ace-step-multilingual", r"\.wav$")
    plan["acestep15"] = [{"name": f"acestep15/{PurePosixPath(p).name}", "url": HF.format("jacobrrak/ace-step-multilingual")
                          + urllib.parse.quote(p)} for p in rng.sample(files, 150)]
    files = hf_files("auteo/yue2-music-samples", r"\.mp3$")
    plan["yue2_web"] = [{"name": f"yue2_web/{PurePosixPath(p).name}", "url": HF.format("auteo/yue2-music-samples")
                         + urllib.parse.quote(p)} for p in files]
    zi = [i for i in zipfile.ZipFile(f44.RemoteFile(MUSDB)).infolist() if i.filename.endswith("/mixture.wav")]
    zi.sort(key=lambda i: i.filename)
    plan["musdb"] = [{"name": "musdb/" + i.filename.split("/")[-2], "zip": [i.header_offset, i.compress_size,
                      len(i.filename.encode())]} for i in zi]
    plan_file.write_text(json.dumps(plan, indent=1))
    print("plan: " + ", ".join(f"{s} {len(v)}" for s, v in plan.items()))
    return plan


# ---------- reading the audio ----------

def decode(blob, seconds):
    """(samples x channels float64, sample rate) of up to `seconds`; a cut-off file is read up to the cut."""
    import soundfile as sf
    chunks, got = [], 0
    with sf.SoundFile(io.BytesIO(blob)) as snd:
        sr = snd.samplerate
        try:
            for b in snd.blocks(blocksize=sr, dtype="float64", always_2d=True):
                chunks.append(b)
                got += len(b)
                if got >= sr * seconds:
                    break
        except Exception:  # a FLAC cut in the middle "loses sync" at the cut: keep what came before
            pass
    if not chunks:
        raise ValueError("nothing decoded")
    return np.concatenate(chunks)[: int(sr * seconds)], sr


def zip_wav_start(offset, csize, name_len, seconds):
    """The first `seconds` of a deflated WAV inside the remote MUSDB zip: (samples x channels, sr, bytes read)."""
    import fresh44_test as f44
    head, _ = f44.http_get(MUSDB, offset, offset + 30 + name_len + 1023)
    n, e = struct.unpack("<HH", head[26:30])
    pos, end = offset + 30 + n + e, offset + 30 + n + e + csize
    dec, raw, need, fmt, data_at, got = zlib.decompressobj(-15), b"", None, None, None, len(head)
    while pos < end and (need is None or len(raw) < need):
        chunk, _ = f44.http_get(MUSDB, pos, min(end, pos + 8_000_000) - 1)
        pos += len(chunk)
        got += len(chunk)
        raw += dec.decompress(chunk)
        if need is None and len(raw) > 4096:
            k = 12
            while k + 8 <= len(raw):
                cid, size = raw[k:k + 4], struct.unpack("<I", raw[k + 4:k + 8])[0]
                if cid == b"fmt ":
                    fmt = struct.unpack("<HHIIHH", raw[k + 8:k + 24])
                elif cid == b"data":
                    data_at = k + 8
                    break
                k += 8 + size + (size & 1)
            _, ch, sr, _, _, bits = fmt
            need = data_at + int(seconds * sr) * ch * bits // 8
    _, ch, sr, _, _, bits = fmt
    if bits != 16:
        raise ValueError(f"{bits}-bit WAV not handled")
    pcm = raw[data_at:need]
    pcm = pcm[: len(pcm) // (2 * ch) * 2 * ch]
    return np.frombuffer(pcm, "<i2").reshape(-1, ch) / 32768.0, sr, got


def load(job):
    import fresh44_test as f44
    source = job["source"]
    if source == "musdb":
        return zip_wav_start(*job["zip"], seconds=120.0)
    cap = 10_000_000 if source == "yue2_web" else 40_000_000
    blob, _ = f44.http_get(job["url"], 0, cap - 1)
    data, sr = decode(blob, 240.0)
    return data, sr, len(blob)


# ---------- scoring one song (worker process) ----------

BUNDLE = None


def work(job):
    """Stream one song, score it with predict's pipeline. (source, name, result or None, error, bytes read)."""
    global BUNDLE
    import joblib
    import detect
    from fetch_data import to_format
    from frame_probe import modulation_x
    if BUNDLE is None:
        BUNDLE = joblib.load(MODEL)
    source, name = job["source"], job["name"]
    try:
        data, sr, got = load(job)
    except Exception as exc:
        return source, name, None, f"{type(exc).__name__}: {exc}"[:160], 0
    if sr < 44100 or len(data) < sr * 10:
        return source, name, None, f"skipped: {sr} Hz, {len(data) / sr:.1f} s", got
    windows, orig = [], detect.two_band_window

    def recorded(*a, **k):
        r = orig(*a, **k)
        windows.append(r[0].astype(np.float32))
        return r
    detect.two_band_window = recorded
    try:
        r = detect.two_band_scores(data, sr, BUNDLE, mode="windows", bank=True)
    except Exception as exc:
        return source, name, None, f"{type(exc).__name__}: {exc}"[:160], got
    finally:
        detect.two_band_window = orig
    out = {k: float(r[k]) for k in ("p", "bank_p", "s16", "s44", "e16", "e44", "top", "seconds")}
    out.update(bank_i=int(r["bank_i"]), sr=int(sr), fps=np.stack(windows))
    first = data[: int(sr * 30)]
    try:  # idea 3 (frame traces): modulation spectrum of the first 30 s, and after an MP3 round trip if lossless
        out["mod"] = modulation_x(first.mean(1).astype(np.float32), sr)
        if SOURCES[source]:
            m, msr = decode(to_format(first, sr, 44100, BUNDLE["bands"][1]["mp3_level"]), 30.0)
            out["mod_mp3"] = modulation_x(m.mean(1).astype(np.float32), msr)
    except Exception:
        pass
    return source, name, out, "", got


def quiet():
    import fresh44_test as f44
    f44.quiet_worker()


def download(plan, workers):
    from frame_probe import GRID
    OUT.mkdir(parents=True, exist_ok=True)
    t0, total = time.time(), 0
    for source, items in plan.items():
        if (OUT / f"{source}.npz").exists():
            continue
        rows, errs = [], []
        with ProcessPoolExecutor(workers, initializer=quiet) as pool:
            futs = [pool.submit(work, dict(it, source=source)) for it in items]
            for k, fut in enumerate(as_completed(futs), 1):
                s, name, out, err, got = fut.result()
                total += got
                if out is None:
                    errs.append(f"{name}: {err}")
                else:
                    rows.append((name, out))
                if k % 25 == 0:
                    print(f"  {source} {k}/{len(items)}, {total / 1e9:.2f} GB, {(time.time() - t0) / 60:.0f} min",
                          flush=True)
        rows.sort()
        if not rows:
            print(f"{source}: no song could be read (e.g. {errs[0] if errs else '?'}); nothing saved", flush=True)
            continue
        fps = [r[1]["fps"] for r in rows]
        mod = np.full((len(rows), 2, 2, len(GRID)), np.nan, np.float32)  # [song, lossless/MP3, band, rate]
        for i, (_, o) in enumerate(rows):
            if "mod" in o:
                mod[i, 0] = o["mod"]
            if "mod_mp3" in o:
                mod[i, 1] = o["mod_mp3"]
        keys = ("p", "bank_p", "bank_i", "s16", "s44", "e16", "e44", "top", "seconds", "sr")
        np.savez_compressed(OUT / f"{source}.npz", names=np.array([r[0] for r in rows]),
                            fps=np.concatenate(fps), n_windows=np.array([len(f) for f in fps]), mod=mod,
                            skipped=np.array(errs, dtype=str), **{k: np.array([r[1][k] for r in rows]) for k in keys})
        print(f"{source}: {len(rows)} songs, {len(errs)} skipped{' (e.g. ' + errs[0] + ')' if errs else ''}; "
              f"{total / 1e9:.2f} GB so far, {(time.time() - t0) / 60:.0f} min", flush=True)


# ---------- the report ----------

def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def report():
    import joblib
    b = joblib.load(MODEL)
    bk = b["bank"]
    real_clf = b["real_scores"]["clf"]
    res, pooled = {}, {"flag": 0, "n": 0}
    for source in SOURCES:
        p = OUT / f"{source}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        clf_rank = np.searchsorted(real_clf, d["p"], side="right") / len(real_clf)
        bs = np.maximum(clf_rank, d["bank_p"])  # predict_two_band's bank score
        q = np.searchsorted(bk["clf_bank_real"], bs, side="right") / len(bk["clf_bank_real"])
        flag = bs > bk["clf_bank_cutoff"]
        n, k = len(flag), int(flag.sum())
        by_bank = flag & (d["bank_p"] > clf_rank)
        res[source] = {
            "real" if source in REAL else "AI": True, "songs": n, "skipped": int(len(d["skipped"])),
            "flagged (rule B, 5% cut-off)": k / n, "95% interval": wilson(k, n),
            "flagged by the bank, not the classifier": float(by_bank.mean()),
            "classifier alone (5% cut-off)": float(np.mean(d["p"] > b["cutoff"])),
            "levels": {"likely real": float(np.mean(q <= 0.90)), "unsure": float(np.mean((q > 0.90) & (q <= 0.99))),
                       "likely AI": float(np.mean(q > 0.99))},
            "windows (median)": float(np.median(d["n_windows"])), "seconds (median)": float(np.median(d["seconds"])),
            "content top under 16 kHz": float(np.mean(d["top"] < 16)),
        }
        if source in REAL:
            pooled["flag"] += k
            pooled["n"] += n
    if pooled["n"]:
        res["all real"] = {"songs": pooled["n"], "flagged (rule B, 5% cut-off)": pooled["flag"] / pooled["n"],
                           "95% interval": wilson(pooled["flag"], pooled["n"])}
    print(f"\n{'source':10s} {'songs':>5s} {'flagged':>8s}  95% interval   {'clf only':>8s}  likely real/unsure/AI")
    for s, r in res.items():
        lo, hi = r["95% interval"]
        lv = r.get("levels")
        print(f"{s:10s} {r['songs']:5d} {100 * r['flagged (rule B, 5% cut-off)']:7.1f}%  {100 * lo:5.1f}-{100 * hi:5.1f}%"
              + (f"   {100 * r['classifier alone (5% cut-off)']:7.1f}%  "
                 f"{100 * lv['likely real']:.0f} / {100 * lv['unsure']:.0f} / {100 * lv['likely AI']:.0f}%" if lv else ""))
    (HERE / "reports" / "fresh_test.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=0, help="songs per source, for a quick trial into a scratch folder")
    ap.add_argument("--out", default=None, help="features folder (for a quick trial)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.report:
        report()
        return
    plan_file = HERE / "features_tm" / "fresh_test" / "plan.json"  # the picks, shared by quick trials
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    plan = json.loads(plan_file.read_text()) if plan_file.exists() else make_plan(plan_file)
    if args.plan_only:
        return
    if args.n:
        plan = {s: v[: args.n] for s, v in plan.items()}
    download(plan, args.workers)
    report()


if __name__ == "__main__":
    main()
