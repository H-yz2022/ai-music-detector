r"""Probe: do generators with no comb (Lyria, Mubert, Mureka) leave a trace in TIME instead of frequency?

The comb in the average spectrum comes from upsampling. A decoder that builds audio from fixed frames can also make
the sound's loudness flicker at its frame rate (for example 25 frames per second), which the average spectrum cannot
see. So for each song (first 30 s, mono, native sample rate) this measures the "modulation spectrum": the power
envelope of two bands (1-5 kHz, 5-16 kHz), its slow changes removed, and the spectrum of what is left from 5 to 400 Hz
at 1/30 Hz resolution. A frame-rate trace would be a thin peak at a fixed rate, in the same place for every song of
a generator.

Songs streamed (only the first 30 s where the file allows; nothing saved but the measurements,
features_tm\frame_probe.npz): Mubert 149 and Suno 50 (Echoes; Suno as a check that frame traces show up at all),
Lyria Pro 3 100 (HAIM), Lyria 3 51 (sleeping-ai/Lyria3), Mureka v9 100 (MUSIC8K), real: 150 Jamendo (jam-alt) and
150 FMA small. About 1.3 GB streamed.

Every MP3 file has frames of 1,152 samples (38.28 Hz at 44.1 kHz, 41.67 Hz at 48 kHz) and granules of 576, so
real songs show those rates too; a trace must be somewhere else.

Rule fixed before looking: a source has a frame trace if (1) its average modulation spectrum, after removing the
smooth shape, has a thin peak at a fixed rate that is not an MP3 frame or granule rate (or a multiple), and (2) at
that rate at least half of its songs score above 95% of the real songs. Then (and only then) it is worth building
a feature and testing it properly.

  python -I frame_probe.py            # stream and measure (resumes per source)
  python -I frame_probe.py --report   # the analysis only
"""
import argparse
import io
import json
import random
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "features_tm" / "frame_probe"
GRID = np.arange(5.0, 400.0, 1 / 30)
BANDS = ((1000.0, 5000.0), (5000.0, 16000.0))
SECONDS = 30.0
ECHOES = "https://huggingface.co/datasets/Octavian97/Echoes/resolve/main/Echoes.zip"
FMA_SMALL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
HAIM = "https://huggingface.co/datasets/mippia/HAIM/resolve/main/A2_fake_audio/lyria_pro3-00000-of-00001.parquet"
MP3_RATES = [sr / n for sr in (44100, 48000) for n in (1152, 576)]


def modulation(blob):
    """(2, len(GRID)) modulation spectra of one song, and its sample rate; None if unusable."""
    import soundfile as sf
    with sf.SoundFile(io.BytesIO(blob)) as snd:
        sr = snd.samplerate
        x = snd.read(int(sr * SECONDS), dtype="float32", always_2d=True).mean(1)
    if sr < 32000 or len(x) < sr * 20:
        return None, sr
    return modulation_x(x, sr), sr


def modulation_x(x, sr):
    """(2, len(GRID)) modulation spectra of mono samples x (the first SECONDS are used)."""
    from scipy.signal import butter, decimate, sosfiltfilt
    x = np.asarray(x[: int(sr * SECONDS)])
    out = np.zeros((len(BANDS), len(GRID)), np.float32)
    for k, (lo, hi) in enumerate(BANDS):
        hi = min(hi, 0.45 * sr)
        y = sosfiltfilt(butter(6, [lo, hi], "bandpass", fs=sr, output="sos"), x.astype(np.float64))
        e = y * y
        for q in (4, 4, 2):  # power envelope at sr / 32 (1378 Hz at 44.1 kHz), anti-aliased
            e = decimate(e, q, ftype="fir", zero_phase=True)
        er = sr / 32
        e = np.log(np.maximum(e, 1e-12))
        w = int(er * 0.25)  # remove the slow changes (music dynamics below ~4 Hz)
        e = e - np.convolve(e, np.ones(w) / w, mode="same")
        e = e[w:-w] * np.hanning(len(e) - 2 * w)
        spec = np.abs(np.fft.rfft(e, n=int(er * 60)))  # zero-padded to 1/60 Hz bins, read at 1/30 Hz
        f = np.fft.rfftfreq(int(er * 60), 1 / er)
        out[k] = np.interp(GRID, f, spec)
    return out


def work(job):
    import fresh44_test as f44
    source, name, kind, where = job
    try:
        if kind == "zip":
            blob, got = f44.zip_member(*where)
        elif kind == "http":
            blob, got = f44.mp3_start(where)
        elif kind == "parquet":
            import pyarrow.parquet as pq
            rf = f44.RemoteFile(where[0])
            t = pq.ParquetFile(rf).read_row_group(where[1], columns=["audio", "track_id"])
            res = []
            for audio, tid in zip(t.column("audio").to_pylist(), t.column("track_id").to_pylist()):
                try:
                    m, sr = modulation(audio["bytes"] if isinstance(audio, dict) else audio)
                except Exception:
                    m, sr = None, 0
                if m is not None:
                    res.append((source, f"{source}/{tid}", m, sr))
            return res, rf.fetched, None
        else:
            raise ValueError(kind)
        m, sr = modulation(blob)
        return ([(source, name, m, sr)] if m is not None else []), got, None if m is not None else f"sr {sr} or short"
    except Exception as exc:
        return [], 0, f"{name}: {type(exc).__name__}: {exc}"[:160]


def plan(seed=0):
    import fresh44_test as f44
    from build_fakeprints import echoes_name
    from more44_test import hf_tree
    rng = random.Random(seed)
    jobs = {}
    big = f44.RemoteFile(ECHOES)
    by = {}
    for i in zipfile.ZipFile(big).infolist():
        if i.filename.lower().endswith(".mp3"):
            by.setdefault(PurePosixPath(echoes_name(i.filename)).parent.name.lower(), []).append(i)
    for src, n in (("mubert", 0), ("suno", 50)):
        ents = sorted(by[src], key=lambda i: i.filename)
        ents = rng.sample(ents, n) if n else ents
        jobs[src] = [(src, f"{src}/{PurePosixPath(i.filename).name}", "zip",
                      (ECHOES, i.header_offset, i.compress_size, i.compress_type, len(i.filename.encode())))
                     for i in ents]
    fma = f44.RemoteFile(FMA_SMALL)
    ents = [i for i in zipfile.ZipFile(fma).infolist() if i.filename.endswith(".mp3")]
    jobs["real_fma"] = [("real_fma", f"fma/{PurePosixPath(i.filename).name}", "zip",
                         (FMA_SMALL, i.header_offset, i.compress_size, i.compress_type, len(i.filename.encode())))
                        for i in rng.sample(ents, 150)]
    for src, repo, folder, n in (("real_jamendo", "jamendolyrics/jam-alt", "subsets", 150),
                                 ("lyria3", "sleeping-ai/Lyria3", "", 0)):
        jobs[src] = [(s, name, "http", where[1]) for s, name, where in f44.hf_jobs(src, repo, folder, 0, n, seed)]
    files = sorted(x["path"] for x in hf_tree("homura23/MUSIC8K", "mureka_v9") if x["path"].lower().endswith(".mp3"))
    base = "https://huggingface.co/datasets/homura23/MUSIC8K/resolve/main/"
    import urllib.parse
    jobs["mureka"] = [("mureka", f"mureka/{PurePosixPath(p).name}", "http", base + urllib.parse.quote(p))
                      for p in rng.sample(files, 100)]
    jobs["lyria_pro3"] = [("lyria_pro3", f"lyria_pro3/rg{rg}", "parquet", (HAIM, rg)) for rg in range(5)]
    return jobs


def download(workers):
    import fresh44_test as f44
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {s: j for s, j in plan().items() if not (OUT / f"{s}.npz").exists()}
    t0, total = time.time(), 0
    for src, js in jobs.items():
        rows, errs = [], []
        with ProcessPoolExecutor(workers, initializer=f44.quiet_worker) as pool:
            for fut in as_completed([pool.submit(work, j) for j in js]):
                res, got, err = fut.result()
                rows += res
                total += got
                if err:
                    errs.append(err)
        if rows:
            np.savez_compressed(OUT / f"{src}.npz", names=np.array([r[1] for r in rows]),
                                mod=np.stack([r[2] for r in rows]).astype(np.float32), sr=np.array([r[3] for r in rows]))
        print(f"{src}: {len(rows)} songs, {len(errs)} skipped{' (e.g. ' + errs[0] + ')' if errs else ''}; "
              f"{total / 1e6:.0f} MB so far, {(time.time() - t0) / 60:.1f} min", flush=True)


def flat(m):
    """Remove the smooth shape (in log, a running median over 3 Hz), keep what sticks out: like the fakeprint."""
    from scipy.ndimage import median_filter
    lg = np.log(np.maximum(m.astype(np.float64), 1e-9))
    return lg - median_filter(lg, size=(1,) * (lg.ndim - 1) + (91,), mode="nearest")


def report():
    data = {p.stem: dict(np.load(p)) for p in sorted(OUT.glob("*.npz"))}
    real = np.concatenate([flat(data[s]["mod"]) for s in data if s.startswith("real")])
    print(f"{len(real)} real songs; sample rates: " + ", ".join(
        f"{s} {sorted(set(int(x) for x in d['sr']))}" for s, d in data.items()))
    res = {}
    near_mp3 = lambda f: any(abs(f - k * r) < 0.3 for r in MP3_RATES for k in range(1, 12))  # noqa: E731
    for s, d in data.items():
        fl = flat(d["mod"])
        res[s] = {}
        for b in range(len(BANDS)):
            mean = fl[:, b].mean(0)
            ref = real[:, b].mean(0)
            # the 8 tallest thin peaks of the source's average, above the real songs' average
            diff = mean - ref
            order = np.argsort(diff)[::-1]
            peaks = []
            for i in order:
                if all(abs(GRID[i] - GRID[j]) > 1.0 for j in peaks):
                    peaks.append(i)
                if len(peaks) == 8:
                    break
            rows = []
            for i in peaks:
                sl = slice(max(0, i - 2), i + 3)
                song = fl[:, b, sl].max(1)
                cut = np.quantile(real[:, b, sl].max(1), 0.95)
                rows.append({"rate": round(float(GRID[i]), 3), "height": round(float(diff[i]), 3),
                             "above 95% of real": round(float(np.mean(song > cut)), 3), "mp3": bool(near_mp3(GRID[i]))})
            res[s][f"{int(BANDS[b][0])}-{int(BANDS[b][1])} Hz"] = rows
    for s, bands in res.items():
        print(f"\n== {s} ({len(data[s]['names'])} songs)")
        for bname, rows in bands.items():
            print(f"  band {bname}: " + "; ".join(
                f"{r['rate']:.2f} Hz +{r['height']:.2f} ({100 * r['above 95% of real']:.0f}%{', MP3' if r['mp3'] else ''})"
                for r in rows[:6]))
    verdict = {s: any(r["above 95% of real"] >= 0.5 and not r["mp3"] for rows in b.values() for r in rows)
               for s, b in res.items() if not s.startswith("real")}
    print("\nFrame trace by the rule: " + ", ".join(f"{s} {'YES' if v else 'no'}" for s, v in verdict.items()))
    (HERE / "reports" / "frame_probe.json").write_text(json.dumps({"peaks": res, "verdict": verdict}, indent=1))
    return data, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if not args.report:
        download(args.workers)
    report()


if __name__ == "__main__":
    main()
