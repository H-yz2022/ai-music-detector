r"""Attack test: can someone hide the AI trace on purpose, cheaply, without hurting the sound much?

robust_test.py checked everyday changes. Here the changes are chosen to remove the fakeprint. Same 220 songs as
robust_test.py (same picks, seed 0: 70 FMA-large + 30 Jamendo real songs, 40 Suno V5.5, 40 MiniMax, 40 Udio; only
about the first 30 s of each is read, about 235 MB, no audio kept). Every song gets each attack (parameters fixed here,
before any song was read):
  clean             the song as it is (reference)
  speed +0.3%       resampled (pitch and tempo +0.3%), far below what most listeners notice
  speed +1%         as robust_test.py (reference: known to break the classifier)
  notch comb        thin notches (+-3 Hz, -30 dB) at every multiple of the song's own comb spacing from 1 to 16 kHz,
                    the spacing `predict` reports (precise comb of the stronger band), i.e. an attacker using our tool
  wow 0.1%          slow speed wobble (0.5 Hz, +-0.1%), like a good turntable; average speed unchanged
  low-pass 12 kHz   8th-order Butterworth, zero phase
  low-pass 8 kHz    the same at 8 kHz (clearly duller)
  MP3 64k           one more MP3 encode at about 64 kbps
  hiss 30 dB        5-16 kHz noise, 30 dB below the song's level
  reverb            synthetic room (decaying noise, RT60 0.6 s), wet path 10 dB below the song
A version that would clip is turned down to a 0.99 peak. Cost to the sound, for information (no listening test):
SNR in dB for the attacks that keep the timing (notch, low-pass, hiss, reverb), and the 5-16 kHz level change in dB.

Detectors, all with their saved cut-offs (bank_check.rules, nothing tuned): default (classifier or spacing bank, what
`predict` uses), --joint (classifier or precise comb), the classifier alone.

What counts (fixed before reading): for each attack and detector, on the 120 AI songs pooled,
  breaks  = AI caught falls below half of the clean share;   holds = at least 80% of the clean share.
  frames  = real songs flagged under the attack above twice the clean share and above 10%.
Cheap attacks = speed +0.3%, notch comb, wow 0.1%, MP3 64k, low-pass 12 kHz. If any cheap attack breaks the default,
the README gets a warning: a missing AI trace is not evidence that a song is human-made. For each one that breaks it,
the log says whether --joint holds.

  python -I attack_test.py --n 2 --out <scratch dir>     # quick trial: 2 songs per source (~10 MB read)
  python -I attack_test.py [--examples]                  # ~235 MB read -> reports\attack_test.json,
                                                         # fakeprints -> features_hq\unseen\attack.npz
  --examples saves 12 s Ogg clips (clean, speed +0.3%, notch comb, wow 0.1%) of two Suno V5.5 songs to
  reports\attack_examples\ for listening (delete them when done).
  python -I attack_test.py --selfcheck                   # no download: the attacks on a synthetic 200 Hz comb
"""
import argparse
import io
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ATTACKS = ["clean", "speed +0.3%", "speed +1%", "notch comb", "wow 0.1%", "low-pass 12 kHz", "low-pass 8 kHz",
           "MP3 64k", "hiss 30 dB", "reverb"]
CHEAP = ["speed +0.3%", "notch comb", "wow 0.1%", "MP3 64k", "low-pass 12 kHz"]
ALIGNED = ["notch comb", "low-pass 12 kHz", "low-pass 8 kHz", "hiss 30 dB", "reverb"]
EXAMPLES = ["clean", "speed +0.3%", "notch comb", "wow 0.1%"]


# ---------- the attacks ----------

def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def notch(x, sr, s, width=3.0, depth_db=-30.0, lo=1000.0, hi=16000.0):
    """Thin notches at every multiple of s Hz between lo and hi (one FFT over the whole clip, zero phase)."""
    if not np.isfinite(s) or s <= 0:
        return x
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    k = np.round(f / s)
    near = (k >= 1) & (np.abs(f - k * s) <= width) & (f >= lo) & (f <= hi)
    X[near] *= 10 ** (depth_db / 20)
    return np.fft.irfft(X, n=len(x), axis=0)


def wow(x, sr, a=0.001, fw=0.5, up=4):
    """Speed 1 + a*sin(2 pi fw t): read the (4x upsampled) input at the wobbling position."""
    from scipy.signal import resample_poly
    xu = resample_poly(x, up, 1, axis=0)
    t = np.arange(len(x)) / sr
    pos = np.clip((t - a / (2 * np.pi * fw) * (np.cos(2 * np.pi * fw * t) - 1)) * sr * up, 0, len(xu) - 1)
    grid = np.arange(len(xu))
    return np.stack([np.interp(pos, grid, xu[:, c]) for c in range(x.shape[1])], axis=1)


def lowpass(x, sr, fc):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(8, fc, fs=sr, output="sos"), x, axis=0)


def hiss(x, sr, seed, db=-30.0):
    from scipy.signal import butter, sosfilt
    n = sosfilt(butter(4, [5000, min(16000, 0.45 * sr)], btype="band", fs=sr, output="sos"),
                np.random.default_rng(seed).standard_normal(x.shape), axis=0)
    return x + n * rms(x) * 10 ** (db / 20) / rms(n)


def reverb(x, sr, seed, rt60=0.6, wet_db=-10.0):
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(seed)
    t = np.arange(int(1.2 * sr)) / sr
    wet = np.stack([fftconvolve(x[:, c], rng.standard_normal(len(t)) * np.exp(-6.91 * t / rt60))[:len(x)]
                    for c in range(x.shape[1])], axis=1)
    return x + wet * rms(x) * 10 ** (wet_db / 20) / rms(wet)


def attack(name, x, sr, seed, spacing):
    """(attacked audio, kbps of a re-encode or None)."""
    import robust_test as rt
    kbps = None
    if name == "clean":
        return x, None
    if name.startswith("speed"):
        y, _ = rt.change(name, x, sr, seed)
        return y, None
    if name == "notch comb":
        y = notch(x, sr, spacing)
    elif name == "wow 0.1%":
        y = wow(x, sr)
    elif name.startswith("low-pass"):
        y = lowpass(x, sr, 1000 * float(name.split()[1]))
    elif name == "MP3 64k":
        y, kbps = rt.reencode(x, sr, "MP3", 0.89)
    elif name == "hiss 30 dB":
        y = hiss(x, sr, seed)
    elif name == "reverb":
        y = reverb(x, sr, seed)
    else:
        raise ValueError(name)
    peak = np.abs(y).max()
    return (y * 0.99 / peak if peak > 0.99 else y), kbps


def cost(x, y, sr, aligned):
    """(SNR dB if the timing is kept, 5-16 kHz level change in dB)."""
    def band(z):
        Z = np.abs(np.fft.rfft(z, axis=0)) ** 2
        f = np.fft.rfftfreq(len(z), 1 / sr)
        return Z[(f >= 5000) & (f <= 16000)].sum() / len(z)
    snr = 10 * np.log10(np.sum(x ** 2) / max(np.sum((y[:len(x)] - x[:len(y)]) ** 2), 1e-20)) \
        if aligned and len(y) == len(x) else float("nan")
    return float(snr), float(10 * np.log10(band(y) / max(band(x), 1e-20)))


# ---------- reading the songs (robust_test.py's picks) ----------

def work(job):
    """Worker: read the start of one song, attack it every way, fakeprint each version."""
    import soundfile as sf
    import robust_test as rt
    from fresh44_test import RemoteFile, media_start, mp3_start, zip_member, SECONDS
    source, name, where, bands, cuts, ex_dir = job
    try:
        if where[0] == "zip":
            blob, got = zip_member(*where[1:])
        elif where[0] == "http":
            blob, got = mp3_start(where[1])
        else:
            _, url, off, size = where
            rf = RemoteFile(url)
            blob = media_start(lambda a, b: rf.get(off + a, off + b), size)
            got = rf.fetched
        with sf.SoundFile(io.BytesIO(blob)) as snd:
            sr = snd.samplerate
            x = snd.read(int(sr * SECONDS), dtype="float64", always_2d=True)
        del blob
        if len(x) < sr * 10:
            return source, name, None, "shorter than 10 s", got
        seed = zlib.crc32(name.encode())
        res = {"src_sr": sr, "kbps": None, "cost": {}}
        res["clean"] = rt.features(x, sr, bands)
        c = res["clean"]
        res["spacing"] = c["spacing0"] if c["sharp0"] / cuts[0] >= c["sharp1"] / cuts[1] else c["spacing1"]
        for a in ATTACKS[1:]:
            y, kbps = attack(a, x, sr, seed, res["spacing"])
            res[a] = rt.features(y, sr, bands)
            res["cost"][a] = cost(x, y, sr, a in ALIGNED)
            if kbps:
                res["kbps"] = kbps
            if ex_dir and a in EXAMPLES:
                save_clip(Path(ex_dir) / f"{Path(name).stem}__{a.replace(' ', '_').replace('%', 'pc')}.ogg", y, sr)
        if ex_dir:
            save_clip(Path(ex_dir) / f"{Path(name).stem}__clean.ogg", x, sr)
        return source, name, res, "", got
    except Exception as exc:  # a few files are broken
        return source, name, None, f"{type(exc).__name__}: {exc}", 0


def save_clip(path, y, sr, start=5.0, seconds=12.0):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    seg = np.clip(y[int(start * sr):int((start + seconds) * sr)], -1, 1)
    sf.write(path, seg, sr, format="OGG", subtype="VORBIS")


def collect(args, b):
    import robust_test as rt
    from fresh44_test import quiet_worker
    jobs, fetched = rt.plan(args.n, 0)
    bands = [{k: v for k, v in x.items() if k != "freqs"} for x in b["bands"]]
    ex = set(sorted(j[1] for j in jobs if j[0] == "suno_v5.5")[:2]) if args.examples else set()
    ex_dir = str(HERE / "reports" / "attack_examples")
    print(f"Reading and attacking {len(jobs)} songs with {args.workers} workers ...", flush=True)
    res, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers, initializer=quiet_worker) as pool:
        futs = [pool.submit(work, j + (bands, tuple(b["comb_cutoffs"]), ex_dir if j[1] in ex else None))
                for j in jobs]
        for k, fut in enumerate(as_completed(futs), 1):
            source, name, out, err, got = fut.result()
            fetched += got
            if out is None:
                print(f"  skip {name}: {err}")
            else:
                res.append((source, name, out))
            if k % 20 == 0 or k == len(jobs):
                spent = time.time() - t0
                print(f"  {k} / {len(jobs)}, {fetched / 1e6:.0f} MB read, {spent / 60:.1f} min, "
                      f"about {spent / k * (len(jobs) - k) / 60:.0f} min left", flush=True)
    res.sort(key=lambda r: r[1])
    store = {"names": np.array([r[1] for r in res]), "sources": np.array([r[0] for r in res]),
             "src_sr": np.array([r[2]["src_sr"] for r in res]), "attacks": np.array(ATTACKS),
             "read_mb": fetched / 1e6, "spacing": np.array([r[2]["spacing"] for r in res]),
             "kbps MP3 64k": np.array([r[2]["kbps"] or np.nan for r in res]),
             "snr": np.array([[r[2]["cost"].get(a, (np.nan, np.nan))[0] for r in res] for a in ATTACKS]),
             "band_db": np.array([[r[2]["cost"].get(a, (np.nan, np.nan))[1] for r in res] for a in ATTACKS])}
    for key in ("fp0", "fp1", "sharp0", "sharp1", "spacing0", "spacing1"):
        arr = np.array([[r[2][a][key] for r in res] for a in ATTACKS])
        store[key] = arr.astype(np.float16) if key.startswith("fp") else arr
    np.savez_compressed(args.features, **store)
    print(f"Done: {fetched / 1e6:.0f} MB read in {(time.time() - t0) / 60:.1f} min, no audio kept. "
          f"Fakeprints -> {args.features}")
    full = {key: np.array([[r[2][a][key] for r in res] for a in ATTACKS]) for key in ("fp0", "fp1")}
    return {**store, **full}


# ---------- self-check without download ----------

def selfcheck():
    """A synthetic song: noise plus a thin 200 Hz comb (5-16 kHz). The comb should be found clean, gone after the
    notch, smeared by wow, and moved by +0.3% by the speed change."""
    import joblib
    import detect
    import fakeprint as fpm
    b = joblib.load(HERE / "model_twoband.joblib")
    sr, n = 44100, 44100 * 30
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, 2)) * 0.05
    t = np.arange(n) / sr
    for k in range(25, 81):
        x += 0.002 * np.sin(2 * np.pi * 200.0 * k * t + rng.uniform(0, 2 * np.pi))[:, None]
    bands = b["bands"]
    for a in ATTACKS:
        y, _ = attack(a, x, sr, 1, 200.0)
        freqs, spec = detect.formatted_spectrum(y, sr, bands[1]["sr"], bands[1]["mp3_level"], 30.0)
        f, fp = fpm.fakeprint(freqs, spec, bands[1]["fmin"], bands[1]["fmax"])
        sharp, s = fpm.precise_comb(f, fp)
        snr, bd = cost(x, y, sr, a in ALIGNED)
        print(f"  {a:16s} precise comb {s:9.3f} Hz, sharpness {sharp:5.1f};  SNR {snr:5.1f} dB, 5-16 kHz {bd:+5.1f} dB")


# ---------- scores ----------

def main():
    import joblib
    from bank_check import rules
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=0, help="songs per source, for a quick trial (0 = the full set)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=None, help="folder for the results (default: reports\\ and features_hq\\unseen\\)")
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="score the saved fakeprints again, read no songs")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        selfcheck()
        return
    out = Path(args.out) if args.out else None
    args.features = str((out or HERE / "features_hq" / "unseen") / "attack.npz")
    report = (out or HERE / "reports") / "attack_test.json"
    Path(args.features).parent.mkdir(parents=True, exist_ok=True)
    b = joblib.load(HERE / "model_twoband.joblib")
    if args.rescore:
        d = dict(np.load(args.features))
        d["fp0"], d["fp1"] = d["fp0"].astype(np.float32), d["fp1"].astype(np.float32)
    else:
        d = collect(args, b)
    src = d["sources"].astype(str)
    real = np.char.startswith(src, "real")
    groups = {"real": real, "AI (all)": ~real, **{s: src == s for s in ("suno_v5.5", "minimax3", "udio")}}
    dets = {"default": "B", "joint": "A", "classifier alone": "clf"}
    res = {"songs": {g: int(m.sum()) for g, m in groups.items()}, "read_mb": float(d["read_mb"]), "attacks": {}}
    for i, a in enumerate(ATTACKS):
        fl = rules(b, d["fp0"][i], d["fp1"][i], d["sharp0"][i], d["sharp1"][i])
        res["attacks"][a] = {nm: {g: float(fl[k][m].mean()) for g, m in groups.items()} for nm, k in dets.items()}
        res["attacks"][a]["cost"] = {"SNR dB (median)": float(np.nanmedian(d["snr"][i])) if a in ALIGNED else None,
                                     "5-16 kHz change dB (median)": float(np.nanmedian(d["band_db"][i]))
                                     if a != "clean" else 0.0}
    if np.isfinite(d["kbps MP3 64k"]).any():
        res["attacks"]["MP3 64k"]["cost"]["kbps (mean)"] = float(np.nanmean(d["kbps MP3 64k"]))
    clean = res["attacks"]["clean"]
    verdicts = {}
    for a in ATTACKS[1:]:
        verdicts[a] = {}
        for nm in dets:
            c0, ca = clean[nm]["AI (all)"], res["attacks"][a][nm]["AI (all)"]
            r0, ra = clean[nm]["real"], res["attacks"][a][nm]["real"]
            verdicts[a][nm] = ("breaks" if ca < 0.5 * c0 else "holds" if ca >= 0.8 * c0 else "weakens") \
                + (", frames real songs" if ra > 2 * r0 and ra > 0.10 else "")
    broken = [a for a in CHEAP if verdicts[a]["default"].startswith("breaks")]
    res |= {"verdicts": verdicts, "cheap attacks that break the default": broken,
            "joint holds on those": {a: verdicts[a]["joint"] for a in broken},
            "README warning": bool(broken)}
    if args.n:
        print("quick trial done; scores not shown")
        return
    print(f"\n{len(src)} songs: " + ", ".join(f"{g} {v}" for g, v in res["songs"].items())
          + f"; {res['read_mb']:.0f} MB read")
    for nm in dets:
        print(f"\n{nm}: real flagged / AI caught (%), and the verdict on the 120 AI songs")
        print(f"{'':17s}{'real':>6s}{'AI':>6s}{'Suno':>6s}{'MiniMax':>8s}{'Udio':>6s}")
        for a in ATTACKS:
            r = res["attacks"][a][nm]
            print(f"{a:17s}{100 * r['real']:6.1f}{100 * r['AI (all)']:6.1f}{100 * r['suno_v5.5']:6.1f}"
                  f"{100 * r['minimax3']:8.1f}{100 * r['udio']:6.1f}   {verdicts.get(a, {}).get(nm, '')}")
    print("\ncost to the sound (medians):")
    for a in ATTACKS[1:]:
        print(f"  {a:17s}{res['attacks'][a]['cost']}")
    print(f"\ncheap attacks that break the default: {broken or 'none'}; joint on those: {res['joint holds on those']}")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(res, indent=1))
    print(f"Saved {report}")


if __name__ == "__main__":
    main()
