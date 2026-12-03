r"""Idea 3a: does MP3 hide a decoder's frame trace? Lossless vs MP3 modulation spectra (no download).

frame_probe.py found no frame-rate trace (loudness flicker at a fixed rate) for Lyria, Mubert or Mureka, but it only
had MP3 audio. No lossless Lyria or Mubert exists, so this asks the question on the generators we have lossless:
fresh_test.py kept, for each lossless song, the modulation spectrum of its first 30 s as it came (FLAC / WAV) and
after an MP3 round trip (44.1 kHz mono, the 5-16 kHz band's MP3 setting). Sources: YuE2 (120; its decoder works in
frames of 25 per second), ACE-Step 1.5 (150), real MUSDB18-HQ studio mixes (150, the reference).

Rule fixed before looking (same as frame_probe.py, the real reference being MUSDB in the same format):
- a source has a trace in a format if, at a fixed rate that is not an MP3 frame or granule rate (or a multiple),
  its average stands above the real songs' average and at least half of its songs score above 95% of the real songs;
- MP3 hides a trace if a rate passes in lossless and fails after the MP3 round trip.
If MP3 hides YuE2's or ACE-Step's trace, frame_probe's "no trace" for Lyria / Mubert says little, and lossless
copies would be worth looking for. If the trace survives MP3 (or there is none in lossless either), it stands.

  python -I lossless_probe.py      # reports\lossless_probe.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from frame_probe import BANDS, GRID, MP3_RATES, flat  # noqa: E402

HERE = Path(__file__).resolve().parent
FT = HERE / "features_tm" / "fresh_test"


def peaks(fl, real, b, n=8):
    """The n tallest thin peaks of a source's average above the real average, band b, with the share of songs
    above 95% of real songs there."""
    diff = fl[:, b].mean(0) - real[:, b].mean(0)
    rows, picked = [], []
    for i in np.argsort(diff)[::-1]:
        if all(abs(GRID[i] - GRID[j]) > 1.0 for j in picked):
            picked.append(i)
            sl = slice(max(0, i - 2), i + 3)
            cut = np.quantile(real[:, b, sl].max(1), 0.95)
            near = any(abs(GRID[i] - k * r) < 0.3 for r in MP3_RATES for k in range(1, 12))
            rows.append({"rate": round(float(GRID[i]), 3), "height": round(float(diff[i]), 3),
                         "above 95% of real": round(float(np.mean(fl[:, b, sl].max(1) > cut)), 3), "mp3": near})
        if len(picked) == n:
            break
    return rows


def main():
    mods = {s: np.load(FT / f"{s}.npz")["mod"] for s in ("yue2", "acestep15", "musdb")}
    res, verdict = {}, {}
    for f, fmt in enumerate(("lossless", "mp3")):
        real = flat(mods["musdb"][:, f])
        for s in ("yue2", "acestep15"):
            m = mods[s][:, f]
            m = m[np.isfinite(m).all(axis=(1, 2))]
            fl = flat(m)
            res[f"{s} {fmt}"] = {f"{int(lo)}-{int(hi)} Hz": peaks(fl, real, b) for b, (lo, hi) in enumerate(BANDS)}
            passing = sorted({r["rate"] for rows in res[f"{s} {fmt}"].values() for r in rows
                              if r["above 95% of real"] >= 0.5 and not r["mp3"]})
            verdict[f"{s} {fmt}"] = passing
            print(f"\n== {s}, {fmt} ({len(m)} songs)")
            for band, rows in res[f"{s} {fmt}"].items():
                print(f"  {band}: " + "; ".join(f"{r['rate']:.2f} Hz +{r['height']:.2f} ({100 * r['above 95% of real']:.0f}%"
                                                f"{', MP3' if r['mp3'] else ''})" for r in rows[:6]))
    print()
    for s in ("yue2", "acestep15"):
        lo, mp = verdict[f"{s} lossless"], verdict[f"{s} mp3"]
        hidden = [r for r in lo if not any(abs(r - q) <= 0.1 for q in mp)]
        print(f"{s}: trace in lossless at {lo or 'none'}; after MP3 at {mp or 'none'}; hidden by MP3: {hidden or 'none'}")
        verdict[f"{s} hidden by MP3"] = hidden
    (HERE / "reports" / "lossless_probe.json").write_text(json.dumps({"peaks": res, "verdict": verdict}, indent=1))


if __name__ == "__main__":
    main()
