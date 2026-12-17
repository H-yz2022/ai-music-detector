r"""New Lyria songs for the MuQ helper of fresh2_test.py, scored once.

fresh2_test.py found that B + MuQ2 (the shipped detector or the retrained MuQ helper) catches more AI songs at the
same false-alarm rate (4.5% of 448 new real songs), but its songs had no Lyria, the main weak spot. This test adds
new Lyria songs. Nothing is fitted here: the models and cut-offs are fresh2_test.py's (features_tm\fresh2\
frozen.joblib, sha256 5fb4b31a5a7c9ee4, saved before any song of either test was read), so the real-song false
alarms are the ones measured there.

Songs: teamsleeping/Lyria-281K (gated; songs from Google's FlowMusic app, made with Lyria; M4A), 300 clips picked at
random (seed 5) from 10 random folders of audio/, 30 s from 40% into each song (the whole clip if shorter than
50 s), clips under 20 s skipped. MuQ2 was trained on 151 other Lyria songs (Lyria Pro 3 and Lyria 3), so Lyria is a
known family for MuQ2 and for B; these are new songs of it.

Rule fixed before any song is read: the helper works on Lyria if B + MuQ2 catches at least 30 points more of these
songs than B. (B caught 4-14% of earlier Lyria songs.)

  main venv:  python -I lyria_test.py --plan       # lists file names only
  .venv-muq:  python -I lyria_test.py --stream     # needs Hugging Face access to the set; ~0.8 GB, no audio kept
  main venv:  python -I lyria_test.py --report     # reports\lyria_test.json
"""
import argparse
import io
import json
import os
import random
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1" if "--stream" in sys.argv else "6")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# the model cache lives next to the project, the login token stays where `hf auth login` puts it
os.environ.setdefault("HF_TOKEN_PATH", str(Path.home() / ".cache" / "huggingface" / "token"))
os.environ.setdefault("HF_HOME", str(HERE.parent / ".hf-cache"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402

REPO = "teamsleeping/Lyria-281K"
URL = "https://huggingface.co/datasets/" + REPO + "/resolve/main/{}"
OUT = HERE / "features_tm" / "lyria"
PLAN = HERE / "reports" / "lyria_test_plan.json"
FROZEN = HERE / "features_tm" / "fresh2" / "frozen.joblib"
LAYER = 1


def make_plan(seed=5):
    from huggingface_hub import HfApi
    api, rng = HfApi(), random.Random(seed)
    folders = sorted(x.path for x in api.list_repo_tree(REPO, "audio", repo_type="dataset") if not hasattr(x, "size"))
    plan = []
    for f in sorted(rng.sample(folders, 10)):
        files = sorted((x.path, x.size) for x in api.list_repo_tree(REPO, f, repo_type="dataset")
                       if x.path.endswith(".m4a"))
        plan += [{"name": p, "url": URL.format(p), "size": s} for p, s in sorted(rng.sample(files, 30))]
        print(f, len(files), flush=True)
    print(f"{len(plan)} clips, {sum(x['size'] for x in plan) / 1e9:.2f} GB", flush=True)
    return plan


def read_song(job, token):
    import av
    import requests
    import embed_test as et
    r = requests.get(job["url"], headers={"Authorization": f"Bearer {token}"}, timeout=180)
    r.raise_for_status()
    with av.open(io.BytesIO(r.content)) as c:
        s = c.streams.audio[0]
        sr = s.rate
        rs = av.AudioResampler(format="fltp", layout=s.layout.name, rate=sr)
        parts = [f.to_ndarray() for fr in c.decode(s) for f in rs.resample(fr)]
    return et.middle(np.concatenate(parts, 1).T.astype(np.float64), sr), sr, len(r.content)


def work(job, token):
    import joblib
    import embed_test as et
    import muq_test as mt
    if mt.BUNDLE is None:
        mt.BUNDLE = joblib.load(et.MODEL)
    try:
        data, sr, got = read_song(job, token)
        if sr < 44100 or len(data) < sr * 20:
            return job["name"], None, None, f"{sr} Hz, {len(data) / sr:.1f} s", got
        p, share, a = mt.scores_and_audio(data, sr)
        return job["name"], {"p": p, "bank_share": share, "sr": sr}, a, "", got
    except Exception as exc:
        return job["name"], None, None, f"{type(exc).__name__}: {exc}"[:160], 0


def stream(workers=3):
    import fresh44_test as f44
    import muq_test as mt
    from huggingface_hub import get_token
    token = get_token()
    assert token, "not logged in: run `hf auth login` first"
    plan = json.loads(PLAN.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    mt.LAYERS = LAYER + 1
    muq, t0, total, rows, errs = mt.Muq(6), time.time(), 0, [], []
    with ProcessPoolExecutor(workers, initializer=f44.quiet_worker) as pool:
        todo, futs = list(plan), set()
        while todo or futs:
            while todo and len(futs) < workers + 3:
                futs.add(pool.submit(work, todo.pop(0), token))
            ready, futs = wait(futs, return_when=FIRST_COMPLETED)
            for fut in ready:
                name, row, a, err, got = fut.result()
                total += got
                if row is None:
                    errs.append(f"{name}: {err}")
                else:
                    rows.append(row | {"name": name, "muq": muq(a)[LAYER]})
    rows.sort(key=lambda r: r["name"])
    np.savez(OUT / "lyria.npz", skipped=np.array(errs, dtype=str), **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    print(f"lyria: {len(rows)} songs, {len(errs)} problems {errs[:3]}; {total / 1e9:.2f} GB, "
          f"{(time.time() - t0) / 60:.0f} min", flush=True)


def report():
    import joblib
    import fresh2_test as f2
    from fresh_test import wilson
    b = joblib.load(HERE / "model_twoband.joblib")
    fz = joblib.load(FROZEN)
    z = np.load(OUT / "lyria.npz")
    rb = f2.b_rank(b, z["p"], z["bank_share"])
    rm = f2.rank(fz["muq_ref"], fz["muq"](z["muq"]))
    flags = {"B": rb > fz["cut_b"], "B + MuQ2": np.maximum(rb, rm) > fz["cut_b_muq"], "MuQ2": rm > fz["cut_muq"]}
    res = {k: {"caught": float(v.mean()), "95%": [float(x) for x in wilson(int(v.sum()), len(v))]} for k, v in flags.items()}
    res["songs"], res["skipped"] = len(rb), len(z["skipped"])
    real = json.loads((HERE / "reports" / "fresh2_test.json").read_text())["all real"]
    res["real flagged (fresh2_test.py)"] = {k: real[k] for k in flags}
    res["helper works on Lyria"] = res["B + MuQ2"]["caught"] >= res["B"]["caught"] + 0.30
    for k in flags:
        print(f"{k:10s} Lyria caught {100 * res[k]['caught']:5.1f}% (95%: {100 * res[k]['95%'][0]:.1f}-"
              f"{100 * res[k]['95%'][1]:.1f}%)   real flagged in fresh2_test.py {100 * real[k]:.1f}%")
    print(f"{res['songs']} songs, {res['skipped']} skipped; helper works on Lyria (+30 points): {res['helper works on Lyria']}")
    (HERE / "reports" / "lyria_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for o in ("--plan", "--stream", "--report"):
        ap.add_argument(o, action="store_true")
    a = ap.parse_args()
    if a.plan:
        PLAN.write_text(json.dumps(make_plan(), indent=1))
    if a.stream:
        stream()
    if a.report:
        report()
