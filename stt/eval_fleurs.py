"""Measure CER/WER of an STT backend on the FLEURS Mongolian test set.

usage: python stt/eval_fleurs.py [--n 200] [--backend hf|ct2]
"""
import argparse, csv, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jiwer
from stt.mnstt import Transcriber, normalize_for_eval

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--backend", default="ct2")
a = ap.parse_args()

rows = list(csv.reader(open(ROOT / "data/fleurs_mn_test.tsv"), delimiter="\t"))
seen, items = set(), []
for r in rows:  # one clip per sentence, spread over the set
    if r[2] not in seen:  # one clip per distinct sentence
        seen.add(r[2]); items.append((r[1], r[2]))
items = items[: a.n]
t = Transcriber(backend=a.backend)
refs, hyps, t0, dur = [], [], time.time(), 0.0
for i, (wav, ref) in enumerate(items):
    out = t.transcribe(str(ROOT / "data/fleurs/test" / wav))
    refs.append(normalize_for_eval(ref)); hyps.append(normalize_for_eval(out["text"]))
    dur += out["duration"]
    if i < 3:
        print("REF:", refs[-1]); print("HYP:", hyps[-1])
el = time.time() - t0
import json; json.dump(list(zip(refs, hyps)), open(ROOT / "data/stt_eval_pairs.json", "w"), ensure_ascii=False)
print(f"n={len(items)} CER={jiwer.cer(refs, hyps)*100:.2f}% WER={jiwer.wer(refs, hyps)*100:.2f}% "
      f"audio={dur:.0f}s wall={el:.0f}s RTF={el/dur:.3f}")
