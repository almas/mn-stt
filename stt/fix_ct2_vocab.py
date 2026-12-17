"""BuzzASR's generation_config uses special-token ids that differ from its
tokenizer's table. CTranslate2 finds specials by name, so move the names to
the ids the model was trained with."""
import json, sys
from pathlib import Path
hf, ct2 = Path(sys.argv[1]), Path(sys.argv[2])
g = json.load(open(hf / "generation_config.json"))
vp = ct2 / "vocabulary.json"; v = json.load(open(vp))
want = {g["eos_token_id"]: "<|endoftext|>", g["decoder_start_token_id"]: "<|startoftranscript|>",
        g["task_to_id"]["transcribe"]: "<|transcribe|>", g["task_to_id"]["translate"]: "<|translate|>",
        g["no_timestamps_token_id"]: "<|notimestamps|>", **{i: t for t, i in g["lang_to_id"].items()}}
for i, name in enumerate(v):
    if name in want.values() and want.get(i) != name:
        v[i] = f"<|unused_{i}|>"
for i, name in want.items():
    v[i] = name
json.dump(v, open(vp, "w"), ensure_ascii=False)
print("patched", len(want), "tokens")

# stock-Whisper suppress lists carry ids beyond this vocabulary; CTranslate2 rejects them
cp = ct2 / "config.json"; c = json.load(open(cp))
for k, val in c.items():
    if isinstance(val, list) and val and isinstance(val[0], int):
        c[k] = [x for x in val if x < len(v)]
json.dump(c, open(cp, "w"), indent=1)
