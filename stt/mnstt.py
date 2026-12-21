"""Mongolian speech-to-text.

Model: BuzzASR/mongolian (Whisper-large-v3 full fine-tune, MIT).
Long audio is cut at pauses with Silero VAD (MIT) into <=28 s chunks, so any
length works and every segment gets a timestamp.
"""
from __future__ import annotations

import os, re, subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HF_MODEL = os.environ.get("MN_STT_MODEL", str(ROOT / "models/BuzzASR__mongolian"))
CT2_MODEL = os.environ.get("MN_STT_CT2", str(ROOT / "models/buzzasr-mn-ct2"))
SR = 16000
MAX_CHUNK = 28.0


def ffmpeg_exe() -> str:
    import shutil
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg  # bundles a static ffmpeg build
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_audio(path: str) -> np.ndarray:
    """Decode any audio/video file to 16 kHz mono float32 with ffmpeg."""
    out = subprocess.run(
        [ffmpeg_exe(), "-nostdin", "-v", "error", "-i", path, "-f", "f32le",
         "-ac", "1", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).copy()


def vad_chunks(audio: np.ndarray, max_len: float = MAX_CHUNK):
    """Group VAD speech regions into chunks no longer than max_len seconds."""
    if len(audio) / SR <= max_len:
        return [(0, len(audio))]
    import torch
    from silero_vad import load_silero_vad, get_speech_timestamps
    model = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(audio), model, sampling_rate=SR,
                               min_silence_duration_ms=300, speech_pad_ms=200)
    chunks, cur = [], None
    lim = int(max_len * SR)
    for t in ts:
        s, e = t["start"], t["end"]
        while e - s > lim:  # a single very long speech run: hard split
            if cur: chunks.append(cur); cur = None
            chunks.append((s, s + lim)); s += lim
        if cur and e - cur[0] <= lim:
            cur = (cur[0], e)
        else:
            if cur: chunks.append(cur)
            cur = (s, e)
    if cur: chunks.append(cur)
    return chunks


_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_for_eval(s: str) -> str:
    s = s.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", s)).strip()


def _fmt(t: float, sep=","):
    h, r = divmod(int(t * 1000), 3600000); m, r = divmod(r, 60000); s, ms = divmod(r, 1000)
    return f"{h:02}:{m:02}:{s:02}{sep}{ms:03}"


def to_srt(segments) -> str:
    return "\n".join(f"{i}\n{_fmt(s['start'])} --> {_fmt(s['end'])}\n{s['text']}\n"
                     for i, s in enumerate(segments, 1))


class Transcriber:
    def __init__(self, backend: str = "ct2", device: str = "cuda", beams: int = 5):
        self.backend, self.beams = backend, beams
        if backend == "ct2":
            import ctranslate2
            from transformers import WhisperProcessor
            self.proc = WhisperProcessor.from_pretrained(HF_MODEL)
            threads = int(os.environ.get("STT_THREADS", "4"))
            self.model = ctranslate2.models.Whisper(
                CT2_MODEL, device=device,
                compute_type="int8_float16" if device == "cuda" else "int8",
                intra_threads=threads, inter_threads=1)
            import json
            g = json.load(open(Path(HF_MODEL) / "generation_config.json"))
            # BuzzASR replaced the tokenizer, so token ids differ from stock Whisper
            self.eos = g["eos_token_id"]
            ids = [g["decoder_start_token_id"]]
            lang = (g.get("lang_to_id") or {}).get("<|mn|>")
            if lang is not None: ids.append(lang)
            ids += [g["task_to_id"]["transcribe"], g["no_timestamps_token_id"]]
            self.prompt = ids  # needs stt/fix_ct2_vocab.py applied to the CT2 model
        else:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            self.torch = torch
            self.proc = WhisperProcessor.from_pretrained(HF_MODEL)
            self.model = WhisperForConditionalGeneration.from_pretrained(
                HF_MODEL, torch_dtype=torch.float16).to(device).eval()
            self.device = device

    def _decode(self, pieces: list[np.ndarray]) -> list[str]:
        feats = self.proc(pieces, sampling_rate=SR, return_tensors="np").input_features
        if self.backend == "ct2":
            import ctranslate2
            res = self.model.generate(ctranslate2.StorageView.from_array(np.ascontiguousarray(feats, dtype=np.float32)),
                                      [self.prompt] * len(pieces), beam_size=self.beams,
                                      repetition_penalty=float(os.environ.get("MN_STT_RP", 1.0)), no_repeat_ngram_size=0,
                                      max_length=440)
            return [self.proc.tokenizer.decode([i for i in r.sequences_ids[0] if i < self.eos], skip_special_tokens=True).strip()
                    for r in res]
        with self.torch.inference_mode():
            x = self.torch.from_numpy(feats).to(self.device).half()
            ids = self.model.generate(x, num_beams=self.beams, repetition_penalty=1.1, max_new_tokens=440)
        return [t.strip() for t in self.proc.batch_decode(ids, skip_special_tokens=True)]

    def transcribe(self, path_or_audio, batch: int = 8) -> dict:
        audio = load_audio(path_or_audio) if isinstance(path_or_audio, str) else path_or_audio
        chunks = vad_chunks(audio)
        segs = []
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            texts = self._decode([audio[s:e] for s, e in part])
            segs += [{"start": s / SR, "end": e / SR, "text": t} for (s, e), t in zip(part, texts) if t]
        return {"text": " ".join(s["text"] for s in segs), "segments": segs,
                "duration": len(audio) / SR}
