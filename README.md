# mn-stt: Mongolian speech recognition

Mongolian speech → Cyrillic text, any length, with SRT timestamps. Runs locally (GPU or CPU),
and a smaller model also runs in the browser.

Part of a set of small Mongolian voice tools:

- **mn-stt** (this repo): speech recognition
- [mn-tts](https://github.com/almas/mn-tts): text to speech, and the volunteer voice recorder that collects CC0 recordings to train it
- [mn-ocr](https://github.com/almas/mn-ocr): traditional-script OCR (the original repo these were split from, formerly mn-voice-ocr, with the full shared history)

| What it does | Engine | Measured |
|---|---|---|
| Mongolian speech → Cyrillic text, any length, SRT timestamps | BuzzASR/mongolian (Whisper-large-v3 fine-tune) on CTranslate2 int8, Silero VAD chunking | FLEURS test, 300 distinct sentences: **CER 8.6%, WER 22.9%**, 30× faster than real time on one RTX 3090; 7.8-min long-form file: CER 10.3% |

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup.sh                 # downloads the model and converts it for CTranslate2
python cli.py stt recording.mp3 --srt > recording.srt
python app.py                         # web UI on http://127.0.0.1:7860 (MN_HOST / MN_PORT)
```

Add `--cpu` to run without a GPU (slower but works). Any audio/video format is accepted
(ffmpeg, bundled through imageio-ffmpeg if none is installed).

## How it works

Audio is decoded to 16 kHz mono. Files longer than 28 s are cut at pauses (Silero VAD) into
≤28 s chunks, batched through Whisper. BuzzASR replaced Whisper's tokenizer, so its special-token
ids differ from stock Whisper; `stt/fix_ct2_vocab.py` patches the CTranslate2 conversion
accordingly (re-run it after any re-conversion).

```bash
python stt/eval_fleurs.py --n 300     # CER/WER on FLEURS
```

## STT service (`server/`)

`server/stt_service.py` is a tiny FastAPI endpoint, `POST` a WAV → `{"text": ...}`. The
[mn-tts](https://github.com/almas/mn-tts) voice recorder uses it (`REC_STT_URL`) to re-transcribe
each upload, so misread sentences are caught at once. Settings: `STT_DEVICE` (`cuda`/`cpu`),
`STT_BEAMS` (1 on a CPU is about twice as fast), `STT_HOST`, `STT_PORT`.
`server/mnvoice-stt.user.service` runs it as a low-priority systemd user unit on CPU.

## STT in the browser (`web/mnstt/`)

A smaller Whisper model runs on the visitor's device with transformers.js (WebGPU when
available, WASM otherwise). The voice never leaves the device; the model (~68 MB) is downloaded
once, after asking, and kept in Cache Storage. See the comment at the top of `web/mnstt/engine.js`
for the API; `web/mnstt/test.html` is a test page.

## Known limits

STT outputs digits for numbers and follows FLEURS spelling conventions; abbreviations are
sometimes spelled out (АНУ → Америкийн Нэгдсэн Улс).

## Licenses

| Component | License | Commercial use |
|---|---|---|
| This repo's code (see LICENSE) | MIT | yes |
| BuzzASR/mongolian | MIT (base Whisper: MIT) | yes |
| Silero VAD, CTranslate2 | MIT | yes |
| FLEURS (evaluation only) | CC-BY 4.0 | — |
