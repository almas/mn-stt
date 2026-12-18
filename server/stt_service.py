"""Tiny STT service for the voice recorder's REC_STT_URL hook (github.com/almas/mn-tts): POST WAV -> {"text": ...}."""
import io, os, sys
from pathlib import Path
import numpy as np, soundfile as sf, librosa
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stt.mnstt import Transcriber
app = FastAPI()
# STT_BEAMS=1 (greedy): about twice as fast on a CPU, and close enough to tell the right speech from the wrong
stt = Transcriber("ct2", device=os.environ.get("STT_DEVICE", "cuda"), beams=int(os.environ.get("STT_BEAMS", "5")))

@app.post("/transcribe")
async def transcribe(req: Request):
    body = await req.body()
    if len(body) > 64 << 20:  # blog post audio (~20 min at 22 kHz) is verified too
        return {"text": ""}
    try:
        x, sr = sf.read(io.BytesIO(body), dtype="float32", always_2d=True)
    except Exception:
        return JSONResponse({"text": ""}, status_code=400)
    x = librosa.resample(x.mean(1), orig_sr=sr, target_sr=16000) if sr != 16000 else x.mean(1)
    return {"text": stt.transcribe(x)["text"]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("STT_HOST", "127.0.0.1"), port=int(os.environ.get("STT_PORT", "7863")))
