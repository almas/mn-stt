from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import os
import tempfile

import torch
import gradio as gr

_MODELS = {}


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_stt():
    key = ("stt", "ct2")
    if key not in _MODELS:
        from stt.mnstt import Transcriber

        _MODELS[key] = Transcriber(backend="ct2", device=_device())
    return _MODELS[key]


def stt_transcribe(audio_path):
    if not audio_path:
        return "", None

    from stt.mnstt import to_srt

    s = _get_stt()
    r = s.transcribe(audio_path)

    text = r.get("text") or ""
    srt = to_srt(r.get("segments") or [])

    tmp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".srt",
        mode="w",
        encoding="utf-8",
    )
    tmp.write(srt)
    tmp.close()

    return text, tmp.name


with gr.Blocks(
    title="Монгол яриа таних / Mongolian STT",
) as demo:
    gr.Markdown("# Монгол яриа таних / Mongolian STT")

    with gr.Tab("Яриа таних (STT)"):
        stt_audio = gr.Audio(
            sources=["upload", "microphone"],
            type="filepath",
            label="Audio",
        )
        stt_btn = gr.Button("Transcribe")
        stt_text = gr.Textbox(label="Text", lines=6)
        stt_srt = gr.File(label="SRT")

        stt_btn.click(
            fn=stt_transcribe,
            inputs=stt_audio,
            outputs=[stt_text, stt_srt],
        )

if __name__ == "__main__":
    host = os.environ.get("MN_HOST", "127.0.0.1")
    port = int(os.environ.get("MN_PORT", "7860"))
    demo.launch(server_name=host, server_port=port)
