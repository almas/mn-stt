// Speech recognition worker: Whisper (mn-whisper-base or mn-whisper-small, ONNX) with transformers.js. Audio in: 16 kHz mono.
import { pipeline, env } from "@huggingface/transformers";

let asr = null;
self.onmessage = async ({ data: m }) => {
  try {
    if (m.init) {
      // our own server is the "hub": files are fetched from m.host and kept in Cache Storage (transformers-cache)
      Object.assign(env, { allowLocalModels: false, allowRemoteModels: true, remoteHost: m.host, remotePathTemplate: "{model}/", useBrowserCache: true });
      env.backends.onnx.wasm.wasmPaths = m.ort;
      // threads need a cross-origin isolated page, which blog pages are not
      env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 2, 4) : 1;
      asr = await pipeline("automatic-speech-recognition", m.model, {
        device: m.device, dtype: m.dtype,
        progress_callback: (p) => { if (p.status === "progress") self.postMessage({ progress: { file: p.file, loaded: p.loaded } }); },
      });
      self.postMessage({ id: m.id, ok: true });
      return;
    }
    const t = performance.now();
    const out = await asr(m.audio, {
      language: "mongolian", task: "transcribe", num_beams: 1, max_new_tokens: 220,
      ...(m.audio.length > 16000 * 30 ? { chunk_length_s: 30, stride_length_s: 5 } : {}),
    });
    self.postMessage({ id: m.id, text: (Array.isArray(out) ? out[0] : out).text.trim(), ms: performance.now() - t });
  } catch (e) {
    self.postMessage({ id: m.id, error: String(e?.message || e) });
  }
};
