// Mongolian speech-to-text in the browser: Whisper (fine-tuned on Common Voice CC0 and FLEURS CC-BY-4.0;
// https://github.com/almas/mn-whisper-small) with transformers.js. The voice never leaves the device.
// Two models, chosen from what the device can do: mn-whisper-small (~225 MB) where WebGPU works — the best
// in-browser weights — and mn-whisper-base (~75 MB) otherwise, on the CPU. probe() tells which one would be
// used without loading anything. A model is downloaded once, after a question, and kept in Cache Storage.
//
//   const stt = await import("https://www.blogmn.net/voice/tts/stt/mnstt.js");
//   const { device, model, downloaded } = await stt.probe();   // optional, no download
//   if (!(await stt.ready())) return;          // asks before the first download, shows progress
//   const rec = await stt.record({ onLevel }); // microphone; rec.stop() -> 16 kHz audio
//   const text = await stt.transcribe(await rec.stop());
//
// Code: MIT.

const ROOT = new URL("../", import.meta.url).href, ORT = ROOT + "r1/ort/";
const MODELS = typeof __MODELS__ === "object" ? __MODELS__ : {}; // id -> { ver, files, bytes }, written by build.mjs
// encoder 4-bit + decoder 8-bit: about as accurate as full precision (CER 12.8 vs 12.1 for small, 16.4 vs 15.2 for base)
const DTYPE = { encoder_model: "q4", decoder_model_merged: "q8" };
const GPU_KEY = "mnstt-gpu-v1"; // "no": WebGPU failed here (or was too slow)
const CACHE = "transformers-cache";

// ---------- model ----------
let loading = null, worker = null, n = 0, bytes = 0;
const waits = new Map();
let onProg = null;
export let used = ""; // the backend the last load ended up using: "webgpu" or "wasm"

function call(msg, transfer) {
  const id = ++n;
  return new Promise((resolve, reject) => { waits.set(id, { resolve, reject }); worker.postMessage({ ...msg, id }, transfer || []); });
}
async function hasGPU() {
  try { return localStorage.getItem(GPU_KEY) !== "no" && !!navigator.gpu && !!(await navigator.gpu.requestAdapter()); } catch { return false; }
}
async function device() { return (await hasGPU()) ? "webgpu" : "wasm"; }
// the small model only where the GPU makes it quick enough; without WebGPU the CPU runs base
const pickModel = (dev) => (dev === "webgpu" ? "mn-whisper-small" : "mn-whisper-base");
function start(dev, model) {
  const m = MODELS[model] || { ver: "s1" };
  bytes = m.bytes || 0;
  worker?.terminate();
  // the worker is bundled into this file: a worker must be same-origin, and a blob URL is
  worker = new Worker(URL.createObjectURL(new Blob([__WORKER_SRC__], { type: "text/javascript" })), { type: "module" });
  const got = {};
  worker.onmessage = ({ data }) => {
    if (data.progress) { got[data.progress.file] = data.progress.loaded; onProg?.(Object.values(got).reduce((a, b) => a + b, 0), bytes || 72e6); return; }
    const p = waits.get(data.id); if (!p) return; waits.delete(data.id);
    data.error ? p.reject(new Error(data.error)) : p.resolve(data);
  };
  worker.onerror = (e) => { for (const p of waits.values()) p.reject(new Error(e.message || "worker")); waits.clear(); };
  return call({ init: true, host: ROOT + m.ver + "/", ort: ORT, model, device: dev, dtype: DTYPE });
}
export function load(onProgress, want) {
  onProg = onProgress;
  loading ??= (async () => {
    let dev = await device(), model = want || pickModel(dev);
    try { await start(dev, model); }
    catch (e) {
      if (dev !== "webgpu") throw e;
      console.warn("mnstt: WebGPU off for this browser:", e?.message || e);
      try { localStorage.setItem(GPU_KEY, "no"); } catch {}
      dev = "wasm"; model = pickModel(dev);
      await start(dev, model);
    }
    used = dev;
  })();
  loading.catch(() => { loading = null; });
  return loading;
}
export async function isDownloaded(model) {
  model ||= pickModel(await device());
  const m = MODELS[model];
  if (!m) return false;
  try {
    const c = await caches.open(CACHE), f = Object.keys(m.files || {});
    for (const k of f.length ? f : ["onnx/encoder_model_q4.onnx"]) if (!(await c.match(`${ROOT}${m.ver}/${model}/${k}`))) return false;
    return true;
  } catch { return false; }
}

/** What this device would use, without loading anything: the backend, the model, its size and whether it is stored. */
export async function probe() {
  const dev = await device(), model = pickModel(dev);
  return { device: dev, model, downloaded: await isDownloaded(model), bytes: MODELS[model]?.bytes || 0 };
}

/** Ready to transcribe: asks before the first download (popup with progress). false: the reader said no. */
export async function ready() {
  const model = pickModel(await device());
  if (loading || (await isDownloaded(model))) { await load(); return true; }
  const d = popup(model, MODELS[model]?.bytes || 72e6);
  const ok = await d.ask();
  if (!ok) return false;
  try { await load((g, t) => d.progress(g, t)); d.close(); return true; }
  catch (e) { d.close(); throw e; }
}

/** Text from 16 kHz mono audio (the array is handed to the worker: it is empty afterwards). */
export async function transcribe(audio) {
  // near silence: Whisper would make up a sentence
  let peak = 0; for (let i = 0; i < audio.length; i++) { const v = Math.abs(audio[i]); if (v > peak) peak = v; }
  if (audio.length < 16000 * 0.3 || peak < 0.02) return "";
  await load();
  const sec = audio.length / 16000, r = await call({ audio }, [audio.buffer]);
  // a weak GPU can be slower than the CPU: then this browser uses the CPU next time
  if (used === "webgpu" && sec > 3 && r.ms / 1000 / sec > 1.5) { try { localStorage.setItem(GPU_KEY, "no"); } catch {} }
  return r.text;
}

// ---------- microphone ----------
/** Starts recording. Returns { stop() -> Promise<Float32Array 16 kHz>, cancel() }. */
export async function record({ onLevel, maxSec = 120 } = {}) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  const ctx = new (self.AudioContext || self.webkitAudioContext)();
  const an = ctx.createAnalyser(); an.fftSize = 512; ctx.createMediaStreamSource(stream).connect(an);
  const buf = new Float32Array(an.fftSize);
  const rec = new MediaRecorder(stream), parts = [];
  rec.ondataavailable = (e) => e.data.size && parts.push(e.data);
  let timer = setInterval(() => { an.getFloatTimeDomainData(buf); let s = 0; for (const v of buf) s += v * v; onLevel?.(Math.min(1, Math.sqrt(s / buf.length) * 6)); }, 80);
  const end = () => { clearInterval(timer); timer = null; stream.getTracks().forEach(t => t.stop()); ctx.close(); };
  const done = new Promise(r => (rec.onstop = r));
  rec.start(500);
  const limit = setTimeout(() => rec.state === "recording" && rec.stop(), maxSec * 1000);
  return {
    async stop() {
      clearTimeout(limit);
      if (rec.state === "recording") rec.stop();
      await done; end();
      return to16k(await new Blob(parts, { type: rec.mimeType }).arrayBuffer());
    },
    cancel() { clearTimeout(limit); if (rec.state === "recording") rec.stop(); if (timer) end(); },
    get stopped() { return rec.state !== "recording"; },
    done,
  };
}
async function to16k(bytes) {
  const tmp = new (self.AudioContext || self.webkitAudioContext)();
  const a = await tmp.decodeAudioData(bytes); tmp.close();
  const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(a.duration * 16000)), 16000);
  const s = off.createBufferSource(); s.buffer = a; s.connect(off.destination); s.start();
  return (await off.startRendering()).getChannelData(0);
}

// ---------- popup ----------
function popup(model, total) {
  if (!document.getElementById("mnstt-css")) {
    const st = document.createElement("style"); st.id = "mnstt-css";
    st.textContent = `.mnstt-dlg{border:0;border-radius:14px;padding:20px 22px;max-width:min(92vw,380px);font:15px/1.45 system-ui,sans-serif;color:#222;background:#fff;box-shadow:0 10px 40px #0004}
.mnstt-dlg::backdrop{background:#0005}.mnstt-dlg h3{margin:0 0 8px;font-size:17px}.mnstt-dlg p{margin:0 0 14px;color:#555}
.mnstt-dlg .bar{height:8px;border-radius:4px;background:#eee;overflow:hidden;margin:4px 0 6px}.mnstt-dlg .bar i{display:block;height:100%;width:0;background:#e8590c;transition:width .2s}
.mnstt-dlg .mb{font-size:13px;color:#777;min-height:1em}.mnstt-dlg .row{display:flex;gap:8px;justify-content:flex-end;margin-top:12px}
.mnstt-dlg button{font:inherit;border-radius:999px;padding:7px 16px;border:1px solid #ccc;background:#fff;cursor:pointer}.mnstt-dlg button.go{background:#e8590c;border-color:#e8590c;color:#fff}`;
    document.head.append(st);
  }
  const d = document.createElement("dialog"); d.className = "mnstt-dlg";
  const mb = Math.round(total / 1e6);
  d.innerHTML = `<h3>Яриаг бичвэр болгох</h3><p>Анх удаа ашиглахад хэл таних загвар (${model}, ${mb} МБ) татна. Дараа нь энэ төхөөрөмжид хадгалагдана. Таны дуу хоолой хаашаа ч илгээгдэхгүй.</p>
<div class="bar" hidden><i></i></div><div class="mb"></div><div class="row"><button type="button" class="no">Болих</button><button type="button" class="go">Татах</button></div>`;
  document.body.append(d); d.showModal();
  let shown = 0;
  return {
    ask: () => new Promise(r => {
      d.querySelector(".no").onclick = () => { d.close(); d.remove(); r(false); };
      d.oncancel = (e) => { e.preventDefault(); };
      d.querySelector(".go").onclick = () => { d.querySelector(".row").hidden = true; d.querySelector(".bar").hidden = false; d.querySelector("p").textContent = "Татаж байна…"; r(true); };
    }),
    progress(g, t) { shown = Math.max(shown, Math.min(1, g / t)); d.querySelector(".bar i").style.width = (shown * 100).toFixed(1) + "%"; d.querySelector(".mb").textContent = `${(shown * t / 1e6).toFixed(1)} / ${(t / 1e6).toFixed(0)} МБ`; },
    close() { d.close(); d.remove(); },
  };
}
