// Builds dist/ for www.blogmn.net/voice/tts/stt/ (a folder inside the TTS dir: deploy it after the TTS
// files, and never rsync --delete the TTS dist over it):
//   mnstt.js            loader (served no-cache): export * from "./e/mnstt-<hash>.js"
//   e/mnstt-<hash>.js   engine + worker (transformers.js bundled; immutable)
//   s1/mn-whisper-base/ model (transformers.js layout; immutable): the CPU/WASM choice, 68 MB
//   s2/mn-whisper-small/ model: the WebGPU choice, 211 MB (immutable; a new model = s3/)
//   r1/ort/             onnxruntime-web runtime files (shared by both models)
// Models: ~/workspace/mn-whisper-small/release/browser/mn-whisper-base and -small (MODEL_BASE / MODEL_SMALL),
// the files of release v1.0.
import { build } from "esbuild";
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { createHash } from "node:crypto";
import { homedir } from "node:os";

const rel = `${homedir()}/workspace/mn-whisper-small/release/browser`;
const models = [
  { id: "mn-whisper-base", ver: "s1", dir: process.env.MODEL_BASE || `${rel}/mn-whisper-base` },
  { id: "mn-whisper-small", ver: "s2", dir: process.env.MODEL_SMALL || `${rel}/mn-whisper-small` },
];
const out = "dist";
rmSync(out, { recursive: true, force: true });
mkdirSync(`${out}/e`, { recursive: true });
const gz = (f) => writeFileSync(f + ".gz", gzipSync(readFileSync(f), { level: 9 }));
const meta = {};
for (const { id, ver, dir } of models) {
  const M = `${out}/${ver}/${id}`;
  mkdirSync(`${M}/onnx`, { recursive: true });
  const files = {};
  for (const f of readdirSync(dir)) if (/\.(json|txt)$|^LICENSE$/.test(f)) { cpSync(`${dir}/${f}`, `${M}/${f}`); gz(`${M}/${f}`); }
  for (const f of ["encoder_model_q4.onnx", "decoder_model_merged_quantized.onnx"]) { cpSync(`${dir}/onnx/${f}`, `${M}/onnx/${f}`); files["onnx/" + f] = statSync(`${M}/onnx/${f}`).size; }
  files["tokenizer.json"] = statSync(`${M}/tokenizer.json`).size;
  meta[id] = { ver, files, bytes: Object.values(files).reduce((a, b) => a + b, 0) };
}
const ORT = "node_modules/onnxruntime-web/dist/", R = `${out}/r1/ort`;
mkdirSync(R, { recursive: true });
for (const f of readdirSync(ORT)) if (/^ort-wasm-simd-threaded.*\.(wasm|mjs)$/.test(f)) { cpSync(ORT + f, `${R}/${f}`); gz(`${R}/${f}`); }
const target = ["es2022", "safari16.4", "chrome113"];
const worker = await build({ entryPoints: ["worker.js"], bundle: true, minify: true, format: "esm", target, write: false, logLevel: "warning" });
const eng = await build({ define: { __MODELS__: JSON.stringify(meta), __WORKER_SRC__: JSON.stringify(worker.outputFiles[0].text) },
  entryPoints: ["engine.js"], bundle: true, minify: true, format: "esm", target, write: false, legalComments: "eof", logLevel: "warning" });
const code = eng.outputFiles[0].contents, name = `mnstt-${createHash("sha256").update(code).digest("hex").slice(0, 10)}.js`;
writeFileSync(`${out}/e/${name}`, code); gz(`${out}/e/${name}`);
writeFileSync(`${out}/mnstt.js`, `export * from "./e/${name}";\n`);
cpSync("test.html", `${out}/test.html`);
console.log(name, code.length, "bytes", meta);
