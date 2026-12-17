// Builds dist/ for www.blogmn.net/voice/tts/stt/ (a folder inside the TTS dir: deploy it after the TTS
// files, and never rsync --delete the TTS dist over it):
//   mnstt.js            loader (served no-cache): export * from "./e/mnstt-<hash>.js"
//   e/mnstt-<hash>.js   engine + worker (transformers.js bundled; immutable)
//   s1/mn-whisper-base/ model (transformers.js layout; immutable: a new model = s2/)
//   s1/ort/             onnxruntime-web runtime files
// Model: ~/workspace/mn-whisper-small/release/browser/mn-whisper-base (MODEL_DIR), the files of release v1.0.
import { build } from "esbuild";
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { createHash } from "node:crypto";
import { homedir } from "node:os";

const model = process.env.MODEL_DIR || `${homedir()}/workspace/mn-whisper-small/release/browser/mn-whisper-base`; // = GitHub release v1.0
const out = "dist", ver = "s1", M = `${out}/${ver}/mn-whisper-base`;
rmSync(out, { recursive: true, force: true });
mkdirSync(`${M}/onnx`, { recursive: true }); mkdirSync(`${out}/${ver}/ort`, { recursive: true }); mkdirSync(`${out}/e`, { recursive: true });
const gz = (f) => writeFileSync(f + ".gz", gzipSync(readFileSync(f), { level: 9 }));
const files = {};
for (const f of readdirSync(model)) if (/\.(json|txt)$|^LICENSE$/.test(f)) { cpSync(`${model}/${f}`, `${M}/${f}`); gz(`${M}/${f}`); }
for (const f of ["encoder_model_q4.onnx", "decoder_model_merged_quantized.onnx"]) { cpSync(`${model}/onnx/${f}`, `${M}/onnx/${f}`); files["onnx/" + f] = statSync(`${M}/onnx/${f}`).size; }
files["tokenizer.json"] = statSync(`${M}/tokenizer.json`).size;
const ORT = "node_modules/onnxruntime-web/dist/";
for (const f of readdirSync(ORT)) if (/^ort-wasm-simd-threaded.*\.(wasm|mjs)$/.test(f)) { cpSync(ORT + f, `${out}/${ver}/ort/${f}`); gz(`${out}/${ver}/ort/${f}`); }
const target = ["es2022", "safari16.4", "chrome113"];
const worker = await build({ entryPoints: ["worker.js"], bundle: true, minify: true, format: "esm", target, write: false, logLevel: "warning" });
const eng = await build({ define: { __FILES__: JSON.stringify(files), __WORKER_SRC__: JSON.stringify(worker.outputFiles[0].text) },
  entryPoints: ["engine.js"], bundle: true, minify: true, format: "esm", target, write: false, legalComments: "eof", logLevel: "warning" });
const code = eng.outputFiles[0].contents, name = `mnstt-${createHash("sha256").update(code).digest("hex").slice(0, 10)}.js`;
writeFileSync(`${out}/e/${name}`, code); gz(`${out}/e/${name}`);
writeFileSync(`${out}/mnstt.js`, `export * from "./e/${name}";\n`);
cpSync("test.html", `${out}/test.html`);
console.log(name, code.length, "bytes", files);
