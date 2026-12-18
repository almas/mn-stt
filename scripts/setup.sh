#!/usr/bin/env bash
# Download the STT model into ./models (not stored in git).
# usage: bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

# STT: BuzzASR/mongolian (MIT) -> CTranslate2, then fix its special-token ids
if [ ! -f models/buzzasr-mn-ct2/model.bin ]; then
  hf download BuzzASR/mongolian --local-dir models/BuzzASR__mongolian
  ct2-transformers-converter --model models/BuzzASR__mongolian --output_dir models/buzzasr-mn-ct2 \
    --quantization float16 --copy_files tokenizer_config.json preprocessor_config.json
  python stt/fix_ct2_vocab.py models/BuzzASR__mongolian models/buzzasr-mn-ct2
fi

echo "setup done"
