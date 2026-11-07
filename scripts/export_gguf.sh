#!/usr/bin/env bash
# Merge the LoRA adapter, convert to GGUF and quantise with llama.cpp. Needs git, cmake, a C++ compiler and the merged model.
#   bash scripts/export_gguf.sh checkpoints/lora-s13
set -euo pipefail
mkdir -p gguf
ADAPTER="${1:?path to the LoRA adapter directory}"
python scripts/merge_lora.py --adapter "$ADAPTER" --out merged
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
pip install -q -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python llama.cpp/convert_hf_to_gguf.py merged --outfile gguf/ruc-f16.gguf --outtype f16
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build llama.cpp/build --target llama-quantize -j >/dev/null
for Q in Q4_K_M Q8_0; do
  llama.cpp/build/bin/llama-quantize gguf/ruc-f16.gguf "gguf/ruc-qwen2.5-1.5b-${Q,,}.gguf" "$Q"
done
ls -la gguf
