#!/usr/bin/env bash
# Download the small-model skeleton assets.
# Run this on the cloud GPU machine (Linux) or on a machine with a working
# Hugging Face mirror/proxy. By default only the 1.5B main model is fetched.
#
# Examples:
#   bash scripts/download_models.sh
#   DOWNLOAD_EXTRA=1 bash scripts/download_models.sh   # also fetch 7B teacher/baseline
#
# Edit the commented hetero model after the TA confirms the model pair.

set -euo pipefail

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$ROOT/models}"
mkdir -p "$MODEL_DIR"

if command -v hf >/dev/null 2>&1; then
    HF_CLI=(hf)
elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_CLI=(huggingface-cli)
else
    echo "ERROR: neither 'hf' nor 'huggingface-cli' found. Install huggingface_hub first." >&2
    exit 1
fi

download_model() {
    local repo_id="$1"
    local name="${repo_id##*/}"
    local dest="$MODEL_DIR/$name"
    if [ -d "$dest" ] && [ -n "$(ls -A "$dest" 2>/dev/null)" ]; then
        echo "skip existing: $dest"
        return
    fi
    echo "downloading: $repo_id -> $dest"
    "${HF_CLI[@]}" download "$repo_id" --local-dir "$dest"
}

download_model "Qwen/Qwen2.5-Math-1.5B-Instruct"

if [ "${DOWNLOAD_EXTRA:-0}" = "1" ]; then
    download_model "Qwen/Qwen2.5-Math-7B-Instruct"
    # Heterogeneous ablation model: choose after the TA answer / download test.
    # download_model "microsoft/Phi-3.5-mini-instruct"
    # download_model "meta-llama/Llama-3.2-3B-Instruct"
fi
