#!/usr/bin/env bash
# Download the starting datasets.
# Run on the cloud GPU machine (Linux) or locally with a working mirror/proxy.
#
# Examples:
#   bash scripts/download_data.sh
#   DOWNLOAD_OPENR1=1 bash scripts/download_data.sh

set -euo pipefail

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
mkdir -p "$DATA_DIR"

if command -v hf >/dev/null 2>&1; then
    HF_CLI=(hf)
elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_CLI=(huggingface-cli)
else
    echo "ERROR: neither 'hf' nor 'huggingface-cli' found. Install huggingface_hub first." >&2
    exit 1
fi

download_dataset() {
    local repo_id="$1"
    local name="${repo_id##*/}"
    local dest="$DATA_DIR/$name"
    if [ -d "$dest" ] && [ -n "$(ls -A "$dest" 2>/dev/null)" ]; then
        echo "skip existing: $dest"
        return
    fi
    echo "downloading dataset: $repo_id -> $dest"
    "${HF_CLI[@]}" download "$repo_id" --repo-type dataset --local-dir "$dest"
}

download_dataset "HuggingFaceH4/MATH-500"
download_dataset "agentica-org/DeepScaleR-Preview-Dataset"

if [ "${DOWNLOAD_OPENR1:-0}" = "1" ]; then
    download_dataset "open-r1/OpenR1-Math-220k"
fi
