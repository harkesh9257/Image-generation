#!/usr/bin/env bash
set -euo pipefail

MARKER="/kaggle/working/.deps_installed"
if [ -f "$MARKER" ]; then
    echo "Dependencies already installed; skipping."
    exit 0
fi

echo "Installing pipeline dependencies..."
python -m pip install -q --upgrade \
    "diffusers>=0.31.0" \
    "transformers>=4.45.0" \
    "accelerate>=0.34.0" \
    "bitsandbytes>=0.44.0" \
    "spandrel>=0.4.0" \
    "safetensors>=0.4.5" \
    "huggingface_hub>=0.25.0" \
    "pyyaml>=6.0" \
    "sentencepiece>=0.2.0"

touch "$MARKER"
echo "Setup complete."
