#!/usr/bin/env bash
# ANDRY / SkinScanner V5 — One-step environment bootstrap for Kaggle (2xT4) & Colab Pro (L4/A100)
set -euo pipefail

echo "=== ANDRY V5 ENVIRONMENT CHECK ==="
python3 --version
python3 - <<'PY'
import torch
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(), "| count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    cap = torch.cuda.get_device_capability(i)
    bf16 = cap[0] >= 8 and torch.cuda.is_bf16_supported()
    print(f"  GPU {i}: {p.name} | {p.total_memory/1024**3:.1f} GiB | sm_{cap[0]}{cap[1]} | bf16={bf16}")
PY

echo "=== INSTALLING V5 DEPENDENCIES ==="
python3 -m pip install -q -U transformers accelerate huggingface_hub safetensors scikit-learn scipy pillow pandas

echo "=== RUNNING V5 UNIT TESTS ==="
python3 src/v5/test_v5_pipeline.py
echo "=== V5 BOOTSTRAP COMPLETE ==="
