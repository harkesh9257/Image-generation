# 2K AI Image Generation & Upscaling Pipeline

Modular GitHub-driven 2K image generation pipeline for **Kaggle Free Tier (2× Tesla T4, 16GB VRAM)**.

- **Generators:** `flux-dev` (default, 4-bit NF4), `flux-schnell`, `sdxl`
- **2K Upscaler:** `spandrel` + `RealESRGAN_x2plus` (no `basicsr` dependency)
- **Dual-T4 Support:** Generator on `cuda:0`, upscaler on `cuda:1` (auto-falls back to sequential on 1 GPU)

## One-Command Kaggle Runner

Add your `HF_TOKEN` in Kaggle **Add-ons → Secrets** (required for `flux-dev`), then paste this single cell into your Kaggle notebook:

```python
import os, subprocess
from kaggle_secrets import UserSecretsClient

try:
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    print("HF_TOKEN secret not found; flux-schnell and sdxl still work without it.")

REPO_DIR = "/kaggle/working/Image-generation"
if os.path.exists(REPO_DIR):
    subprocess.run(["git", "-C", REPO_DIR, "pull"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/harkesh9257/Image-generation.git", REPO_DIR], check=True)

subprocess.run(["bash", f"{REPO_DIR}/setup_kaggle.sh"], check=True)
subprocess.run([
    "python", f"{REPO_DIR}/main.py",
    "--prompt", "cinematic portrait of a cyberpunk astronaut in neon rain, 8k, detailed",
    "--model", "flux-schnell",
    "--aspect", "16:9",
], check=True)
```

Outputs and JSON metadata sidecars are saved to `/kaggle/working/outputs/`.
