# 2K AI Image Generation & Upscaling Pipeline

Modular GitHub-driven 2K image generation pipeline for **Kaggle Free Tier (2× Tesla T4, 16GB VRAM)**.

- **Generators (No `HF_TOKEN` needed):**
  - `flux-dev-4bit` *(default)* — `diffusers/FLUX.1-dev-bnb-4bit` (12.5 GB, dual-T4 sharded, 20 steps, native 512-token T5, best overall quality)
  - `flux-schnell-4bit` — `magespace/FLUX.1-schnell-bnb-nf4` (12.5 GB, dual-T4 sharded, **4 steps — fastest FLUX**)
  - `juggernaut-xl` — `RunDiffusion/Juggernaut-XL-v9` (best cinematic SDXL)
  - `dreamshaper-xl` — `Lykon/dreamshaper-xl-v2-turbo` (fast 8-step 3D/Pixar/stylized SDXL)
  - `realvis-xl` — `SG161222/RealVisXL_V5.0` (photorealistic SDXL)
  - `sdxl` — `stabilityai/stable-diffusion-xl-base-1.0`
  - Plus gated official `flux-dev` and `flux-schnell` when `HF_TOKEN` is set.
- **2K Upscaler:** `spandrel` with tiled **`4x-UltraSharp`** *(default, sharpest)* or `RealESRGAN_x2plus` (no `basicsr` dependency)
- **Disk safety:** Model weights cache in `/tmp/hf_cache` so Kaggle's 19.5 GiB `/kaggle/working` stays free for outputs.
- **Dual-T4 Support:** Generator on `cuda:0`, upscaler on `cuda:1` (auto-falls back to sequential on 1 GPU)

- **Prompt UI:** `app.py` (Gradio web interface with live step progress bar, `--tunnel gradio` or `--tunnel bore`)

## One-Command Kaggle Prompt UI

Paste this single cell into your Kaggle notebook to pull the latest code and open the browser prompt interface:

```python
import os, subprocess

REPO_DIR = "/kaggle/working/Image-generation"
if os.path.exists(REPO_DIR):
    subprocess.run(["git", "-C", REPO_DIR, "pull"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/harkesh9257/Image-generation.git", REPO_DIR], check=True)

subprocess.run(["bash", f"{REPO_DIR}/setup_kaggle.sh"], check=True)
subprocess.run(["python", "-u", f"{REPO_DIR}/app.py", "--tunnel", "gradio"], check=True)
```

*(Change `"gradio"` to `"bore"` if you want a `http://bore.pub:<PORT>` link instead of `*.gradio.live`.)*

## One-Command Kaggle CLI Runner

Add your `HF_TOKEN` in Kaggle **Add-ons → Secrets** only if using `flux-dev` or `flux-schnell`, then paste this single cell into your Kaggle notebook:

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
    "--model", "sdxl",
    "--aspect", "16:9",
], check=True)
```

Outputs and JSON metadata sidecars are saved to `/kaggle/working/outputs/`.
