import gc
import os
from typing import Callable, Optional

import torch
from diffusers import (
    AutoencoderKL,
    BitsAndBytesConfig,
    FluxPipeline,
    FluxTransformer2DModel,
    StableDiffusionXLPipeline,
)
from PIL import Image

from config import ASPECT_RATIOS, MODEL_DEFAULTS


class ImageGenerator:
    """Modular base-image generator supporting Flux (4-bit NF4) and SDXL on T4 GPUs."""

    def __init__(self, model_name: str, device: str = "cuda:0", cache_dir: Optional[str] = None):
        if model_name not in MODEL_DEFAULTS:
            raise ValueError(f"Unsupported model '{model_name}'. Choose from: {list(MODEL_DEFAULTS)}")

        self.model_name = model_name
        self.meta = MODEL_DEFAULTS[model_name]
        self.device = device if torch.cuda.is_available() else "cpu"
        self.cache_dir = cache_dir
        self.hf_token = os.environ.get("HF_TOKEN")
        self.pipe = None

        if self.meta["requires_token"] and not self.hf_token:
            raise EnvironmentError(
                f"Model '{model_name}' requires HF_TOKEN. Set it via Kaggle Secrets or os.environ['HF_TOKEN']."
            )

    def load(self) -> None:
        if self.pipe is not None:
            return

        repo_id = self.meta["repo_id"]
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        if self.model_name in ("flux-dev", "flux-schnell"):
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
            transformer = FluxTransformer2DModel.from_pretrained(
                repo_id,
                subfolder="transformer",
                quantization_config=quant_config,
                torch_dtype=dtype,
                token=self.hf_token,
                cache_dir=self.cache_dir,
            )
            self.pipe = FluxPipeline.from_pretrained(
                repo_id,
                transformer=transformer,
                torch_dtype=dtype,
                token=self.hf_token,
                cache_dir=self.cache_dir,
            )
            # Keep peak VRAM under 16GB on Tesla T4
            if self.device.startswith("cuda"):
                gpu_idx = int(self.device.split(":")[1]) if ":" in self.device else 0
                self.pipe.enable_model_cpu_offload(gpu_id=gpu_idx)
        else:
            sdxl_kwargs = {
                "torch_dtype": dtype,
                "variant": "fp16" if dtype == torch.float16 else None,
                "use_safetensors": True,
                "token": self.hf_token,
                "cache_dir": self.cache_dir,
            }
            if dtype == torch.float16:
                try:
                    vae = AutoencoderKL.from_pretrained(
                        "madebyollin/sdxl-vae-fp16-fix",
                        torch_dtype=torch.float16,
                        cache_dir=self.cache_dir,
                    )
                    sdxl_kwargs["vae"] = vae
                    print("Loaded madebyollin/sdxl-vae-fp16-fix for accurate fp16 colors.", flush=True)
                except Exception as exc:
                    print(f"Warning: could not load sdxl-vae-fp16-fix ({exc}); using default VAE.", flush=True)

            self.pipe = StableDiffusionXLPipeline.from_pretrained(repo_id, **sdxl_kwargs)
            self.pipe.to(self.device)
            if hasattr(self.pipe, "enable_vae_slicing"):
                self.pipe.enable_vae_slicing()

    def generate(
        self,
        prompt: str,
        aspect: str = "1:1",
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
        seed: Optional[int] = None,
        negative_prompt: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        self.load()
        width, height = ASPECT_RATIOS.get(aspect, (1024, 1024))
        num_steps = steps if steps is not None else self.meta["steps"]
        guidance_scale = guidance if guidance is not None else self.meta["guidance"]

        gen_device = self.device if self.model_name == "sdxl" else "cpu"
        generator = torch.Generator(device=gen_device).manual_seed(seed) if seed is not None else None

        kwargs = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_inference_steps": num_steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
        }
        if self.model_name == "sdxl" and negative_prompt:
            kwargs["negative_prompt"] = negative_prompt

        if progress_callback is not None:
            def _on_step_end(pipe, step_index, timestep, callback_kwargs):
                progress_callback(step_index + 1, num_steps)
                return callback_kwargs

            kwargs["callback_on_step_end"] = _on_step_end

        result = self.pipe(**kwargs)
        return result.images[0]

    def unload(self) -> None:
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
