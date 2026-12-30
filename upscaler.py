import gc
import os
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from spandrel import ImageModelDescriptor, ModelLoader


UPSCALE_WEIGHTS = {
    "RealESRGAN_x2plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    "4x-UltraSharp": "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth",
}


class ImageUpscaler:
    """2K image upscaler powered by spandrel (no basicsr dependency)."""

    def __init__(
        self,
        model_name: str = "RealESRGAN_x2plus",
        mode: str = "esrgan",
        target_long_edge: int = 2048,
        device: str = "cuda:1",
        cache_dir: str = "/kaggle/working/cache",
    ):
        self.model_name = model_name
        self.mode = mode
        self.target_long_edge = target_long_edge
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if not torch.cuda.is_available():
            self.device = "cpu"
        elif torch.cuda.device_count() > 1:
            self.device = device
        else:
            self.device = "cuda:0"

        self.model: Optional[ImageModelDescriptor] = None

    def _ensure_weights(self) -> Path:
        if self.model_name not in UPSCALE_WEIGHTS:
            raise ValueError(f"Unknown upscaler '{self.model_name}'. Options: {list(UPSCALE_WEIGHTS)}")
        dest = self.cache_dir / f"{self.model_name}.pth"
        if not dest.exists() or dest.stat().st_size == 0:
            url = UPSCALE_WEIGHTS[self.model_name]
            print(f"Downloading upscaler weights: {self.model_name}...", flush=True)
            subprocess.run(["curl", "-fSL", "--retry", "3", "-o", str(dest), url], check=True)
        return dest

    def load(self) -> None:
        if self.model is not None:
            return
        weights_path = self._ensure_weights()
        loaded = ModelLoader().load_from_file(weights_path)
        if not isinstance(loaded, ImageModelDescriptor):
            raise TypeError(f"Expected ImageModelDescriptor, got {type(loaded)}")
        self.model = loaded.eval().to(self.device)
        if self.device.startswith("cuda"):
            self.model = self.model.half()

    def upscale(self, image: Image.Image) -> Image.Image:
        if self.mode == "tiled-ai":
            raise NotImplementedError("tiled-ai mode is reserved for future implementation.")
        if self.mode != "esrgan":
            raise ValueError(f"Unsupported upscale mode: {self.mode}")

        self.load()
        arr = np.array(image.convert("RGB")).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        if self.device.startswith("cuda"):
            tensor = tensor.half()

        with torch.no_grad():
            out = self.model(tensor).squeeze(0).float().clamp(0, 1).cpu()

        out_np = (out.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        upscaled = Image.fromarray(out_np)

        # Normalize long edge to exact 2K target (2048px)
        w, h = upscaled.size
        long_edge = max(w, h)
        if long_edge != self.target_long_edge:
            scale = self.target_long_edge / long_edge
            upscaled = upscaled.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)

        return upscaled

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
