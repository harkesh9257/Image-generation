import gc
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from spandrel import ImageModelDescriptor, ModelLoader


UPSCALE_WEIGHTS = {
    "4x-UltraSharp": "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth",
    "RealESRGAN_x2plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
}


class ImageUpscaler:
    """2K image upscaler powered by spandrel with low-VRAM tiled inference."""

    def __init__(
        self,
        model_name: str = "4x-UltraSharp",
        mode: str = "esrgan",
        target_long_edge: int = 2048,
        device: str = "cuda:1",
        cache_dir: str = "/tmp/hf_cache",
        tile_size: int = 512,
        tile_pad: int = 32,
    ):
        self.model_name = model_name
        self.mode = mode
        self.target_long_edge = target_long_edge
        self.tile_size = tile_size
        self.tile_pad = tile_pad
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

    def _run_tiled(self, arr: np.ndarray) -> np.ndarray:
        """Tile-based ESRGAN inference so 4x models never OOM on 16GB T4 GPUs."""
        scale = self.model.scale
        h, w, c = arr.shape
        out = np.zeros((h * scale, w * scale, c), dtype=np.float32)

        tile = self.tile_size
        pad = self.tile_pad

        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y_end = min(y + tile, h)
                x_end = min(x + tile, w)
                y_in0 = max(y - pad, 0)
                x_in0 = max(x - pad, 0)
                y_in1 = min(y_end + pad, h)
                x_in1 = min(x_end + pad, w)

                patch = arr[y_in0:y_in1, x_in0:x_in1, :]
                tensor = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(self.device)
                if self.device.startswith("cuda"):
                    tensor = tensor.half()

                with torch.no_grad():
                    sr = self.model(tensor).squeeze(0).float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()

                crop_y0 = (y - y_in0) * scale
                crop_x0 = (x - x_in0) * scale
                crop_y1 = crop_y0 + (y_end - y) * scale
                crop_x1 = crop_x0 + (x_end - x) * scale

                out[y * scale : y_end * scale, x * scale : x_end * scale, :] = sr[
                    crop_y0:crop_y1, crop_x0:crop_x1, :
                ]
        return out

    def upscale(self, image: Image.Image) -> Image.Image:
        if self.mode == "tiled-ai":
            raise NotImplementedError("tiled-ai mode is reserved for future implementation.")
        if self.mode != "esrgan":
            raise ValueError(f"Unsupported upscale mode: {self.mode}")

        self.load()
        arr = np.array(image.convert("RGB")).astype(np.float32) / 255.0
        h, w, _ = arr.shape

        if self.model.scale > 2 or max(h, w) > 1024:
            out_np = self._run_tiled(arr)
        else:
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
            if self.device.startswith("cuda"):
                tensor = tensor.half()
            with torch.no_grad():
                out = self.model(tensor).squeeze(0).float().clamp(0, 1).cpu()
            out_np = out.permute(1, 2, 0).numpy()

        upscaled = Image.fromarray((out_np * 255.0).round().astype(np.uint8))

        # Normalize long edge to exact 2K target (2048px)
        uw, uh = upscaled.size
        long_edge = max(uw, uh)
        if long_edge != self.target_long_edge:
            ratio = self.target_long_edge / long_edge
            upscaled = upscaled.resize((round(uw * ratio), round(uh * ratio)), Image.Resampling.LANCZOS)

        return upscaled

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
