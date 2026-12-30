from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple
import yaml


ASPECT_RATIOS: Dict[str, Tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
}

MODEL_DEFAULTS: Dict[str, Dict] = {
    "flux-dev": {
        "repo_id": "black-forest-labs/FLUX.1-dev",
        "steps": 28,
        "guidance": 3.5,
        "requires_token": True,
    },
    "flux-schnell": {
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "steps": 4,
        "guidance": 0.0,
        "requires_token": False,
    },
    "sdxl": {
        "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "steps": 30,
        "guidance": 7.0,
        "requires_token": False,
    },
}


@dataclass
class UpscaleConfig:
    enabled: bool = True
    mode: str = "esrgan"
    model_name: str = "RealESRGAN_x2plus"
    target_long_edge: int = 2048


@dataclass
class DeviceConfig:
    generator: str = "cuda:0"
    upscaler: str = "cuda:1"


@dataclass
class PipelineConfig:
    model: str = "flux-schnell"
    aspect: str = "1:1"
    steps: Optional[int] = None
    guidance: Optional[float] = None
    upscale: UpscaleConfig = field(default_factory=UpscaleConfig)
    devices: DeviceConfig = field(default_factory=DeviceConfig)
    output_dir: str = "/kaggle/working/outputs"
    cache_dir: str = "/kaggle/working/cache"

    @classmethod
    def from_yaml(cls, path: str | Path = "config.yaml") -> "PipelineConfig":
        p = Path(path)
        if not p.exists():
            return cls()
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        upscale_data = data.get("upscale", {})
        devices_data = data.get("devices", {})
        return cls(
            model=data.get("model", "flux-dev"),
            aspect=data.get("aspect", "1:1"),
            steps=data.get("steps"),
            guidance=data.get("guidance"),
            upscale=UpscaleConfig(**upscale_data),
            devices=DeviceConfig(**devices_data),
            output_dir=data.get("output_dir", "/kaggle/working/outputs"),
            cache_dir=data.get("cache_dir", "/kaggle/working/cache"),
        )
