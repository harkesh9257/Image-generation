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
    "flux-dev-4bit": {
        "repo_id": "diffusers/FLUX.1-dev-bnb-4bit",
        "arch": "flux",
        "prequantized": True,
        "steps": 20,
        "guidance": 3.5,
        "max_sequence_length": 512,
        "requires_token": False,
        "scheduler": "default",
        "label": "FLUX.1-dev 4-bit (Best Quality, 20 steps, No Token)",
    },
    "flux-schnell-4bit": {
        "repo_id": "magespace/FLUX.1-schnell-bnb-nf4",
        "arch": "flux",
        "prequantized": True,
        "steps": 4,
        "guidance": 0.0,
        "max_sequence_length": 512,
        "requires_token": False,
        "scheduler": "default",
        "label": "FLUX.1-schnell 4-bit (Fast 4 steps, 512-tok, No Token)",
    },
    "juggernaut-xl": {
        "repo_id": "RunDiffusion/Juggernaut-XL-v9",
        "arch": "sdxl",
        "prequantized": False,
        "steps": 28,
        "guidance": 5.5,
        "requires_token": False,
        "scheduler": "default",
        "label": "Juggernaut XL v9 (Best Cinematic SDXL, No Token)",
    },
    "dreamshaper-xl": {
        "repo_id": "Lykon/dreamshaper-xl-v2-turbo",
        "arch": "sdxl",
        "prequantized": False,
        "steps": 8,
        "guidance": 2.0,
        "requires_token": False,
        "scheduler": "dpmpp",
        "label": "DreamShaper XL v2 Turbo (Fast 3D/Pixar, No Token)",
    },
    "realvis-xl": {
        "repo_id": "SG161222/RealVisXL_V5.0",
        "arch": "sdxl",
        "prequantized": False,
        "steps": 28,
        "guidance": 5.0,
        "requires_token": False,
        "scheduler": "default",
        "label": "RealVisXL v5.0 (Photorealistic SDXL, No Token)",
    },
    "sdxl": {
        "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "arch": "sdxl",
        "prequantized": False,
        "steps": 30,
        "guidance": 7.0,
        "requires_token": False,
        "scheduler": "default",
        "label": "SDXL Base 1.0 (Classic, No Token)",
    },
    "flux-dev": {
        "repo_id": "black-forest-labs/FLUX.1-dev",
        "arch": "flux",
        "prequantized": False,
        "steps": 28,
        "guidance": 3.5,
        "max_sequence_length": 512,
        "requires_token": True,
        "scheduler": "default",
        "label": "FLUX.1-dev Official (Needs HF_TOKEN)",
    },
    "flux-schnell": {
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "arch": "flux",
        "prequantized": False,
        "steps": 4,
        "guidance": 0.0,
        "max_sequence_length": 512,
        "requires_token": True,
        "scheduler": "default",
        "label": "FLUX.1-schnell Official (Fast, Needs HF_TOKEN)",
    },
}


@dataclass
class UpscaleConfig:
    enabled: bool = True
    mode: str = "esrgan"
    model_name: str = "4x-UltraSharp"
    target_long_edge: int = 2048


@dataclass
class DeviceConfig:
    generator: str = "cuda:0"
    upscaler: str = "cuda:1"


@dataclass
class PipelineConfig:
    model: str = "flux-dev-4bit"
    aspect: str = "1:1"
    steps: Optional[int] = None
    guidance: Optional[float] = None
    upscale: UpscaleConfig = field(default_factory=UpscaleConfig)
    devices: DeviceConfig = field(default_factory=DeviceConfig)
    output_dir: str = "/kaggle/working/outputs"
    cache_dir: str = "/tmp/hf_cache"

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
            model=data.get("model", "flux-dev-4bit"),
            aspect=data.get("aspect", "1:1"),
            steps=data.get("steps"),
            guidance=data.get("guidance"),
            upscale=UpscaleConfig(**upscale_data),
            devices=DeviceConfig(**devices_data),
            output_dir=data.get("output_dir", "/kaggle/working/outputs"),
            cache_dir=data.get("cache_dir", "/tmp/hf_cache"),
        )
