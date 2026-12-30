import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from config import ASPECT_RATIOS, MODEL_DEFAULTS, PipelineConfig
from generator import ImageGenerator
from upscaler import ImageUpscaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2K AI Image Generation & Upscaling Pipeline")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for image generation")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--model", type=str, choices=list(MODEL_DEFAULTS), help="Generator backend")
    parser.add_argument("--aspect", type=str, choices=list(ASPECT_RATIOS), help="Aspect ratio preset")
    parser.add_argument("--steps", type=int, default=None, help="Inference steps")
    parser.add_argument("--guidance", type=float, default=None, help="Guidance scale")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (random if omitted)")
    parser.add_argument("--batch", type=int, default=1, help="Number of images to generate")
    parser.add_argument("--upscale", dest="upscale", action="store_true", default=None, help="Enable 2K upscaling")
    parser.add_argument("--no-upscale", dest="upscale", action="store_false", help="Disable 2K upscaling")
    parser.add_argument("--upscale-mode", type=str, choices=["esrgan", "tiled-ai"], help="Upscaler mode")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig.from_yaml(args.config)

    model_name = args.model or cfg.model
    aspect = args.aspect or cfg.aspect
    steps = args.steps if args.steps is not None else cfg.steps
    guidance = args.guidance if args.guidance is not None else cfg.guidance
    do_upscale = args.upscale if args.upscale is not None else cfg.upscale.enabled
    upscale_mode = args.upscale_mode or cfg.upscale.mode
    out_dir = Path(args.output_dir or cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generator = ImageGenerator(model_name=model_name, device=cfg.devices.generator, cache_dir=cfg.cache_dir)
    upscaler = (
        ImageUpscaler(
            model_name=cfg.upscale.model_name,
            mode=upscale_mode,
            target_long_edge=cfg.upscale.target_long_edge,
            device=cfg.devices.upscaler,
            cache_dir=cfg.cache_dir,
        )
        if do_upscale
        else None
    )

    single_gpu = torch.cuda.device_count() <= 1
    base_seed = args.seed if args.seed is not None else random.randint(0, 2**31 - 1)

    for i in range(args.batch):
        seed = base_seed + i
        t0 = time.time()
        print(f"[{i + 1}/{args.batch}] Generating ({model_name}, {aspect}, seed={seed})...", flush=True)
        image = generator.generate(
            prompt=args.prompt,
            aspect=aspect,
            steps=steps,
            guidance=guidance,
            seed=seed,
        )

        if single_gpu and upscaler is not None:
            generator.unload()

        if upscaler is not None:
            print(f"[{i + 1}/{args.batch}] Upscaling to 2K ({cfg.upscale.model_name})...", flush=True)
            image = upscaler.upscale(image)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        stem = f"{stamp}_{model_name}_{seed}"
        img_path = out_dir / f"{stem}.png"
        meta_path = out_dir / f"{stem}.json"

        image.save(img_path, format="PNG")
        meta = {
            "prompt": args.prompt,
            "model": model_name,
            "aspect": aspect,
            "resolution": list(image.size),
            "seed": seed,
            "steps": steps or MODEL_DEFAULTS[model_name]["steps"],
            "guidance": guidance if guidance is not None else MODEL_DEFAULTS[model_name]["guidance"],
            "upscaled": do_upscale,
            "upscale_model": cfg.upscale.model_name if do_upscale else None,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Saved: {img_path} ({image.size[0]}x{image.size[1]}, {meta['elapsed_sec']}s)", flush=True)

    generator.unload()
    if upscaler is not None:
        upscaler.unload()


if __name__ == "__main__":
    main()
