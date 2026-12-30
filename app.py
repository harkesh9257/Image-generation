import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
import torch
from PIL import Image

from config import ASPECT_RATIOS, MODEL_DEFAULTS, PipelineConfig
from generator import ImageGenerator
from sprite_sheet import stitch_sprite_sheet
from upscaler import ImageUpscaler

BORE_URL = "https://github.com/ekzhang/bore/releases/download/v0.5.1/bore-v0.5.1-x86_64-unknown-linux-musl.tar.gz"

DEFAULT_SHEET_STYLE = (
    "chibi 2D sticker mascot, thick crisp dark charcoal outline, vibrant flat cel shading, "
    "isolated centered on solid pure white background"
)
DEFAULT_SHEET_ITEMS = "\n".join([
    "muscular crimson-red berserker mascot wearing bronze shoulder armor and spiked wristbands, roaring joyfully with arms raised",
    "crimson-red berserker mascot flexing one giant fist toward viewer, fierce grinning eyebrows",
    "crimson-red berserker mascot standing arms crossed, glaring suspiciously sideways",
    "crimson-red berserker mascot pointing excitedly upward with fiery orange sparks",
    "crimson armored T-Rex dinosaur mascot side profile, roaring open mouth, ivory teeth, glowing orange cracks, bronze saddle",
    "crimson armored T-Rex dinosaur mascot stomping dynamically forward, mouth wide open",
    "crimson armored T-Rex dinosaur mascot tiny front arms raised snarling playfully with dust puff",
    "crimson berserker mascot riding atop crimson armored T-Rex mascot mid-charge, fists up gripping leather reins",
    "ornate golden-bronze chunky cartoon padlock closed tight, glowing amber keyhole",
    "ornate golden-bronze cartoon padlock burst wide open with golden sparks and broken shackle flying up",
    "blank shiny golden VIP movie ticket sticker, clean empty amber center, no text",
    "heavy crossed dark-iron prison bars and snapping chain links bursting outward",
    "fractured cartoon patchwork planet globe with glowing emerald, orange and cyan tectonic cracks",
    "vintage cartoon director clapperboard and megaphone crossed with small golden star burst",
    "prehistoric volcanic canyon mini-island prop with tiny palms, magma crack and dino skull",
    "dynamic spiky crimson-orange-gold comic explosion starburst VFX sticker",
])


def build_ui(cfg: PipelineConfig) -> gr.Blocks:
    state = {
        "generator": None,
        "model_name": None,
        "upscaler": None,
        "upscaler_name": None,
    }
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    single_gpu = torch.cuda.device_count() <= 1

    def on_model_change(model_name: str) -> Tuple[int, float]:
        meta = MODEL_DEFAULTS[model_name]
        return meta["steps"], meta["guidance"]

    def run_generation(
        prompt: str,
        negative_prompt: str,
        model_name: str,
        aspect: str,
        steps: int,
        guidance: float,
        seed_input: float,
        do_upscale: bool,
        upscaler_name: str,
        progress=gr.Progress(),
    ) -> Tuple[Optional[Image.Image], str]:
        prompt = (prompt or "").strip()
        if not prompt:
            raise gr.Error("Please enter a prompt.")

        if MODEL_DEFAULTS[model_name]["requires_token"] and not os.environ.get("HF_TOKEN"):
            raise gr.Error(
                f"Model '{model_name}' requires HF_TOKEN. Add it in Kaggle Secrets or choose 'sdxl'."
            )

        seed = int(seed_input) if seed_input is not None and int(seed_input) >= 0 else random.randint(0, 2**31 - 1)
        t0 = time.time()

        if state["generator"] is None or state["model_name"] != model_name:
            if state["generator"] is not None:
                state["generator"].unload()
            progress(0.0, desc=f"Loading {model_name} (first run downloads weights)...")
            state["generator"] = ImageGenerator(
                model_name=model_name,
                device=cfg.devices.generator,
                cache_dir=cfg.cache_dir,
            )
            state["generator"].load()
            state["model_name"] = model_name

        def step_cb(step: int, total: int) -> None:
            frac = 0.05 + 0.80 * (step / max(total, 1))
            progress(frac, desc=f"Generating step {step}/{total}...")

        image = state["generator"].generate(
            prompt=prompt,
            negative_prompt=(negative_prompt or "").strip() or None,
            aspect=aspect,
            steps=int(steps),
            guidance=float(guidance),
            seed=seed,
            progress_callback=step_cb,
        )

        if single_gpu and do_upscale:
            state["generator"].unload()
            state["generator"] = None
            state["model_name"] = None

        if do_upscale:
            chosen_upscaler = upscaler_name or cfg.upscale.model_name
            progress(0.88, desc=f"Upscaling to 2K ({chosen_upscaler})...")
            if state["upscaler"] is None or state["upscaler_name"] != chosen_upscaler:
                if state["upscaler"] is not None:
                    state["upscaler"].unload()
                state["upscaler"] = ImageUpscaler(
                    model_name=chosen_upscaler,
                    mode=cfg.upscale.mode,
                    target_long_edge=cfg.upscale.target_long_edge,
                    device=cfg.devices.upscaler,
                    cache_dir=cfg.cache_dir,
                )
                state["upscaler_name"] = chosen_upscaler
            image = state["upscaler"].upscale(image)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        stem = f"{stamp}_{model_name}_{seed}"
        img_path = out_dir / f"{stem}.png"
        meta_path = out_dir / f"{stem}.json"

        image.save(img_path, format="PNG")
        elapsed = round(time.time() - t0, 2)
        meta = {
            "prompt": prompt,
            "negative_prompt": (negative_prompt or "").strip(),
            "model": model_name,
            "aspect": aspect,
            "resolution": list(image.size),
            "seed": seed,
            "steps": int(steps),
            "guidance": float(guidance),
            "upscaled": bool(do_upscale),
            "upscale_model": (upscaler_name or cfg.upscale.model_name) if do_upscale else None,
            "elapsed_sec": elapsed,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        progress(1.0, desc="Done!")

        status = (
            f"Done in {elapsed}s | {image.size[0]}x{image.size[1]} | "
            f"model={model_name} | seed={seed} | words={len(prompt.split())}\nSaved: {img_path}"
        )
        return image, status

    def run_sprite_sheet(
        style_prefix: str,
        items_text: str,
        negative_prompt: str,
        model_name: str,
        grid_choice: str,
        steps: int,
        guidance: float,
        seed_input: float,
        auto_trim: bool,
        sheet_size: int,
        progress=gr.Progress(),
    ) -> Tuple[Optional[Image.Image], str]:
        items = [line.strip() for line in (items_text or "").splitlines() if line.strip()]
        if not items:
            raise gr.Error("Enter at least one sticker description (one per line).")

        if MODEL_DEFAULTS[model_name]["requires_token"] and not os.environ.get("HF_TOKEN"):
            raise gr.Error(
                f"Model '{model_name}' requires HF_TOKEN. Add it in Kaggle Secrets or choose 'sdxl'."
            )

        cols, rows = [int(x) for x in grid_choice.split("x")]
        max_cells = cols * rows
        items = items[:max_cells]
        base_seed = int(seed_input) if seed_input is not None and int(seed_input) >= 0 else random.randint(0, 2**31 - 1)
        style_prefix = (style_prefix or "").strip()
        neg = (negative_prompt or "").strip() or None
        t0 = time.time()

        if state["generator"] is None or state["model_name"] != model_name:
            if state["generator"] is not None:
                state["generator"].unload()
            progress(0.0, desc=f"Loading {model_name}...")
            state["generator"] = ImageGenerator(
                model_name=model_name,
                device=cfg.devices.generator,
                cache_dir=cfg.cache_dir,
            )
            state["generator"].load()
            state["model_name"] = model_name

        cells = []
        total_items = len(items)
        for idx, desc in enumerate(items):
            cell_prompt = f"{style_prefix}, {desc}" if style_prefix else desc
            cell_seed = base_seed + idx

            def step_cb(step: int, total: int, _idx=idx) -> None:
                frac = (_idx + step / max(total, 1)) / total_items
                progress(min(0.95, frac), desc=f"Sticker {_idx + 1}/{total_items} — step {step}/{total}")

            cell_img = state["generator"].generate(
                prompt=cell_prompt,
                negative_prompt=neg,
                aspect="1:1",
                steps=int(steps),
                guidance=float(guidance),
                seed=cell_seed,
                progress_callback=step_cb,
            )
            cells.append(cell_img)

        progress(0.97, desc=f"Stitching {cols}x{rows} sprite sheet...")
        sheet = stitch_sprite_sheet(
            cells,
            cols=cols,
            rows=rows,
            sheet_size=int(sheet_size),
            padding_ratio=0.10,
            auto_trim=bool(auto_trim),
        )

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        stem = f"{stamp}_spritesheet_{cols}x{rows}_{base_seed}"
        img_path = out_dir / f"{stem}.png"
        meta_path = out_dir / f"{stem}.json"
        sheet.save(img_path, format="PNG")
        elapsed = round(time.time() - t0, 2)
        meta_path.write_text(
            json.dumps(
                {
                    "mode": "sprite_sheet",
                    "grid": grid_choice,
                    "style_prefix": style_prefix,
                    "items": items,
                    "negative_prompt": neg or "",
                    "model": model_name,
                    "base_seed": base_seed,
                    "steps": int(steps),
                    "guidance": float(guidance),
                    "sheet_size": int(sheet_size),
                    "elapsed_sec": elapsed,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        progress(1.0, desc="Done!")
        status = (
            f"Stitched {len(cells)} stickers into {cols}x{rows} ({sheet.size[0]}x{sheet.size[1]}) "
            f"in {elapsed}s | seed={base_seed}\nSaved: {img_path}"
        )
        return sheet, status

    default_model = cfg.model if cfg.model in MODEL_DEFAULTS else "flux-dev-4bit"
    default_meta = MODEL_DEFAULTS[default_model]
    model_choices = [(meta.get("label", key), key) for key, meta in MODEL_DEFAULTS.items()]
    gpu_info = (
        f"{torch.cuda.device_count()} GPU(s): "
        + ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
        if torch.cuda.is_available()
        else "CPU mode"
    )

    def clear_model_cache() -> str:
        if state["generator"] is not None:
            state["generator"].unload()
            state["generator"] = None
            state["model_name"] = None
        freed = 0.0
        for p_str in {cfg.cache_dir, "/kaggle/working/cache"}:
            p = Path(p_str)
            if p.exists():
                for child in p.iterdir():
                    if child.name.endswith(".pth"):
                        continue
                    size = sum(f.stat().st_size for f in child.rglob("*") if f.is_file()) if child.is_dir() else child.stat().st_size
                    freed += size / (1024 ** 3)
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
        return f"Cleared ~{freed:.2f} GB of cached model weights (kept upscaler .pth & outputs)."

    with gr.Blocks(title="2K AI Image Generator") as demo:
        gr.Markdown(
            f"# 2K AI Image Generation & Upscaling\nRunning on **{gpu_info}** | "
            "Default: **FLUX.1-dev 4-bit** (native 512-token T5, zero `HF_TOKEN` needed)"
        )

        with gr.Tabs():
            with gr.Tab("Single 2K Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        prompt = gr.Textbox(
                            label="Prompt (native 512-token T5 on FLUX; chunked 300–600+ words on SDXL)",
                            placeholder="Describe the image you want to generate...",
                            lines=6,
                        )
                        negative_prompt = gr.Textbox(
                            label="Negative Prompt (used for SDXL models only)",
                            value="blurry, low quality, distorted, watermark, text, monochrome, grayscale",
                            lines=2,
                        )
                        with gr.Row():
                            model_dd = gr.Dropdown(
                                choices=model_choices,
                                value=default_model,
                                label="Model",
                            )
                            aspect_dd = gr.Dropdown(
                                choices=list(ASPECT_RATIOS.keys()),
                                value=cfg.aspect if cfg.aspect in ASPECT_RATIOS else "9:16",
                                label="Aspect Ratio",
                            )
                        with gr.Row():
                            steps_sl = gr.Slider(
                                minimum=4,
                                maximum=50,
                                step=1,
                                value=default_meta["steps"],
                                label="Steps",
                            )
                            guidance_sl = gr.Slider(
                                minimum=0.0,
                                maximum=15.0,
                                step=0.5,
                                value=default_meta["guidance"],
                                label="Guidance Scale",
                            )
                        with gr.Row():
                            seed_num = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
                            upscale_cb = gr.Checkbox(value=cfg.upscale.enabled, label="Enable 2K Upscale")
                            upscaler_dd = gr.Dropdown(
                                choices=[
                                    ("4x-UltraSharp (Sharpest, tiled)", "4x-UltraSharp"),
                                    ("RealESRGAN x2plus (Fastest)", "RealESRGAN_x2plus"),
                                ],
                                value=cfg.upscale.model_name,
                                label="Upscaler",
                            )

                        with gr.Row():
                            generate_btn = gr.Button("Generate 2K Image", variant="primary")
                            clear_cache_btn = gr.Button("Clear Model Cache")

                    with gr.Column(scale=1):
                        output_img = gr.Image(label="Generated Image", type="pil")
                        status_box = gr.Textbox(label="Status / Output Path", interactive=False, lines=3)

                model_dd.change(fn=on_model_change, inputs=[model_dd], outputs=[steps_sl, guidance_sl])
                clear_cache_btn.click(fn=clear_model_cache, inputs=[], outputs=[status_box])
                generate_btn.click(
                    fn=run_generation,
                    inputs=[
                        prompt,
                        negative_prompt,
                        model_dd,
                        aspect_dd,
                        steps_sl,
                        guidance_sl,
                        seed_num,
                        upscale_cb,
                        upscaler_dd,
                    ],
                    outputs=[output_img, status_box],
                )

            with gr.Tab("Sprite Sheet (4x4 Stitch)"):
                gr.Markdown(
                    "Generates each sticker **individually** (vivid colors, short prompt) and stitches them into "
                    "a clean, zero-grid-line `#FFFFFF` sprite sheet."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        sheet_style = gr.Textbox(
                            label="Shared Style Prefix",
                            value=DEFAULT_SHEET_STYLE,
                            lines=2,
                        )
                        sheet_items = gr.Textbox(
                            label="Stickers (1 short prompt per line)",
                            value=DEFAULT_SHEET_ITEMS,
                            lines=10,
                        )
                        sheet_neg = gr.Textbox(
                            label="Negative Prompt (SDXL models only)",
                            value=(
                                "grid lines, border, frame, collage, multiple objects, text, letters, numbers, "
                                "watermark, grayscale, monochrome, dark background, photorealistic, 3d cgi"
                            ),
                            lines=2,
                        )
                        with gr.Row():
                            sheet_model = gr.Dropdown(
                                choices=model_choices,
                                value="dreamshaper-xl",
                                label="Model (DreamShaper XL recommended for fast stickers)",
                            )
                            sheet_grid = gr.Dropdown(
                                choices=["2x2", "3x3", "4x4"],
                                value="4x4",
                                label="Grid",
                            )
                            sheet_size = gr.Dropdown(
                                choices=[2048, 3072, 4096],
                                value=2048,
                                label="Sheet Size (px)",
                            )
                        with gr.Row():
                            sheet_steps = gr.Slider(4, 40, step=1, value=8, label="Steps per Sticker")
                            sheet_guidance = gr.Slider(0.0, 15.0, step=0.5, value=2.0, label="Guidance")
                        with gr.Row():
                            sheet_seed = gr.Number(value=-1, precision=0, label="Base Seed (-1 = random)")
                            sheet_trim = gr.Checkbox(value=True, label="Auto-trim & Center White Margin")

                        sheet_btn = gr.Button("Generate Sprite Sheet", variant="primary")

                    with gr.Column(scale=1):
                        sheet_output = gr.Image(label="Stitched Sprite Sheet", type="pil")
                        sheet_status = gr.Textbox(label="Status / Output Path", interactive=False, lines=2)

                sheet_model.change(fn=on_model_change, inputs=[sheet_model], outputs=[sheet_steps, sheet_guidance])
                sheet_btn.click(
                    fn=run_sprite_sheet,
                    inputs=[
                        sheet_style,
                        sheet_items,
                        sheet_neg,
                        sheet_model,
                        sheet_grid,
                        sheet_steps,
                        sheet_guidance,
                        sheet_seed,
                        sheet_trim,
                        sheet_size,
                    ],
                    outputs=[sheet_output, sheet_status],
                )

    return demo


def ensure_bore() -> str:
    existing = shutil.which("bore")
    if existing:
        return existing
    print("Installing bore tunnel binary...", flush=True)
    subprocess.run(
        f"curl -fsSL {BORE_URL} | tar -xz -C /usr/local/bin",
        shell=True,
        check=True,
    )
    return "/usr/local/bin/bore"


def parse_args() -> argparse.Namespace:
    default_cfg = str(Path(__file__).resolve().parent / "config.yaml")
    parser = argparse.ArgumentParser(description="Gradio UI for 2K AI Image Generation")
    parser.add_argument("--config", type=str, default=default_cfg, help="Path to config.yaml")
    parser.add_argument("--port", type=int, default=7860, help="Local server port")
    parser.add_argument(
        "--tunnel",
        type=str,
        choices=["gradio", "bore", "none"],
        default="gradio",
        help="Public tunnel method (use 'bore' if Gradio share link fails)",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    args = parse_args()
    cfg = PipelineConfig.from_yaml(args.config)
    print("Building Gradio prompt interface...", flush=True)
    demo = build_ui(cfg).queue()

    if args.tunnel == "gradio":
        print(f"Launching Gradio + public share link on port {args.port}...", flush=True)
        _, local_url, share_url = demo.launch(
            server_name="0.0.0.0",
            server_port=args.port,
            share=True,
            prevent_thread_lock=True,
        )
        print(f"\n>>> LOCAL URL:  {local_url}", flush=True)
        print(f">>> PUBLIC URL: {share_url} <<<\n", flush=True)
        try:
            while True:
                time.sleep(30)
                print(f"[alive] {share_url or local_url}", flush=True)
        except KeyboardInterrupt:
            print("Shutting down...", flush=True)
    elif args.tunnel == "bore":
        bore_bin = ensure_bore()
        demo.launch(
            server_name="0.0.0.0",
            server_port=args.port,
            share=False,
            prevent_thread_lock=True,
        )
        print(
            f"Starting bore tunnel on port {args.port}... Open http://bore.pub:<PORT> printed below:",
            flush=True,
        )
        subprocess.run([bore_bin, "local", str(args.port), "--to", "bore.pub"], check=False)
    else:
        demo.launch(server_name="0.0.0.0", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
