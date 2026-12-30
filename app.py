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
from upscaler import ImageUpscaler

BORE_URL = "https://github.com/ekzhang/bore/releases/download/v0.5.1/bore-v0.5.1-x86_64-unknown-linux-musl.tar.gz"


def build_ui(cfg: PipelineConfig) -> gr.Blocks:
    state = {
        "generator": None,
        "model_name": None,
        "upscaler": None,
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
            progress(0.88, desc=f"Upscaling to 2K ({cfg.upscale.model_name})...")
            if state["upscaler"] is None:
                state["upscaler"] = ImageUpscaler(
                    model_name=cfg.upscale.model_name,
                    mode=cfg.upscale.mode,
                    target_long_edge=cfg.upscale.target_long_edge,
                    device=cfg.devices.upscaler,
                    cache_dir=cfg.cache_dir,
                )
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
            "upscale_model": cfg.upscale.model_name if do_upscale else None,
            "elapsed_sec": elapsed,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        progress(1.0, desc="Done!")

        status = (
            f"Done in {elapsed}s | {image.size[0]}x{image.size[1]} | "
            f"model={model_name} | seed={seed}\nSaved: {img_path}"
        )
        return image, status

    default_model = cfg.model if cfg.model in MODEL_DEFAULTS else "sdxl"
    default_meta = MODEL_DEFAULTS[default_model]
    gpu_info = (
        f"{torch.cuda.device_count()} GPU(s): "
        + ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
        if torch.cuda.is_available()
        else "CPU mode"
    )

    with gr.Blocks(title="2K AI Image Generator") as demo:
        gr.Markdown(f"# 2K AI Image Generation & Upscaling\nRunning on **{gpu_info}**")

        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the image you want to generate...",
                    lines=4,
                )
                negative_prompt = gr.Textbox(
                    label="Negative Prompt (used for SDXL)",
                    value="blurry, low quality, distorted, watermark, text",
                    lines=2,
                )
                with gr.Row():
                    model_dd = gr.Dropdown(
                        choices=list(MODEL_DEFAULTS.keys()),
                        value=default_model,
                        label="Model",
                    )
                    aspect_dd = gr.Dropdown(
                        choices=list(ASPECT_RATIOS.keys()),
                        value=cfg.aspect if cfg.aspect in ASPECT_RATIOS else "16:9",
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
                    upscale_cb = gr.Checkbox(value=cfg.upscale.enabled, label="2K Upscale (RealESRGAN)")

                generate_btn = gr.Button("Generate 2K Image", variant="primary")

            with gr.Column(scale=1):
                output_img = gr.Image(label="Generated Image", type="pil")
                status_box = gr.Textbox(label="Status / Output Path", interactive=False, lines=2)

        model_dd.change(fn=on_model_change, inputs=[model_dd], outputs=[steps_sl, guidance_sl])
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
            ],
            outputs=[output_img, status_box],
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
