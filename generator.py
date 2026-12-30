import gc
import os
import shutil
from typing import Callable, Optional

import torch
from diffusers import (
    AutoencoderKL,
    BitsAndBytesConfig,
    DPMSolverMultistepScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
    StableDiffusionXLPipeline,
)
from PIL import Image

from config import ASPECT_RATIOS, MODEL_DEFAULTS


class ImageGenerator:
    """Modular base-image generator supporting pre-quantized FLUX (no token) and modern SDXL models."""

    def __init__(self, model_name: str, device: str = "cuda:0", cache_dir: Optional[str] = None):
        if model_name not in MODEL_DEFAULTS:
            raise ValueError(f"Unsupported model '{model_name}'. Choose from: {list(MODEL_DEFAULTS)}")

        self.model_name = model_name
        self.meta = MODEL_DEFAULTS[model_name]
        self.arch = self.meta.get("arch", "sdxl")
        self.device = device if torch.cuda.is_available() else "cpu"
        self.cache_dir = cache_dir
        self.hf_token = os.environ.get("HF_TOKEN")
        self.pipe = None

        if self.meta["requires_token"] and not self.hf_token:
            raise EnvironmentError(
                f"Model '{model_name}' requires HF_TOKEN. Set it via Kaggle Secrets or pick an ungated model."
            )

        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

    def _log_free_disk(self) -> None:
        target = self.cache_dir or "."
        try:
            free_gb = shutil.disk_usage(target).free / (1024 ** 3)
            print(f"Cache dir: {target} ({free_gb:.1f} GB free)", flush=True)
        except Exception:
            pass

    def load(self) -> None:
        if self.pipe is not None:
            return

        repo_id = self.meta["repo_id"]
        self._log_free_disk()

        if self.arch == "flux":
            multi_gpu = torch.cuda.is_available() and torch.cuda.device_count() > 1
            if self.meta.get("prequantized"):
                # Pre-quantized BnB 4-bit repo already stores quantization_config; match its bfloat16 compute dtype
                flux_dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
                print(f"Loading pre-quantized FLUX 4-bit from {repo_id}...", flush=True)
                loaded_sharded = False
                if multi_gpu:
                    try:
                        max_mem = {i: "13GiB" for i in range(torch.cuda.device_count())}
                        self.pipe = FluxPipeline.from_pretrained(
                            repo_id,
                            torch_dtype=flux_dtype,
                            device_map="balanced",
                            max_memory=max_mem,
                            token=self.hf_token,
                            cache_dir=self.cache_dir,
                        )
                        loaded_sharded = True
                        print(
                            f"Sharded FLUX across {torch.cuda.device_count()} GPUs (zero CPU offload).",
                            flush=True,
                        )
                    except Exception as exc:
                        print(
                            f"Warning: dual-GPU sharding failed ({exc}); falling back to single-GPU CPU offload.",
                            flush=True,
                        )
                if not loaded_sharded:
                    self.pipe = FluxPipeline.from_pretrained(
                        repo_id,
                        torch_dtype=flux_dtype,
                        token=self.hf_token,
                        cache_dir=self.cache_dir,
                    )
                    if self.device.startswith("cuda"):
                        gpu_idx = int(self.device.split(":")[1]) if ":" in self.device else 0
                        self.pipe.enable_model_cpu_offload(gpu_id=gpu_idx)
            else:
                dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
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
                if self.device.startswith("cuda"):
                    gpu_idx = int(self.device.split(":")[1]) if ":" in self.device else 0
                    self.pipe.enable_model_cpu_offload(gpu_id=gpu_idx)

            if hasattr(self.pipe, "vae"):
                if hasattr(self.pipe.vae, "enable_tiling"):
                    self.pipe.vae.enable_tiling()
                if hasattr(self.pipe.vae, "enable_slicing"):
                    self.pipe.vae.enable_slicing()
        else:
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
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

            print(f"Loading SDXL model from {repo_id}...", flush=True)
            self.pipe = StableDiffusionXLPipeline.from_pretrained(repo_id, **sdxl_kwargs)

            if self.meta.get("scheduler") == "dpmpp":
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    self.pipe.scheduler.config,
                    use_karras_sigmas=True,
                )

            self.pipe.to(self.device)
            if hasattr(self.pipe, "enable_vae_slicing"):
                self.pipe.enable_vae_slicing()

    def _encode_sdxl_long_prompt(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        max_chunks: int = 8,
    ):
        """Encode 300+ word prompts (up to ~600 tokens) by chunking across SDXL's two CLIP encoders."""
        tok1, tok2 = self.pipe.tokenizer, self.pipe.tokenizer_2
        enc1, enc2 = self.pipe.text_encoder, self.pipe.text_encoder_2
        device = self.device

        def tokenize_chunks(tokenizer, text: str):
            raw = tokenizer(
                text or "",
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
            chunk_len = tokenizer.model_max_length - 2
            if not raw:
                return [[]]
            chunks = [raw[i : i + chunk_len] for i in range(0, len(raw), chunk_len)]
            return chunks[:max_chunks]

        pos_c1 = tokenize_chunks(tok1, prompt)
        pos_c2 = tokenize_chunks(tok2, prompt)
        neg_c1 = tokenize_chunks(tok1, negative_prompt or "")
        neg_c2 = tokenize_chunks(tok2, negative_prompt or "")
        num_chunks = max(len(pos_c1), len(pos_c2), len(neg_c1), len(neg_c2))

        def encode_pair(tok, enc, chunks, pad_id: int, need_pooled: bool = False):
            bos = tok.bos_token_id if tok.bos_token_id is not None else 49406
            eos = tok.eos_token_id if tok.eos_token_id is not None else 49407
            max_len = tok.model_max_length

            hidden_list = []
            pooled_list = []
            for idx in range(num_chunks):
                body = chunks[idx] if idx < len(chunks) else []
                ids = [bos] + body + [eos]
                ids += [pad_id] * (max_len - len(ids))
                tensor = torch.tensor([ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    out = enc(tensor, output_hidden_states=True)
                hidden_list.append(out.hidden_states[-2])
                if need_pooled:
                    pooled_list.append(out[0])

            cat_hidden = torch.cat(hidden_list, dim=1)
            if not need_pooled:
                return cat_hidden, None
            active = max(1, len(chunks))
            pooled = torch.stack(pooled_list[:active], dim=0).mean(dim=0)
            return cat_hidden, pooled

        pad1 = tok1.pad_token_id if tok1.pad_token_id is not None else tok1.eos_token_id
        pad2 = tok2.pad_token_id if tok2.pad_token_id is not None else 0

        pos_h1, _ = encode_pair(tok1, enc1, pos_c1, pad1, need_pooled=False)
        pos_h2, pos_pooled = encode_pair(tok2, enc2, pos_c2, pad2, need_pooled=True)
        neg_h1, _ = encode_pair(tok1, enc1, neg_c1, pad1, need_pooled=False)
        neg_h2, neg_pooled = encode_pair(tok2, enc2, neg_c2, pad2, need_pooled=True)

        return (
            torch.cat([pos_h1, pos_h2], dim=-1),
            torch.cat([neg_h1, neg_h2], dim=-1),
            pos_pooled,
            neg_pooled,
            num_chunks,
        )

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

        gen_device = self.device if self.arch == "sdxl" else "cpu"
        generator = torch.Generator(device=gen_device).manual_seed(seed) if seed is not None else None

        kwargs = {
            "width": width,
            "height": height,
            "num_inference_steps": num_steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
        }

        if self.arch == "flux":
            kwargs["prompt"] = prompt
            kwargs["max_sequence_length"] = 512
        else:
            def _tok_len(tok, text: str) -> int:
                return len(tok(text or "", add_special_tokens=False, truncation=False)["input_ids"])

            tok_len = max(_tok_len(self.pipe.tokenizer, prompt), _tok_len(self.pipe.tokenizer_2, prompt))
            neg_len = max(
                _tok_len(self.pipe.tokenizer, negative_prompt or ""),
                _tok_len(self.pipe.tokenizer_2, negative_prompt or ""),
            )
            if tok_len > 75 or neg_len > 75:
                p_emb, n_emb, p_pool, n_pool, n_chunks = self._encode_sdxl_long_prompt(
                    prompt, negative_prompt
                )
                print(
                    f"Long prompt encoded: {tok_len} tokens across {n_chunks} chunks (no 77-token truncation).",
                    flush=True,
                )
                kwargs["prompt_embeds"] = p_emb
                kwargs["negative_prompt_embeds"] = n_emb
                kwargs["pooled_prompt_embeds"] = p_pool
                kwargs["negative_pooled_prompt_embeds"] = n_pool
            else:
                kwargs["prompt"] = prompt
                if negative_prompt:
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
            # Remove accelerate device_map hooks so GPU memory is released cleanly on model switch
            try:
                from accelerate.hooks import remove_hook_from_module

                for attr in ("transformer", "text_encoder", "text_encoder_2", "vae", "unet"):
                    mod = getattr(self.pipe, attr, None)
                    if mod is not None:
                        remove_hook_from_module(mod, recurse=True)
            except Exception:
                pass
            del self.pipe
            self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
