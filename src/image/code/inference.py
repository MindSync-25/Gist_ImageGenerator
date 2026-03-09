"""
inference.py — SageMaker custom inference handler for FLUX.1-schnell

This file runs INSIDE the SageMaker container. It follows the
SageMaker inference contract:

    model_fn   → load model once at container startup
    input_fn   → deserialise incoming request
    predict_fn → run inference
    output_fn  → serialise response

Request format (application/json):
    {
        "prompt": "satirical comic of indian politician...",
        "width": 1024,                  # optional, default 1024
        "height": 1024,                 # optional, default 1024
        "num_inference_steps": 4,       # optional, default 4 (schnell sweet spot)
        "guidance_scale": 0.0,          # optional, default 0.0 (schnell is guidance-free)
        "seed": 42                      # optional, for reproducibility
    }

Response format (application/json):
    {
        "image_base64": "<base64-encoded PNG string>",
        "width": 1024,
        "height": 1024,
        "prompt": "...",
        "seed": 42
    }
"""

import base64
import io
import json
import logging
import os
import random
import time

import torch

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ─────────────────────────────────────────────────────────────────────────────
#  Model loading  (called once when the container starts)
# ─────────────────────────────────────────────────────────────────────────────

def model_fn(model_dir: str):
    """
    Load FLUX.1-schnell pipeline onto GPU.

    If the HuggingFace inference toolkit pre-downloaded the model into model_dir
    (because HF_MODEL_ID was set), we load directly from that directory to avoid
    a second 24 GB download.  Otherwise we fall back to downloading from the Hub.
    """
    from diffusers import FluxPipeline
    from pathlib import Path

    model_dir_path = Path(model_dir)
    # model_index.json is the root config file for FluxPipeline / diffusers models
    if (model_dir_path / "model_index.json").exists():
        load_path = model_dir
        logger.info("Loading FLUX from pre-downloaded model_dir: %s", model_dir)
    else:
        load_path = os.environ.get("HF_MODEL_ID", "black-forest-labs/FLUX.1-schnell")
        logger.info("Loading FLUX from HuggingFace Hub: %s", load_path)

    t0 = time.perf_counter()

    # ── Memory strategy: 4-bit NF4 quantization ──────────────────────────────
    # FLUX.1-schnell in bfloat16: T5(9.5GB) + Transformer(11GB) + rest(1GB) = 22GB total.
    # A10G has 24GB → only 2GB headroom for activations → OOM.
    #
    # 8-bit T5 alone is NOT enough: transformer is still 11GB → total 16GB → OOM on .to("cuda").
    # Solution: quantize BOTH large components to 4-bit NF4 via bitsandbytes:
    #
    #   T5-XXL encoder:  9.5 GB → ~2.4 GB  (NF4)
    #   Transformer:    11.0 GB → ~2.75 GB  (NF4)
    #   CLIP + VAE:     ~1.0 GB  (bfloat16)
    #   ─────────────────────────────────────
    #   Total GPU:       ~6.2 GB  →  18 GB free for activations ✓
    #
    # Inference: ~15s/image (vs 90s CPU offload; vs OOM with full bfloat16)
    # INVOKE_WORKERS=3 → max queue latency = 3×15 = 45s < SageMaker 60s timeout ✓
    # ─────────────────────────────────────────────────────────────────────────
    from diffusers import FluxTransformer2DModel
    from transformers import T5EncoderModel, BitsAndBytesConfig

    nf4_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,    # nested quantisation — saves another ~0.4 GB
    )

    logger.info("Loading Transformer in 4-bit NF4 (11 GB → ~2.75 GB) ...")
    transformer = FluxTransformer2DModel.from_pretrained(
        load_path,
        subfolder="transformer",
        quantization_config=nf4_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",   # critical: bitsandbytes places quantized layers on CUDA during load
    )

    logger.info("Loading T5-XXL in 4-bit NF4 (9.5 GB → ~2.4 GB) ...")
    text_encoder_2 = T5EncoderModel.from_pretrained(
        load_path,
        subfolder="text_encoder_2",
        quantization_config=nf4_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",   # critical: places on CUDA during load, not via .to("cuda") after
    )

    logger.info("Assembling pipeline (CLIP + VAE in bfloat16) ...")
    pipe = FluxPipeline.from_pretrained(
        load_path,
        transformer=transformer,
        text_encoder_2=text_encoder_2,
        torch_dtype=torch.bfloat16,
    )
    # Move only CLIP and VAE — transformer + T5 already on CUDA via bitsandbytes
    pipe.text_encoder = pipe.text_encoder.to("cuda")
    pipe.vae = pipe.vae.to("cuda")

    logger.info("Model loaded in %.1fs | GPU used: ~6.2 GB / 24 GB", time.perf_counter() - t0)
    return pipe


# ─────────────────────────────────────────────────────────────────────────────
#  Input deserialisation
# ─────────────────────────────────────────────────────────────────────────────

def input_fn(input_data, content_type: str) -> dict:
    if content_type == "application/json":
        return json.loads(input_data)
    raise ValueError(f"Unsupported content type: {content_type!r}. Use application/json.")


# ─────────────────────────────────────────────────────────────────────────────
#  Inference
# ─────────────────────────────────────────────────────────────────────────────

def predict_fn(data: dict, pipe) -> dict:
    prompt    = data.get("prompt", "")
    width     = int(data.get("width",  1024))
    height    = int(data.get("height", 1024))
    steps     = int(data.get("num_inference_steps", 4))
    guidance  = float(data.get("guidance_scale", 0.0))   # 0.0 = guidance-free (schnell)
    seed      = data.get("seed") or random.randint(0, 2**32 - 1)

    if not prompt:
        raise ValueError("'prompt' field is required and cannot be empty.")

    logger.info(
        "Generating image | prompt='%s...' | %dx%d | steps=%d | seed=%d",
        prompt[:80], width, height, steps, seed,
    )

    generator = torch.Generator("cuda").manual_seed(int(seed))

    t0 = time.perf_counter()
    output = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
        max_sequence_length=256,   # schnell: 256 saves VRAM vs default 512, no quality loss for comic prompts
    )
    elapsed = time.perf_counter() - t0
    logger.info("Image generated in %.1fs", elapsed)

    # Encode image as base64 PNG
    image = output.images[0]
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    image_b64 = base64.b64encode(buffer.read()).decode("utf-8")

    return {
        "image_base64": image_b64,
        "width":  width,
        "height": height,
        "prompt": prompt,
        "seed":   seed,
        "inference_time_seconds": round(elapsed, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Output serialisation
# ─────────────────────────────────────────────────────────────────────────────

def output_fn(prediction: dict, accept: str):
    return json.dumps(prediction), "application/json"
