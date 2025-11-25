# Tutorial 17: Flux Pipeline Guide

**Level**: Intermediate
**Time**: 20 minutes
**Prerequisites**: Tutorial 01, Tutorial 16 (SDXL)

## What is Flux?

**Flux** is Black Forest Labs' new generation of diffusion models with:
- **Flow matching** instead of diffusion
- **Transformer architecture** (DiT) instead of UNet
- **Better quality** than SDXL
- **Improved prompt following**

## Basic Usage

```python
from diffusers import FluxPipeline
import torch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",  # Fast variant
    torch_dtype=torch.bfloat16
).to("cuda")

image = pipe(
    prompt="a cat",
    num_inference_steps=4  # Schnell uses 4 steps
).images[0]
```

**File**: `src/diffusers/pipelines/flux/pipeline_flux.py`

## Flux Variants

### FLUX.1-schnell (Fast)

```python
pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell")
# 4 steps, very fast
```

### FLUX.1-dev (Quality)

```python
pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev")
# 20-50 steps, best quality
```

## Flow Matching vs Diffusion

**Diffusion**: Gradual denoising from noise to image
**Flow Matching**: Direct path from noise to image (straighter, faster)

## Memory Optimization

Flux is large (~12B parameters):

```python
pipe.enable_model_cpu_offload()
pipe.enable_vae_slicing()
pipe.enable_vae_tiling()

# Or use sequential offloading
pipe.enable_sequential_cpu_offload()
```

## LoRA with Flux

```python
pipe.load_lora_weights("path/to/flux_lora")
image = pipe("a photo").images[0]
```

## Best Practices

### ✅ DO:
- Use schnell for fast iteration
- Use dev for final quality
- Enable memory optimizations
- Use bfloat16 if supported

### ❌ DON'T:
- Use SD/SDXL LoRAs (incompatible)
- Expect same parameters as SD/SDXL

## Key Concepts

✅ Flux uses flow matching (not diffusion)
✅ Transformer architecture (DiT)
✅ Schnell: 4 steps, Dev: 20-50 steps
✅ Better quality than SDXL
✅ Requires ~12 GB+ VRAM

## References

- **Models**: https://huggingface.co/black-forest-labs
- **Pipeline**: `src/diffusers/pipelines/flux/`
