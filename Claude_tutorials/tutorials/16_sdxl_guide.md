# Tutorial 16: Stable Diffusion XL Guide

**Level**: Intermediate
**Time**: 30 minutes
**Prerequisites**: Tutorial 01 (Basic Text-to-Image)

## What is SDXL?

**Stable Diffusion XL** is the next-generation model with:
- **Higher resolution**: 1024×1024 native
- **Better quality**: Improved photorealism and details
- **Larger model**: 3.5B parameters (vs 0.9B for SD 1.5)
- **Dual text encoders**: CLIP + OpenCLIP

**Paper**: https://arxiv.org/abs/2307.01952

## Basic Usage

```python
from diffusers import StableDiffusionXLPipeline
import torch

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    variant="fp16"
).to("cuda")

image = pipe(
    prompt="a photo of an astronaut riding a horse on mars",
    num_inference_steps=50
).images[0]
```

**File**: `src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py`

## SDXL + Refiner

Two-stage pipeline for best quality:

```python
from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline

# Base model
base = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16
).to("cuda")

# Refiner model
refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-refiner-1.0",
    torch_dtype=torch.float16
).to("cuda")

# Generate with base
prompt = "a majestic lion"
base_image = base(
    prompt=prompt,
    num_inference_steps=50,
    output_type="latent"  # Don't decode yet
).images[0]

# Refine
refined_image = refiner(
    prompt=prompt,
    image=base_image,
    num_inference_steps=50
).images[0]
```

## Memory Optimization

SDXL requires ~7 GB VRAM. Optimizations:

```python
# Enable optimizations
pipe.enable_model_cpu_offload()  # ~3 GB savings
pipe.enable_vae_slicing()
pipe.enable_vae_tiling()  # For >1024 resolution

# Generate
image = pipe(prompt, num_inference_steps=50).images[0]
```

## Resolution

Native resolution: 1024×1024

```python
# Square
image = pipe(prompt, height=1024, width=1024).images[0]

# Portrait
image = pipe(prompt, height=1280, width=768).images[0]

# Landscape
image = pipe(prompt, height=768, width=1280).images[0]
```

## LoRA with SDXL

```python
# Load SDXL LoRA
pipe.load_lora_weights("path/to/sdxl_lora")

# Generate
image = pipe("a photo").images[0]
```

## SDXL Turbo

Fast generation (1-4 steps):

```python
from diffusers import AutoPipelineForText2Image

pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sdxl-turbo",
    torch_dtype=torch.float16
).to("cuda")

# 1-step generation
image = pipe(
    prompt="a sunset",
    num_inference_steps=1,
    guidance_scale=0.0  # Turbo doesn't use CFG
).images[0]
```

## SDXL vs SD 1.5

| Feature | SD 1.5 | SDXL |
|---------|--------|------|
| **Param** | 0.9B | 3.5B |
| **Resolution** | 512×512 | 1024×1024 |
| **VRAM** | ~2 GB | ~7 GB |
| **Quality** | Good | Excellent |
| **Speed** | Fast | Slower |

## Best Practices

### ✅ DO:
- Use 1024×1024 or higher resolutions
- Enable memory optimizations
- Use refiner for best quality
- Try SDXL Turbo for speed

### ❌ DON'T:
- Use 512×512 (not optimized for it)
- Forget memory optimizations on <16 GB VRAM
- Mix SD 1.5 and SDXL LoRAs

## Next Steps

- **Tutorial 04**: Memory Optimization
- **Tutorial 05**: LoRA with SDXL
- **Tutorial 17**: Flux (newer architecture)

## Key Concepts

✅ SDXL: 1024×1024 native, better quality
✅ Dual text encoders (CLIP + OpenCLIP)
✅ Refiner for enhanced details
✅ SDXL Turbo for fast generation
✅ Requires 7 GB+ VRAM (with optimizations: 3-4 GB)
✅ Not compatible with SD 1.5 LoRAs

## References

- **Paper**: https://arxiv.org/abs/2307.01952
- **Models**: https://huggingface.co/stabilityai
- **Pipeline**: `src/diffusers/pipelines/stable_diffusion_xl/`
