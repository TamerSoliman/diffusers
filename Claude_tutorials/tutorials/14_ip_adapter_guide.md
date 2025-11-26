# Tutorial 14: IP-Adapter Guide

**Level**: Intermediate
**Time**: 25 minutes
**Prerequisites**: Tutorial 01 (Basic Text-to-Image), Tutorial 13 (ControlNet)

## What is IP-Adapter?

**IP-Adapter** (Image Prompt Adapter) enables **image-based prompting** - use images instead of/alongside text prompts to guide generation.

**Paper**: "IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models"
**GitHub**: https://github.com/tencent-ailab/IP-Adapter

### Key Concept

```
Text Prompt: "a person in a garden"
+ Image Prompt: [photo of specific person]
= Generated image matching text description with person's appearance from image
```

## Installation

```bash
pip install diffusers transformers accelerate
```

## Basic Usage

```python
from diffusers import StableDiffusionPipeline
from diffusers.models import IPAdapterModel
import torch

# Load base pipeline
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load IP-Adapter
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")

# Load image prompt
from PIL import Image
image_prompt = Image.open("reference.jpg")

# Generate
output = pipe(
    prompt="a photo in a garden",
    ip_adapter_image=image_prompt,
    num_inference_steps=50
)
image = output.images[0]
```

**File**: `src/diffusers/loaders/ip_adapter.py`

## IP-Adapter Strength

```python
# Set IP-Adapter scale
pipe.set_ip_adapter_scale(0.6)  # 0.0 to 1.0

# Generate
image = pipe(
    prompt="a portrait",
    ip_adapter_image=reference_image
).images[0]

# Different scales
scales = [0.3, 0.6, 0.9]
for scale in scales:
    pipe.set_ip_adapter_scale(scale)
    image = pipe("a photo", ip_adapter_image=ref).images[0]
    image.save(f"output_scale_{scale}.png")
```

**Range**:
- **0.0**: No image influence
- **0.3-0.5**: Subtle style transfer
- **0.6-0.8**: Balanced (recommended)
- **0.9-1.0**: Strong similarity

## Use Cases

### 1. Style Transfer

```python
style_image = Image.open("art_style.jpg")
pipe.set_ip_adapter_scale(0.8)

image = pipe(
    prompt="a cat",
    ip_adapter_image=style_image
).images[0]
# Cat in the artistic style of reference image
```

### 2. Subject Consistency

```python
character_image = Image.open("character.jpg")
pipe.set_ip_adapter_scale(0.7)

scenes = ["in a forest", "on a beach", "in a city"]
for scene in scenes:
    image = pipe(
        prompt=f"a photo {scene}",
        ip_adapter_image=character_image
    ).images[0]
```

### 3. Composition Reference

```python
composition_ref = Image.open("layout.jpg")
pipe.set_ip_adapter_scale(0.5)

image = pipe(
    prompt="a modern building",
    ip_adapter_image=composition_ref
).images[0]
```

## IP-Adapter with SDXL

```python
from diffusers import StableDiffusionXLPipeline

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16
).to("cuda")

pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter_sdxl.bin")

pipe.set_ip_adapter_scale(0.6)
image = pipe(prompt="...", ip_adapter_image=ref_image).images[0]
```

## Multiple IP-Adapters

```python
# Load multiple IP-Adapters
pipe.load_ip_adapter(
    "h94/IP-Adapter",
    subfolder="models",
    weight_name=["ip-adapter_sd15.bin", "ip-adapter-plus_sd15.bin"]
)

# Set individual scales
pipe.set_ip_adapter_scale([0.6, 0.4])

# Use multiple image prompts
output = pipe(
    prompt="a photo",
    ip_adapter_image=[image1, image2]
).images[0]
```

## IP-Adapter Plus

Enhanced version with better quality:

```python
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter-plus_sd15.bin")

# Better face/subject fidelity
pipe.set_ip_adapter_scale(0.7)
image = pipe(prompt="a portrait", ip_adapter_image=face_ref).images[0]
```

## IP-Adapter + ControlNet

Combine spatial and image control:

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny")
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "sd-v1-5",
    controlnet=controlnet
).to("cuda")

pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")

pipe.set_ip_adapter_scale(0.6)

output = pipe(
    prompt="a photo",
    image=canny_image,  # ControlNet
    ip_adapter_image=style_ref  # IP-Adapter
).images[0]
```

## Best Practices

### ✅ DO:
- Use clear, high-quality reference images
- Start with scale 0.6 and adjust
- Combine with descriptive text prompts
- Test different IP-Adapter variants

### ❌ DON'T:
- Use very low quality references
- Expect perfect replication (it's guidance, not copying)
- Forget to set ip_adapter_scale

## Next Steps

- **Tutorial 13**: ControlNet - Combine with IP-Adapter
- **Tutorial 15**: Advanced Prompting - Enhance text prompts
- **Reference**: `src/diffusers/loaders/ip_adapter.py`

## Key Concepts

✅ IP-Adapter uses images as prompts
✅ Scale controls image influence (0.0-1.0)
✅ Works for style, subject, composition
✅ Compatible with SDXL, ControlNet
✅ Multiple IP-Adapters can be combined
✅ IP-Adapter Plus for better quality

## References

- **GitHub**: https://github.com/tencent-ailab/IP-Adapter
- **Models**: https://huggingface.co/h94/IP-Adapter
- **Implementation**: `src/diffusers/loaders/ip_adapter.py`
