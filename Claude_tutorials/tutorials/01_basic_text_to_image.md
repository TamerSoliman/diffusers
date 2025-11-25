# Tutorial 01: Basic Text-to-Image Generation with Diffusers

**Level**: Beginner
**Time**: 15 minutes
**Prerequisites**: Python, PyTorch basics

## Overview

Learn how to generate images from text prompts using Stable Diffusion through the Diffusers library. This tutorial covers the fundamental workflow: loading a pipeline, generating images, and understanding basic parameters.

## Installation

```bash
pip install diffusers transformers accelerate safetensors
```

## Basic Usage

### Step 1: Import Required Libraries

```python
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
```

### Step 2: Load the Pipeline

```python
# Load Stable Diffusion 1.5
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16  # Use FP16 for memory efficiency
)

# Move to GPU
pipe = pipe.to("cuda")
```

**What's happening:**
- `from_pretrained()` downloads and loads all components (UNet, VAE, text encoder, scheduler)
- `torch_dtype=torch.float16` uses half precision (saves 50% memory)
- `.to("cuda")` moves the entire pipeline to GPU

**File loaded**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py:200-298`

### Step 3: Generate an Image

```python
# Your text prompt
prompt = "a photograph of an astronaut riding a horse on mars"

# Generate image
image = pipe(prompt).images[0]

# Save the result
image.save("astronaut_on_mars.png")
```

**What's happening:**
- Pipeline encodes the text prompt using CLIP text encoder
- Generates random noise in latent space
- Iteratively denoises for 50 steps (default)
- Decodes latent to pixel space using VAE
- Returns PIL Image

### Step 4: Display the Image

```python
# Display in Jupyter
display(image)

# Or show using PIL
image.show()
```

## Understanding Key Parameters

### Number of Inference Steps

```python
# Faster generation (lower quality)
image = pipe(prompt, num_inference_steps=25).images[0]

# Higher quality (slower)
image = pipe(prompt, num_inference_steps=100).images[0]
```

**Trade-off**: More steps = better quality but slower generation
- **25 steps**: ~2 seconds, good for iteration
- **50 steps**: ~4 seconds, balanced (default)
- **100 steps**: ~8 seconds, high quality

### Guidance Scale

```python
# Weak guidance (more creative, less accurate to prompt)
image = pipe(prompt, guidance_scale=3.0).images[0]

# Strong guidance (follows prompt closely, less diversity)
image = pipe(prompt, guidance_scale=15.0).images[0]
```

**What it does**: Controls how strongly the image follows the text prompt
- **1.0**: No guidance (unconditional generation)
- **7.5**: Balanced (default)
- **15-20**: Very literal interpretation of prompt

**Algorithm**: Classifier-Free Guidance (CFG)
**File**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py:1052-1054`

### Image Dimensions

```python
# Square 512x512 (default, fastest)
image = pipe(prompt).images[0]

# Portrait 512x768
image = pipe(prompt, height=768, width=512).images[0]

# Landscape 768x512
image = pipe(prompt, height=512, width=768).images[0]
```

**Constraints**: Must be multiples of 8 (due to VAE architecture)

### Negative Prompts

```python
prompt = "a beautiful landscape"
negative_prompt = "people, humans, cars, buildings"

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=50,
    guidance_scale=7.5
).images[0]
```

**What it does**: Guides generation away from unwanted concepts

### Random Seed for Reproducibility

```python
import torch

# Set seed for reproducible results
generator = torch.Generator(device="cuda").manual_seed(42)

image = pipe(
    prompt="a sunset over mountains",
    generator=generator
).images[0]

# Same seed = same image (with same prompt and parameters)
```

## Complete Example

```python
import torch
from diffusers import StableDiffusionPipeline

# 1. Load pipeline
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# 2. Define parameters
prompt = "a majestic lion in a forest, highly detailed, 4k"
negative_prompt = "blurry, low quality, cartoon"
generator = torch.Generator(device="cuda").manual_seed(123)

# 3. Generate
image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=50,
    guidance_scale=7.5,
    height=512,
    width=512,
    generator=generator
).images[0]

# 4. Save
image.save("lion_in_forest.png")
```

## Batch Generation

Generate multiple images at once:

```python
# Generate 4 images from same prompt
images = pipe(
    prompt="a cat wearing a hat",
    num_images_per_prompt=4
).images

# Save all images
for i, img in enumerate(images):
    img.save(f"cat_{i}.png")
```

## Memory Optimization

If you run out of GPU memory:

```python
# Enable memory efficient attention (requires PyTorch 2.0+)
pipe.enable_attention_slicing()

# Or use CPU offloading
pipe.enable_model_cpu_offload()
```

**See**: Tutorial 04 - Memory Optimization Guide for more techniques

## Understanding the Output

```python
output = pipe(prompt="a sunset")

# Access images
images = output.images  # List of PIL Images

# Check if any images were flagged by safety checker
nsfw_flags = output.nsfw_content_detected  # List of booleans
```

## Common Issues and Solutions

### Issue 1: CUDA Out of Memory

**Solution**:
```python
# Use smaller dimensions
image = pipe(prompt, height=512, width=512).images[0]

# Enable memory optimizations
pipe.enable_attention_slicing()
pipe.enable_vae_slicing()
```

### Issue 2: Images Don't Match Prompt

**Solution**:
```python
# Increase guidance scale
image = pipe(prompt, guidance_scale=12.0).images[0]

# Use more descriptive prompts
prompt = "a highly detailed photograph of a red apple on a wooden table, studio lighting, 4k"
```

### Issue 3: Slow Generation

**Solution**:
```python
# Reduce inference steps
image = pipe(prompt, num_inference_steps=25).images[0]

# Use FP16
pipe = StableDiffusionPipeline.from_pretrained(
    "model_id",
    torch_dtype=torch.float16
).to("cuda")
```

## Next Steps

- **Tutorial 02**: Understanding Schedulers - Learn how different schedulers affect quality and speed
- **Tutorial 03**: Swapping Schedulers - Change the denoising algorithm
- **Tutorial 04**: Memory Optimization - Advanced techniques for larger images
- **Tutorial 13**: ControlNet Usage - Add spatial control to your generations

## Key Concepts Learned

✅ Loading a Stable Diffusion pipeline
✅ Generating images from text prompts
✅ Key parameters: `num_inference_steps`, `guidance_scale`, `height`, `width`
✅ Negative prompts for better control
✅ Reproducible generation with seeds
✅ Batch generation
✅ Basic troubleshooting

## References

- **Pipeline Documentation**: `reference_materials/01_TOP_50_CRITICAL_APIs.md` (Entry #6)
- **Component Overview**: `reference_materials/02_COMPONENT_REFERENCE_TABLE.md`
- **Theoretical Foundation**: `reference_materials/04_THEORETICAL_FOUNDATIONS.md` (Paper #5: Latent Diffusion)
