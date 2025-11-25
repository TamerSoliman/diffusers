# Tutorial 18: Video Generation (SVD)

**Level**: Intermediate
**Time**: 25 minutes
**Prerequisites**: Tutorial 01, Tutorial 11

## What is SVD?

**Stable Video Diffusion** generates short videos from images or text.

**Paper**: "Stable Video Diffusion" (Stability AI, 2023)

## Basic Usage: Image-to-Video

```python
from diffusers import StableVideoDiffusionPipeline
from PIL import Image
import torch

pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid-xt",
    torch_dtype=torch.float16
).to("cuda")

# Load conditioning image
image = Image.open("frame.jpg").resize((1024, 576))

# Generate video
frames = pipe(
    image=image,
    num_frames=25,  # 25 frames (~1 second at 25 fps)
    num_inference_steps=25
).frames[0]

# Save as video
from diffusers.utils import export_to_video
export_to_video(frames, "output.mp4", fps=7)
```

**File**: `src/diffusers/pipelines/stable_video_diffusion/pipeline_stable_video_diffusion.py`

## Parameters

### num_frames

```python
# Short clip
frames = pipe(image, num_frames=14).frames[0]

# Longer clip
frames = pipe(image, num_frames=25).frames[0]
```

### decode_chunk_size

Memory optimization:

```python
frames = pipe(
    image=image,
    num_frames=25,
    decode_chunk_size=8  # Decode 8 frames at a time
).frames[0]
```

## Motion Control

```python
# More motion
frames = pipe(
    image=image,
    motion_bucket_id=127  # 0-255, higher = more motion
).frames[0]

# Less motion (more stable)
frames = pipe(
    image=image,
    motion_bucket_id=50
).frames[0]
```

## Memory Optimization

```python
pipe.enable_model_cpu_offload()
pipe.enable_vae_slicing()
pipe.enable_vae_tiling()

frames = pipe(
    image=image,
    num_frames=14,  # Fewer frames
    decode_chunk_size=4  # Smaller chunks
).frames[0]
```

## Saving Videos

```python
from diffusers.utils import export_to_video, export_to_gif

# MP4
export_to_video(frames, "output.mp4", fps=7)

# GIF
export_to_gif(frames, "output.gif")
```

## Best Practices

### ✅ DO:
- Use clear, well-composed input images
- Start with 14 frames for testing
- Enable memory optimizations
- Adjust motion_bucket_id for desired movement

### ❌ DON'T:
- Use very complex input images (may be unstable)
- Generate 100+ frame videos (memory intensive)

## Key Concepts

✅ SVD: Image-to-video generation
✅ 14-25 frames typical
✅ motion_bucket_id controls movement amount
✅ decode_chunk_size for memory optimization
✅ Requires ~10 GB+ VRAM

## References

- **Models**: https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt
- **Pipeline**: `src/diffusers/pipelines/stable_video_diffusion/`
