# Tutorial 13: ControlNet Usage Guide

**Level**: Intermediate
**Time**: 35 minutes
**Prerequisites**: Tutorial 01 (Basic Text-to-Image), Tutorial 11 (Pipeline Components)

## What is ControlNet?

**ControlNet** adds **spatial control** to diffusion models using conditioning images (edges, depth, pose, etc.).

**Paper**: "Adding Conditional Control to Text-to-Image Diffusion Models" (Zhang et al., 2023)
**arXiv**: https://arxiv.org/abs/2302.05543

### Key Concept

**Problem**: Text-to-image models can't control exact composition/structure

**Solution**: Guide generation with spatial maps:
- **Canny edges**: Control outlines
- **Depth maps**: Control 3D structure
- **Pose**: Control human poses
- **Scribbles**: Rough sketches
- **Seg maps**: Semantic segmentation

### How It Works

```
Text Prompt: "a photo of a cat"
+ Canny Edge Map: [edges of desired composition]
= Image matching both text and spatial structure
```

**File**: `src/diffusers/models/controlnet.py`

## Installation

```bash
pip install diffusers transformers accelerate controlnet_aux
```

**controlnet_aux**: Preprocessing tools for creating condition images

## Basic Usage

### Step 1: Load ControlNet Model

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
import torch

# Load ControlNet model
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny",
    torch_dtype=torch.float16
)

# Load pipeline
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16
).to("cuda")
```

**File**: `src/diffusers/pipelines/controlnet/pipeline_controlnet.py`

### Step 2: Prepare Conditioning Image

```python
from PIL import Image
import cv2
import numpy as np

# Load image
image = Image.open("input.jpg")

# Convert to grayscale
image_np = np.array(image)
gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

# Detect edges with Canny
edges = cv2.Canny(gray, 100, 200)

# Convert back to PIL
canny_image = Image.fromarray(edges)
canny_image.save("canny_edges.png")
```

Or use controlnet_aux:

```python
from controlnet_aux import CannyDetector

canny_detector = CannyDetector()
canny_image = canny_detector(image)
```

### Step 3: Generate with ControlNet

```python
# Generate
output = pipe(
    prompt="a photo of a cat, highly detailed",
    image=canny_image,  # Conditioning image
    num_inference_steps=50,
    guidance_scale=7.5
)

image = output.images[0]
image.save("output.png")
```

## Available ControlNet Models

### 1. Canny Edge Detection

**Best for**: Controlling outlines and structure

```python
controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny")

from controlnet_aux import CannyDetector
detector = CannyDetector()
canny_image = detector(input_image)
```

**Use case**: Preserve composition from reference image

### 2. Depth Map

**Best for**: 3D structure and spatial relationships

```python
controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-depth")

from controlnet_aux import MidasDetector
depth_estimator = MidasDetector.from_pretrained("lllyasviel/Annotators")
depth_image = depth_estimator(input_image)
```

**Use case**: Match 3D layout of scene

### 3. OpenPose (Human Pose)

**Best for**: Controlling human body poses

```python
controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-openpose")

from controlnet_aux import OpenposeDetector
pose_detector = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
pose_image = pose_detector(input_image)
```

**Use case**: Generate people in specific poses

### 4. Scribble

**Best for**: Rough sketches and quick ideation

```python
controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-scribble")

from controlnet_aux import HEDdetector
hed = HEDdetector.from_pretrained("lllyasviel/Annotators")
scribble_image = hed(input_image, scribble=True)
```

**Use case**: Turn simple drawings into detailed images

### 5. Normal Map

**Best for**: Surface orientation and lighting

```python
controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-normal")

from controlnet_aux import NormalBaeDetector
normal_detector = NormalBaeDetector.from_pretrained("lllyasviel/Annotators")
normal_image = normal_detector(input_image)
```

### 6. Segmentation

**Best for**: Semantic layout control

```python
controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-seg")

from controlnet_aux import SamDetector
sam = SamDetector.from_pretrained("ybelkada/segment-anything", subfolder="checkpoints")
seg_image = sam(input_image)
```

### 7. Lineart

**Best for**: Clean line drawings

```python
controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-mlsd")

from controlnet_aux import MLSDdetector
mlsd = MLSDdetector.from_pretrained("lllyasviel/Annotators")
lineart_image = mlsd(input_image)
```

## Complete Example: Canny ControlNet

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from controlnet_aux import CannyDetector
from PIL import Image
import torch

# 1. Load models
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny",
    torch_dtype=torch.float16
)

pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16
).to("cuda")

# 2. Load and process image
input_image = Image.open("room.jpg")
canny_detector = CannyDetector()
canny_image = canny_detector(input_image)

# 3. Generate with different prompts using same structure
prompts = [
    "a modern living room, minimalist style",
    "a cozy living room, warm lighting",
    "a futuristic living room, sci-fi style"
]

for i, prompt in enumerate(prompts):
    output = pipe(
        prompt=prompt,
        image=canny_image,
        num_inference_steps=50,
        guidance_scale=7.5
    )
    output.images[0].save(f"output_{i}.png")
```

## Controlling ControlNet Strength

### Conditioning Scale

```python
# Weak control (more creative freedom)
image = pipe(
    prompt="a cat",
    image=canny_image,
    controlnet_conditioning_scale=0.5  # 0.0 to 1.0
).images[0]

# Strong control (strict adherence)
image = pipe(
    prompt="a cat",
    image=canny_image,
    controlnet_conditioning_scale=1.0
).images[0]

# Very strong control
image = pipe(
    prompt="a cat",
    image=canny_image,
    controlnet_conditioning_scale=1.5  # Can go > 1.0
).images[0]
```

**Range**:
- **0.0**: No ControlNet influence
- **0.3-0.5**: Subtle guidance
- **0.8-1.0**: Balanced (default 1.0)
- **1.2-1.5**: Strict adherence
- **> 1.5**: Very strict, may reduce quality

## Multi-ControlNet

Combine multiple ControlNets for fine-grained control:

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, MultiControlNetModel

# Load multiple ControlNets
controlnet_canny = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny")
controlnet_depth = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-depth")

# Create Multi-ControlNet
controlnet = MultiControlNetModel([controlnet_canny, controlnet_depth])

# Load pipeline
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "sd-v1-5",
    controlnet=controlnet
).to("cuda")

# Prepare both conditioning images
canny_image = canny_detector(input_image)
depth_image = depth_estimator(input_image)

# Generate with both controls
output = pipe(
    prompt="a room",
    image=[canny_image, depth_image],  # List of conditioning images
    controlnet_conditioning_scale=[0.8, 0.6],  # Individual scales
).images[0]
```

## ControlNet with Image-to-Image

Combine ControlNet with img2img for more control:

```python
from diffusers import StableDiffusionControlNetImg2ImgPipeline

pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
    "sd-v1-5",
    controlnet=controlnet
).to("cuda")

output = pipe(
    prompt="a photo of a cat",
    image=init_image,  # Starting image
    control_image=canny_image,  # ControlNet conditioning
    strength=0.7,  # How much to change init_image
).images[0]
```

## ControlNet with Inpainting

```python
from diffusers import StableDiffusionControlNetInpaintPipeline

pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
    "sd-v1-5",
    controlnet=controlnet
).to("cuda")

output = pipe(
    prompt="a modern chair",
    image=image,
    mask_image=mask,
    control_image=canny_image,
).images[0]
```

## SDXL ControlNet

```python
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel

# Load SDXL ControlNet
controlnet = ControlNetModel.from_pretrained(
    "diffusers/controlnet-canny-sdxl-1.0",
    torch_dtype=torch.float16
)

pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    controlnet=controlnet,
    torch_dtype=torch.float16
).to("cuda")

# Generate at higher resolution
output = pipe(
    prompt="a detailed cityscape",
    image=canny_image,
    num_inference_steps=50
).images[0]
```

## Tips and Best Practices

### ✅ DO:

1. **Preprocess conditioning images carefully**:
   ```python
   # Adjust detector parameters
   canny_image = canny_detector(image, low_threshold=100, high_threshold=200)
   ```

2. **Test different conditioning scales**:
   ```python
   for scale in [0.5, 0.8, 1.0, 1.2]:
       image = pipe(..., controlnet_conditioning_scale=scale)
   ```

3. **Match conditioning image resolution**:
   ```python
   # Resize both to same resolution
   input_image = input_image.resize((512, 512))
   canny_image = canny_detector(input_image)
   ```

4. **Combine with negative prompts**:
   ```python
   pipe(prompt="...", negative_prompt="blurry, low quality", image=canny_image)
   ```

### ❌ DON'T:

1. Don't use mismatched resolutions
2. Don't expect perfect accuracy at scale > 1.5
3. Don't use wrong ControlNet type (e.g., depth for pose)
4. Don't skip preprocessing quality

## Troubleshooting

### Issue: ControlNet Not Affecting Output

```python
# Solution 1: Increase conditioning scale
controlnet_conditioning_scale=1.5

# Solution 2: Check conditioning image
canny_image.show()  # Verify it has visible structure

# Solution 3: Reduce CFG guidance (allows more ControlNet influence)
guidance_scale=5.0
```

### Issue: Output Too Similar to Conditioning

```python
# Solution: Reduce conditioning scale
controlnet_conditioning_scale=0.5

# Or increase creativity with guidance
guidance_scale=10.0
```

### Issue: Poor Quality

```python
# Solution 1: Improve conditioning image quality
canny_image = canny_detector(image, low_threshold=50, high_threshold=150)

# Solution 2: More inference steps
num_inference_steps=75

# Solution 3: Better prompt
prompt="highly detailed, 8k, photorealistic"
```

## Example: Pose-Controlled Portrait

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from controlnet_aux import OpenposeDetector
from PIL import Image
import torch

# Load models
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-openpose",
    torch_dtype=torch.float16
)

pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "sd-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16
).to("cuda")

# Extract pose
pose_detector = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
input_image = Image.open("person.jpg")
pose_image = pose_detector(input_image)
pose_image.save("pose.png")

# Generate different characters in same pose
characters = [
    "a professional photo of a businessman",
    "a photo of a superhero",
    "a photo of an astronaut"
]

for i, character in enumerate(characters):
    output = pipe(
        prompt=character,
        image=pose_image,
        num_inference_steps=50
    )
    output.images[0].save(f"character_{i}.png")
```

## Next Steps

- **Tutorial 14**: IP-Adapter Guide - Image-based prompting
- **Tutorial 15**: Advanced Prompting Techniques - Better text control
- **Tutorial 12**: Building Custom Pipelines - Create ControlNet variants
- **Reference**: `src/diffusers/models/controlnet.py`

## Key Concepts Learned

✅ ControlNet adds spatial control to diffusion models
✅ 7+ types: Canny, Depth, Pose, Scribble, Normal, Seg, Lineart
✅ Conditioning scale controls influence (0.0-1.5+)
✅ Can combine multiple ControlNets
✅ Works with img2img, inpainting, SDXL
✅ Preprocessing quality affects results
✅ Balance between control and creativity

## References

- **Paper**: https://arxiv.org/abs/2302.05543
- **Implementation**: `src/diffusers/models/controlnet.py`
- **Pipeline**: `src/diffusers/pipelines/controlnet/pipeline_controlnet.py`
- **Models**: https://huggingface.co/lllyasviel
- **controlnet_aux**: https://github.com/patrickvonplaten/controlnet_aux
