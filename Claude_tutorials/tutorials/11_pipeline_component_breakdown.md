# Tutorial 11: Pipeline Component Breakdown

**Level**: Intermediate
**Time**: 30 minutes
**Prerequisites**: Tutorial 01 (Basic Text-to-Image), Tutorial 10 (Diffusion Theory)

## Overview

This tutorial dissects the **StableDiffusionPipeline** into its core components, explaining what each piece does and how they interact.

**Goal**: Understand every component loaded by `from_pretrained()`.

## The Complete Pipeline

### Loading a Pipeline

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")
```

**What gets loaded**:
1. **Text Encoder** (CLIP)
2. **Tokenizer**
3. **UNet** (denoising model)
4. **VAE** (encoder/decoder)
5. **Scheduler** (sampling algorithm)
6. **Safety Checker** (NSFW filter)
7. **Feature Extractor** (for safety checker)

**File**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py:150-298`

## Component 1: Tokenizer

### Purpose

Converts text strings into token IDs that the text encoder understands.

### Usage

```python
from transformers import CLIPTokenizer

tokenizer = pipe.tokenizer
# Type: transformers.CLIPTokenizer

# Tokenize a prompt
prompt = "a photograph of an astronaut riding a horse"
tokens = tokenizer(
    prompt,
    padding="max_length",
    max_length=tokenizer.model_max_length,  # 77 tokens
    truncation=True,
    return_tensors="pt"
)

print(tokens.input_ids.shape)  # [1, 77]
print(tokens.input_ids[0][:10])  # First 10 token IDs
```

### Details

- **Max length**: 77 tokens
- **Special tokens**:
  - `49406`: Start token (BOS)
  - `49407`: End token (EOS)
  - `49408`: Padding token
- **Behavior**: Truncates if > 77 tokens, pads if < 77

**File**: Loaded from HuggingFace Transformers library

### Example: Inspecting Tokens

```python
prompt = "a beautiful sunset over mountains"
tokens = tokenizer(prompt, return_tensors="pt")

# Decode tokens back to text
for i in range(min(10, tokens.input_ids.shape[1])):
    token_id = tokens.input_ids[0, i].item()
    token_text = tokenizer.decode([token_id])
    print(f"Token {i}: {token_id} = '{token_text}'")

# Output:
# Token 0: 49406 = '<|startoftext|>'
# Token 1: 320 = 'a'
# Token 2: 1695 = 'beautiful'
# Token 3: 17403 = 'sunset'
# ...
```

## Component 2: Text Encoder

### Purpose

Converts token IDs into embeddings that guide image generation.

### Architecture

**CLIP Text Encoder** (ViT-L/14):
- **Input**: Token IDs [batch, 77]
- **Output**: Text embeddings [batch, 77, 768]
- **Layers**: 12 transformer layers
- **Attention heads**: 12
- **Hidden size**: 768

**File**: Loaded from HuggingFace Transformers (`openai/clip-vit-large-patch14`)

### Usage

```python
from transformers import CLIPTextModel

text_encoder = pipe.text_encoder
# Type: transformers.CLIPTextModel

# Encode text
tokens = pipe.tokenizer("a sunset", return_tensors="pt").input_ids.to("cuda")
embeddings = text_encoder(tokens)[0]

print(embeddings.shape)  # [1, 77, 768]
```

### Embeddings Structure

```python
# Each token becomes a 768-dimensional vector
# embeddings[0, 0, :] = embedding for first token
# embeddings[0, 1, :] = embedding for second token
# ...
# embeddings[0, 76, :] = embedding for last token

# These embeddings guide generation via cross-attention
```

### Empty Embedding (for CFG)

```python
# For classifier-free guidance, we need unconditional embeddings
uncond_tokens = pipe.tokenizer(
    "",  # Empty string
    padding="max_length",
    max_length=77,
    return_tensors="pt"
).input_ids.to("cuda")

uncond_embeddings = text_encoder(uncond_tokens)[0]
# Used as "no text guidance" in CFG
```

## Component 3: UNet

### Purpose

The **core model** that predicts noise in latent space.

### Architecture

**UNet2DConditionModel**:
- **Input**: Noisy latent [batch, 4, 64, 64], timestep, text embeddings
- **Output**: Predicted noise [batch, 4, 64, 64]
- **Parameters**: ~860M (Stable Diffusion 1.5)
- **Structure**: Encoder → Bottleneck → Decoder with skip connections

**File**: `src/diffusers/models/unets/unet_2d_condition.py`

### Key Blocks

```python
unet = pipe.unet
# Type: diffusers.models.unet_2d_condition.UNet2DConditionModel

print("Down blocks:", len(unet.down_blocks))  # 4
print("Mid block:", unet.mid_block)            # 1
print("Up blocks:", len(unet.up_blocks))       # 4

# Each block contains:
# - ResNet layers (spatial processing)
# - Attention layers (cross-attention with text, self-attention within image)
```

### Usage

```python
import torch

# Prepare inputs
latent = torch.randn(1, 4, 64, 64).to("cuda", torch.float16)
timestep = torch.tensor([500]).to("cuda")
text_embeddings = text_encoder(tokens)[0]

# Forward pass
with torch.no_grad():
    noise_pred = unet(
        latent,
        timestep,
        encoder_hidden_states=text_embeddings
    ).sample

print(noise_pred.shape)  # [1, 4, 64, 64]
```

### Attention Layers

The UNet has two types of attention:

**Self-Attention** (within image):
```python
# Image features attend to each other
# Q, K, V all from image features
```

**Cross-Attention** (image-to-text):
```python
# Image features attend to text
# Q from image, K and V from text embeddings
```

**File**: `src/diffusers/models/attention.py`

### Down/Mid/Up Structure

```
Input Latent [4, 64, 64]
    ↓
Down Block 1: ResNet + Attention → [320, 64, 64]
Down Block 2: ResNet + Attention + Downsample → [640, 32, 32]
Down Block 3: ResNet + Attention + Downsample → [1280, 16, 16]
Down Block 4: ResNet + Downsample → [1280, 8, 8]
    ↓
Mid Block: ResNet + Attention + ResNet → [1280, 8, 8]
    ↓
Up Block 1: ResNet + Upsample → [1280, 16, 16] (+ skip from Down 3)
Up Block 2: ResNet + Attention + Upsample → [640, 32, 32] (+ skip from Down 2)
Up Block 3: ResNet + Attention + Upsample → [320, 64, 64] (+ skip from Down 1)
Up Block 4: ResNet + Attention → [320, 64, 64]
    ↓
Output Convolution → [4, 64, 64]
```

## Component 4: VAE (Variational Autoencoder)

### Purpose

**Encoder**: Compress images to latent space
**Decoder**: Decompress latents back to images

### Architecture

**AutoencoderKL**:
- **Encoder**: Image [3, 512, 512] → Latent [4, 64, 64]
- **Decoder**: Latent [4, 64, 64] → Image [3, 512, 512]
- **Compression**: 8× spatial, 64× total (with channels)
- **Parameters**: ~84M

**File**: `src/diffusers/models/autoencoders/autoencoder_kl.py`

### Usage

```python
from diffusers import AutoencoderKL
from PIL import Image
import torchvision.transforms as T

vae = pipe.vae
# Type: diffusers.AutoencoderKL

# Load and encode image
image = Image.open("image.jpg").resize((512, 512))
image_tensor = T.ToTensor()(image).unsqueeze(0).to("cuda", torch.float16)
image_tensor = image_tensor * 2 - 1  # [0, 1] → [-1, 1]

with torch.no_grad():
    # Encode
    latent = vae.encode(image_tensor).latent_dist.sample()
    latent = latent * 0.18215  # Scaling factor

    print(latent.shape)  # [1, 4, 64, 64]

    # Decode
    decoded = vae.decode(latent / 0.18215).sample
    decoded = (decoded + 1) / 2  # [-1, 1] → [0, 1]

    # Convert to PIL
    decoded_image = T.ToPILImage()(decoded[0].cpu())
```

### Scaling Factor

**Important**: VAE uses a scaling factor of `0.18215`:

```python
# Encoding
latent = vae.encode(image).latent_dist.sample() * 0.18215

# Decoding
image = vae.decode(latent / 0.18215).sample
```

**Why**: Normalizes latent distribution for better diffusion training.

### KL Divergence

The "KL" in AutoencoderKL refers to KL divergence regularization:

```python
# During VAE training (not diffusion training)
posterior = vae.encode(image).latent_dist
latent = posterior.sample()

# KL divergence: encourages latent ~ N(0, I)
kl_loss = posterior.kl().mean()
```

**Purpose**: Ensures latents have nice statistical properties.

## Component 5: Scheduler

### Purpose

Defines the **sampling algorithm** (how to remove noise step by step).

### Common Schedulers

```python
from diffusers import (
    DDPMScheduler,
    DDIMScheduler,
    EulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
    UniPCMultistepScheduler,
)

# Default scheduler
scheduler = pipe.scheduler
# Type: diffusers.PNDMScheduler (or others)

print(scheduler.config)
# Shows: beta_schedule, num_train_timesteps, etc.
```

**File**: `src/diffusers/schedulers/`

### Scheduler Configuration

```python
# View config
config = pipe.scheduler.config

print(config.num_train_timesteps)  # 1000
print(config.beta_schedule)        # "scaled_linear"
print(config.prediction_type)      # "epsilon" (predicting noise)
```

### Swapping Schedulers

```python
from diffusers import DPMSolverMultistepScheduler

# Replace scheduler
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config
)

# Now uses DPM-Solver++ for sampling
```

**See**: Tutorial 03 (Swapping Schedulers)

## Component 6: Safety Checker

### Purpose

Detects potentially inappropriate (NSFW) content in generated images.

### Architecture

**CLIP-based classifier**:
- Uses CLIP vision model
- Classifies images into safe/unsafe categories
- Optional: Can be disabled

**File**: `src/diffusers/pipelines/stable_diffusion/safety_checker.py`

### Usage

```python
safety_checker = pipe.safety_checker
# Type: diffusers.pipelines.stable_diffusion.safety_checker.StableDiffusionSafetyChecker

# Safety checker is called automatically during generation
image = pipe("a sunset").images[0]
# If flagged, image is blurred
```

### Disabling Safety Checker

```python
# Load without safety checker
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    safety_checker=None
)

# Or set to None after loading
pipe.safety_checker = None
```

**Warning**: Only disable if you have a legitimate use case.

## Component 7: Feature Extractor

### Purpose

Preprocesses images for the safety checker.

### Usage

```python
feature_extractor = pipe.feature_extractor
# Type: transformers.CLIPImageProcessor

# Converts PIL images to tensors for safety checker
# Used internally, rarely needed explicitly
```

## How Components Work Together

### The Complete Generation Flow

```python
def generate_image(pipe, prompt, num_inference_steps=50):
    # 1. TOKENIZER: Text → Token IDs
    tokens = pipe.tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        return_tensors="pt"
    ).input_ids.to("cuda")

    # 2. TEXT ENCODER: Token IDs → Embeddings
    text_embeddings = pipe.text_encoder(tokens)[0]

    # For CFG, also get unconditional embeddings
    uncond_tokens = pipe.tokenizer("", padding="max_length", max_length=77, return_tensors="pt").input_ids.to("cuda")
    uncond_embeddings = pipe.text_encoder(uncond_tokens)[0]

    # Concatenate for CFG
    embeddings = torch.cat([uncond_embeddings, text_embeddings])

    # 3. SCHEDULER: Initialize noise
    latent = torch.randn(1, 4, 64, 64).to("cuda", torch.float16)
    pipe.scheduler.set_timesteps(num_inference_steps)

    # 4. DENOISING LOOP
    for t in pipe.scheduler.timesteps:
        # Expand latent for CFG
        latent_input = torch.cat([latent] * 2)

        # UNET: Predict noise
        with torch.no_grad():
            noise_pred = pipe.unet(
                latent_input,
                t,
                encoder_hidden_states=embeddings
            ).sample

        # Split CFG predictions
        noise_uncond, noise_text = noise_pred.chunk(2)

        # Apply classifier-free guidance
        noise_pred = noise_uncond + 7.5 * (noise_text - noise_uncond)

        # SCHEDULER: Denoise step
        latent = pipe.scheduler.step(noise_pred, t, latent).prev_sample

    # 5. VAE DECODER: Latent → Image
    latent = latent / 0.18215
    with torch.no_grad():
        image = pipe.vae.decode(latent).sample

    # Post-processing
    image = (image + 1) / 2  # [-1, 1] → [0, 1]
    image = image.clamp(0, 1)

    # 6. SAFETY CHECKER (optional)
    if pipe.safety_checker is not None:
        safety_outputs = pipe.safety_checker(
            pipe.feature_extractor(image, return_tensors="pt").pixel_values,
            clip_input=None
        )
        nsfw_detected = safety_outputs[1]

    # Convert to PIL
    from torchvision.transforms import ToPILImage
    pil_image = ToPILImage()(image[0].cpu())

    return pil_image
```

**File**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py:600-900`

## Memory Requirements

### Component Sizes (FP16)

| Component | Parameters | Memory (FP16) |
|-----------|------------|---------------|
| **Text Encoder** | ~124M | ~250 MB |
| **UNet** | ~860M | ~1.7 GB |
| **VAE** | ~84M | ~170 MB |
| **Total** | ~1.07B | ~2.1 GB |

### Runtime Memory

Additional memory needed during generation:
- **Latents**: 4 × 64 × 64 × 4 bytes ≈ 64 KB (negligible)
- **Activations**: ~500 MB (depends on batch size)
- **Attention**: ~200 MB (depends on resolution)

**Total peak**: ~2.8 GB for 512×512 generation

## Inspecting Components

### Accessing Components

```python
pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5")

# Access any component
tokenizer = pipe.tokenizer
text_encoder = pipe.text_encoder
unet = pipe.unet
vae = pipe.vae
scheduler = pipe.scheduler
safety_checker = pipe.safety_checker
feature_extractor = pipe.feature_extractor

# List all components
print(pipe.components)
# {'vae': AutoencoderKL, 'text_encoder': CLIPTextModel, ...}
```

### Component Configuration

```python
# UNet config
print(pipe.unet.config)

# VAE config
print(pipe.vae.config)

# Scheduler config
print(pipe.scheduler.config)
```

### Saving/Loading Individual Components

```python
# Save individual component
pipe.unet.save_pretrained("my_unet")

# Load individual component
from diffusers import UNet2DConditionModel
unet = UNet2DConditionModel.from_pretrained("my_unet")

# Replace in pipeline
pipe.unet = unet
```

## Modifying Components

### Example: Replace VAE

```python
from diffusers import AutoencoderKL

# Load better VAE
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")

# Replace in pipeline
pipe.vae = vae

# Now uses better VAE for encoding/decoding
```

### Example: Replace Text Encoder

```python
from transformers import CLIPTextModel

# Load different text encoder (same architecture)
text_encoder = CLIPTextModel.from_pretrained("custom-text-encoder")

# Replace
pipe.text_encoder = text_encoder
```

### Example: Custom Component

```python
class CustomSafetyChecker:
    def __call__(self, clip_input, images):
        # Custom logic
        return images, [False] * len(images)

# Replace safety checker
pipe.safety_checker = CustomSafetyChecker()
```

## CPU Offloading Component Flow

### Sequential Offloading

```python
pipe.enable_sequential_cpu_offload()

# Components move: CPU → GPU → CPU in sequence
# 1. Text encoder on GPU (encode text) → CPU
# 2. UNet on GPU (denoising loop) → CPU
# 3. VAE on GPU (decode latent) → CPU
```

**Memory savings**: Only one component on GPU at a time

### Model Offloading

```python
pipe.enable_model_cpu_offload()

# Smarter layer-level offloading
# Better parallelism than sequential
```

**File**: `src/diffusers/pipelines/pipeline_utils.py:800-1000`

## Latent Dimensions

### Understanding Latent Shape

```python
# Image resolution → Latent shape
512 × 512 → 64 × 64 × 4
768 × 768 → 96 × 96 × 4
1024 × 1024 → 128 × 128 × 4

# Formula: latent_size = image_size / 8
# Channels: always 4 for SD 1.x and SDXL
```

### Why 4 Channels?

VAE encoder outputs a distribution (mean and logvar):
- **Mean**: 4 channels
- **Logvar**: 4 channels

Sample from distribution:
```python
posterior = vae.encode(image).latent_dist
mean = posterior.mean      # [batch, 4, 64, 64]
logvar = posterior.logvar  # [batch, 4, 64, 64]

# Sample
latent = posterior.sample()  # [batch, 4, 64, 64]
```

## Next Steps

- **Tutorial 19**: VAE Architecture Explained - Deep dive into encoder/decoder
- **Tutorial 20**: UNet Architecture Walkthrough - Understanding the denoising model
- **Tutorial 21**: Attention Processor System - How attention works
- **Tutorial 12**: Building Custom Pipelines - Combine components differently
- **Reference**: `reference_materials/02_COMPONENT_REFERENCE_TABLE.md`

## Key Concepts Learned

✅ StableDiffusionPipeline has 7 main components
✅ Tokenizer converts text to token IDs
✅ Text Encoder (CLIP) creates embeddings from tokens
✅ UNet predicts noise in latent space
✅ VAE encodes/decodes images to/from latents (8× compression)
✅ Scheduler defines sampling algorithm
✅ Safety Checker filters inappropriate content
✅ Components can be swapped, modified, or replaced
✅ Total model size: ~2.1 GB in FP16
✅ Generation flow: Text → Tokens → Embeddings → UNet (denoising) → VAE (decode) → Image

## References

- **Pipeline Implementation**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py`
- **UNet**: `src/diffusers/models/unets/unet_2d_condition.py`
- **VAE**: `src/diffusers/models/autoencoders/autoencoder_kl.py`
- **Schedulers**: `src/diffusers/schedulers/`
- **Component Table**: `reference_materials/02_COMPONENT_REFERENCE_TABLE.md`
- **Top APIs**: `reference_materials/01_TOP_50_CRITICAL_APIs.md`
