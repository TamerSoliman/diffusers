# Tutorial 10: Diffusion Theory Simplified

**Level**: Intermediate
**Time**: 35 minutes
**Prerequisites**: Tutorial 01 (Basic Text-to-Image), Tutorial 02 (Understanding Schedulers)

## Overview

This tutorial explains the **mathematical foundations** of diffusion models in an accessible way, bridging theory and practice.

**Goal**: Understand the "why" behind the code you're using.

## Core Concept: The Diffusion Process

### The Big Idea

**Diffusion models work in two phases**:

1. **Forward process (training)**: Gradually add noise to an image
2. **Reverse process (generation)**: Gradually remove noise

```
Forward:  Clean Image → Noisy Image → Pure Noise
Reverse:  Pure Noise → Noisy Image → Clean Image
```

**Key insight**: If we can learn to reverse the noise-adding process, we can generate images from pure noise.

## Forward Process (Adding Noise)

### Mathematical Formulation

Given a clean image **x₀**, we add noise at each timestep **t**:

```
x_t = √(α_t) · x_0 + √(1 - α_t) · ε

Where:
- x_0: Original clean image
- x_t: Noisy image at timestep t
- α_t: Noise schedule coefficient (controls amount of signal)
- ε: Random Gaussian noise ~ N(0, I)
- t: Timestep (0 = clean, T = pure noise)
```

**In plain English**: The noisy image is a weighted mix of the original image and random noise.

### Noise Schedule

The **noise schedule** controls how quickly noise is added:

```python
# Linear schedule (DDPM original)
betas = torch.linspace(0.0001, 0.02, 1000)
alphas = 1 - betas
alpha_cumprod = torch.cumprod(alphas, dim=0)

# At timestep t:
# α_t = alpha_cumprod[t]
# More noise as t increases
```

**File**: `src/diffusers/schedulers/scheduling_ddpm.py:47-89`

### Example: Forward Process

```python
import torch
from diffusers import DDPMScheduler
from PIL import Image
import torchvision.transforms as T

# Load image
image = Image.open("image.jpg")
image_tensor = T.ToTensor()(image).unsqueeze(0)  # [1, 3, H, W]

# Create scheduler
scheduler = DDPMScheduler(num_train_timesteps=1000)

# Add noise at different timesteps
timesteps = [0, 250, 500, 750, 1000]

for t in timesteps:
    # Sample noise
    noise = torch.randn_like(image_tensor)

    # Add noise according to schedule
    noisy_image = scheduler.add_noise(
        image_tensor,
        noise,
        torch.tensor([t])
    )

    # Visualize
    noisy_pil = T.ToPILImage()(noisy_image[0])
    noisy_pil.save(f"noisy_t{t}.png")
```

**Result**: Images get progressively noisier as **t** increases.

## Reverse Process (Removing Noise)

### The Core Question

**Problem**: Given a noisy image **x_t**, how do we get **x_{t-1}** (slightly less noisy)?

**Solution**: Train a neural network to predict the noise **ε** that was added.

### What the Model Learns

The UNet learns to predict:
```
ε_θ(x_t, t) ≈ ε

Where:
- ε_θ: Neural network (UNet)
- x_t: Noisy image at timestep t
- t: Current timestep
- ε: The noise that was added
```

**Once we know ε**, we can subtract it to denoise the image.

### Denoising Step

```python
# Simplified denoising step
def denoise_step(model, x_t, t):
    # 1. Predict the noise
    predicted_noise = model(x_t, t)

    # 2. Estimate original image
    alpha_t = get_alpha(t)
    x_0_estimate = (x_t - sqrt(1 - alpha_t) * predicted_noise) / sqrt(alpha_t)

    # 3. Compute x_{t-1}
    alpha_t_prev = get_alpha(t - 1)
    x_t_prev = (
        sqrt(alpha_t_prev) * x_0_estimate +
        sqrt(1 - alpha_t_prev) * predicted_noise
    )

    return x_t_prev
```

**File**: `src/diffusers/schedulers/scheduling_ddpm.py:300-400` (step function)

## Training Objective

### Loss Function

**Simple objective**: Predict the noise that was added.

```python
# Training loop (simplified)
def train_step(model, x_0):
    # 1. Sample random timestep
    t = random.randint(0, T)

    # 2. Sample noise
    ε = torch.randn_like(x_0)

    # 3. Create noisy image
    x_t = sqrt(alpha_t) * x_0 + sqrt(1 - alpha_t) * ε

    # 4. Predict noise
    ε_pred = model(x_t, t)

    # 5. Compute loss (MSE between true and predicted noise)
    loss = MSE(ε, ε_pred)

    return loss
```

**That's it!** This simple loss function is the core of diffusion model training.

**File**: `examples/train_unconditional.py` (training loop)

### Why This Works

**Intuition**: If the model can predict the noise at any timestep, it has learned:
- What clean images look like
- How noise corrupts images
- How to reverse the corruption

## Latent Diffusion (Stable Diffusion)

### Problem with Pixel-Space Diffusion

Operating directly on pixels (512×512×3) is:
- ❌ Computationally expensive
- ❌ Slow to train/generate
- ❌ Requires large models

### Solution: Latent Space Diffusion

**Key innovation** of Stable Diffusion:

1. **Compress image** to latent space using VAE encoder (512×512 → 64×64)
2. **Perform diffusion** in latent space (8× smaller!)
3. **Decode latents** back to pixels using VAE decoder

```
Image Space:     512 × 512 × 3 = 786,432 dimensions
Latent Space:    64 × 64 × 4 = 16,384 dimensions

Speedup: ~48× fewer dimensions
```

**File**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py`

### VAE (Variational Autoencoder)

The VAE is pre-trained separately:

```python
from diffusers import AutoencoderKL

vae = AutoencoderKL.from_pretrained("sd-vae-ft-mse")

# Encode image to latent
latent = vae.encode(image).latent_dist.sample() * 0.18215

# Decode latent to image
reconstructed = vae.decode(latent / 0.18215).sample
```

**Compression factor**: 8× spatial (64× total with channels)

**File**: `src/diffusers/models/autoencoders/autoencoder_kl.py`

### Latent Diffusion Process

```
1. Image → VAE Encode → Latent (z_0)
2. Add noise to latent: z_t = √(α_t)·z_0 + √(1-α_t)·ε
3. UNet predicts noise in latent space: ε_θ(z_t, t)
4. Denoise latent: z_t → z_{t-1} → ... → z_0
5. VAE Decode → Image
```

**Benefit**: All expensive diffusion operations happen in compressed space.

## Text Conditioning (Text-to-Image)

### How Text Guides Generation

**Problem**: How do we make the model generate images matching a text prompt?

**Solution**: Cross-attention between image features and text embeddings.

### CLIP Text Encoder

```python
from transformers import CLIPTextModel, CLIPTokenizer

# Encode text
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")

# Get text embeddings
text_input = tokenizer("a cat", return_tensors="pt")
text_embeddings = text_encoder(text_input.input_ids)[0]
# Shape: [1, 77, 768] (77 tokens, 768-dim embeddings)
```

**File**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py:350-450`

### Cross-Attention

The UNet uses cross-attention to attend to text:

```python
# Simplified cross-attention
class CrossAttention:
    def forward(self, image_features, text_embeddings):
        # Image features as Query
        Q = self.to_q(image_features)

        # Text embeddings as Key and Value
        K = self.to_k(text_embeddings)
        V = self.to_v(text_embeddings)

        # Attention: which text tokens are relevant for each image region?
        attention_scores = Q @ K.T / sqrt(dim)
        attention_weights = softmax(attention_scores)

        # Apply attention to values
        output = attention_weights @ V

        return output
```

**Intuition**: Each image region "looks at" the relevant parts of the text prompt.

**File**: `src/diffusers/models/attention.py:200-450`

## Classifier-Free Guidance (CFG)

### Problem: Text Conditioning Alone is Weak

Without CFG:
- Model somewhat follows prompt
- But often ignores or weakly follows text

### Solution: Amplify Text Conditioning

**Algorithm**:
```
1. Run model twice per step:
   - ε_cond = UNet(z_t, t, text_embeddings)     # With text
   - ε_uncond = UNet(z_t, t, empty_embeddings)  # Without text

2. Amplify the difference:
   ε_guided = ε_uncond + guidance_scale * (ε_cond - ε_uncond)

3. Use ε_guided for denoising
```

**Intuition**:
- `ε_uncond`: What model would generate without text
- `ε_cond`: What model generates with text
- Difference: How text changes generation
- Amplify difference: Stronger text influence

**File**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py:1052-1054`

### Guidance Scale Impact

```python
guidance_scale = 1.0   # No guidance (ignores text)
guidance_scale = 7.5   # Balanced (default)
guidance_scale = 15.0  # Very strong text adherence
guidance_scale = 20.0  # Literal interpretation
```

**Trade-off**:
- Low: Creative but may not follow prompt
- High: Follows prompt but less diverse

### Code Example

```python
# CFG in practice
def cfg_denoising_step(unet, latent, timestep, text_embeddings, guidance_scale=7.5):
    # Prepare inputs
    latent_input = torch.cat([latent] * 2)  # Duplicate for batch processing
    embeddings = torch.cat([uncond_embeddings, text_embeddings])

    # Single forward pass for both
    noise_pred = unet(latent_input, timestep, encoder_hidden_states=embeddings).sample

    # Split predictions
    noise_uncond, noise_text = noise_pred.chunk(2)

    # Apply CFG
    noise_guided = noise_uncond + guidance_scale * (noise_text - noise_uncond)

    return noise_guided
```

## DDPM vs DDIM vs Other Samplers

### DDPM (Original)

**Algorithm**: Stochastic (adds noise during sampling)

```python
# DDPM step (simplified)
def ddpm_step(x_t, noise_pred, t):
    # Deterministic part
    mean = compute_mean(x_t, noise_pred, t)

    # Stochastic part (adds noise)
    variance = get_variance(t)
    if t > 0:
        noise = torch.randn_like(x_t)
        x_t_prev = mean + sqrt(variance) * noise
    else:
        x_t_prev = mean

    return x_t_prev
```

**Characteristics**:
- Needs 1000 steps
- Stochastic (different results each time)
- High quality

**File**: `src/diffusers/schedulers/scheduling_ddpm.py:300-400`

### DDIM (Deterministic)

**Key insight**: We don't need to follow the exact training process.

**Algorithm**: Skip timesteps, deterministic

```python
# DDIM step (simplified)
def ddim_step(x_t, noise_pred, t, t_prev):
    # Predict x_0
    alpha_t = get_alpha(t)
    x_0_pred = (x_t - sqrt(1 - alpha_t) * noise_pred) / sqrt(alpha_t)

    # Jump directly to t_prev (can skip many steps!)
    alpha_prev = get_alpha(t_prev)
    x_t_prev = sqrt(alpha_prev) * x_0_pred + sqrt(1 - alpha_prev) * noise_pred

    return x_t_prev
```

**Characteristics**:
- Needs 20-50 steps
- Deterministic (same seed = same output)
- Nearly same quality as DDPM

**File**: `src/diffusers/schedulers/scheduling_ddim.py:200-300`

### Why DDIM is Faster

**DDPM**: Must follow each timestep: 1000 → 999 → 998 → ... → 0

**DDIM**: Can skip: 1000 → 950 → 900 → ... → 50 → 0 (20 steps)

**Mathematics**: DDIM reformulates the reverse process to allow skipping.

## Advanced: Score-Based Perspective

### Score Function

**Alternative view** of diffusion models: They learn the **score function**.

**Score**: Gradient of the log probability
```
∇_x log p(x) = "Direction to move x to increase probability"
```

**What the model learns**:
```
s_θ(x_t, t) ≈ ∇_x log p(x_t)
```

**Connection to noise prediction**:
```
ε_θ(x_t, t) = -σ_t · s_θ(x_t, t)

Where σ_t is noise level at timestep t
```

**Why this matters**: Explains connection to other generative models (score matching, Langevin dynamics).

## Practical Implications

### 1. Why More Steps ≠ Always Better

After a certain point (20-50 steps for modern samplers), quality plateaus:

```python
steps = [10, 20, 50, 100, 200]
# Quality: ⭐⭐ → ⭐⭐⭐⭐ → ⭐⭐⭐⭐⭐ → ⭐⭐⭐⭐⭐ → ⭐⭐⭐⭐⭐
# Time:    1s  →  2s   →  5s   →  10s  →  20s

# Sweet spot: 20-50 steps with good sampler (DPM-Solver++, UniPC)
```

### 2. Why Guidance Scale Matters

```python
# Low guidance: Model "doesn't listen" to prompt
guidance_scale = 3.0  # Ignores parts of text

# Balanced: Good adherence
guidance_scale = 7.5  # Default

# High guidance: Forced adherence (may hurt diversity)
guidance_scale = 15.0  # Hyper-literal
```

### 3. Why Resolution Affects Memory

**Latent dimensions scale with image resolution**:

```python
# 512×512 image
latent_size = 64 × 64 × 4 = 16,384

# 1024×1024 image
latent_size = 128 × 128 × 4 = 65,536  # 4× larger!

# Attention memory: O(n²) where n = latent_size
# 4× spatial = 16× attention memory
```

### 4. Why VAE Matters

**Quality bottleneck**: VAE can only reconstruct so well

```python
# Perfect latent → VAE decode → Image has artifacts
# Because VAE compression is lossy
```

**Common fix**: Fine-tune VAE or use better VAE (sd-vae-ft-mse)

## Mathematical Notation Summary

| Symbol | Meaning |
|--------|---------|
| x₀ | Clean image |
| x_t | Noisy image at timestep t |
| z_t | Noisy latent at timestep t |
| ε | Noise (Gaussian) |
| ε_θ | Noise predicted by model |
| α_t | Signal coefficient at timestep t |
| β_t | Noise coefficient at timestep t |
| t | Timestep (0 to T) |
| T | Total timesteps |
| θ | Model parameters |

## Connections to Papers

### DDPM (Ho et al. 2020)

**Core contributions**:
- Simple training objective: predict noise
- Forward process with Gaussian noise
- Reverse process as learned denoising

**Paper**: https://arxiv.org/abs/2006.11239

### DDIM (Song et al. 2020)

**Core contributions**:
- Deterministic sampling
- Can skip timesteps (faster)
- Non-Markovian process

**Paper**: https://arxiv.org/abs/2010.02502

### Latent Diffusion (Rombach et al. 2022)

**Core contributions**:
- Diffusion in latent space (VAE)
- Cross-attention for conditioning
- Classifier-free guidance

**Paper**: https://arxiv.org/abs/2112.10752

## Visualizing the Process

### Understanding Through Code

```python
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
import matplotlib.pyplot as plt

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

# Hook to capture intermediate latents
intermediate_latents = []

def save_latent(self, sample, timestep):
    intermediate_latents.append(sample.cpu())
    return sample

# Monkey patch scheduler step
original_step = pipe.scheduler.step
def hooked_step(*args, **kwargs):
    result = original_step(*args, **kwargs)
    save_latent(None, result.prev_sample, kwargs.get('timestep', 0))
    return result

pipe.scheduler.step = hooked_step

# Generate
prompt = "a sunset over mountains"
image = pipe(prompt, num_inference_steps=20).images[0]

# Visualize denoising process
fig, axes = plt.subplots(1, len(intermediate_latents), figsize=(20, 4))
for i, latent in enumerate(intermediate_latents):
    # Decode latent to image
    with torch.no_grad():
        img = pipe.vae.decode(latent / 0.18215).sample
    img = (img + 1) / 2  # [-1, 1] → [0, 1]
    axes[i].imshow(img[0].permute(1, 2, 0).numpy())
    axes[i].set_title(f"Step {i}")
    axes[i].axis('off')

plt.show()
```

## Next Steps

- **Tutorial 02**: Understanding Schedulers - Different sampling algorithms
- **Tutorial 11**: Pipeline Component Breakdown - How pieces fit together
- **Tutorial 20**: UNet Architecture - The model that predicts noise
- **Reference**: `reference_materials/04_THEORETICAL_FOUNDATIONS.md`

## Key Concepts Learned

✅ Forward process adds noise gradually
✅ Model learns to predict noise (ε_θ)
✅ Training objective: MSE between true and predicted noise
✅ Latent diffusion works in compressed space (8× compression)
✅ VAE encodes/decodes images to/from latents
✅ Cross-attention connects text to images
✅ Classifier-Free Guidance amplifies text conditioning
✅ DDIM allows skipping steps (faster sampling)
✅ Score-based perspective connects to other methods
✅ Mathematics explains practical behaviors

## References

- **DDPM Paper**: https://arxiv.org/abs/2006.11239
- **DDIM Paper**: https://arxiv.org/abs/2010.02502
- **Latent Diffusion Paper**: https://arxiv.org/abs/2112.10752
- **Classifier-Free Guidance**: https://arxiv.org/abs/2207.12598
- **Implementation**: `src/diffusers/schedulers/` and `src/diffusers/pipelines/`
- **Theory Reference**: `reference_materials/04_THEORETICAL_FOUNDATIONS.md`
