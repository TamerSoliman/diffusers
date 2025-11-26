# Tutorial 12: Building Custom Pipelines

**Level**: Advanced
**Time**: 40 minutes
**Prerequisites**: Tutorial 11 (Pipeline Component Breakdown)

## Overview

Learn to build **custom pipelines** by combining Diffusers components in new ways or creating entirely new workflows.

**Use cases**:
- Custom generation workflows
- Experimental sampling methods
- Integration with other models
- Research prototypes

## Understanding Pipeline Structure

### Base Pipeline Class

All pipelines inherit from `DiffusionPipeline`:

```python
from diffusers import DiffusionPipeline

class CustomPipeline(DiffusionPipeline):
    def __init__(self, vae, text_encoder, tokenizer, unet, scheduler):
        super().__init__()

        # Register components
        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler
        )

    @torch.no_grad()
    def __call__(self, prompt, num_inference_steps=50, guidance_scale=7.5):
        # Custom generation logic
        pass
```

**File**: `src/diffusers/pipelines/pipeline_utils.py` (DiffusionPipeline base class)

## Method 1: Modify Existing Pipeline

### Example: Custom Guidance Scale Schedule

```python
from diffusers import StableDiffusionPipeline
import torch

class DynamicGuidancePipeline(StableDiffusionPipeline):
    @torch.no_grad()
    def __call__(
        self,
        prompt,
        num_inference_steps=50,
        initial_guidance=15.0,
        final_guidance=5.0,
        **kwargs
    ):
        # Prepare inputs
        batch_size = 1
        device = self._execution_device

        # Encode prompt
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        text_embeddings = self.text_encoder(text_inputs.input_ids.to(device))[0]

        # Unconditional embeddings
        uncond_input = self.tokenizer(
            "",
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        uncond_embeddings = self.text_encoder(uncond_input.input_ids.to(device))[0]

        # Concatenate
        text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

        # Initialize latents
        latents = torch.randn(
            (batch_size, self.unet.config.in_channels, 64, 64),
            device=device,
            dtype=text_embeddings.dtype
        )

        # Set timesteps
        self.scheduler.set_timesteps(num_inference_steps)

        # Denoising loop with dynamic guidance
        for i, t in enumerate(self.scheduler.timesteps):
            # Linearly interpolate guidance scale
            progress = i / len(self.scheduler.timesteps)
            guidance_scale = initial_guidance + (final_guidance - initial_guidance) * progress

            # Expand latents for CFG
            latent_model_input = torch.cat([latents] * 2)

            # Predict noise
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings,
            ).sample

            # CFG with dynamic guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            # Denoise
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        # Decode
        latents = latents / self.vae.config.scaling_factor
        image = self.vae.decode(latents).sample

        # Post-process
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()

        # Convert to PIL
        image = self.numpy_to_pil(image)

        return {"images": image}

# Usage
pipe = DynamicGuidancePipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5"
).to("cuda")

image = pipe(
    "a sunset",
    initial_guidance=15.0,  # Strong at start
    final_guidance=5.0      # Weaker at end
)["images"][0]
```

## Method 2: Build From Scratch

### Example: Simple Text-to-Image Pipeline

```python
from diffusers import DiffusionPipeline, UNet2DConditionModel, AutoencoderKL, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
import torch

class SimpleT2IPipeline(DiffusionPipeline):
    def __init__(self, vae, text_encoder, tokenizer, unet, scheduler):
        super().__init__()
        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler
        )

    @torch.no_grad()
    def __call__(self, prompt, num_inference_steps=50, guidance_scale=7.5):
        device = self._execution_device

        # 1. Encode text
        text_input = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt"
        )
        text_embeddings = self.text_encoder(text_input.input_ids.to(device))[0]

        # 2. Create unconditional embeddings
        uncond_input = self.tokenizer("", padding="max_length", max_length=77, return_tensors="pt")
        uncond_embeddings = self.text_encoder(uncond_input.input_ids.to(device))[0]

        # 3. Concatenate for CFG
        embeddings = torch.cat([uncond_embeddings, text_embeddings])

        # 4. Initialize latents
        latents = torch.randn(1, 4, 64, 64, device=device, dtype=embeddings.dtype)

        # 5. Set timesteps
        self.scheduler.set_timesteps(num_inference_steps)

        # 6. Denoising loop
        for t in self.scheduler.timesteps:
            # Expand for CFG
            latent_input = torch.cat([latents] * 2)

            # Predict noise
            noise_pred = self.unet(latent_input, t, encoder_hidden_states=embeddings).sample

            # CFG
            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + guidance_scale * (noise_text - noise_uncond)

            # Denoise step
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        # 7. Decode latents
        image = self.vae.decode(latents / 0.18215).sample

        # 8. Post-process
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()
        image = self.numpy_to_pil(image)

        return {"images": image}

# Build pipeline from components
vae = AutoencoderKL.from_pretrained("sd-v1-5", subfolder="vae").to("cuda")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to("cuda")
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
unet = UNet2DConditionModel.from_pretrained("sd-v1-5", subfolder="unet").to("cuda")
scheduler = DDIMScheduler.from_pretrained("sd-v1-5", subfolder="scheduler")

pipe = SimpleT2IPipeline(vae, text_encoder, tokenizer, unet, scheduler)

# Generate
result = pipe("a sunset over mountains")
image = result["images"][0]
```

## Advanced: Multi-Stage Pipeline

### Example: Upscale Pipeline

Combine multiple models in a pipeline:

```python
class TextToImageUpscalePipeline(DiffusionPipeline):
    def __init__(self, base_pipeline, upscaler_pipeline):
        super().__init__()
        self.base_pipeline = base_pipeline
        self.upscaler_pipeline = upscaler_pipeline

    @torch.no_grad()
    def __call__(self, prompt, num_inference_steps=50):
        # Stage 1: Base generation
        base_image = self.base_pipeline(
            prompt,
            num_inference_steps=num_inference_steps
        ).images[0]

        # Stage 2: Upscale
        upscaled_image = self.upscaler_pipeline(
            prompt=prompt,
            image=base_image
        ).images[0]

        return {"images": [upscaled_image]}

# Usage
from diffusers import StableDiffusionPipeline, StableDiffusionUpscalePipeline

base = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")
upscaler = StableDiffusionUpscalePipeline.from_pretrained(
    "stabilityai/stable-diffusion-x4-upscaler"
).to("cuda")

pipe = TextToImageUpscalePipeline(base, upscaler)
result = pipe("a detailed landscape")
```

## Custom Sampling Algorithms

### Example: Custom Scheduler Integration

```python
class CustomSamplerPipeline(StableDiffusionPipeline):
    def custom_euler_step(self, model_output, timestep, sample):
        """Custom Euler step with modifications"""
        # Get sigma for this timestep
        sigma = self.scheduler.sigmas[timestep]
        sigma_next = self.scheduler.sigmas[timestep + 1] if timestep < len(self.scheduler.sigmas) - 1 else 0

        # Euler step with custom scaling
        dt = sigma_next - sigma
        sample = sample + model_output * dt * 1.5  # Custom scaling factor

        return sample

    @torch.no_grad()
    def __call__(self, prompt, num_inference_steps=50, **kwargs):
        # Standard setup
        # ... (text encoding, latent initialization)

        # Custom denoising loop
        for i, t in enumerate(self.scheduler.timesteps):
            # Predict noise
            noise_pred = self.unet(...).sample

            # Custom sampling step
            latents = self.custom_euler_step(noise_pred, i, latents)

        # Decode and return
        # ...
```

## Experimental Features

### Example: Attention Control Pipeline

```python
from typing import Optional, Callable

class AttentionControlPipeline(StableDiffusionPipeline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attention_maps = []

    def register_attention_hooks(self):
        """Hook into attention layers to capture/modify attention"""
        def hook_fn(module, input, output):
            # Capture attention maps
            self.attention_maps.append(output.detach().cpu())
            return output

        # Register hooks on cross-attention layers
        for name, module in self.unet.named_modules():
            if "attn2" in name:  # Cross-attention
                module.register_forward_hook(hook_fn)

    @torch.no_grad()
    def __call__(self, prompt, capture_attention=False, **kwargs):
        if capture_attention:
            self.attention_maps = []
            self.register_attention_hooks()

        # Standard generation
        result = super().__call__(prompt, **kwargs)

        if capture_attention:
            result["attention_maps"] = self.attention_maps

        return result

# Usage
pipe = AttentionControlPipeline.from_pretrained("sd-v1-5").to("cuda")
result = pipe("a cat", capture_attention=True)
image = result.images[0]
attention_maps = result["attention_maps"]
```

## Community Pipelines

### What Are Community Pipelines?

User-contributed pipelines in the Diffusers repository:

**Location**: `examples/community/`

### Using Community Pipelines

```python
from diffusers import DiffusionPipeline

# Load community pipeline by file
pipe = DiffusionPipeline.from_pretrained(
    "sd-v1-5",
    custom_pipeline="lpw_stable_diffusion"  # Long Prompt Weighting
).to("cuda")

# Or load from file
pipe = DiffusionPipeline.from_pretrained(
    "sd-v1-5",
    custom_pipeline="/path/to/my_pipeline.py"
).to("cuda")
```

### Popular Community Pipelines

1. **lpw_stable_diffusion**: Long prompt weighting (>77 tokens)
2. **stable_diffusion_xl_instantid**: InstantID for SDXL
3. **stable_diffusion_mega**: Multiple features combined
4. **stable_diffusion_animatediff**: AnimateDiff integration

**File**: `examples/community/README.md`

## Creating Reusable Custom Pipelines

### Step 1: Define Pipeline Class

```python
# my_custom_pipeline.py
from diffusers import DiffusionPipeline
import torch

class MyCustomPipeline(DiffusionPipeline):
    """
    Custom pipeline for [description of what it does]

    Args:
        vae: VAE model
        text_encoder: Text encoder
        tokenizer: Tokenizer
        unet: UNet model
        scheduler: Noise scheduler
    """

    def __init__(self, vae, text_encoder, tokenizer, unet, scheduler):
        super().__init__()
        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler
        )

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        num_inference_steps: int = 50,
        # ... other parameters
    ):
        """
        Generate image from text prompt.

        Args:
            prompt: Text description
            num_inference_steps: Number of denoising steps

        Returns:
            Dictionary with 'images' key containing generated images
        """
        # Implementation
        pass
```

### Step 2: Save and Share

```python
# Save pipeline
pipe.save_pretrained("./my_custom_pipeline")

# Share on HuggingFace Hub
pipe.push_to_hub("username/my-custom-pipeline")

# Load later
from diffusers import DiffusionPipeline
pipe = DiffusionPipeline.from_pretrained("username/my-custom-pipeline")
```

## Best Practices

### ✅ DO:

1. **Inherit from DiffusionPipeline**:
   ```python
   class MyPipeline(DiffusionPipeline):
       ...
   ```

2. **Register components**:
   ```python
   self.register_modules(vae=vae, unet=unet, ...)
   ```

3. **Use `@torch.no_grad()`** for inference:
   ```python
   @torch.no_grad()
   def __call__(self, ...):
   ```

4. **Handle device properly**:
   ```python
   device = self._execution_device
   ```

5. **Document your pipeline**:
   ```python
   """
   MyCustomPipeline: [Clear description]

   Args:
       ...
   """
   ```

### ❌ DON'T:

1. Don't forget to move tensors to device
2. Don't leave gradients enabled during inference
3. Don't hardcode device (`cuda` vs `cpu`)
4. Don't skip error handling
5. Don't ignore memory management

## Example: Prompt Interpolation Pipeline

Complete example combining concepts:

```python
from diffusers import StableDiffusionPipeline
import torch

class PromptInterpolationPipeline(StableDiffusionPipeline):
    """
    Generate images by interpolating between two prompts during generation.
    """

    @torch.no_grad()
    def __call__(
        self,
        prompt_start: str,
        prompt_end: str,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
    ):
        device = self._execution_device

        # Encode both prompts
        text_start = self.tokenizer(prompt_start, padding="max_length", max_length=77, return_tensors="pt")
        emb_start = self.text_encoder(text_start.input_ids.to(device))[0]

        text_end = self.tokenizer(prompt_end, padding="max_length", max_length=77, return_tensors="pt")
        emb_end = self.text_encoder(text_end.input_ids.to(device))[0]

        # Unconditional
        uncond = self.tokenizer("", padding="max_length", max_length=77, return_tensors="pt")
        uncond_emb = self.text_encoder(uncond.input_ids.to(device))[0]

        # Initialize latents
        latents = torch.randn(1, 4, 64, 64, device=device, dtype=emb_start.dtype)
        self.scheduler.set_timesteps(num_inference_steps)

        # Denoising with interpolation
        for i, t in enumerate(self.scheduler.timesteps):
            # Interpolate embeddings based on progress
            progress = i / len(self.scheduler.timesteps)
            text_emb = (1 - progress) * emb_start + progress * emb_end

            # CFG
            embeddings = torch.cat([uncond_emb, text_emb])
            latent_input = torch.cat([latents] * 2)

            noise_pred = self.unet(latent_input, t, encoder_hidden_states=embeddings).sample
            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + guidance_scale * (noise_text - noise_uncond)

            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        # Decode
        image = self.vae.decode(latents / 0.18215).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()
        image = self.numpy_to_pil(image)

        return {"images": image}

# Usage
pipe = PromptInterpolationPipeline.from_pretrained("sd-v1-5").to("cuda")
result = pipe(
    prompt_start="a sunny day",
    prompt_end="a starry night"
)
image = result["images"][0]
```

## Debugging Custom Pipelines

### Print Intermediate Shapes

```python
def __call__(self, prompt):
    # ... setup code ...

    print(f"Text embeddings: {text_embeddings.shape}")  # [1, 77, 768]
    print(f"Latents: {latents.shape}")  # [1, 4, 64, 64]

    for i, t in enumerate(self.scheduler.timesteps):
        noise_pred = self.unet(...).sample
        print(f"Step {i}, noise_pred: {noise_pred.shape}")

        latents = self.scheduler.step(...).prev_sample
        print(f"Step {i}, latents: {latents.shape}")
```

### Visualize Intermediate Latents

```python
def visualize_latent(self, latent, step):
    # Decode to image
    with torch.no_grad():
        image = self.vae.decode(latent / 0.18215).sample

    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.cpu().permute(0, 2, 3, 1).numpy()
    pil_image = self.numpy_to_pil(image)[0]
    pil_image.save(f"step_{step}.png")
```

## Next Steps

- **Tutorial 11**: Pipeline Component Breakdown - Understand components
- **Tutorial 13**: ControlNet Usage - Add spatial control to pipelines
- **Tutorial 14**: IP-Adapter Guide - Image prompting pipelines
- **Reference**: `examples/community/` - Community pipeline examples
- **Code**: `src/diffusers/pipelines/` - Official pipeline implementations

## Key Concepts Learned

✅ Pipelines inherit from DiffusionPipeline
✅ Use register_modules() to register components
✅ Custom __call__() method defines generation logic
✅ Can modify existing pipelines or build from scratch
✅ Multi-stage pipelines combine multiple models
✅ Community pipelines extend functionality
✅ Proper device handling and memory management
✅ Interpolation and custom sampling strategies
✅ Debugging and visualization techniques

## References

- **Base Class**: `src/diffusers/pipelines/pipeline_utils.py`
- **Stable Diffusion Pipeline**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py`
- **Community Pipelines**: `examples/community/`
- **HF Guide**: https://huggingface.co/docs/diffusers/using-diffusers/custom_pipeline_overview
