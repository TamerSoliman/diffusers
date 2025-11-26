# Tutorial 03: Swapping Schedulers - Practical Guide

**Level**: Beginner to Intermediate
**Time**: 15 minutes
**Prerequisites**: Tutorial 02 (Understanding Schedulers)

## Why Swap Schedulers?

Different schedulers offer different trade-offs:
- **Speed**: DPM-Solver++ is 2-3× faster than DDIM
- **Quality**: Some schedulers excel at specific tasks
- **Compatibility**: Some models work better with specific schedulers
- **Reproducibility**: DDIM is deterministic, Euler Ancestral is not

## Basic Scheduler Swapping

### Method 1: During Pipeline Loading

```python
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# Load pipeline with custom scheduler from the start
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    scheduler=DPMSolverMultistepScheduler.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        subfolder="scheduler"
    )
)
```

### Method 2: After Pipeline Loading (Most Common)

```python
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler

# Load pipeline with default scheduler
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5"
)

# Swap scheduler
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

# Now use with new scheduler
image = pipe("a sunset").images[0]
```

**Key insight**: `from_config()` preserves the original scheduler's configuration while using the new algorithm.

### Method 3: Creating Scheduler from Scratch

```python
from diffusers import DDIMScheduler

# Create scheduler with custom config
scheduler = DDIMScheduler(
    num_train_timesteps=1000,
    beta_start=0.00085,
    beta_end=0.012,
    beta_schedule="scaled_linear",
    clip_sample=False,
    set_alpha_to_one=False,
)

pipe.scheduler = scheduler
```

## Complete Examples

### Example 1: Speed Comparison

```python
import torch
import time
from diffusers import (
    StableDiffusionPipeline,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    UniPCMultistepScheduler
)

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

prompt = "a majestic eagle flying over mountains"
seed = 42

schedulers = {
    "DDIM (50 steps)": (DDIMScheduler, 50),
    "DPM-Solver++ (20 steps)": (DPMSolverMultistepScheduler, 20),
    "UniPC (15 steps)": (UniPCMultistepScheduler, 15),
}

for name, (scheduler_class, steps) in schedulers.items():
    # Swap scheduler
    pipe.scheduler = scheduler_class.from_config(pipe.scheduler.config)

    # Generate with timing
    generator = torch.Generator(device="cuda").manual_seed(seed)
    start = time.time()

    image = pipe(
        prompt,
        num_inference_steps=steps,
        generator=generator
    ).images[0]

    elapsed = time.time() - start

    image.save(f"eagle_{name.replace(' ', '_')}.png")
    print(f"{name}: {elapsed:.2f}s")
```

**Expected output:**
```
DDIM (50 steps): 4.2s
DPM-Solver++ (20 steps): 1.8s
UniPC (15 steps): 1.3s
```

### Example 2: Quality Comparison

```python
from diffusers import (
    EulerDiscreteScheduler,
    EulerAncestralDiscreteScheduler,
    HeunDiscreteScheduler,
    DPMSolverMultistepScheduler
)

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

prompt = "a highly detailed portrait of a woman, studio lighting"
steps = 25

schedulers_to_test = {
    "Euler": EulerDiscreteScheduler,
    "Euler_Ancestral": EulerAncestralDiscreteScheduler,
    "Heun": HeunDiscreteScheduler,
    "DPM-Solver++": DPMSolverMultistepScheduler,
}

for name, scheduler_class in schedulers_to_test.items():
    pipe.scheduler = scheduler_class.from_config(pipe.scheduler.config)

    image = pipe(
        prompt,
        num_inference_steps=steps,
        guidance_scale=7.5
    ).images[0]

    image.save(f"portrait_{name}.png")
```

**Visual comparison tip**: View all images side-by-side to judge quality differences

### Example 3: Reproducibility Test

```python
# Test deterministic vs stochastic schedulers

seed = 12345
generator1 = torch.Generator(device="cuda").manual_seed(seed)
generator2 = torch.Generator(device="cuda").manual_seed(seed)

# DDIM (Deterministic)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

img1 = pipe("a cat", generator=generator1).images[0]
img2 = pipe("a cat", generator=generator2).images[0]

# Images should be identical
difference = sum(sum(sum(abs(img1.getdata()[i] - img2.getdata()[i]) for i in range(len(img1.getdata())))))
print(f"DDIM difference: {difference}")  # Should be 0

# Euler Ancestral (Stochastic)
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
    pipe.scheduler.config
)

generator1 = torch.Generator(device="cuda").manual_seed(seed)
generator2 = torch.Generator(device="cuda").manual_seed(seed)

img1 = pipe("a cat", generator=generator1).images[0]
img2 = pipe("a cat", generator=generator2).images[0]

# Images will be different
print("Euler Ancestral: Images differ (expected)")
```

## Advanced Scheduler Configuration

### Customizing DPM-Solver++

```python
from diffusers import DPMSolverMultistepScheduler

# Basic swap
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config
)

# Advanced configuration
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    solver_order=2,              # 1, 2, or 3 (2 recommended)
    algorithm_type="dpmsolver++",  # or "dpmsolver"
    use_karras_sigmas=False,     # Karras noise schedule
    lower_order_final=True,      # Use first order for last step
)
```

**Parameters explained**:
- `solver_order`: Higher = better quality but slower (2 is optimal)
- `algorithm_type`: "dpmsolver++" is improved version
- `use_karras_sigmas`: Alternative noise schedule (try both)
- `lower_order_final`: Stabilizes final step

### Customizing DDIM

```python
from diffusers import DDIMScheduler

pipe.scheduler = DDIMScheduler.from_config(
    pipe.scheduler.config,
    eta=0.0,                    # 0=deterministic, 1=stochastic
    clip_sample=False,          # Don't clip intermediate samples
    set_alpha_to_one=False,     # Compatibility setting
)
```

**The `eta` parameter**:
- `eta=0.0`: Fully deterministic (DDIM)
- `eta=1.0`: Stochastic like DDPM
- `eta=0.5`: Hybrid approach

### Using Karras Sigmas

```python
from diffusers import EulerDiscreteScheduler

pipe.scheduler = EulerDiscreteScheduler.from_config(
    pipe.scheduler.config,
    use_karras_sigmas=True  # Alternative noise distribution
)
```

**Effect**: Karras sigmas can improve quality for some prompts

## Scheduler Compatibility

### Check Scheduler Config

```python
# View current scheduler configuration
print(pipe.scheduler.config)

# Output shows:
# - num_train_timesteps
# - beta_start, beta_end
# - beta_schedule
# - prediction_type
# - etc.
```

### Important Config Fields

```python
# Most important for compatibility:
config = pipe.scheduler.config

prediction_type = config.prediction_type  # "epsilon" or "v_prediction"
timestep_spacing = config.timestep_spacing  # "leading", "trailing", etc.
```

**Warning**: Some schedulers require specific `prediction_type`. Most Stable Diffusion models use "epsilon".

### Safe Swapping Pattern

```python
def safe_swap_scheduler(pipe, new_scheduler_class):
    """Safely swap scheduler while preserving config"""
    try:
        pipe.scheduler = new_scheduler_class.from_config(
            pipe.scheduler.config
        )
        print(f"Successfully swapped to {new_scheduler_class.__name__}")
    except Exception as e:
        print(f"Error swapping scheduler: {e}")
        print("Keeping original scheduler")

# Usage
safe_swap_scheduler(pipe, DPMSolverMultistepScheduler)
```

## Model-Specific Recommendations

### Stable Diffusion 1.5
**Best**: DPM-Solver++ or UniPC (20 steps)
**Alternative**: DDIM (50 steps) for reproducibility
**Avoid**: DDPM (too slow)

```python
# Recommended for SD 1.5
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    solver_order=2
)
```

### Stable Diffusion XL
**Best**: Euler or DPM-Solver++ (25-30 steps)
**Alternative**: UniPC (20 steps)

```python
# Recommended for SDXL
from diffusers import EulerDiscreteScheduler

pipe.scheduler = EulerDiscreteScheduler.from_config(
    pipe.scheduler.config
)
```

### Flux Models (Flow Matching)
**Required**: FlowMatchEulerDiscreteScheduler
**Don't use**: DDPM/DDIM schedulers (won't work)

```python
from diffusers import FlowMatchEulerDiscreteScheduler

# Flux requires flow matching scheduler
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
    pipe.scheduler.config
)
```

## Common Issues and Solutions

### Issue 1: Image Quality Degradation

**Problem**: Swapping scheduler makes images worse

**Solution**: Adjust `num_inference_steps`

```python
# WRONG: Using default steps with fast scheduler
pipe.scheduler = DPMSolverMultistepScheduler.from_config(...)
image = pipe(prompt, num_inference_steps=50).images[0]  # Too many

# RIGHT: Use optimal steps
image = pipe(prompt, num_inference_steps=20).images[0]  # Just right
```

### Issue 2: "Incompatible Scheduler" Error

**Problem**: Scheduler doesn't work with model

**Cause**: Different `prediction_type` or `timestep_spacing`

**Solution**: Check compatibility

```python
# Check what model expects
print(f"Model prediction type: {pipe.unet.config.prediction_type}")
print(f"Scheduler prediction type: {pipe.scheduler.config.prediction_type}")

# If mismatch, scheduler may not work properly
```

### Issue 3: No Difference in Results

**Problem**: Scheduler swap doesn't change anything

**Cause**: Using same seed without adjusting steps

**Solution**: Use appropriate step count for each scheduler

```python
# Test with different step counts
for steps in [15, 20, 25, 30]:
    image = pipe(prompt, num_inference_steps=steps).images[0]
    image.save(f"test_{steps}.png")
```

### Issue 4: Slower After Swapping

**Problem**: DPM-Solver++ is slower than expected

**Cause**: `solver_order=3` or too many steps

**Solution**: Use recommended settings

```python
# Fast configuration
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    solver_order=2,  # Not 3
)

image = pipe(prompt, num_inference_steps=20).images[0]  # Not 50
```

## Scheduler Cheat Sheet

### Quick Reference

```python
# Fastest
from diffusers import UniPCMultistepScheduler
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
# Use 15-20 steps

# Best Quality/Speed Balance
from diffusers import DPMSolverMultistepScheduler
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
# Use 20-25 steps

# Deterministic
from diffusers import DDIMScheduler
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, eta=0.0)
# Use 40-50 steps

# Creative/Varied
from diffusers import EulerAncestralDiscreteScheduler
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
# Use 25-30 steps

# Simple/Reliable
from diffusers import EulerDiscreteScheduler
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
# Use 25-30 steps
```

## Best Practices

### ✅ DO:
- Test multiple schedulers for your specific use case
- Adjust `num_inference_steps` based on scheduler
- Keep scheduler config compatible with model
- Document which scheduler you use in production

### ❌ DON'T:
- Use DDPM for inference (too slow)
- Expect same results with different schedulers
- Use too many steps with fast schedulers
- Change schedulers without testing

## Next Steps

- **Tutorial 04**: Memory Optimization - Make generation more efficient
- **Tutorial 10**: Diffusion Theory - Understand the math behind schedulers
- **Tutorial 25**: Production Optimization - Best settings for deployment
- **Reference**: `reference_materials/03_ALGORITHMIC_MECHANISMS.md` (Noise Scheduling section)

## Key Concepts Learned

✅ Three methods to swap schedulers
✅ Scheduler-specific configuration options
✅ Optimal step counts for each scheduler
✅ Compatibility considerations
✅ Model-specific recommendations
✅ Common issues and solutions
✅ Production-ready scheduler patterns

## References

- **Scheduler APIs**: `reference_materials/01_TOP_50_CRITICAL_APIs.md` (Entries #31-45)
- **Implementation**: `reference_materials/03_ALGORITHMIC_MECHANISMS.md` (Noise Scheduling)
- **Papers**: `reference_materials/04_THEORETICAL_FOUNDATIONS.md` (Sampling section)
