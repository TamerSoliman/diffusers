# Tutorial 02: Understanding Schedulers in Diffusers

**Level**: Beginner to Intermediate
**Time**: 20 minutes
**Prerequisites**: Tutorial 01 (Basic Text-to-Image)

## What Are Schedulers?

Schedulers define **how noise is added and removed** during the diffusion process. They control:
1. **Noise schedule**: How much noise at each timestep
2. **Denoising algorithm**: How to remove noise (DDPM, DDIM, DPM-Solver, etc.)
3. **Number of steps**: How many iterations needed

**Core concept**: All diffusion models learn to predict noise. The scheduler determines how to use those predictions to generate images.

## The Diffusion Process

### Forward Process (Training)
```
Clean Image → +noise → +noise → +noise → Pure Noise
   x_0          x_1       x_2       ...      x_T
```

### Reverse Process (Inference - what schedulers control)
```
Pure Noise → -noise → -noise → -noise → Clean Image
   x_T          ...       x_2       x_1        x_0
```

**Scheduler's job**: Define how to go from x_t to x_{t-1}

## Major Scheduler Types

### 1. DDPM (Denoising Diffusion Probabilistic Models)

**File**: `src/diffusers/schedulers/scheduling_ddpm.py`

**Characteristics**:
- **Original algorithm** from Ho et al. 2020
- **Stochastic**: Adds noise during sampling
- **Steps**: Typically 1000 (very slow)
- **Quality**: High quality but impractical for inference

```python
from diffusers import StableDiffusionPipeline, DDPMScheduler

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5")
pipe.scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

# Needs many steps for good results
image = pipe("a sunset", num_inference_steps=1000).images[0]
```

**When to use**: Research, understanding diffusion theory
**When NOT to use**: Production (too slow)

### 2. DDIM (Denoising Diffusion Implicit Models)

**File**: `src/diffusers/schedulers/scheduling_ddim.py`

**Characteristics**:
- **Deterministic**: Same seed = same image
- **Faster**: 10-50 steps typical
- **Quality**: Nearly identical to DDPM
- **Algorithm**: Non-Markovian process

```python
from diffusers import DDIMScheduler

pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

# Much faster than DDPM
image = pipe("a sunset", num_inference_steps=50).images[0]
```

**When to use**: Default choice for most use cases
**Speed**: ~4 seconds for 50 steps

**Key parameter**: `eta`
- `eta=0`: Fully deterministic (default)
- `eta=1`: Stochastic like DDPM

```python
scheduler = DDIMScheduler.from_config(
    pipe.scheduler.config,
    eta=0.0  # Deterministic
)
```

### 3. Euler Discrete

**File**: `src/diffusers/schedulers/scheduling_euler_discrete.py`

**Characteristics**:
- **ODE solver**: Treats diffusion as solving an ordinary differential equation
- **Simple**: First-order Euler method
- **Fast**: 20-30 steps
- **Popular**: Default for many models

```python
from diffusers import EulerDiscreteScheduler

pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

image = pipe("a sunset", num_inference_steps=30).images[0]
```

**When to use**: Good balance of speed and quality
**Speed**: ~2.5 seconds for 30 steps

### 4. Euler Ancestral

**File**: `src/diffusers/schedulers/scheduling_euler_ancestral_discrete.py`

**Characteristics**:
- **Stochastic**: Adds noise at each step
- **Creative**: More variation
- **Less predictable**: Different results each run

```python
from diffusers import EulerAncestralDiscreteScheduler

pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
    pipe.scheduler.config
)

image = pipe("a sunset", num_inference_steps=30).images[0]
```

**When to use**: Want more variation/creativity
**When NOT to use**: Need reproducible results

### 5. DPM-Solver++ (Multistep)

**File**: `src/diffusers/schedulers/scheduling_dpmsolver_multistep.py`

**Characteristics**:
- **Fastest high-quality**: 15-20 steps
- **Multistep method**: Uses past predictions
- **Order 1-3**: Higher order = better quality
- **Recommended**: Best speed/quality trade-off

```python
from diffusers import DPMSolverMultistepScheduler

pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    solver_order=2  # Can be 1, 2, or 3
)

# Excellent quality with few steps
image = pipe("a sunset", num_inference_steps=20).images[0]
```

**When to use**: Production, when speed matters
**Speed**: ~1.5 seconds for 20 steps
**Quality**: Comparable to DDIM 50 steps

**Key parameter**: `solver_order`
- Order 1: Fastest, lower quality
- Order 2: Balanced (default, recommended)
- Order 3: Slower, slightly better

### 6. UniPC (Unified Predictor-Corrector)

**File**: `src/diffusers/schedulers/scheduling_unipc_multistep.py`

**Characteristics**:
- **State-of-the-art**: Best speed/quality as of 2023
- **Predictor-Corrector**: Combines prediction and refinement
- **Very fast**: 10-20 steps

```python
from diffusers import UniPCMultistepScheduler

pipe.scheduler = UniPCMultistepScheduler.from_config(
    pipe.scheduler.config
)

image = pipe("a sunset", num_inference_steps=15).images[0]
```

**When to use**: Want absolute best performance
**Speed**: Fastest for given quality level

### 7. LCM (Latent Consistency Models)

**File**: `src/diffusers/schedulers/scheduling_lcm.py`

**Characteristics**:
- **Ultra-fast**: 1-4 steps
- **Distilled**: Requires specially trained models
- **Real-time**: Suitable for interactive applications

```python
from diffusers import LCMScheduler

# NOTE: Requires LCM-distilled model!
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

# Real-time generation
image = pipe("a sunset", num_inference_steps=4).images[0]
```

**When to use**: Real-time applications
**Limitation**: Requires LCM-LoRA or LCM-distilled models

## Scheduler Comparison Table

| Scheduler | Steps | Speed | Quality | Deterministic | Best For |
|-----------|-------|-------|---------|---------------|----------|
| DDPM | 1000 | ⭐ | ⭐⭐⭐⭐⭐ | ❌ | Research |
| DDIM | 50 | ⭐⭐⭐ | ⭐⭐⭐⭐ | ✅ | General use |
| Euler | 30 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ✅ | Balanced |
| Euler Ancestral | 30 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ❌ | Variation |
| DPM-Solver++ | 20 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ✅ | Production |
| UniPC | 15 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ✅ | Best performance |
| LCM | 4 | ⭐⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ✅ | Real-time |

## Practical Examples

### Example 1: Comparing Schedulers

```python
import torch
from diffusers import (
    StableDiffusionPipeline,
    DDIMScheduler,
    EulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
    UniPCMultistepScheduler
)

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

prompt = "a serene lake at sunset"
seed = 42
generator = torch.Generator(device="cuda").manual_seed(seed)

schedulers = {
    "DDIM": DDIMScheduler,
    "Euler": EulerDiscreteScheduler,
    "DPM-Solver++": DPMSolverMultistepScheduler,
    "UniPC": UniPCMultistepScheduler,
}

for name, scheduler_class in schedulers.items():
    pipe.scheduler = scheduler_class.from_config(pipe.scheduler.config)

    import time
    start = time.time()

    image = pipe(
        prompt,
        num_inference_steps=20,
        generator=generator
    ).images[0]

    elapsed = time.time() - start

    image.save(f"sunset_{name}.png")
    print(f"{name}: {elapsed:.2f}s")
```

### Example 2: Finding Optimal Steps

```python
# Test different step counts
steps_to_test = [10, 15, 20, 25, 30, 50]

pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config
)

for steps in steps_to_test:
    image = pipe(
        "a mountain landscape",
        num_inference_steps=steps
    ).images[0]

    image.save(f"mountain_steps_{steps}.png")
```

**Observation**: Quality plateaus around 20-25 steps for DPM-Solver++

### Example 3: Scheduler Configuration

```python
# Access scheduler configuration
print(pipe.scheduler.config)

# Common configurations:
scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    solver_order=2,              # Multistep order
    prediction_type="epsilon",   # What model predicts
    thresholding=False,          # Dynamic thresholding
    algorithm_type="dpmsolver++", # DPM variant
)
```

## How Schedulers Work Internally

### Noise Schedule (Beta Schedule)

All schedulers define how noise is distributed across timesteps:

```python
# Linear schedule (DDPM original)
betas = torch.linspace(0.0001, 0.02, 1000)

# Scaled linear (Stable Diffusion default)
betas = torch.linspace(0.0001**0.5, 0.02**0.5, 1000) ** 2

# Cosine schedule (Improved DDPM)
# More noise at early/late steps
```

**File**: `src/diffusers/schedulers/scheduling_ddpm.py:47-89`

### The Step Function

Core of every scheduler:

```python
# Simplified DDPM step
def step(self, model_output, timestep, sample):
    # 1. Predict original clean image
    pred_original = self.predict_original(model_output, timestep, sample)

    # 2. Compute previous sample
    pred_prev_sample = self.compute_prev_sample(
        pred_original, timestep, sample
    )

    # 3. Add noise (if stochastic)
    if timestep > 0:
        noise = torch.randn_like(sample)
        pred_prev_sample += self.get_variance(timestep) ** 0.5 * noise

    return pred_prev_sample
```

**Differences between schedulers**: How they implement steps 1-3

## Scheduler-Specific Tips

### DDIM
- Use `eta=0` for reproducibility
- Increase `eta` for more variation
- Good for image-to-image (deterministic)

### Euler
- Simple and stable
- Good default choice
- Works well with all models

### DPM-Solver++
- Use `solver_order=2` for best balance
- Can go as low as 10 steps
- Excellent for production

### UniPC
- Currently best performance
- May have compatibility issues with some models
- Test before deploying

### LCM
- Only works with LCM models/LoRAs
- Requires 1-8 steps (not more)
- Different guidance scale range (1.0-2.0)

## When to Change Schedulers

### Use DDIM when:
- ✅ Need reproducibility
- ✅ Working with image-to-image
- ✅ Want proven stability

### Use Euler when:
- ✅ Want simplicity
- ✅ Model trained with Euler
- ✅ Need reliable results

### Use DPM-Solver++ when:
- ✅ Speed is critical
- ✅ Production deployment
- ✅ Batch processing

### Use UniPC when:
- ✅ Want absolute best performance
- ✅ Willing to test compatibility
- ✅ Using latest models

### Use LCM when:
- ✅ Real-time generation needed
- ✅ Have LCM models
- ✅ Interactive applications

## Common Pitfalls

### ❌ Wrong: Using too many steps with fast schedulers
```python
# DPM-Solver++ doesn't benefit from 100 steps
image = pipe(prompt, num_inference_steps=100).images[0]  # Wasteful
```

### ✅ Right: Optimal steps for each scheduler
```python
# DPM-Solver++ sweet spot
image = pipe(prompt, num_inference_steps=20).images[0]
```

### ❌ Wrong: Expecting LCM to work with any model
```python
# Will produce poor results without LCM model
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
```

### ✅ Right: Use LCM with compatible models
```python
# Load LCM LoRA first
pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
```

## Next Steps

- **Tutorial 03**: Swapping Schedulers - Practical guide to changing schedulers
- **Tutorial 10**: Diffusion Theory Simplified - Mathematical foundations
- **Reference**: `reference_materials/01_TOP_50_CRITICAL_APIs.md` (Entries #31-45: Schedulers)

## Key Concepts Learned

✅ What schedulers do in diffusion models
✅ Major scheduler types (DDPM, DDIM, Euler, DPM-Solver++, UniPC, LCM)
✅ Speed vs quality trade-offs
✅ When to use each scheduler
✅ How noise schedules work
✅ Optimal step counts for each scheduler

## References

- **Scheduler APIs**: `reference_materials/01_TOP_50_CRITICAL_APIs.md` (Schedulers section)
- **Component Table**: `reference_materials/02_COMPONENT_REFERENCE_TABLE.md` (Scheduler Components)
- **Papers**: `reference_materials/04_THEORETICAL_FOUNDATIONS.md` (Sampling & Scheduling section)
- **DPM-Solver Paper**: https://arxiv.org/abs/2206.00927
- **UniPC Paper**: https://arxiv.org/abs/2302.04867
