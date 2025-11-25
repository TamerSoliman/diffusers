# Tutorial 05: LoRA Loading and Usage

**Level**: Intermediate
**Time**: 20 minutes
**Prerequisites**: Tutorial 01 (Basic Text-to-Image)

## What is LoRA?

**LoRA** (Low-Rank Adaptation) allows fine-tuning diffusion models with minimal parameters:
- **Full model**: ~5GB for Stable Diffusion 1.5
- **LoRA**: ~10-100MB (0.1% of parameters)

**Benefits**:
- Small file sizes (easy sharing)
- Fast loading/swapping
- Combinable (use multiple LoRAs)
- Preserves base model quality

**Paper**: https://arxiv.org/abs/2106.09685
**Implementation**: `src/diffusers/models/lora.py`

## How LoRA Works

### Mathematical Concept

```
Original: W (d × d matrix)
LoRA: W' = W + B × A

Where:
- B: (d × r) matrix
- A: (r × d) matrix
- r: rank (typically 4-64, much smaller than d)
```

**Example**: If d=1024 and r=16:
- Original parameters: 1024 × 1024 = 1,048,576
- LoRA parameters: (1024 × 16) + (16 × 1024) = 32,768 (3% of original)

## Loading LoRA Weights

### Basic Loading

```python
from diffusers import StableDiffusionPipeline
import torch

# Load base model
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load LoRA weights from HuggingFace Hub
pipe.load_lora_weights("sayakpaul/sd-model-finetuned-lora-t4")

# Generate with LoRA
image = pipe("A pokemon with blue eyes").images[0]
```

**File**: `src/diffusers/loaders/lora_pipeline.py:100-300`

### Loading from Local File

```python
# Load from local .safetensors file
pipe.load_lora_weights("/path/to/lora.safetensors")

# Or from directory
pipe.load_lora_weights("/path/to/lora_directory")
```

### Loading Specific Adapter

```python
# Load and assign adapter name
pipe.load_lora_weights(
    "sayakpaul/sd-model-finetuned-lora-t4",
    adapter_name="pokemon"
)
```

## Adjusting LoRA Strength

### Scale Parameter

```python
# Load LoRA
pipe.load_lora_weights("lora_model_id")

# Full strength (default)
image = pipe("a dog").images[0]

# 50% strength
pipe.set_adapters(["default"], adapter_weights=[0.5])
image = pipe("a dog").images[0]

# 150% strength (stronger effect)
pipe.set_adapters(["default"], adapter_weights=[1.5])
image = pipe("a dog").images[0]

# Disable LoRA (strength = 0)
pipe.set_adapters(["default"], adapter_weights=[0.0])
image = pipe("a dog").images[0]  # Base model only
```

**Range**: Typically 0.0 to 2.0
- **0.0**: No LoRA effect (base model)
- **0.5-0.8**: Subtle style transfer
- **1.0**: Full LoRA (default)
- **1.5-2.0**: Exaggerated effect

### Per-Prompt Scaling

```python
# Load LoRA with specific strength for each generation
pipe.load_lora_weights("style_lora")

# Test different strengths
strengths = [0.3, 0.6, 0.9, 1.2]
for strength in strengths:
    pipe.set_adapters(["default"], adapter_weights=[strength])
    image = pipe("a landscape").images[0]
    image.save(f"landscape_strength_{strength}.png")
```

## Combining Multiple LoRAs

### Loading Multiple LoRAs

```python
# Load first LoRA
pipe.load_lora_weights(
    "style_lora_id",
    adapter_name="style"
)

# Load second LoRA
pipe.load_lora_weights(
    "character_lora_id",
    adapter_name="character"
)

# Use both with different weights
pipe.set_adapters(
    ["style", "character"],
    adapter_weights=[0.8, 1.0]
)

# Generate with combined LoRAs
image = pipe("a portrait in anime style").images[0]
```

### Dynamic LoRA Mixing

```python
# Load 3 LoRAs
pipe.load_lora_weights("lora_A", adapter_name="A")
pipe.load_lora_weights("lora_B", adapter_name="B")
pipe.load_lora_weights("lora_C", adapter_name="C")

# Mix with different weights
pipe.set_adapters(
    ["A", "B", "C"],
    adapter_weights=[0.5, 0.7, 0.3]
)

image = pipe("a scene").images[0]
```

### Composition Example

```python
# Artistic style LoRA + Character LoRA + Environmental LoRA
pipe.load_lora_weights("art-style-lora", adapter_name="style")
pipe.load_lora_weights("character-lora", adapter_name="char")
pipe.load_lora_weights("environment-lora", adapter_name="env")

# Balanced composition
pipe.set_adapters(
    ["style", "char", "env"],
    adapter_weights=[0.8, 1.0, 0.6]
)

image = pipe(
    "a character in a forest, artistic style",
    num_inference_steps=30
).images[0]
```

## Fusing LoRA

**Merge LoRA into base model** for slightly faster inference:

```python
# Load LoRA
pipe.load_lora_weights("lora_id")

# Fuse into model weights
pipe.fuse_lora()

# Now LoRA is permanently merged
# Slightly faster (no LoRA overhead)
image = pipe("a dog").images[0]

# Can't adjust strength anymore
```

**Trade-offs**:
- ✅ Faster inference (~5-10%)
- ❌ Can't change LoRA strength
- ❌ Can't easily remove LoRA
- ❌ Can't combine with other LoRAs

### When to Fuse

```python
# Don't fuse: experimental/multiple LoRAs
pipe.load_lora_weights("style_lora")
# Test different strengths
pipe.set_adapters(["default"], adapter_weights=[0.8])

# Do fuse: production with single LoRA at fixed strength
pipe.load_lora_weights("final_style")
pipe.fuse_lora()
# Deploy
```

## Unfusing LoRA

```python
# Fuse LoRA
pipe.fuse_lora()

# Later, unfuse to get base model back
pipe.unfuse_lora()

# Back to base model
image = pipe("a dog").images[0]
```

## Unloading LoRA

```python
# Load LoRA
pipe.load_lora_weights("lora_id", adapter_name="my_lora")

# Use it
image = pipe("test").images[0]

# Unload specific LoRA
pipe.unload_lora_weights("my_lora")

# Or unload all LoRAs
pipe.unload_lora_weights()

# Back to base model
```

## SDXL LoRA

```python
from diffusers import StableDiffusionXLPipeline

# Load SDXL
pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16
).to("cuda")

# Load SDXL LoRA
pipe.load_lora_weights("sdxl_lora_id")

# Generate
image = pipe("a photo", num_inference_steps=30).images[0]
```

## LCM-LoRA (Fast Generation)

**1-4 step generation** with LCM-LoRA:

```python
from diffusers import StableDiffusionPipeline, LCMScheduler

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load LCM-LoRA
pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")

# Switch to LCM scheduler
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

# Generate in 4 steps!
image = pipe(
    "a sunset",
    num_inference_steps=4,
    guidance_scale=1.0  # LCM uses lower guidance
).images[0]
```

**Speed**: ~0.5 seconds per image
**Quality**: Good for real-time applications

## Finding LoRAs

### HuggingFace Hub

```python
# Search on HuggingFace:
# https://huggingface.co/models?other=lora

# Popular LoRAs:
# - Style transfer
# - Character/subject training
# - Concept learning
# - LCM-LoRA (fast generation)
```

### CivitAI

Many community LoRAs available at https://civitai.com

Download .safetensors file and load locally:

```python
pipe.load_lora_weights("/downloads/civitai_lora.safetensors")
```

## Practical Examples

### Example 1: Style Transfer

```python
# Base model
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load style LoRA
pipe.load_lora_weights("watercolor-style-lora")

# Generate with style
image = pipe(
    "a mountain landscape",
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]
```

### Example 2: Character Consistency

```python
# Load character LoRA (trained on specific character)
pipe.load_lora_weights("my-character-lora")

# Generate same character in different scenes
prompts = [
    "character standing in a forest",
    "character sitting at a desk",
    "character running on a beach"
]

for i, prompt in enumerate(prompts):
    image = pipe(prompt).images[0]
    image.save(f"character_scene_{i}.png")
```

### Example 3: Strength Comparison

```python
prompt = "a portrait in artistic style"
pipe.load_lora_weights("artistic-style-lora")

# Test different strengths
for strength in [0.0, 0.3, 0.6, 0.9, 1.2]:
    pipe.set_adapters(["default"], adapter_weights=[strength])

    image = pipe(prompt).images[0]
    image.save(f"style_strength_{strength}.png")
```

## Common Issues

### Issue: LoRA Has No Effect

**Solution**: Check LoRA is loaded and strength > 0

```python
# Verify LoRA is loaded
print(pipe.get_active_adapters())  # Should list your LoRA

# Check strength
pipe.set_adapters(["default"], adapter_weights=[1.0])
```

### Issue: Too Strong Effect

**Solution**: Reduce strength

```python
# Try lower strength
pipe.set_adapters(["default"], adapter_weights=[0.5])
```

### Issue: Multiple LoRAs Conflict

**Solution**: Adjust relative weights

```python
# Balance the weights
pipe.set_adapters(
    ["lora_A", "lora_B"],
    adapter_weights=[0.6, 0.4]  # Try different ratios
)
```

### Issue: SDXL LoRA on SD1.5

**Error**: Architecture mismatch

**Solution**: Use compatible LoRA for your base model

```python
# SD 1.5 LoRAs for SD 1.5 models
# SDXL LoRAs for SDXL models
```

## Best Practices

### ✅ DO:
- Test different strength values
- Start with strength 1.0, then adjust
- Unload LoRAs when not needed
- Use descriptive adapter names
- Verify LoRA compatibility with base model

### ❌ DON'T:
- Mix SD 1.5 and SDXL LoRAs
- Fuse LoRA if you need flexibility
- Use too many LoRAs at once (3-4 max)
- Expect perfect results without tuning

## Advanced: Training Your Own LoRA

See **Tutorial 07: DreamBooth Guide** for training custom LoRAs

Basic command:
```bash
accelerate launch train_dreambooth_lora.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --instance_data_dir="my_images" \
  --output_dir="my_lora" \
  --instance_prompt="a sks dog" \
  --rank=4
```

## Memory Considerations

LoRA adds minimal memory overhead:
- **Storage**: 10-100 MB per LoRA
- **GPU memory**: < 50 MB additional
- **Multiple LoRAs**: Additive (~50 MB each)

```python
# LoRA is memory efficient
base_model = 4 GB
+ 3 LoRAs = 4.15 GB total  # Negligible increase
```

## Next Steps

- **Tutorial 07**: DreamBooth Training - Create custom LoRAs
- **Tutorial 08**: Textual Inversion - Alternative fine-tuning
- **Tutorial 12**: Custom Pipelines - Advanced LoRA usage
- **Reference**: `reference_materials/03_ALGORITHMIC_MECHANISMS.md` (LoRA section)

## Key Concepts Learned

✅ What LoRA is and how it works
✅ Loading LoRA weights (Hub, local files)
✅ Adjusting LoRA strength (0.0-2.0)
✅ Combining multiple LoRAs
✅ Fusing vs unfusing
✅ LCM-LoRA for fast generation
✅ SDXL LoRA compatibility
✅ Best practices and troubleshooting

## References

- **LoRA Implementation**: `src/diffusers/models/lora.py`
- **Loading**: `src/diffusers/loaders/lora_pipeline.py`
- **Algorithm**: `reference_materials/03_ALGORITHMIC_MECHANISMS.md` (LoRA section)
- **Paper**: https://arxiv.org/abs/2106.09685
