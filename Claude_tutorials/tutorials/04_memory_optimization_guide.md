# Tutorial 04: Memory Optimization Guide

**Level**: Intermediate
**Time**: 25 minutes
**Prerequisites**: Tutorial 01 (Basic Text-to-Image)

## Memory Requirements Overview

**Baseline** (Stable Diffusion 1.5, 512×512):
- **FP32**: ~8 GB GPU memory
- **FP16**: ~4 GB GPU memory
- **With optimizations**: ~2 GB GPU memory

**Goal**: Run Stable Diffusion on GPUs with limited VRAM (4GB or less)

## Optimization Techniques Comparison

| Technique | Memory Saving | Speed Impact | Quality Impact |
|-----------|---------------|--------------|----------------|
| FP16 (Half Precision) | 50% | ✅ 2× faster | ⚠️ Negligible |
| Attention Slicing | 30-40% | ❌ 10% slower | ✅ None |
| VAE Slicing | 15-20% | ❌ 5% slower | ✅ None |
| VAE Tiling | Enables high-res | ❌ Slower | ✅ None |
| CPU Offloading (Sequential) | 75% | ❌ 20% slower | ✅ None |
| CPU Offloading (Model) | 60% | ❌ 10% slower | ✅ None |
| xFormers | 40% | ✅ 20% faster | ✅ None |
| Flash Attention | 35% | ✅ 2-4× faster | ✅ None |

## 1. Mixed Precision (FP16/BF16)

### Half Precision (FP16)

**Most important optimization** - do this first!

```python
import torch
from diffusers import StableDiffusionPipeline

# Load in FP16
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16  # 50% memory reduction
)
pipe = pipe.to("cuda")

# Generate
image = pipe("a sunset").images[0]
```

**Memory savings**: ~4 GB → ~2 GB
**Speed improvement**: 2× faster
**Quality loss**: Minimal (< 1% PSNR difference)

### BFloat16 (BF16)

**For newer GPUs** (Ampere/Ada/Hopper):

```python
# BF16 has better numerical stability than FP16
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.bfloat16
).to("cuda")
```

**Advantage**: Less prone to NaN/Inf errors than FP16

### Converting Existing Pipeline

```python
# Load in FP32 first
pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5")

# Convert to FP16
pipe = pipe.to(torch.float16).to("cuda")
```

## 2. Attention Slicing

**Trades compute for memory** - processes attention in chunks

### Enable Attention Slicing

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Enable with automatic slice size
pipe.enable_attention_slicing()

# Or specify slice size manually
pipe.enable_attention_slicing(slice_size=1)  # Most memory efficient

# Disable if needed
pipe.disable_attention_slicing()
```

**How it works**: Instead of computing full attention matrix, processes in smaller chunks

**File**: `src/diffusers/models/attention.py:400-500`

### Slice Size Options

```python
# Auto (recommended)
pipe.enable_attention_slicing("auto")

# Maximum memory savings (slowest)
pipe.enable_attention_slicing(1)

# Balanced
pipe.enable_attention_slicing(2)

# Minimal savings (faster)
pipe.enable_attention_slicing(4)
```

**Memory savings**: 30-40% for high-resolution images

## 3. VAE Slicing

**Decodes latents in chunks** instead of all at once

```python
# Enable VAE slicing
pipe.enable_vae_slicing()

# Disable if needed
pipe.disable_vae_slicing()
```

**When to use**: Generating high-resolution images (>512×512)

**How it works**: VAE decoder processes latent tiles separately

**File**: `src/diffusers/pipelines/pipeline_utils.py:1100-1150`

**Memory savings**: 15-20% during decoding phase

### Example: High Resolution with VAE Slicing

```python
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("cuda")

pipe.enable_vae_slicing()

# Generate 768×768 image
image = pipe(
    "a landscape",
    height=768,
    width=768
).images[0]
```

## 4. VAE Tiling

**For very high resolution** (1024×1024+)

```python
# Enable VAE tiling
pipe.enable_vae_tiling()

# Disable if needed
pipe.disable_vae_tiling()
```

**How it works**: Processes image in overlapping tiles, then blends

**File**: `src/diffusers/models/autoencoders/autoencoder_kl.py:400-500`

**Memory benefit**: Can generate arbitrarily large images

### Example: 2K Image Generation

```python
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("cuda")

pipe.enable_vae_tiling()
pipe.enable_vae_slicing()

# Generate 2048×2048 image
image = pipe(
    "a detailed landscape",
    height=2048,
    width=2048
).images[0]
```

## 5. CPU Offloading

**Move models between CPU and GPU** as needed

### Sequential CPU Offloading

**Most memory efficient** - only one model on GPU at a time

```python
# Enable sequential offloading
pipe.enable_sequential_cpu_offload()

# Now components move: text_encoder → unet → vae
image = pipe("a sunset").images[0]
```

**Execution order**:
1. Text encoder on GPU → CPU
2. UNet on GPU → CPU
3. VAE on GPU → CPU

**Memory savings**: ~75% (can run on 2GB GPU)
**Speed penalty**: ~20% slower (PCIe transfer overhead)

**File**: `src/diffusers/pipelines/pipeline_utils.py:800-900`

### Model CPU Offloading

**Less aggressive** - smarter offloading with hooks

```python
# Enable model offloading
pipe.enable_model_cpu_offload()

# Automatically manages GPU/CPU transfers
image = pipe("a sunset").images[0]
```

**Difference from sequential**:
- Layer-level offloading (not model-level)
- Better pipeline parallelism
- Slightly less memory savings but faster

**Memory savings**: ~60%
**Speed penalty**: ~10% slower

**File**: `src/diffusers/pipelines/pipeline_utils.py:900-1000`

### Comparison

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
)

# Option 1: No offloading (needs ~4GB)
pipe = pipe.to("cuda")

# Option 2: Model offloading (~1.5GB)
pipe.enable_model_cpu_offload()

# Option 3: Sequential offloading (~1GB)
pipe.enable_sequential_cpu_offload()
```

## 6. Memory-Efficient Attention

### PyTorch 2.0+ (Flash Attention)

**Automatic in PyTorch 2.0+** with `scaled_dot_product_attention`

```python
# If PyTorch >= 2.0, this is automatic
pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Verify PyTorch version
import torch
print(f"PyTorch version: {torch.__version__}")
```

**Memory savings**: 35-40%
**Speed improvement**: 2-4× faster attention
**No code changes needed** (automatic)

**File**: `src/diffusers/models/attention_processor.py:150-250` (AttnProcessor2_0)

### xFormers (For PyTorch < 2.0)

```bash
# Install xFormers
pip install xformers
```

```python
# Enable xFormers attention
pipe.enable_xformers_memory_efficient_attention()

# Disable if needed
pipe.disable_xformers_memory_efficient_attention()
```

**Memory savings**: 40%
**Speed improvement**: 20% faster
**Works with**: PyTorch 1.12+

**File**: `src/diffusers/models/attention_processor.py:300-400` (XFormersAttnProcessor)

## 7. Combining Techniques

### Maximum Memory Efficiency

```python
import torch
from diffusers import StableDiffusionPipeline

# Load in FP16
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
)

# Enable all optimizations
pipe.enable_sequential_cpu_offload()  # Most aggressive
pipe.enable_attention_slicing("auto")
pipe.enable_vae_slicing()

# Can now run on ~1.5 GB GPU
image = pipe(
    "a beautiful sunset over mountains",
    num_inference_steps=25
).images[0]
```

**Total memory**: ~1.5 GB
**Speed**: Slower but usable

### Balanced Configuration

```python
# Load in FP16
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Enable moderate optimizations
pipe.enable_attention_slicing("auto")
pipe.enable_vae_slicing()

# If PyTorch 2.0+, Flash Attention is automatic
# Otherwise:
try:
    pipe.enable_xformers_memory_efficient_attention()
except:
    pass

# Good balance: ~2GB memory, fast
image = pipe("a sunset").images[0]
```

### Maximum Speed (Less Memory Optimization)

```python
# FP16 + Flash Attention/xFormers
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Only enable xFormers (if available)
try:
    pipe.enable_xformers_memory_efficient_attention()
except:
    pass  # PyTorch 2.0+ has Flash Attention by default

# Fastest: ~3GB memory
image = pipe("a sunset", num_inference_steps=20).images[0]
```

## 8. Monitoring Memory Usage

### Check GPU Memory

```python
import torch

def print_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"Allocated: {allocated:.2f} GB")
        print(f"Reserved: {reserved:.2f} GB")

# Before generation
print_gpu_memory()

# Generate
image = pipe("a sunset").images[0]

# After generation
print_gpu_memory()
```

### Clear Cache

```python
import torch

# Clear GPU cache
torch.cuda.empty_cache()

# Check memory again
print_gpu_memory()
```

### Benchmark Memory Usage

```python
import torch
from diffusers import StableDiffusionPipeline

def measure_memory(pipe, prompt="a sunset"):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start_mem = torch.cuda.memory_allocated() / 1024**3

    # Generate
    _ = pipe(prompt).images[0]

    peak_mem = torch.cuda.max_memory_allocated() / 1024**3
    current_mem = torch.cuda.memory_allocated() / 1024**3

    print(f"Start: {start_mem:.2f} GB")
    print(f"Peak: {peak_mem:.2f} GB")
    print(f"Final: {current_mem:.2f} GB")
    print(f"Peak usage: {peak_mem - start_mem:.2f} GB")

# Test configurations
configs = {
    "Baseline FP32": lambda: StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda"),
    "FP16": lambda: StableDiffusionPipeline.from_pretrained("sd-v1-5", torch_dtype=torch.float16).to("cuda"),
    "FP16 + Attention Slicing": lambda: enable_optimizations(pipe, ["attention_slicing"]),
}

for name, config in configs.items():
    print(f"\n{name}:")
    pipe = config()
    measure_memory(pipe)
    del pipe
    torch.cuda.empty_cache()
```

## 9. Platform-Specific Optimizations

### Apple Silicon (M1/M2/M3)

```python
import torch
from diffusers import StableDiffusionPipeline

# Use MPS backend
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
)
pipe = pipe.to("mps")

# Enable attention slicing
pipe.enable_attention_slicing()

image = pipe("a sunset").images[0]
```

### AMD GPUs (ROCm)

```python
# Use ROCm
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("cuda")  # ROCm uses "cuda" device string

# Same optimizations apply
pipe.enable_attention_slicing()
```

### CPU-Only Generation

```python
# CPU generation (very slow but works)
pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5")
# Don't use .to("cuda")

# Generate (will take minutes)
image = pipe("a sunset", num_inference_steps=20).images[0]
```

## 10. Advanced: Quantization

### 8-bit Quantization (BitsAndBytes)

```bash
pip install bitsandbytes
```

```python
from diffusers import StableDiffusionPipeline
import torch

# Load with 8-bit quantization
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16,
    load_in_8bit=True  # Experimental
)

# Further 30-40% memory reduction
```

**Warning**: Experimental feature, may affect quality

## Optimization Decision Tree

```
Start: What's your GPU VRAM?

├─ 12GB+
│  └─ Use: FP16 only
│     Memory: ~3.5 GB
│     Speed: Maximum
│
├─ 8GB
│  └─ Use: FP16 + Attention Slicing + VAE Slicing
│     Memory: ~2.5 GB
│     Speed: Fast
│
├─ 6GB
│  └─ Use: FP16 + Attention Slicing + Model CPU Offloading
│     Memory: ~1.8 GB
│     Speed: Medium
│
├─ 4GB
│  └─ Use: FP16 + All Slicing + Sequential CPU Offloading
│     Memory: ~1.5 GB
│     Speed: Slower
│
└─ <4GB
   └─ Use: FP16 + All Optimizations + Consider smaller model
      Memory: ~1.2 GB
      Speed: Slow
```

## Best Practices

### ✅ DO:
- Always use FP16/BF16 (biggest impact)
- Enable attention slicing for high-res
- Use VAE tiling for 1024+ images
- Measure actual memory usage
- Test quality after optimizations

### ❌ DON'T:
- Stack all optimizations if not needed
- Use CPU offloading if you have enough VRAM
- Forget to benchmark memory
- Assume quality is unchanged (test!)

## Troubleshooting

### Issue: Still Running Out of Memory

```python
# Try this aggressive configuration
pipe.enable_sequential_cpu_offload()
pipe.enable_attention_slicing(1)  # Most aggressive
pipe.enable_vae_slicing()
pipe.enable_vae_tiling()

# Reduce resolution
image = pipe(prompt, height=448, width=448).images[0]
```

### Issue: Generation Too Slow

```python
# Disable CPU offloading
pipe.disable_sequential_cpu_offload()

# Use balanced attention slicing
pipe.enable_attention_slicing("auto")  # Not 1

# Reduce inference steps
image = pipe(prompt, num_inference_steps=20).images[0]
```

### Issue: Quality Degradation

```python
# Check if using FP16 caused issues
# Try BF16 instead
pipe = pipe.to(torch.bfloat16)

# Or disable attention slicing
pipe.disable_attention_slicing()
```

## Next Steps

- **Tutorial 06**: Attention Optimization - Deep dive into attention backends
- **Tutorial 26**: Quantization Guide - Further compression techniques
- **Tutorial 25**: Production Optimization - Deployment best practices
- **Reference**: `reference_materials/03_ALGORITHMIC_MECHANISMS.md` (Memory Offloading section)

## Key Concepts Learned

✅ Mixed precision (FP16/BF16) - 50% memory savings
✅ Attention slicing - 30-40% savings
✅ VAE slicing and tiling - enables high-res
✅ CPU offloading - 60-75% savings
✅ Memory-efficient attention (Flash/xFormers)
✅ Combining techniques effectively
✅ Monitoring and benchmarking
✅ Platform-specific optimizations

## References

- **Memory Techniques**: `reference_materials/03_ALGORITHMIC_MECHANISMS.md` (Memory Offloading section)
- **Attention Optimization**: `reference_materials/03_ALGORITHMIC_MECHANISMS.md` (Attention section)
- **Pipeline Methods**: `reference_materials/01_TOP_50_CRITICAL_APIs.md` (Entry #1: DiffusionPipeline)
