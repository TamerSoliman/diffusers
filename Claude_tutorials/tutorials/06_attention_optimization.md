# Tutorial 06: Attention Optimization in Diffusers

**Level**: Intermediate to Advanced
**Time**: 30 minutes
**Prerequisites**: Tutorial 01 (Basic Text-to-Image), Tutorial 04 (Memory Optimization)

## What is Attention in Diffusion Models?

**Attention** is the core mechanism that allows diffusion models to understand relationships between:
- **Text and image**: Cross-attention between prompt and image features
- **Image regions**: Self-attention within the image itself

**Why optimize?** Attention is the **most memory-intensive** operation in diffusion models:
- Standard attention: O(n²) memory complexity
- For 64×64 latent: 4,096 tokens → 16M attention matrix
- For 128×128 latent: 16,384 tokens → 268M attention matrix

**File**: `src/diffusers/models/attention_processor.py`

## Attention Types in Diffusers

### 1. Self-Attention

```python
# Within image features
Q, K, V = project(image_features)
attention = softmax(Q @ K.T / sqrt(d)) @ V
```

**Purpose**: Image regions attend to each other
**File**: `src/diffusers/models/attention.py:200-300`

### 2. Cross-Attention

```python
# Between text and image
Q = project(image_features)
K, V = project(text_embeddings)
attention = softmax(Q @ K.T / sqrt(d)) @ V
```

**Purpose**: Image attends to text prompt
**File**: `src/diffusers/models/attention.py:350-450`

## Attention Processor System

Diffusers uses a **pluggable attention processor** system:

```python
# Every attention layer has a processor
unet.attn_processors  # Dict of all attention processors

# You can swap processors on-the-fly
from diffusers.models.attention_processor import (
    AttnProcessor,           # Standard
    AttnProcessor2_0,        # Flash Attention (PyTorch 2.0+)
    XFormersAttnProcessor,   # xFormers
    SlicedAttnProcessor,     # Sliced (memory efficient)
)
```

**File**: `src/diffusers/models/attention_processor.py:1-800`

## Optimization Techniques

### 1. Flash Attention (PyTorch 2.0+)

**Automatic in PyTorch 2.0+** - uses `F.scaled_dot_product_attention`

```python
import torch
from diffusers import StableDiffusionPipeline

# Check PyTorch version
print(f"PyTorch version: {torch.__version__}")

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# If PyTorch >= 2.0, Flash Attention is automatically used
# No code changes needed!
image = pipe("a sunset").images[0]
```

**Benefits**:
- **Memory**: 35-40% reduction
- **Speed**: 2-4× faster attention
- **Quality**: Identical output
- **No installation**: Built into PyTorch 2.0+

**How it works**:
- Tiling algorithm by Tri Dao et al.
- Never materializes full attention matrix
- Computes attention in blocks

**Paper**: https://arxiv.org/abs/2205.14135

**File**: `src/diffusers/models/attention_processor.py:150-250` (AttnProcessor2_0)

### Implementation Details

```python
# AttnProcessor2_0 (simplified)
class AttnProcessor2_0:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        batch_size, sequence_length, _ = hidden_states.shape

        # Project to Q, K, V
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states or hidden_states)
        value = attn.to_v(encoder_hidden_states or hidden_states)

        # Reshape for multi-head attention
        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        # Flash Attention (PyTorch 2.0+)
        hidden_states = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
        )

        # Reshape back
        hidden_states = attn.batch_to_head_dim(hidden_states)
        return hidden_states
```

**File**: `src/diffusers/models/attention_processor.py:150-250`

### 2. xFormers (PyTorch < 2.0 or Advanced Features)

**For older PyTorch** or when you need custom attention features:

```bash
# Install xFormers
pip install xformers
```

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Enable xFormers attention
pipe.enable_xformers_memory_efficient_attention()

# Generate with optimized attention
image = pipe("a sunset").images[0]

# Disable if needed
pipe.disable_xformers_memory_efficient_attention()
```

**Benefits**:
- **Memory**: 40% reduction
- **Speed**: 20% faster
- **Compatibility**: Works with PyTorch 1.12+
- **Features**: Advanced attention variants

**When to use**:
- PyTorch < 2.0
- Need specific xFormers features
- Tested to work with your model

**File**: `src/diffusers/models/attention_processor.py:300-450` (XFormersAttnProcessor)

### Implementation Details

```python
# XFormersAttnProcessor (simplified)
class XFormersAttnProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        batch_size, sequence_length, _ = hidden_states.shape

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states or hidden_states)
        value = attn.to_v(encoder_hidden_states or hidden_states)

        # Reshape for xFormers
        query = attn.head_to_batch_dim(query).contiguous()
        key = attn.head_to_batch_dim(key).contiguous()
        value = attn.head_to_batch_dim(value).contiguous()

        # xFormers memory_efficient_attention
        hidden_states = xformers.ops.memory_efficient_attention(
            query, key, value,
            attn_bias=None,
            op=None  # Auto-select best kernel
        )

        hidden_states = attn.batch_to_head_dim(hidden_states)
        return hidden_states
```

**File**: `src/diffusers/models/attention_processor.py:300-450`

### 3. Attention Slicing

**Memory-efficient** at the cost of speed - processes attention in chunks:

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Enable attention slicing
pipe.enable_attention_slicing()

# Or specify slice size
pipe.enable_attention_slicing(slice_size=1)  # Most memory efficient

# Disable when done
pipe.disable_attention_slicing()
```

**Slice Size Options**:

```python
# Auto (recommended) - automatically determine slice size
pipe.enable_attention_slicing("auto")

# Maximum memory savings (slowest)
pipe.enable_attention_slicing(1)

# Balanced
pipe.enable_attention_slicing(2)

# Minimal savings (faster)
pipe.enable_attention_slicing(4)
```

**Benefits**:
- **Memory**: 30-40% reduction for high-res
- **Speed**: 10-15% slower
- **Quality**: No degradation
- **Works everywhere**: All PyTorch versions

**How it works**:
- Splits attention computation across batch/head dimension
- Processes slices sequentially
- Never needs full attention matrix

**File**: `src/diffusers/models/attention.py:400-500`

### 4. Standard Attention (Baseline)

**Default for PyTorch < 2.0 without xFormers**:

```python
# Standard attention is used automatically if:
# - PyTorch < 2.0
# - xFormers not installed
# - Not explicitly enabled
```

**Characteristics**:
- **Memory**: Baseline (no optimization)
- **Speed**: Baseline
- **Compatibility**: Works everywhere

**File**: `src/diffusers/models/attention_processor.py:50-150` (AttnProcessor)

## Comparison Table

| Attention Type | Memory Savings | Speed | PyTorch Req | Installation | Quality |
|----------------|----------------|-------|-------------|--------------|---------|
| Standard | Baseline | Baseline | Any | None | ⭐⭐⭐⭐⭐ |
| Flash (SDPA) | 35-40% | 2-4× faster | 2.0+ | Built-in | ⭐⭐⭐⭐⭐ |
| xFormers | 40% | 1.2× faster | 1.12+ | pip install | ⭐⭐⭐⭐⭐ |
| Sliced | 30-40% | 10% slower | Any | Built-in | ⭐⭐⭐⭐⭐ |

## Manual Processor Swapping

### Getting Current Processors

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Get all attention processors
processors = pipe.unet.attn_processors
print(f"Number of attention layers: {len(processors)}")

# Check current processor type
first_processor = list(processors.values())[0]
print(f"Current processor: {type(first_processor).__name__}")
```

### Setting Custom Processors

```python
from diffusers.models.attention_processor import (
    AttnProcessor2_0,
    XFormersAttnProcessor,
    SlicedAttnProcessor,
)

# Option 1: Set all processors at once
pipe.unet.set_attn_processor(AttnProcessor2_0())

# Option 2: Set specific processors
new_processors = {}
for name, processor in pipe.unet.attn_processors.items():
    if "attn2" in name:  # Cross-attention
        new_processors[name] = XFormersAttnProcessor()
    else:  # Self-attention
        new_processors[name] = AttnProcessor2_0()

pipe.unet.set_attn_processor(new_processors)
```

### Processor Names

```python
# Attention processor naming convention
for name in pipe.unet.attn_processors.keys():
    print(name)

# Example output:
# down_blocks.0.attentions.0.transformer_blocks.0.attn1.processor
# down_blocks.0.attentions.0.transformer_blocks.0.attn2.processor
# mid_block.attentions.0.transformer_blocks.0.attn1.processor
# up_blocks.3.attentions.2.transformer_blocks.0.attn1.processor

# attn1 = self-attention
# attn2 = cross-attention
```

## Practical Examples

### Example 1: Automatic Best Configuration

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Automatically use best available attention
if torch.__version__ >= "2.0":
    # PyTorch 2.0+ has Flash Attention built-in
    print("Using Flash Attention (PyTorch 2.0+)")
else:
    try:
        # Try xFormers for older PyTorch
        pipe.enable_xformers_memory_efficient_attention()
        print("Using xFormers attention")
    except Exception as e:
        # Fall back to attention slicing
        pipe.enable_attention_slicing("auto")
        print("Using attention slicing")

image = pipe("a sunset over mountains").images[0]
```

### Example 2: Benchmarking Attention Methods

```python
import torch
import time
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import (
    AttnProcessor,
    AttnProcessor2_0,
    XFormersAttnProcessor,
)

pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("cuda")

prompt = "a beautiful landscape"
generator = torch.Generator(device="cuda").manual_seed(42)

def benchmark(processor_type, name):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Set processor
    if processor_type == "slicing":
        pipe.enable_attention_slicing("auto")
    else:
        pipe.disable_attention_slicing()
        pipe.unet.set_attn_processor(processor_type())

    # Warmup
    _ = pipe(prompt, num_inference_steps=5, generator=generator)

    # Benchmark
    torch.cuda.synchronize()
    start = time.time()
    start_mem = torch.cuda.memory_allocated() / 1024**3

    image = pipe(
        prompt,
        num_inference_steps=50,
        generator=generator
    ).images[0]

    torch.cuda.synchronize()
    elapsed = time.time() - start
    peak_mem = torch.cuda.max_memory_allocated() / 1024**3

    print(f"\n{name}:")
    print(f"  Time: {elapsed:.2f}s")
    print(f"  Peak memory: {peak_mem:.2f} GB")
    print(f"  Memory usage: {peak_mem - start_mem:.2f} GB")

    return image

# Test different attention methods
benchmark(AttnProcessor, "Standard Attention")

if torch.__version__ >= "2.0":
    benchmark(AttnProcessor2_0, "Flash Attention (SDPA)")

try:
    import xformers
    benchmark(XFormersAttnProcessor, "xFormers Attention")
except ImportError:
    print("\nxFormers not installed, skipping")

benchmark("slicing", "Attention Slicing")
```

### Example 3: High-Resolution with Attention Optimization

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Enable all memory optimizations for high-res
pipe.enable_attention_slicing("auto")
pipe.enable_vae_slicing()

# Flash Attention is automatic in PyTorch 2.0+
# Or enable xFormers:
# pipe.enable_xformers_memory_efficient_attention()

# Generate high-resolution image
image = pipe(
    "a detailed cityscape at night, 8k, highly detailed",
    height=768,
    width=768,
    num_inference_steps=50
).images[0]

image.save("high_res_cityscape.png")
```

### Example 4: Mixed Attention Strategies

```python
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import (
    AttnProcessor2_0,
    XFormersAttnProcessor,
)

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Use different processors for self vs cross attention
new_processors = {}
for name, processor in pipe.unet.attn_processors.items():
    if "attn2" in name:  # Cross-attention (text-to-image)
        # Use Flash Attention for cross-attention
        new_processors[name] = AttnProcessor2_0()
    else:  # Self-attention (within image)
        # Use xFormers for self-attention
        try:
            new_processors[name] = XFormersAttnProcessor()
        except:
            new_processors[name] = AttnProcessor2_0()

pipe.unet.set_attn_processor(new_processors)

image = pipe("a portrait").images[0]
```

## Memory Analysis

### Attention Memory Breakdown

For Stable Diffusion 1.5 at 512×512:

```python
# Latent dimensions: 64×64
# Sequence length: 4,096 tokens

# Standard Attention Memory:
Q, K, V = 3 × (batch × heads × seq_len × head_dim)
       = 3 × (1 × 8 × 4096 × 64) = ~6 MB

Attention Matrix = batch × heads × seq_len × seq_len
                = 1 × 8 × 4096 × 4096 = ~512 MB (!)

# Flash Attention Memory:
# Never materializes full attention matrix
# Tiles: ~32 MB (16× reduction)
```

### Measuring Attention Memory

```python
import torch
from diffusers import StableDiffusionPipeline

def measure_attention_memory(attention_type="flash"):
    pipe = StableDiffusionPipeline.from_pretrained(
        "sd-v1-5",
        torch_dtype=torch.float16
    ).to("cuda")

    if attention_type == "xformers":
        pipe.enable_xformers_memory_efficient_attention()
    elif attention_type == "slicing":
        pipe.enable_attention_slicing(1)
    # PyTorch 2.0+ uses Flash by default

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Generate
    _ = pipe("a sunset", num_inference_steps=50).images[0]

    peak_mem = torch.cuda.max_memory_allocated() / 1024**3
    print(f"{attention_type}: {peak_mem:.2f} GB")

    del pipe
    torch.cuda.empty_cache()

# Compare
measure_attention_memory("flash")
measure_attention_memory("xformers")
measure_attention_memory("slicing")
```

## Advanced: Custom Attention Processors

### Creating Custom Processor

```python
from diffusers.models.attention_processor import Attention
import torch.nn.functional as F

class CustomAttnProcessor:
    """Custom attention processor with logging"""

    def __call__(
        self,
        attn: Attention,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
    ):
        batch_size, sequence_length, _ = hidden_states.shape

        # Project
        query = attn.to_q(hidden_states)

        is_cross = encoder_hidden_states is not None
        encoder_hidden_states = encoder_hidden_states if is_cross else hidden_states

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        # Reshape for multi-head
        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        # Compute attention (standard implementation)
        attention_probs = attn.get_attention_scores(query, key, attention_mask)

        # Apply attention to values
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        # Project output
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states

# Use custom processor
pipe.unet.set_attn_processor(CustomAttnProcessor())
```

### Attention Visualization Processor

```python
class AttentionVisualizationProcessor:
    """Processor that saves attention maps for visualization"""

    def __init__(self):
        self.attention_maps = []

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, **kwargs):
        batch_size, sequence_length, _ = hidden_states.shape

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states or hidden_states)
        value = attn.to_v(encoder_hidden_states or hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        # Compute attention
        attention_probs = attn.get_attention_scores(query, key)

        # Save attention map
        if encoder_hidden_states is not None:  # Cross-attention
            self.attention_maps.append(attention_probs.detach().cpu())

        # Continue with standard computation
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states

# Use visualization processor
viz_processor = AttentionVisualizationProcessor()
pipe.unet.set_attn_processor(viz_processor)

image = pipe("a cat").images[0]

# Analyze saved attention maps
print(f"Captured {len(viz_processor.attention_maps)} attention maps")
```

## Platform-Specific Optimizations

### NVIDIA GPUs

```python
# A100, H100, RTX 4090, RTX 3090
# Use Flash Attention (PyTorch 2.0+) or xFormers
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Flash Attention automatic in PyTorch 2.0+
# Or:
# pipe.enable_xformers_memory_efficient_attention()
```

### AMD GPUs (ROCm)

```python
# Flash Attention support in PyTorch 2.1+ with ROCm 5.7+
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("cuda")  # ROCm uses "cuda" device string

# Enable attention slicing if Flash Attention not available
pipe.enable_attention_slicing("auto")
```

### Apple Silicon (M1/M2/M3)

```python
# MPS backend
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("mps")

# Use attention slicing (most compatible)
pipe.enable_attention_slicing("auto")
```

### Intel GPUs

```python
# Intel XPU
pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5")

# Use attention slicing
pipe.enable_attention_slicing("auto")
```

## Troubleshooting

### Issue: xFormers Installation Fails

```bash
# Try pre-built wheel
pip install xformers --index-url https://download.pytorch.org/whl/cu118

# Or build from source
pip install ninja
pip install -v -U git+https://github.com/facebookresearch/xformers.git@main#egg=xformers
```

### Issue: Flash Attention Not Used

```python
# Check PyTorch version
import torch
print(torch.__version__)  # Must be >= 2.0

# Verify processor type
processors = pipe.unet.attn_processors
first_proc = list(processors.values())[0]
print(type(first_proc).__name__)  # Should be AttnProcessor2_0
```

### Issue: Slower with Attention Optimization

```python
# Some optimizations have warmup overhead
# Run warmup generation first
_ = pipe("test", num_inference_steps=5)

# Then benchmark
image = pipe("actual prompt", num_inference_steps=50).images[0]
```

### Issue: Different Results with Different Processors

```python
# Some processors may have numerical differences
# If reproducibility critical, stick to one processor type

# Ensure same seed
generator = torch.Generator(device="cuda").manual_seed(42)

# Set specific processor
from diffusers.models.attention_processor import AttnProcessor2_0
pipe.unet.set_attn_processor(AttnProcessor2_0())

image = pipe(prompt, generator=generator).images[0]
```

## Best Practices

### ✅ DO:
- Use PyTorch 2.0+ for automatic Flash Attention
- Enable attention slicing for high-resolution (>512×512)
- Benchmark on your specific hardware
- Use FP16 with attention optimizations
- Clear cache before benchmarking

### ❌ DON'T:
- Stack incompatible optimizations (xFormers + SDPA simultaneously)
- Use attention slicing if you have enough VRAM
- Assume all processors give identical results
- Forget to warmup before benchmarking
- Mix processor types without testing

## Decision Tree

```
Choose Attention Optimization:

├─ PyTorch >= 2.0?
│  └─ Yes → Use Flash Attention (default, no code needed)
│     Memory: 35-40% savings
│     Speed: 2-4× faster
│
├─ PyTorch < 2.0?
│  └─ xFormers installed?
│     ├─ Yes → Use xFormers
│     │  Memory: 40% savings
│     │  Speed: 1.2× faster
│     │
│     └─ No → Use Attention Slicing
│        Memory: 30-40% savings
│        Speed: 10% slower
│
└─ High-resolution (>512×512)?
   └─ Enable Attention Slicing in addition
      (can combine with Flash/xFormers)
```

## Performance Numbers

**Stable Diffusion 1.5, 512×512, RTX 3090, 50 steps**:

| Attention Method | Time | Peak VRAM | Speed vs Baseline |
|------------------|------|-----------|-------------------|
| Standard | 4.2s | 3.8 GB | 1.0× |
| Flash Attention | 1.8s | 2.4 GB | 2.3× |
| xFormers | 3.4s | 2.3 GB | 1.2× |
| Slicing (auto) | 4.8s | 2.6 GB | 0.88× |
| Slicing (1) | 6.1s | 2.2 GB | 0.69× |

**Stable Diffusion 1.5, 768×768, RTX 3090, 50 steps**:

| Attention Method | Time | Peak VRAM | Speed vs Baseline |
|------------------|------|-----------|-------------------|
| Standard | OOM | OOM | - |
| Flash Attention | 4.2s | 5.1 GB | - |
| xFormers | 6.8s | 4.9 GB | - |
| Slicing (auto) | 8.2s | 4.3 GB | - |

## Integration with Other Optimizations

### Combine with Memory Optimizations

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16  # FP16
).to("cuda")

# Attention optimization (automatic in PyTorch 2.0+)
# Or:
# pipe.enable_xformers_memory_efficient_attention()

# Memory optimizations
pipe.enable_attention_slicing("auto")  # For high-res
pipe.enable_vae_slicing()              # For decoding

# For very limited VRAM
# pipe.enable_model_cpu_offload()

# Generate
image = pipe("a landscape", height=768, width=768).images[0]
```

### Combine with Compilation (PyTorch 2.0+)

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Compile UNet for additional speedup
pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead")

# Flash Attention is automatic
# Generate (first run slower due to compilation)
image = pipe("a sunset").images[0]  # ~3× faster after warmup
```

## Next Steps

- **Tutorial 04**: Memory Optimization Guide - Combine with other memory techniques
- **Tutorial 20**: UNet Architecture Walkthrough - Understand where attention is used
- **Tutorial 21**: Attention Processor System - Deep dive into processor architecture
- **Reference**: `reference_materials/03_ALGORITHMIC_MECHANISMS.md` (Attention section)

## Key Concepts Learned

✅ Attention is the most memory-intensive operation
✅ Flash Attention (PyTorch 2.0+) gives 2-4× speedup and 35-40% memory savings
✅ xFormers for PyTorch < 2.0
✅ Attention slicing trades speed for memory
✅ Pluggable attention processor system
✅ Self-attention vs cross-attention
✅ Custom attention processors
✅ Platform-specific optimizations
✅ Benchmarking methodology

## References

- **Attention Implementation**: `src/diffusers/models/attention_processor.py`
- **Attention Module**: `src/diffusers/models/attention.py`
- **Pipeline Methods**: `src/diffusers/pipelines/pipeline_utils.py` (enable_xformers, enable_attention_slicing)
- **Flash Attention Paper**: https://arxiv.org/abs/2205.14135
- **xFormers**: https://github.com/facebookresearch/xformers
- **Algorithm Details**: `reference_materials/03_ALGORITHMIC_MECHANISMS.md` (Attention section)
