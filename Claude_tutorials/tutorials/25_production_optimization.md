# Tutorial 25: Production Inference Optimization

**Level**: Advanced
**Time**: 25 minutes
**Prerequisites**: Tutorial 04 (Memory Optimization), Tutorial 06 (Attention)

## Production Optimization Checklist

### 1. Use Optimal Precision

```python
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16,  # FP16
    variant="fp16"
).to("cuda")
```

### 2. Enable Flash Attention

```python
# Automatic in PyTorch 2.0+
# Or:
pipe.enable_xformers_memory_efficient_attention()
```

### 3. Use Fast Scheduler

```python
from diffusers import DPMSolverMultistepScheduler

pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config
)

# Generate in 20 steps instead of 50
image = pipe(prompt, num_inference_steps=20).images[0]
```

### 4. Compile with PyTorch 2.0+

```python
pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead")
# ~30% speedup after warmup
```

### 5. Batch Processing

```python
prompts = ["prompt1", "prompt2", "prompt3", "prompt4"]
images = pipe(prompts, num_inference_steps=20).images
# 4× faster than sequential
```

### 6. CPU Offloading (if needed)

```python
pipe.enable_model_cpu_offload()
# Or sequential for max memory savings
pipe.enable_sequential_cpu_offload()
```

### 7. VAE Optimizations

```python
pipe.enable_vae_slicing()
pipe.enable_vae_tiling()  # For >1024 resolution
```

## Complete Production Setup

```python
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# Load with optimizations
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True
).to("cuda")

# Fast scheduler
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# Enable optimizations
pipe.enable_xformers_memory_efficient_attention()
pipe.enable_vae_slicing()

# Compile (PyTorch 2.0+)
if torch.__version__ >= "2.0":
    pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead")

# Warmup
_ = pipe("warmup", num_inference_steps=1)

# Production generation
def generate(prompt):
    return pipe(prompt, num_inference_steps=20).images[0]
```

## Benchmarking

```python
import time

def benchmark(pipe, prompt, num_runs=10):
    # Warmup
    _ = pipe(prompt, num_inference_steps=20)
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.time()
        _ = pipe(prompt, num_inference_steps=20).images[0]
        torch.cuda.synchronize()
        times.append(time.time() - start)
    
    avg_time = sum(times) / len(times)
    print(f"Average: {avg_time:.2f}s")
    print(f"Images/sec: {1/avg_time:.2f}")
```

## Caching

```python
# Cache compiled model
torch.save(pipe.unet.state_dict(), "compiled_unet.pt")

# Load cached
pipe.unet.load_state_dict(torch.load("compiled_unet.pt"))
```

## Best Practices

### ✅ DO:
- Use FP16
- Enable Flash Attention/xFormers
- Use fast schedulers (DPM++, UniPC)
- Compile with PyTorch 2.0+
- Batch when possible
- Warmup before benchmarking

### ❌ DON'T:
- Use FP32 in production
- Use slow schedulers (DDPM)
- Generate one-by-one if batching possible
- Skip compilation on PyTorch 2.0+

## Performance Targets

**SD 1.5, 512×512, RTX 3090**:
- Baseline: ~4s
- With optimizations: ~1.5s
- With compilation: ~1s

## Key Concepts

✅ FP16 + Flash Attention = 2× faster
✅ Fast schedulers: 20 steps vs 50
✅ PyTorch compilation: +30% speedup
✅ Batching: N× faster for N images
✅ Warmup before production
✅ Monitor and benchmark

## References

- **Tutorial 04**: Memory Optimization
- **Tutorial 06**: Attention Optimization
- **Tutorial 02**: Schedulers
