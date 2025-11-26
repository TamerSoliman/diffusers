# Tutorial 26: Quantization Guide

**Level**: Advanced
**Time**: 20 minutes
**Prerequisites**: Tutorial 04 (Memory Optimization)

## What is Quantization?

**Quantization** reduces model precision for:
- **Lower memory usage**
- **Faster inference**
- **Minimal quality loss**

**Typical**: FP16 (16-bit) → INT8 (8-bit) or INT4 (4-bit)

## BitsAndBytes Integration

### 8-bit Quantization

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16,
    load_in_8bit=True  # Quantize to 8-bit
)

# 30-40% memory reduction
image = pipe("a sunset").images[0]
```

### 4-bit Quantization (NF4)

```python
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4"
)

pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    quantization_config=quantization_config
)

# 50-60% memory reduction
```

## Trade-offs

| Precision | Memory | Speed | Quality |
|-----------|--------|-------|---------|
| FP32 | Baseline | Baseline | ⭐⭐⭐⭐⭐ |
| FP16 | -50% | +2× | ⭐⭐⭐⭐⭐ |
| INT8 | -75% | +1.2× | ⭐⭐⭐⭐ |
| INT4 | -87.5% | +1.5× | ⭐⭐⭐ |

## ONNX Quantization

```python
from optimum.onnxruntime import ORTStableDiffusionPipeline

# Load and quantize
pipe = ORTStableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    export=True
)

# Run optimized
image = pipe("a cat").images[0]
```

## Best Practices

### ✅ DO:
- Test quality after quantization
- Use 8-bit for production (good balance)
- Benchmark speed improvements

### ❌ DON'T:
- Use 4-bit if quality is critical
- Quantize VAE (minimal gains)
- Skip quality validation

## Key Concepts

✅ Quantization reduces precision
✅ 8-bit: 30-40% memory savings
✅ 4-bit: 50-60% memory savings
✅ Trade-off: memory vs quality
✅ bitsandbytes for easy quantization

## References

- **bitsandbytes**: https://github.com/TimDettmers/bitsandbytes
- **Optimum**: https://huggingface.co/docs/optimum
