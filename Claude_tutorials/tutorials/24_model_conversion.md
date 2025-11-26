# Tutorial 24: Model Conversion

**Level**: Intermediate
**Time**: 20 minutes
**Prerequisites**: Tutorial 01

## Converting from Other Formats

### From CompVis/Automatic1111 (.ckpt/.safetensors)

```python
from diffusers import StableDiffusionPipeline

# Convert .ckpt checkpoint
pipe = StableDiffusionPipeline.from_single_file(
    "path/to/model.ckpt",
    torch_dtype=torch.float16
).to("cuda")

# Convert .safetensors
pipe = StableDiffusionPipeline.from_single_file(
    "path/to/model.safetensors",
    torch_dtype=torch.float16
).to("cuda")

# Save in Diffusers format
pipe.save_pretrained("converted_model")
```

**File**: `src/diffusers/pipelines/stable_diffusion/convert_from_ckpt.py`

### From ONNX

```python
from diffusers import OnnxStableDiffusionPipeline

pipe = OnnxStableDiffusionPipeline.from_pretrained(
    "path/to/onnx_model",
    provider="CUDAExecutionProvider"
)
```

### To ONNX

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5")

# Export to ONNX
pipe.to("cpu")
pipe.save_pretrained(
    "onnx_model",
    export=True,
    opset=14
)
```

## Converting LoRA

### From Kohya SS

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Load Kohya LoRA
pipe.load_lora_weights("path/to/kohya_lora.safetensors")
```

### Convert and Save

```python
# Load and convert
pipe.load_lora_weights("kohya_lora.safetensors")

# Save in Diffusers format
pipe.save_lora_weights("diffusers_lora", safe_serialization=True)
```

## Conversion Script

```bash
# CLI tool
python scripts/convert_original_stable_diffusion_to_diffusers.py \
    --checkpoint_path model.ckpt \
    --dump_path converted_model \
    --from_safetensors
```

**File**: `scripts/convert_original_stable_diffusion_to_diffusers.py`

## Best Practices

### ✅ DO:
- Use from_single_file for one-time conversion
- Save in Diffusers format for reuse
- Verify converted model works

### ❌ DON'T:
- Convert repeatedly (convert once, save)
- Mix incompatible formats

## Key Concepts

✅ from_single_file for .ckpt/.safetensors
✅ Conversion script available
✅ LoRA conversion supported
✅ ONNX export/import

## References

- **Conversion Script**: `scripts/convert_original_stable_diffusion_to_diffusers.py`
- **from_single_file**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py`
