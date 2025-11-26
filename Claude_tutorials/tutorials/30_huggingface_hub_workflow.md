# Tutorial 30: HuggingFace Hub Workflow

**Level**: Beginner to Intermediate
**Time**: 20 minutes
**Prerequisites**: Tutorial 01

## HuggingFace Hub Overview

**Hub** hosts models, datasets, and demos.

## Loading from Hub

```python
from diffusers import StableDiffusionPipeline

# Load by model ID
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5"
).to("cuda")

# Load user models
pipe = StableDiffusionPipeline.from_pretrained(
    "username/model-name"
).to("cuda")
```

## Saving to Hub

```bash
# Login
huggingface-cli login
```

```python
# Save pipeline to Hub
pipe.push_to_hub("username/my-model")

# Or save component
pipe.unet.push_to_hub("username/my-unet")
```

## Loading Specific Files

```python
from huggingface_hub import hf_hub_download

# Download single file
file_path = hf_hub_download(
    repo_id="username/model",
    filename="model.safetensors"
)

# Use it
pipe.load_lora_weights(file_path)
```

## Private Models

```python
# Load private model
pipe = StableDiffusionPipeline.from_pretrained(
    "username/private-model",
    use_auth_token=True
).to("cuda")
```

## Model Cards

Create `README.md` in your repo:

```markdown
---
license: creativeml-openrail-m
tags:
- stable-diffusion
- text-to-image
---

# My Model

Description of your model, usage examples, etc.
```

## Sharing LoRA

```python
# Save LoRA
pipe.save_lora_weights("my_lora")

# Upload
from huggingface_hub import HfApi

api = HfApi()
api.upload_folder(
    folder_path="my_lora",
    repo_id="username/my-lora",
    repo_type="model"
)

# Others can load
pipe.load_lora_weights("username/my-lora")
```

## Datasets

```python
from datasets import load_dataset

dataset = load_dataset("username/my-dataset")
```

## Best Practices

### ✅ DO:
- Write clear model cards
- Tag models properly
- Use meaningful repo names
- Test before uploading

### ❌ DON'T:
- Upload without testing
- Forget license information
- Upload copyrighted content

## Key Concepts

✅ Hub hosts models, datasets, spaces
✅ from_pretrained loads from Hub
✅ push_to_hub uploads models
✅ Private repos supported
✅ Model cards for documentation

## References

- **Hub**: https://huggingface.co
- **Docs**: https://huggingface.co/docs/hub
- **API**: https://huggingface.co/docs/huggingface_hub
