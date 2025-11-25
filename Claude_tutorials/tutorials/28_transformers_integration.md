# Tutorial 28: Transformers Library Integration

**Level**: Intermediate
**Time**: 20 minutes
**Prerequisites**: Tutorial 01, Tutorial 11

## Transformers Components

Diffusers uses **transformers** for text encoding.

## Text Encoders

### CLIP Text Encoder

```python
from transformers import CLIPTextModel, CLIPTokenizer

tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")

# Tokenize
inputs = tokenizer("a cat", return_tensors="pt")

# Encode
outputs = text_encoder(**inputs)
text_embeddings = outputs.last_hidden_state  # [1, 77, 768]
```

### SDXL Dual Encoders

```python
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

# CLIP-L
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")

# OpenCLIP
tokenizer_2 = CLIPTokenizer.from_pretrained("laion/CLIP-ViT-bigG-14-laion2B-39B-b160k")
text_encoder_2 = CLIPTextModelWithProjection.from_pretrained("laion/CLIP-ViT-bigG-14-laion2B-39B-b160k")
```

## Swapping Text Encoders

```python
from diffusers import StableDiffusionPipeline
from transformers import CLIPTextModel

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Load custom text encoder
custom_encoder = CLIPTextModel.from_pretrained("custom-encoder")

# Replace
pipe.text_encoder = custom_encoder

# Generate
image = pipe("a sunset").images[0]
```

## Feature Extractor

For safety checker:

```python
from transformers import CLIPImageProcessor

feature_extractor = CLIPImageProcessor.from_pretrained(
    "openai/clip-vit-large-patch14"
)

# Preprocess image
inputs = feature_extractor(images=image, return_tensors="pt")
```

## Best Practices

### ✅ DO:
- Understand text encoder role
- Use correct encoder for model (SD 1.5 vs SDXL)
- Check compatibility when swapping

### ❌ DON'T:
- Mix incompatible encoders
- Modify encoder architecture without retraining

## Key Concepts

✅ CLIP text encoder for SD 1.5
✅ Dual encoders for SDXL
✅ Tokenizer + Text encoder pipeline
✅ Can swap for custom encoders

## References

- **Transformers**: https://huggingface.co/docs/transformers
- **CLIP**: https://huggingface.co/openai/clip-vit-large-patch14
