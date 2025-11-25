# Tutorial 15: Advanced Prompting Techniques

**Level**: Intermediate
**Time**: 25 minutes
**Prerequisites**: Tutorial 01 (Basic Text-to-Image)

## Prompt Engineering Basics

### Anatomy of a Good Prompt

```
[Subject] [Action/Pose] [Environment] [Style] [Quality modifiers]

Example:
"a cat sitting on a windowsill in a cozy room, oil painting style, highly detailed, warm lighting"
```

## Weighting and Emphasis

### Attention/Emphasis Syntax

**CompVis format** (Automatic1111):
```python
# Increase weight with ()
prompt = "a (beautiful) sunset"  # 1.1× weight

# Multiple parentheses
prompt = "a ((very beautiful)) sunset"  # 1.1² = 1.21× weight

# Decrease weight with []
prompt = "a [subtle] sunset"  # 0.9× weight

# Explicit weights
prompt = "a (beautiful:1.5) sunset"  # 1.5× weight
```

**Diffusers native** (with compel):
```python
from compel import Compel

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")
compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder)

# Use + for emphasis, - for de-emphasis
prompt_embeds = compel("a cat+ on a blue+ couch")

image = pipe(prompt_embeds=prompt_embeds).images[0]
```

## Long Prompts (>77 Tokens)

### Problem

CLIP tokenizer limit: 77 tokens

### Solution: Prompt Weighting

```python
from compel import Compel

compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.tokenizer)

# Long prompt (>77 tokens)
long_prompt = """
a highly detailed fantasy landscape with mountains, 
rivers, forests, castles, dragons flying in the sky,
magical lighting, epic scale, cinematic composition,
trending on artstation, 8k quality
"""

# Compel handles tokenization and concatenation
prompt_embeds = compel(long_prompt)
image = pipe(prompt_embeds=prompt_embeds).images[0]
```

## Negative Prompts

### Effective Negative Prompts

```python
negative_prompt = "blurry, low quality, distorted, deformed, ugly, bad anatomy, watermark, signature, text"

image = pipe(
    prompt="a portrait",
    negative_prompt=negative_prompt
).images[0]
```

### Common Negative Keywords

- **Quality**: blurry, low quality, jpeg artifacts
- **Anatomy**: bad anatomy, extra limbs, deformed
- **Artifacts**: watermark, signature, text, logo
- **Style**: cartoon (if wanting realism), 3d render

## Prompt Templates

### Portrait

```python
prompt = "[person description], professional portrait photo, studio lighting, sharp focus, bokeh background, 85mm lens, f/1.8"
negative = "blurry, low quality, bad anatomy, cartoon"
```

### Landscape

```python
prompt = "[scene description], landscape photography, golden hour lighting, dramatic sky, high detail, 4k"
negative = "blurry, low quality, people, buildings"
```

### Artistic Style

```python
prompt = "[subject], in the style of [artist/movement], [medium], highly detailed"
negative = "photograph, realistic, 3d render"
```

## Style Modifiers

**Photography**:
- "professional photo"
- "shot on Canon 5D"
- "bokeh background"
- "golden hour lighting"

**Art Styles**:
- "oil painting"
- "watercolor"
- "digital art"
- "concept art"
- "anime style"

**Quality**:
- "highly detailed"
- "8k quality"
- "sharp focus"
- "masterpiece"

## Prompt Mixing

### Weighted Combination

```python
from compel import Compel

compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder)

# Mix concepts with weights
prompt = "a cat:0.6 AND a dog:0.4"
embeds = compel(prompt)

image = pipe(prompt_embeds=embeds).images[0]
```

## Best Practices

### ✅ DO:
- Be specific and descriptive
- Use quality modifiers
- Test different phrasings
- Use negative prompts
- Reference art styles/artists

### ❌ DON'T:
- Use vague descriptions
- Forget negative prompts
- Overload with contradictions
- Ignore prompt length limits

## Example Prompts

### Photorealistic Portrait

```python
prompt = "professional portrait photo of a woman, studio lighting, sharp focus, bokeh background, 85mm lens, f/1.8, highly detailed"
negative = "blurry, low quality, bad anatomy, deformed, cartoon, 3d render"
```

### Fantasy Landscape

```python
prompt = "epic fantasy landscape, mountains, magical forest, castle in distance, dramatic lighting, concept art style, highly detailed, 4k"
negative = "blurry, low quality, modern, realistic photo"
```

### Product Photography

```python
prompt = "product photography of [item], white background, studio lighting, commercial photo, high detail, 4k"
negative = "blurry, cluttered background, low quality"
```

## Next Steps

- **Tutorial 14**: IP-Adapter - Combine text and image prompts
- **Tutorial 13**: ControlNet - Add spatial control
- **Tutorial 05**: LoRA - Enhance with style LoRAs

## Key Concepts

✅ Structure prompts: subject + style + quality
✅ Use () for emphasis, [] for de-emphasis
✅ Handle long prompts with compel
✅ Negative prompts filter unwanted elements
✅ Style modifiers guide artistic direction
✅ Test and iterate on prompts

## References

- **compel Library**: https://github.com/damian0815/compel
- **Prompt Guide**: https://prompthero.com/stable-diffusion-prompt-guide
