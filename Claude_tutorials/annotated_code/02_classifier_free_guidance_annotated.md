# Annotated: Classifier-Free Guidance (CFG)

**Location**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py:600-900`

## The CFG Algorithm

Classifier-Free Guidance is the KEY technique that makes text-to-image generation work well.

### Why CFG?

**Problem**: Without CFG, text conditioning is weak - model often ignores prompts.

**Solution**: Amplify the difference between conditional and unconditional generation.

## Implementation

```python
# ========== SETUP: Dual Forward Pass ==========

# 1. Check if CFG is enabled
do_classifier_free_guidance = guidance_scale > 1.0

# 2. Prepare DUAL embeddings
if do_classifier_free_guidance:
    # Unconditional embeddings (empty prompt "")
    uncond_tokens = self.tokenizer(
        [""] * batch_size,           # Empty strings
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    ).input_ids.to(device)
    
    uncond_embeddings = self.text_encoder(uncond_tokens)[0]
    # Shape: [batch_size, 77, 768]
    
    # Conditional embeddings (actual prompt)
    text_tokens = self.tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    ).input_ids.to(device)
    
    text_embeddings = self.text_encoder(text_tokens)[0]
    # Shape: [batch_size, 77, 768]
    
    # CONCATENATE: [unconditional, conditional]
    prompt_embeds = torch.cat([uncond_embeddings, text_embeddings])
    # Shape: [batch_size * 2, 77, 768]
    #        ^^^^^^^^^^^^
    #        First half: unconditional
    #        Second half: conditional

# ========== DENOISING LOOP ==========

for i, t in enumerate(timesteps):
    
    # 3. Duplicate latents for batch processing
    if do_classifier_free_guidance:
        # Run UNet ONCE with both unconditional and conditional inputs
        latent_model_input = torch.cat([latents] * 2)
        # Shape: [batch_size * 2, 4, 64, 64]
        #        First half: for unconditional
        #        Second half: for conditional
    else:
        latent_model_input = latents
    
    # 4. UNet forward pass
    noise_pred = self.unet(
        latent_model_input,              # [batch * 2, 4, 64, 64]
        t,                                # Timestep
        encoder_hidden_states=prompt_embeds,  # [batch * 2, 77, 768]
    ).sample
    # Returns: [batch * 2, 4, 64, 64]
    
    # 5. Apply Classifier-Free Guidance
    if do_classifier_free_guidance:
        # Split into unconditional and conditional predictions
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        # noise_pred_uncond: [batch, 4, 64, 64] - what model generates without text
        # noise_pred_text:   [batch, 4, 64, 64] - what model generates with text
        
        # THE KEY EQUATION
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        #            ^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        #            Baseline              Amplification    Text influence
        
        # Mathematically:
        # noise_pred = (1 - guidance_scale) * noise_pred_uncond + guidance_scale * noise_pred_text
        #
        # When guidance_scale = 1.0: noise_pred = noise_pred_text (just use text)
        # When guidance_scale = 7.5: noise_pred = -6.5 * uncond + 7.5 * text (amplified)
        # When guidance_scale = 15.0: Very strong text influence
    
    # 6. Denoise
    latents = self.scheduler.step(noise_pred, t, latents).prev_sample
```

## Mathematical Intuition

### Vector Representation

Think of noise predictions as vectors in high-dimensional space:

```
noise_pred_uncond: Direction model would go without prompt
noise_pred_text:   Direction model would go with prompt

Difference: noise_pred_text - noise_pred_uncond
            = "How much does the prompt change generation?"

CFG: Start at noise_pred_uncond
     Move guidance_scale steps in the direction of (text - uncond)
```

### Visual Analogy

```
Unconditional ●────────────────● Conditional
              0               1.0
              
CFG with guidance_scale = 7.5:

Unconditional ●──────────────────────────────────────→● CFG Result
              0                                      7.5
```

CFG "overshoots" the conditional prediction to make it stronger.

## Guidance Scale Effects

```python
# guidance_scale = 1.0: Just use text (no amplification)
noise_pred = noise_pred_uncond + 1.0 * (noise_pred_text - noise_pred_uncond)
           = noise_pred_text

# guidance_scale = 7.5: Default (strong but not excessive)
noise_pred = noise_pred_uncond + 7.5 * (noise_pred_text - noise_pred_uncond)
           = noise_pred_uncond + 7.5 * noise_pred_text - 7.5 * noise_pred_uncond
           = -6.5 * noise_pred_uncond + 7.5 * noise_pred_text

# guidance_scale = 15.0: Very strong (may hurt diversity)
noise_pred = -14 * noise_pred_uncond + 15 * noise_pred_text
```

### Observations

1. **Higher guidance_scale**: Stronger text adherence, less diversity
2. **Lower guidance_scale**: Weaker text adherence, more creativity
3. **guidance_scale = 1.0**: No guidance (just conditional)
4. **guidance_scale < 1.0**: Rare, moves toward unconditional

## Why Two Forward Passes?

**Original approach** (classifier guidance): 
- Requires separate classifier network
- Expensive to train

**Classifier-Free Guidance**:
- No extra network needed
- Just run UNet twice (or once with batch size 2×)
- "Free" because no additional training

## Efficiency Trick

Instead of two separate forward passes:

```python
# Inefficient
uncond_noise = unet(latents, t, uncond_embeds)
text_noise = unet(latents, t, text_embeds)

# Efficient (used in practice)
combined_noise = unet(
    cat([latents, latents]),           # Duplicate input
    t,
    cat([uncond_embeds, text_embeds])  # Concatenate embeddings
)
uncond_noise, text_noise = combined_noise.chunk(2)
```

Single forward pass processes both in parallel using batching!

## Practical Tips

### Finding Optimal Guidance Scale

```python
# Test different values
for guidance_scale in [3.0, 5.0, 7.5, 10.0, 15.0]:
    image = pipe(
        prompt="a photo of a cat",
        guidance_scale=guidance_scale,
        generator=torch.Generator().manual_seed(42)  # Same seed for comparison
    ).images[0]
    image.save(f"cat_guidance_{guidance_scale}.png")
```

**Typical ranges**:
- **1.0-3.0**: Very creative, may not follow prompt well
- **5.0-7.5**: Balanced (recommended)
- **7.5-12.0**: Strong prompt adherence
- **15.0+**: Very literal, may reduce quality

### Negative Prompts with CFG

```python
# Instead of empty string "", use negative prompt
uncond_tokens = self.tokenizer(
    negative_prompt if negative_prompt else [""] * batch_size,
    ...
)

# CFG now pushes AWAY from negative concepts
# noise_pred = noise_negative + guidance * (noise_text - noise_negative)
```

## References

- **Paper**: "Classifier-Free Diffusion Guidance" (https://arxiv.org/abs/2207.12598)
- **Implementation**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py`
- **Key lines**: Lines 1052-1054 (CFG equation)
