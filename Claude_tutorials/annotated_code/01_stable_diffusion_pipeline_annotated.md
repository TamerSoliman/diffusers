# Annotated: Stable Diffusion Pipeline

**File**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py`

## Complete Annotated __call__ Method

```python
@torch.no_grad()
def __call__(
    self,
    prompt: Union[str, List[str]] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    negative_prompt: Optional[Union[str, List[str]]] = None,
    num_images_per_prompt: Optional[int] = 1,
    eta: float = 0.0,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_prompt_embeds: Optional[torch.FloatTensor] = None,
    output_type: Optional[str] = "pil",
    return_dict: bool = True,
    callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
    callback_steps: int = 1,
    cross_attention_kwargs: Optional[Dict[str, Any]] = None,
):
    """
    Main generation method for Stable Diffusion.
    
    This is the entry point for text-to-image generation.
    It orchestrates all components: text encoding, denoising, and decoding.
    """
    
    # ========== STEP 1: PREPARATION ==========
    
    # 1.1: Set default height/width if not provided
    height = height or self.unet.config.sample_size * self.vae_scale_factor  # 512 for SD 1.5
    width = width or self.unet.config.sample_size * self.vae_scale_factor    # 512 for SD 1.5
    
    # 1.2: Validate inputs
    self.check_inputs(
        prompt,
        height,
        width,
        callback_steps,
        negative_prompt,
        prompt_embeds,
        negative_prompt_embeds,
    )
    
    # ========== STEP 2: TEXT ENCODING ==========
    
    # 2.1: Determine batch size
    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]
    
    # 2.2: Get execution device (cuda/cpu/mps)
    device = self._execution_device
    
    # 2.3: Classifier-Free Guidance requires dual embeddings
    do_classifier_free_guidance = guidance_scale > 1.0
    
    # 2.4: Encode text prompt
    prompt_embeds = self._encode_prompt(
        prompt,
        device,
        num_images_per_prompt,
        do_classifier_free_guidance,
        negative_prompt,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
    )
    # Shape: [batch_size * num_images_per_prompt * 2, 77, 768] if CFG
    #        [batch_size * num_images_per_prompt, 77, 768] otherwise
    # The *2 is for concatenating negative and positive embeddings
    
    # ========== STEP 3: SCHEDULER SETUP ==========
    
    # 3.1: Set timesteps for denoising
    self.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = self.scheduler.timesteps
    # timesteps: [999, 979, 959, ...] (decreasing, noise → clean)
    
    # ========== STEP 4: LATENT INITIALIZATION ==========
    
    # 4.1: Get latent channels (4 for SD)
    num_channels_latents = self.unet.config.in_channels  # 4
    
    # 4.2: Prepare initial latent (pure noise)
    latents = self.prepare_latents(
        batch_size * num_images_per_prompt,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        latents,
    )
    # Shape: [batch_size * num_images_per_prompt, 4, height//8, width//8]
    # Example: [1, 4, 64, 64] for 512×512 image
    
    # ========== STEP 5: DENOISING LOOP ==========
    
    # 5.1: Get guidance scale
    extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)
    
    # 5.2: Main denoising loop
    num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
    
    with self.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            # 5.3: Expand latents for Classifier-Free Guidance
            # If CFG: concatenate [unconditional, conditional] for single forward pass
            latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
            
            # 5.4: Scale latents (some schedulers require this)
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            
            # 5.5: UNET FORWARD PASS - Predict noise
            noise_pred = self.unet(
                latent_model_input,       # Noisy latent at timestep t
                t,                         # Current timestep
                encoder_hidden_states=prompt_embeds,  # Text embeddings
                cross_attention_kwargs=cross_attention_kwargs,
            ).sample
            # Shape: [batch * 2, 4, 64, 64] if CFG
            
            # 5.6: Classifier-Free Guidance
            if do_classifier_free_guidance:
                # Split predictions
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                
                # Apply guidance: amplify difference between conditional and unconditional
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                # This is the KEY equation of Classifier-Free Guidance!
                # Higher guidance_scale = stronger text influence
            
            # 5.7: SCHEDULER STEP - Denoise from t to t-1
            latents = self.scheduler.step(
                noise_pred,    # Predicted noise
                t,              # Current timestep
                latents,        # Current noisy latent
                **extra_step_kwargs
            ).prev_sample
            # Returns slightly less noisy latent at timestep t-1
            
            # 5.8: Callback (optional, for progress monitoring)
            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                progress_bar.update()
                if callback is not None and i % callback_steps == 0:
                    callback(i, t, latents)
    
    # ========== STEP 6: VAE DECODING ==========
    
    # 6.1: Decode latents to images
    if output_type == "latent":
        image = latents  # Return latents directly (useful for img2img pipelines)
    else:
        # Unscale latents (reverse the 0.18215 scaling)
        latents = 1 / self.vae.config.scaling_factor * latents
        
        # VAE decode: latent → pixel space
        image = self.vae.decode(latents).sample
        # Shape: [batch, 3, height, width]
        # Range: [-1, 1]
    
    # ========== STEP 7: POST-PROCESSING ==========
    
    # 7.1: Run safety checker (if enabled)
    has_nsfw_concept = None
    if output_type != "latent":
        image, has_nsfw_concept = self.run_safety_checker(image, device, prompt_embeds.dtype)
        # Blurs image if NSFW detected
    
    # 7.2: Convert to desired output format
    if output_type == "pil":
        # Convert from tensor to PIL Image
        image = self.numpy_to_pil(self.image_processor.postprocess(image, output_type=output_type))
    elif output_type == "latent":
        pass  # Already latents
    else:  # "pt" or "np"
        image = self.image_processor.postprocess(image, output_type=output_type)
    
    # ========== STEP 8: CLEANUP & RETURN ==========
    
    # 8.1: Offload to CPU if enabled
    if hasattr(self, "final_offload_hook") and self.final_offload_hook is not None:
        self.final_offload_hook.offload()
    
    # 8.2: Return results
    if not return_dict:
        return (image, has_nsfw_concept)
    
    return StableDiffusionPipelineOutput(images=image, nsfw_content_detected=has_nsfw_concept)
```

## Key Insights

### 1. Classifier-Free Guidance Implementation

The most important equation in text-to-image generation:

```python
noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
```

**Breakdown**:
- `noise_pred_uncond`: What model would generate without text
- `noise_pred_text`: What model generates with text
- `(noise_pred_text - noise_pred_uncond)`: How much text changes generation
- `guidance_scale * (...)`: Amplify text influence

**Values**:
- `guidance_scale = 1.0`: No guidance (just use text)
- `guidance_scale = 7.5`: Default (balanced)
- `guidance_scale = 15.0`: Very strong text adherence

### 2. Latent Space Operations

All denoising happens in **compressed latent space**:

```
Image: 512×512×3 = 786,432 values
Latent: 64×64×4 = 16,384 values (48× smaller!)
```

This is why Stable Diffusion is fast compared to pixel-space diffusion.

### 3. Scheduler Integration

The scheduler abstracts the denoising algorithm:

```python
latents = self.scheduler.step(noise_pred, t, latents).prev_sample
```

Different schedulers (DDIM, DPM-Solver++, etc.) implement different `step()` logic.

## Flow Summary

```
1. Text → Tokenize → Encode → Embeddings [batch, 77, 768]
2. Random noise → Latents [batch, 4, 64, 64]
3. Loop over timesteps:
   a. UNet predicts noise
   b. Apply CFG
   c. Scheduler denoises
4. VAE decode → Image [batch, 3, 512, 512]
5. Safety check & format conversion
```

## References

- **Full implementation**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py`
- **Text encoding**: `pipeline_stable_diffusion.py:_encode_prompt()`
- **Latent prep**: `pipeline_stable_diffusion.py:prepare_latents()`
