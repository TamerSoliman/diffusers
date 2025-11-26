# Theoretical Foundations: Key Papers Implemented in Diffusers

This document catalogs the foundational research papers and theoretical concepts implemented in the Diffusers library, mapping them to their code implementations.

## Table of Contents
- [Core Diffusion Model Papers](#core-diffusion-model-papers)
- [Latent Diffusion & Stable Diffusion](#latent-diffusion--stable-diffusion)
- [Sampling & Scheduling Papers](#sampling--scheduling-papers)
- [Conditioning & Control Papers](#conditioning--control-papers)
- [Architecture Papers](#architecture-papers)
- [Optimization & Efficiency Papers](#optimization--efficiency-papers)
- [Fine-tuning & Adaptation Papers](#fine-tuning--adaptation-papers)

---

## Core Diffusion Model Papers

### 1. **Deep Unsupervised Learning using Nonequilibrium Thermodynamics**
**Authors**: Sohl-Dickstein et al.
**Year**: 2015
**arXiv**: https://arxiv.org/abs/1503.03585

**Contribution**: First diffusion probabilistic model paper - establishes theoretical foundation.

**Key Concepts**:
- Forward process: Gradually add Gaussian noise following Markov chain
- Reverse process: Learn to reverse the diffusion process
- Connection to thermodynamics and non-equilibrium statistical physics

**Implementation**: Foundational theory for all diffusion schedulers

---

### 2. **Denoising Diffusion Probabilistic Models (DDPM)**
**Authors**: Ho, Jain, Abbeel
**Year**: 2020
**arXiv**: https://arxiv.org/abs/2006.11239
**Code**: https://github.com/hojonathanho/diffusion

**Contribution**: Made diffusion models practical for high-quality image generation.

**Key Innovations**:
1. **Simplified objective**: Predict noise ε instead of data distribution
2. **Improved parameterization**: UNet architecture with timestep conditioning
3. **Noise schedule**: Linear beta schedule with 1000 timesteps
4. **Training objective**: `L = E[||ε - ε_θ(√α̅_t x_0 + √(1-α̅_t) ε, t)||²]`

**Implementation in Diffusers**:
- **File**: `src/diffusers/schedulers/scheduling_ddpm.py`
- **Classes**: `DDPMScheduler`, `DDPMPipeline`
- **Methods**:
  - `add_noise()`: Forward diffusion
  - `step()`: Reverse diffusion (Algorithm 2 from paper)
- **Default config**: 1000 steps, linear beta schedule (0.0001 to 0.02)

**Code mapping**:
```python
# Paper Algorithm 2 (sampling)
# Implemented in DDPMScheduler.step()

# 1. x_T ~ N(0, I)
noise = torch.randn_like(shape)

# 2. for t = T, ..., 1
for t in reversed(range(num_timesteps)):
    # Predict noise
    noise_pred = model(x_t, t)

    # Compute x_{t-1}
    x_t_minus_1 = scheduler.step(noise_pred, t, x_t).prev_sample
```

---

### 3. **Denoising Diffusion Implicit Models (DDIM)**
**Authors**: Song, Meng, Ermon
**Year**: 2020
**arXiv**: https://arxiv.org/abs/2010.02502

**Contribution**: Deterministic sampling with 10-50× fewer steps.

**Key Innovations**:
1. **Non-Markovian process**: Not restricted to Markovian transitions
2. **Deterministic**: `η = 0` gives same result from same noise
3. **Flexible steps**: Can skip timesteps (e.g., sample at t=1000,900,800,...)
4. **Faster inference**: 10-50 steps vs 1000 steps

**Implementation in Diffusers**:
- **File**: `src/diffusers/schedulers/scheduling_ddim.py`
- **Classes**: `DDIMScheduler`, `DDIMPipeline`
- **Key parameter**: `eta` (0 = deterministic, 1 = stochastic like DDPM)

**Code mapping**:
```python
# Paper Equation (12) - DDIM update rule
# Implemented in DDIMScheduler.step()

pred_x0 = (x_t - sqrt(1 - alpha_t) * noise_pred) / sqrt(alpha_t)

dir_xt = sqrt(1 - alpha_t_minus_1 - sigma_t**2) * noise_pred

x_t_minus_1 = sqrt(alpha_t_minus_1) * pred_x0 + dir_xt + sigma_t * noise
```

---

### 4. **Improved Denoising Diffusion Probabilistic Models**
**Authors**: Nichol, Dhariwal
**Year**: 2021
**arXiv**: https://arxiv.org/abs/2102.09672

**Contribution**: Improvements to DDPM for better sample quality.

**Key Innovations**:
1. **Learned variance**: Model predicts both mean and variance
2. **Cosine schedule**: Better noise distribution than linear
3. **Importance sampling**: Focus training on important timesteps
4. **Hybrid objective**: Combine simple and variational objectives

**Implementation in Diffusers**:
- **File**: `src/diffusers/schedulers/scheduling_ddpm.py`
- **Feature**: Cosine beta schedule option
- **Code**:
```python
# Cosine schedule from paper
def betas_for_alpha_bar(num_timesteps, alpha_transform_type="cosine"):
    def alpha_bar_fn(t):
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    # ... (see scheduling_ddpm.py:47-89)
```

---

## Latent Diffusion & Stable Diffusion

### 5. **High-Resolution Image Synthesis with Latent Diffusion Models**
**Authors**: Rombach, Blattmann, Lorenz, Esser, Ommer
**Year**: 2022
**arXiv**: https://arxiv.org/abs/2112.10752
**Project**: https://github.com/CompVis/latent-diffusion

**Contribution**: Stable Diffusion - diffusion in compressed latent space instead of pixel space.

**Key Innovations**:
1. **Latent space diffusion**: Encode to latent → diffuse → decode
2. **Cross-attention conditioning**: Inject text/image embeddings via cross-attention
3. **Perceptual compression**: VQ-regularized autoencoder (later KL-regularized)
4. **Efficiency**: 64× fewer FLOPs than pixel-space diffusion

**Architecture**:
```
Text → CLIP Text Encoder → Text Embeddings
                              ↓ (cross-attention)
Image → VAE Encoder → Latent (z) → UNet Denoiser → Clean Latent → VAE Decoder → Image
                        ↓
                    Add Noise (forward diffusion)
                    Remove Noise (reverse diffusion)
```

**Implementation in Diffusers**:
- **Pipeline**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py`
- **VAE**: `src/diffusers/models/autoencoders/autoencoder_kl.py`
- **UNet**: `src/diffusers/models/unets/unet_2d_condition.py`

**Key code sections**:
```python
# 1. Encode prompt (pipeline_stable_diffusion.py:~400)
prompt_embeds = text_encoder(prompt_ids)[0]

# 2. Prepare latent (8x8 smaller than image)
latents = torch.randn((batch_size, 4, height // 8, width // 8))
latents = latents * scheduler.init_noise_sigma

# 3. Denoising loop
for t in scheduler.timesteps:
    # Predict noise via cross-attention to text
    noise_pred = unet(
        latents, t,
        encoder_hidden_states=prompt_embeds  # Cross-attention
    ).sample

    # Scheduler step
    latents = scheduler.step(noise_pred, t, latents).prev_sample

# 4. Decode to pixels
image = vae.decode(latents / vae.config.scaling_factor).sample
```

**Theoretical mapping**:
- **Section 3**: Latent space formulation → `AutoencoderKL`
- **Section 4.1**: Cross-attention conditioning → `UNet2DConditionModel`
- **Algorithm 1**: Sampling process → `StableDiffusionPipeline.__call__()`

---

### 6. **SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis**
**Authors**: Podell et al. (Stability AI)
**Year**: 2023
**arXiv**: https://arxiv.org/abs/2307.01952

**Contribution**: Stable Diffusion XL - larger, higher quality Stable Diffusion.

**Key Innovations**:
1. **Dual text encoders**: CLIP-L + OpenCLIP-G for better text understanding
2. **Larger UNet**: 2.6B parameters (vs 860M for SD 1.5)
3. **Native resolution**: 1024×1024
4. **Refiner model**: Second-stage model for detail enhancement
5. **Conditioning**: Size and crop conditioning for aspect ratio control

**Implementation in Diffusers**:
- **Pipeline**: `src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py`
- **Refiner**: `src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_img2img.py` (used as refiner)

**Dual text encoding**:
```python
# CLIP-L encoding
prompt_embeds_1 = text_encoder_1(prompt_ids_1)[0]

# OpenCLIP-G encoding
prompt_embeds_2 = text_encoder_2(prompt_ids_2)[0]

# Concatenate
prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)
```

---

## Sampling & Scheduling Papers

### 7. **Elucidating the Design Space of Diffusion-Based Generative Models**
**Authors**: Karras, Aittala, Aila, Laine (NVIDIA)
**Year**: 2022
**arXiv**: https://arxiv.org/abs/2206.00364

**Contribution**: Systematic study of diffusion model design choices.

**Key Insights**:
1. **ODE formulation**: Diffusion as ODE solving
2. **Deterministic sampling**: EDM framework
3. **Noise schedule**: Analysis of different schedules
4. **Stochastic sampling**: When/how to add noise

**Implementation in Diffusers**:
- **Schedulers**: `EDMEulerScheduler`, `EDMDPMSolverMultistepScheduler`
- **File**: `src/diffusers/schedulers/scheduling_edm_euler.py`

---

### 8. **DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling**
**Authors**: Lu, Zhou, Bao, Chen, Li, Zhu
**Year**: 2022
**arXiv**: https://arxiv.org/abs/2206.00927
**Follow-up**: DPM-Solver++ (https://arxiv.org/abs/2211.01095)

**Contribution**: Fast, high-quality sampling in 10-20 steps using ODE solvers.

**Key Innovations**:
1. **ODE formulation**: Reformulate diffusion as ODE
2. **Exponential integrator**: Specialized ODE solver for diffusion
3. **Multistep method**: Use past predictions for better accuracy
4. **Order 1-3**: Higher order = fewer steps needed

**Implementation in Diffusers**:
- **File**: `src/diffusers/schedulers/scheduling_dpmsolver_multistep.py`
- **Class**: `DPMSolverMultistepScheduler`
- **Key parameter**: `solver_order` (1, 2, or 3)

**Algorithm mapping**:
```python
# DPM-Solver Algorithm (multistep)
# Implemented in DPMSolverMultistepScheduler.step()

# Order 1: Euler-like step
if order == 1:
    return self.dpm_solver_first_order_update(...)

# Order 2: Uses current and previous model output
elif order == 2:
    return self.multistep_dpm_solver_second_order_update(...)

# Order 3: Uses current and 2 previous outputs
elif order == 3:
    return self.multistep_dpm_solver_third_order_update(...)
```

**Benefit**: 10-20 steps for quality matching DDIM 50-100 steps.

---

### 9. **UniPC: A Unified Predictor-Corrector Framework for Fast Sampling**
**Authors**: Zhao, Chen, Zhang, Zhou, Zhao, Liu
**Year**: 2023
**arXiv**: https://arxiv.org/abs/2302.04867

**Contribution**: State-of-the-art fast sampling combining prediction and correction.

**Implementation in Diffusers**:
- **File**: `src/diffusers/schedulers/scheduling_unipc_multistep.py`
- **Class**: `UniPCMultistepScheduler`

---

### 10. **Flow Matching for Generative Modeling**
**Authors**: Lipman, Chen, Ben-Hamu, Nickel, Le
**Year**: 2023
**arXiv**: https://arxiv.org/abs/2210.02747

**Contribution**: Alternative to DDPM - learn continuous flows instead of discrete steps.

**Key Concepts**:
1. **Continuous normalizing flow**: Learn ODE from noise to data
2. **Velocity prediction**: Predict v_t instead of noise ε
3. **Rectified flow**: Straighten flow paths
4. **Faster sampling**: More direct paths than diffusion

**Implementation in Diffusers**:
- **File**: `src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py`
- **Models**: Flux, SD3 (use flow matching instead of DDPM)

**ODE formulation**:
```python
# Flow matching ODE: dz/dt = v_t(z)
# Implemented in FlowMatchEulerDiscreteScheduler

# Euler update
z_next = z_current + v_t * dt
```

---

## Conditioning & Control Papers

### 11. **Classifier-Free Diffusion Guidance**
**Authors**: Ho, Salimans
**Year**: 2022
**arXiv**: https://arxiv.org/abs/2207.12598

**Contribution**: Enable strong conditioning without classifier.

**Key Innovation**: Mix conditional and unconditional predictions.

**Formula**: `ε̃ = ε_uncond + w × (ε_cond - ε_uncond)`
- `w > 1`: Amplifies conditional signal
- `w = 1`: No guidance
- `w = 0`: Ignore condition

**Implementation**: Integrated in every conditional pipeline (see `03_ALGORITHMIC_MECHANISMS.md`)

**Trade-off**: Higher `w` = better prompt adherence but less diversity.

---

### 12. **Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet)**
**Authors**: Zhang, Agrawala
**Year**: 2023
**arXiv**: https://arxiv.org/abs/2302.05543
**Code**: https://github.com/lllyasviel/ControlNet

**Contribution**: Add spatial structure control (edges, depth, pose) to diffusion models.

**Key Innovations**:
1. **Trainable copy**: Copy UNet encoder, train copy, freeze original
2. **Zero convolutions**: Initialize to zero so model starts at pretrained behavior
3. **Additive conditioning**: Add ControlNet features to UNet features
4. **Versatile control**: Canny edges, depth, pose, segmentation, normals

**Architecture**:
```
Input Image → ControlNet Encoder (trainable copy) → Control Features
                                                          ↓
Text → UNet (frozen) ← ────────────────────────── Add residual
```

**Implementation in Diffusers**:
- **Model**: `src/diffusers/models/controlnets/controlnet.py`
- **Pipeline**: `src/diffusers/pipelines/controlnet/pipeline_controlnet.py`

**Code structure**:
```python
# ControlNet forward
def forward(self, sample, timestep, encoder_hidden_states, controlnet_cond):
    # Process control image through ControlNet encoder
    down_block_res_samples, mid_block_res_sample = controlnet(
        sample, timestep, encoder_hidden_states, controlnet_cond
    )

    # Add to UNet processing
    sample = unet(
        sample, timestep, encoder_hidden_states,
        down_block_additional_residuals=down_block_res_samples,  # Add here
        mid_block_additional_residual=mid_block_res_sample       # And here
    )
```

---

### 13. **T2I-Adapter: Learning Adapters to Dig out More Controllable Ability**
**Authors**: Mou et al.
**Year**: 2023
**arXiv**: https://arxiv.org/abs/2302.08453

**Contribution**: Lightweight alternative to ControlNet.

**Difference from ControlNet**:
- Smaller (77M vs 400M+ parameters)
- Faster training
- Slightly less control strength

**Implementation in Diffusers**:
- **Model**: `src/diffusers/models/adapter.py`
- **Pipeline**: `src/diffusers/pipelines/t2i_adapter/`

---

### 14. **GLIGEN: Open-Set Grounded Text-to-Image Generation**
**Authors**: Li et al.
**Year**: 2023
**arXiv**: https://arxiv.org/abs/2301.07093

**Contribution**: Bounding box + text conditioning for layout control.

**Implementation in Diffusers**:
- **Pipeline**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion_gligen.py`

---

## Architecture Papers

### 15. **U-Net: Convolutional Networks for Biomedical Image Segmentation**
**Authors**: Ronneberger, Fischer, Brox
**Year**: 2015
**arXiv**: https://arxiv.org/abs/1505.04597

**Contribution**: U-Net architecture - backbone for diffusion models.

**Architecture**:
- **Encoder**: Downsample with convolutions
- **Bottleneck**: Middle processing
- **Decoder**: Upsample with skip connections from encoder

**Adaptation for diffusion**:
- Add timestep conditioning
- Add attention layers (not in original U-Net)
- Add cross-attention for text conditioning

**Implementation in Diffusers**:
- **File**: `src/diffusers/models/unets/unet_2d_condition.py`

---

### 16. **Attention Is All You Need (Transformers)**
**Authors**: Vaswani et al.
**Year**: 2017
**arXiv**: https://arxiv.org/abs/1706.03762

**Contribution**: Transformer architecture - used for text encoding and now denoising.

**Usage in diffusion**:
1. **Text encoding**: CLIP, T5 for prompt embeddings
2. **Cross-attention**: Inject text into UNet
3. **Transformer denoisers**: DiT, Flux (replace UNet)

---

### 17. **Scalable Diffusion Models with Transformers (DiT)**
**Authors**: Peebles, Xie
**Year**: 2023
**arXiv**: https://arxiv.org/abs/2212.09748
**Code**: https://github.com/facebookresearch/DiT

**Contribution**: Replace UNet with transformer for better scaling.

**Key Innovations**:
1. **Patchify**: Treat latent as sequence of patches
2. **Transformer blocks**: Self-attention instead of convolutions
3. **Better scaling**: Transformers scale better to larger models
4. **Adaptive layer norm**: Inject timestep and class conditioning

**Implementation in Diffusers**:
- **File**: `src/diffusers/models/transformers/dit_transformer_2d.py`
- **Class**: `DiTTransformer2DModel`

---

### 18. **Flux: Flow-based Transformer for Image Generation**
**Black Forest Labs**
**Year**: 2024
**Blog**: https://blackforestlabs.ai/

**Contribution**: State-of-the-art open model using flow matching + transformers.

**Innovations**:
1. **Flow matching**: Not diffusion, uses continuous flows
2. **Transformer**: DiT-style architecture
3. **Rectified flows**: Straighter paths for faster sampling

**Implementation in Diffusers**:
- **Model**: `src/diffusers/models/transformers/transformer_flux.py`
- **Pipeline**: `src/diffusers/pipelines/flux/pipeline_flux.py`
- **Scheduler**: `src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py`

---

## Optimization & Efficiency Papers

### 19. **Flash Attention: Fast and Memory-Efficient Exact Attention**
**Authors**: Dao, Fu, Ermon, Rudra, Ré
**Year**: 2022
**arXiv**: https://arxiv.org/abs/2205.14135
**Follow-up**: Flash Attention 2 (https://arxiv.org/abs/2307.08691)

**Contribution**: O(n) memory attention instead of O(n²).

**Key Innovation**: Fused kernel that doesn't materialize full attention matrix.

**Implementation in Diffusers**:
- **File**: `src/diffusers/models/attention_processor.py` (`AttnProcessor2_0`)
- **Backend**: PyTorch's `F.scaled_dot_product_attention` (uses Flash Attention)
- **Activation**: Automatic with PyTorch 2.0+

**Benefit**: 2-4× faster attention, ~40% memory reduction.

---

### 20. **xFormers: A Modular Memory-Efficient Transformers Library**
**Meta AI**
**Code**: https://github.com/facebookresearch/xformers

**Contribution**: Optimized attention implementations.

**Implementation in Diffusers**:
- **File**: `src/diffusers/models/attention_processor.py` (`XFormersAttnProcessor`)
- **Activation**: `pipe.enable_xformers_memory_efficient_attention()`

---

### 21. **Progressive Distillation for Fast Sampling**
**Authors**: Salimans, Ho
**Year**: 2022
**arXiv**: https://arxiv.org/abs/2202.00512

**Contribution**: Distill diffusion models to sample in fewer steps.

**Process**: Train student to predict 2-step result of teacher in 1 step.

**Related**: Latent Consistency Models (LCMs) in Diffusers.

---

### 22. **Latent Consistency Models (LCM)**
**Authors**: Luo et al.
**Year**: 2023
**arXiv**: https://arxiv.org/abs/2310.04378

**Contribution**: 1-4 step generation via consistency distillation.

**Implementation in Diffusers**:
- **Scheduler**: `src/diffusers/schedulers/scheduling_lcm.py`
- **Usage**: Requires LCM-distilled models

**Benefit**: Real-time generation (1-4 steps instead of 20-50).

---

## Fine-tuning & Adaptation Papers

### 23. **LoRA: Low-Rank Adaptation of Large Language Models**
**Authors**: Hu et al. (Microsoft)
**Year**: 2021
**arXiv**: https://arxiv.org/abs/2106.09685

**Contribution**: Parameter-efficient fine-tuning via low-rank updates.

**Formula**: `W' = W + B × A` where `B, A` are low-rank matrices.

**Implementation in Diffusers**:
- **File**: `src/diffusers/models/lora.py`
- **Loading**: `src/diffusers/loaders/lora_pipeline.py`
- **Usage**: `pipe.load_lora_weights("lora_id")`

**Benefit**: Fine-tune with 0.1% of parameters, ~100MB instead of ~5GB.

---

### 24. **DreamBooth: Fine Tuning Text-to-Image Diffusion Models**
**Authors**: Ruiz et al. (Google)
**Year**: 2022
**arXiv**: https://arxiv.org/abs/2208.12242

**Contribution**: Personalize diffusion models with 3-5 images of subject.

**Key Innovation**: Class-specific prior preservation loss.

**Implementation in Diffusers**:
- **Training script**: `examples/dreambooth/train_dreambooth.py`
- **LoRA variant**: `examples/dreambooth/train_dreambooth_lora.py`

**Loss**: `L = E[||ε - ε_θ(z_t, c)||²] + λ × E[||ε - ε_θ(z_t, c_class)||²]`
- First term: Learn subject
- Second term: Preserve general class knowledge

---

### 25. **Textual Inversion: An Image is Worth One Word**
**Authors**: Gal et al.
**Year**: 2022
**arXiv**: https://arxiv.org/abs/2208.01618

**Contribution**: Learn new "words" (embeddings) for concepts.

**Method**: Freeze model, optimize text embedding to represent concept.

**Implementation in Diffusers**:
- **Loading**: `src/diffusers/loaders/textual_inversion.py`
- **Training script**: `examples/textual_inversion/`

---

### 26. **Custom Diffusion: Multi-Concept Customization**
**Authors**: Kumari et al.
**Year**: 2022
**arXiv**: https://arxiv.org/abs/2212.04488

**Contribution**: Fine-tune multiple concepts simultaneously.

**Method**: Fine-tune only cross-attention key/value weights.

**Implementation in Diffusers**:
- **Attention processor**: `CustomDiffusionAttnProcessor`
- **Training script**: `examples/custom_diffusion/`

---

## Video Generation Papers

### 27. **Video Diffusion Models**
**Authors**: Ho et al. (Google)
**Year**: 2022
**arXiv**: https://arxiv.org/abs/2204.03458

**Contribution**: Extend image diffusion to video with 3D UNet.

**Architecture**: Add temporal attention + convolutions to 2D UNet.

**Implementation in Diffusers**:
- **Model**: `src/diffusers/models/unets/unet_3d_condition.py`

---

### 28. **Stable Video Diffusion (SVD)**
**Authors**: Blattmann et al. (Stability AI)
**Year**: 2023
**arXiv**: https://arxiv.org/abs/2311.15127

**Contribution**: Image-to-video using spatio-temporal UNet.

**Implementation in Diffusers**:
- **Model**: `src/diffusers/models/unets/unet_spatio_temporal_condition.py`
- **Pipeline**: `src/diffusers/pipelines/stable_video_diffusion/`

---

### 29. **AnimateDiff: Animate Your Personalized Text-to-Image Models**
**Authors**: Guo et al.
**Year**: 2023
**arXiv**: https://arxiv.org/abs/2307.04725

**Contribution**: Add motion module to any SD model for animation.

**Implementation in Diffusers**:
- **Model**: `src/diffusers/models/unets/unet_motion_model.py`
- **Pipeline**: `src/diffusers/pipelines/animatediff/`

---

## Educational Resources

### Courses & Tutorials

1. **Hugging Face Diffusion Models Course**
   - **URL**: https://huggingface.co/learn/diffusion-course/
   - **Coverage**: Diffusion theory, training, inference, fine-tuning
   - **Code**: Uses Diffusers library throughout

2. **Denoising Diffusion Probabilistic Models (from first principles)**
   - **Tutorial**: https://lilianweng.github.io/posts/2021-07-11-diffusion-models/
   - **Author**: Lilian Weng (OpenAI)
   - **Content**: Mathematical foundations

3. **Annotated Diffusion Model**
   - **Tutorial**: https://huggingface.co/blog/annotated-diffusion
   - **Content**: DDPM implementation walkthrough

### Diffusers Documentation

1. **Conceptual Guides**
   - **Path**: `docs/source/en/conceptual/`
   - **Content**: Philosophy, contribution guidelines

2. **Using Diffusers**
   - **Path**: `docs/source/en/using-diffusers/`
   - **Content**: Loading models, pipelines, schedulers, optimization

3. **API Documentation**
   - **Path**: `docs/source/en/api/`
   - **Content**: Complete API reference for all components

---

## Paper → Code Mapping Summary

| Paper | Key Algorithm/Method | Implementation File | Class/Function |
|-------|---------------------|-------------------|----------------|
| DDPM | Algorithm 2 (sampling) | `scheduling_ddpm.py` | `DDPMScheduler.step()` |
| DDIM | Equation 12 (update) | `scheduling_ddim.py` | `DDIMScheduler.step()` |
| Latent Diffusion | Algorithm 1 (sampling) | `pipeline_stable_diffusion.py` | `StableDiffusionPipeline.__call__()` |
| CFG | Guidance formula | All conditional pipelines | ~line 400-450 in pipelines |
| ControlNet | Zero convolution | `controlnet.py` | `ControlNetModel.forward()` |
| DPM-Solver | Multistep solver | `scheduling_dpmsolver_multistep.py` | `DPMSolverMultistepScheduler` |
| Flow Matching | ODE integration | `scheduling_flow_match_euler_discrete.py` | `FlowMatchEulerDiscreteScheduler` |
| LoRA | Low-rank update | `lora.py` | `LoRALinearLayer` |
| DiT | Transformer denoiser | `dit_transformer_2d.py` | `DiTTransformer2DModel` |

---

## Theoretical Concepts → Implementation

### Forward Diffusion (Adding Noise)

**Theory**: `q(x_t | x_0) = N(√α̅_t x_0, (1 - α̅_t)I)`

**Code**: `DDPMScheduler.add_noise()`
```python
noisy_sample = sqrt_alpha_prod * original + sqrt_one_minus_alpha_prod * noise
```

### Reverse Diffusion (Denoising)

**Theory**: `p_θ(x_{t-1} | x_t) = N(μ_θ(x_t, t), Σ_θ(x_t, t))`

**Code**: `DDPMScheduler.step()`
```python
pred_original = (sample - sqrt_one_minus_alpha_prod * model_output) / sqrt_alpha_prod
pred_prev_sample = ... # Compute mean
variance = self._get_variance(t) * noise
return pred_prev_sample + variance
```

### Cross-Attention Conditioning

**Theory**: `Attention(Q, K, V) = softmax(QK^T / √d_k) V`
- Q from image features
- K, V from text embeddings

**Code**: `Attention.forward()` in `attention.py`
```python
query = self.to_q(hidden_states)  # Image
key = self.to_k(encoder_hidden_states)  # Text
value = self.to_v(encoder_hidden_states)  # Text
attention_output = scaled_dot_product_attention(query, key, value)
```

---

## Related Documentation

- **Top 50 Critical APIs**: `01_TOP_50_CRITICAL_APIs.md`
- **Component Reference Table**: `02_COMPONENT_REFERENCE_TABLE.md`
- **Algorithmic Mechanisms**: `03_ALGORITHMIC_MECHANISMS.md`
- **Annotated Code**: `../annotated_code/`
- **Tutorials**: `../tutorials/`
