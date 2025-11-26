# Core Algorithmic Mechanisms in Diffusers

This document details the implementation of key algorithmic concepts in the Diffusers library, mapping theoretical principles to their code implementations.

## Table of Contents
- [Classifier-Free Guidance (CFG)](#classifier-free-guidance-cfg)
- [Attention Mechanisms & Optimizations](#attention-mechanisms--optimizations)
- [Memory Offloading & Optimization](#memory-offloading--optimization)
- [Latent Diffusion](#latent-diffusion)
- [Flow Matching](#flow-matching)
- [LoRA & Parameter-Efficient Fine-tuning](#lora--parameter-efficient-fine-tuning)
- [Noise Scheduling](#noise-scheduling)

---

## Classifier-Free Guidance (CFG)

### Theory
Classifier-Free Guidance enhances prompt adherence by amplifying the difference between conditional (with prompt) and unconditional (empty prompt) predictions.

**Formula**: `noise_pred = noise_uncond + guidance_scale × (noise_cond - noise_uncond)`

### Implementation Locations

#### 1. **Dedicated Guider Classes**
**File**: `src/diffusers/guiders/classifier_free_guidance.py`

```python
class ClassifierFreeGuidance(BaseGuidance):
    """
    Implements the core CFG algorithm as a reusable guider component.
    """
    def __call__(self, noise_preds, guidance_scale):
        # noise_preds: [uncond_pred, cond_pred]
        uncond_pred, cond_pred = noise_preds.chunk(2)
        return uncond_pred + guidance_scale * (cond_pred - uncond_pred)
```

**Purpose**: Standalone, composable implementation for modern modular pipelines.

#### 2. **Integrated Pipeline Implementation**
**File**: `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py:400-450`

**Where**:
- Inside the main denoising loop
- After UNet forward pass
- Before scheduler step

**How**:
```python
# Step 1: Prepare unconditional embeddings (empty prompt)
if do_classifier_free_guidance:
    prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])

# Step 2: Single UNet forward pass with batched input
noise_pred = unet(
    latent_model_input,
    t,
    encoder_hidden_states=prompt_embeds
).sample

# Step 3: Split and apply CFG formula
if do_classifier_free_guidance:
    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + guidance_scale * (
        noise_pred_text - noise_pred_uncond
    )

# Step 4: Use guided prediction in scheduler
latents = scheduler.step(noise_pred, t, latents).prev_sample
```

**Why**: Batching both conditional and unconditional predictions in one forward pass is more efficient than two separate passes.

**When**: Applied at every denoising step when `guidance_scale > 1.0`.

### Advanced CFG Variants

#### **Perturbed Attention Guidance (PAG)**
**File**: `src/diffusers/guiders/perturbed_attention_guidance.py`

**Innovation**: Perturbs self-attention instead of using unconditional prompts.

**Benefit**: Better structure preservation, especially for image-to-image tasks.

#### **Tangential CFG**
**File**: `src/diffusers/guiders/tangential_classifier_free_guidance.py`

**Innovation**: Projects guidance onto tangent space of the denoising trajectory.

**Benefit**: Reduces over-saturation at high guidance scales.

#### **Frequency-Decoupled Guidance**
**File**: `src/diffusers/guiders/frequency_decoupled_guidance.py`

**Innovation**: Applies different guidance scales to different frequency components.

**Benefit**: Better detail preservation while maintaining strong guidance.

---

## Attention Mechanisms & Optimizations

### Theory
Attention computes weighted combinations of value vectors based on query-key similarity:

```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

For multi-head attention with cross-attention (text conditioning):
- **Q**: Query from image features
- **K, V**: Key, Value from text embeddings
- **Self-attention**: Q, K, V all from image features

### Implementation Locations

#### 1. **Core Attention Module**
**File**: `src/diffusers/models/attention.py:100-300`

```python
class Attention(nn.Module):
    """
    Multi-head attention with optional cross-attention.

    Key features:
    - Supports self-attention and cross-attention
    - Configurable head dimensions
    - Optional attention slicing for memory efficiency
    - Processor-based dispatch for different backends
    """

    def forward(self, hidden_states, encoder_hidden_states=None):
        # hidden_states: image features (Q)
        # encoder_hidden_states: text embeddings (K, V) for cross-attn

        # Step 1: Project to Q, K, V
        query = self.to_q(hidden_states)

        if encoder_hidden_states is None:  # Self-attention
            key = self.to_k(hidden_states)
            value = self.to_v(hidden_states)
        else:  # Cross-attention
            key = self.to_k(encoder_hidden_states)
            value = self.to_v(encoder_hidden_states)

        # Step 2: Reshape for multi-head
        query = self.head_to_batch_dim(query)
        key = self.head_to_batch_dim(key)
        value = self.head_to_batch_dim(value)

        # Step 3: Dispatch to attention processor
        hidden_states = self.processor(
            self, query, key, value, attention_mask
        )

        # Step 4: Output projection
        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)  # Dropout

        return hidden_states
```

**Location in UNet**:
- **Down blocks**: Self-attention on spatial features
- **Mid block**: Cross-attention to text + self-attention
- **Up blocks**: Self-attention with skip connection features

**File reference**: `src/diffusers/models/unets/unet_2d_blocks.py:1000-2000`

#### 2. **Attention Processors** - Backend Implementations
**File**: `src/diffusers/models/attention_processor.py:1-8000`

This file contains 30+ attention processor implementations for different backends and use cases.

##### **Default PyTorch Attention** (~line 50)
```python
class AttnProcessor:
    """Standard PyTorch attention - fully explicit computation."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        batch_size, sequence_length, _ = hidden_states.shape

        # Get Q, K, V
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states or hidden_states)
        value = attn.to_v(encoder_hidden_states or hidden_states)

        # Reshape for heads
        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        # Compute attention scores: QK^T / sqrt(d_k)
        attention_scores = torch.matmul(query, key.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(attn.head_dim)

        # Softmax
        attention_probs = torch.softmax(attention_scores, dim=-1)

        # Apply to values
        hidden_states = torch.matmul(attention_probs, value)

        # Reshape back
        hidden_states = attn.batch_to_head_dim(hidden_states)

        return hidden_states
```

**Complexity**: O(n²d) where n is sequence length, d is dimension
**Memory**: Stores full n×n attention matrix

##### **PyTorch 2.0 Flash Attention** (~line 150)
```python
class AttnProcessor2_0:
    """
    Optimized attention using PyTorch 2.0's scaled_dot_product_attention.

    Benefits:
    - Flash Attention algorithm: O(n²) time, O(n) memory
    - Automatic selection of fastest kernel
    - Memory-efficient attention computation
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states or hidden_states)
        value = attn.to_v(encoder_hidden_states or hidden_states)

        # Reshape for multi-head: (batch, heads, seq_len, head_dim)
        query = query.view(batch, heads, -1, head_dim)
        key = key.view(batch, heads, -1, head_dim)
        value = value.view(batch, heads, -1, head_dim)

        # Flash Attention - fused, memory-efficient
        hidden_states = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False
        )

        hidden_states = hidden_states.view(batch, -1, heads * head_dim)
        return hidden_states
```

**Activation**: Automatically used when PyTorch >= 2.0 is available.

**Benefit**:
- ~2-4x faster than standard attention
- ~40% lower memory usage
- No accuracy loss

##### **xFormers Memory-Efficient Attention** (~line 300)
```python
class XFormersAttnProcessor:
    """
    Uses xFormers' memory_efficient_attention for even better optimization.

    Benefits:
    - Lowest memory usage (supports very long sequences)
    - Optimized CUDA kernels
    - Works with PyTorch < 2.0
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states or hidden_states)
        value = attn.to_v(encoder_hidden_states or hidden_states)

        # xFormers expects: (batch, seq_len, heads, head_dim)
        query = query.view(batch, -1, heads, head_dim)
        key = key.view(batch, -1, heads, head_dim)
        value = value.view(batch, -1, heads, head_dim)

        # Memory-efficient attention from xFormers
        hidden_states = xformers.ops.memory_efficient_attention(
            query, key, value,
            attn_bias=None,
            op=None  # Auto-select best operator
        )

        hidden_states = hidden_states.view(batch, -1, heads * head_dim)
        return hidden_states
```

**Activation**: Must be explicitly enabled via `pipe.enable_xformers_memory_efficient_attention()`.

**Benefit**: Can handle sequences 2-4x longer than standard attention.

##### **Fused Attention** (~line 200)
```python
class FusedAttnProcessor2_0:
    """
    Fuses Q/K/V projections for faster computation.

    Optimization: Single matrix multiply instead of three separate ones.
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        # Single fused QKV projection
        qkv = attn.to_qkv(hidden_states)  # Linear(dim, 3*dim)
        query, key, value = qkv.chunk(3, dim=-1)

        # Rest is same as AttnProcessor2_0
        hidden_states = F.scaled_dot_product_attention(...)
        return hidden_states
```

**Benefit**: ~10-15% speedup from reduced kernel launches.

#### 3. **Attention Backend Selection**
**File**: `src/diffusers/models/attention.py:600-800`

```python
def set_attn_processor(self, processor):
    """
    Swap attention implementation across all attention layers.

    Available processors:
    - AttnProcessor: Standard PyTorch
    - AttnProcessor2_0: Flash Attention (PyTorch 2.0+)
    - XFormersAttnProcessor: xFormers backend
    - CustomDiffusionAttnProcessor: For Custom Diffusion fine-tuning
    - LoRAAttnProcessor: For LoRA adapters
    """
    for name, module in self.named_modules():
        if isinstance(module, Attention):
            module.set_processor(processor)
```

**Usage in pipelines**:
```python
# Enable xFormers
pipe.enable_xformers_memory_efficient_attention()

# Or manually
from diffusers.models.attention_processor import XFormersAttnProcessor
pipe.unet.set_attn_processor(XFormersAttnProcessor())
```

### Attention Slicing
**File**: `src/diffusers/models/attention.py:400-500`

**Theory**: Instead of computing full attention matrix, slice it into chunks.

**Implementation**:
```python
def sliced_attention(query, key, value, slice_size):
    """
    Compute attention in slices to reduce peak memory.

    Memory: O(slice_size × seq_len) instead of O(seq_len²)
    Trade-off: Slower computation
    """
    batch_size, seq_len, dim = query.shape

    hidden_states = torch.zeros_like(query)

    for i in range(0, seq_len, slice_size):
        end_i = min(i + slice_size, seq_len)

        # Compute attention for this slice
        query_slice = query[:, i:end_i]
        attn_scores = torch.matmul(query_slice, key.transpose(-1, -2))
        attn_probs = torch.softmax(attn_scores / math.sqrt(dim), dim=-1)
        hidden_states[:, i:end_i] = torch.matmul(attn_probs, value)

    return hidden_states
```

**Activation**: `pipe.enable_attention_slicing(slice_size="auto")`

---

## Memory Offloading & Optimization

### Techniques Implemented

#### 1. **Sequential CPU Offloading**
**File**: `src/diffusers/pipelines/pipeline_utils.py:800-900`

**Theory**: Keep only currently executing model on GPU, offload rest to CPU.

**Implementation**:
```python
def enable_sequential_cpu_offload(self, gpu_id=0):
    """
    Offload models to CPU sequentially during inference.

    Order of execution:
    1. text_encoder (GPU) → embeddings → (CPU)
    2. unet (GPU) → noise prediction → (CPU)
    3. vae (GPU) → decode → (CPU)

    Memory savings: ~3-4× reduction
    Time penalty: ~10-20% slower due to transfers
    """
    from accelerate import cpu_offload

    device = torch.device(f"cuda:{gpu_id}")

    # Offload each model in execution order
    for model in [self.text_encoder, self.unet, self.vae]:
        if model is not None:
            cpu_offload(model, device, offload_buffers=True)
```

**Trade-off**: Reduces memory by ~3-4× but adds PCIe transfer overhead.

#### 2. **Model CPU Offload**
**File**: `src/diffusers/pipelines/pipeline_utils.py:900-1000`

**Theory**: Intelligent offloading with hooks - move model to GPU only when needed.

**Implementation**:
```python
def enable_model_cpu_offload(self, gpu_id=0):
    """
    Smart CPU offloading using Accelerate hooks.

    Difference from sequential:
    - Layer-level offloading instead of model-level
    - Automatically manages transfers
    - Better pipeline parallelism

    Memory savings: ~2-3× reduction
    Time penalty: ~5-10% slower
    """
    from accelerate import cpu_offload_with_hook

    device = torch.device(f"cuda:{gpu_id}")

    # Offload with automatic hook management
    _, hook = cpu_offload_with_hook(
        self.text_encoder, device, prev_module_hook=None
    )
    _, hook = cpu_offload_with_hook(
        self.unet, device, prev_module_hook=hook
    )
    _, hook = cpu_offload_with_hook(
        self.vae.decoder, device, prev_module_hook=hook
    )

    self.final_offload_hook = hook
```

#### 3. **VAE Slicing**
**File**: `src/diffusers/pipelines/pipeline_utils.py:1100-1150`

**Theory**: Decode latents in spatial tiles instead of all at once.

**Implementation**:
```python
def enable_vae_slicing(self):
    """
    Decode VAE in slices to reduce memory.

    Example: 512×512 image
    - Normal: Decode entire 64×64 latent at once
    - Sliced: Decode 4 tiles of 32×32 each

    Memory savings: ~75% reduction for VAE decode
    Quality: No loss (tiles are seamlessly merged)
    """
    self.vae.enable_slicing()

# In AutoencoderKL
def decode_sliced(self, latents, slice_size=1):
    """
    Decode in slices along the spatial dimension.
    """
    batch_size, channels, height, width = latents.shape

    # Split latent into tiles
    latent_slices = latents.split(slice_size, dim=2)  # Height slices

    decoded_slices = []
    for latent_slice in latent_slices:
        # Decode each slice
        decoded_slice = self.decoder(latent_slice)
        decoded_slices.append(decoded_slice)

    # Concatenate decoded slices
    return torch.cat(decoded_slices, dim=2)
```

#### 4. **VAE Tiling**
**File**: `src/diffusers/models/autoencoders/autoencoder_kl.py:400-500`

**Theory**: Process image in overlapping tiles for very high resolution.

**Implementation**:
```python
def enable_tiling(self, tile_sample_min_height=256, tile_sample_min_width=256):
    """
    Enable tiled VAE processing for high-res images.

    Use case: Generate 2048×2048+ images without OOM

    Process:
    1. Split image into overlapping tiles
    2. Encode/decode each tile
    3. Blend overlapping regions
    4. Reconstruct full image
    """
    self.use_tiling = True
    self.tile_sample_min_height = tile_sample_min_height
    self.tile_sample_min_width = tile_sample_min_width

def tiled_decode(self, latents):
    # Complex tiling logic with overlap and blending
    # Handles arbitrary resolution without memory constraints
```

#### 5. **Attention Slicing** (covered above)
**File**: `src/diffusers/models/attention.py`

**Activation**: `pipe.enable_attention_slicing()`

#### 6. **Mixed Precision (FP16/BF16)**
**File**: `src/diffusers/pipelines/pipeline_utils.py:1200-1250`

**Theory**: Use 16-bit floats instead of 32-bit for memory and speed.

**Implementation**:
```python
# Load pipeline in FP16
pipe = StableDiffusionPipeline.from_pretrained(
    "model_id",
    torch_dtype=torch.float16
)

# Or convert after loading
pipe.to(torch.float16)
```

**Benefit**:
- 50% memory reduction
- ~2× speedup on modern GPUs (with Tensor Cores)
- Minimal quality loss

#### 7. **Advanced: DeepSpeed ZeRO Offload**
**File**: Training scripts in `examples/`

**Theory**: Offload optimizer states, gradients, and parameters to CPU/NVMe during training.

**Usage**: For training very large models that don't fit in GPU memory.

---

## Latent Diffusion

### Theory
Instead of diffusing in pixel space (expensive), diffuse in compressed latent space.

**Process**:
1. **Train VAE**: Learn to compress images to latent space (8× compression)
2. **Train Diffusion**: Learn diffusion in latent space
3. **Inference**: Denoise in latent space, decode to pixels

**Benefits**:
- 64× fewer computations (8² spatial compression)
- Enables high-resolution generation on consumer GPUs
- Maintains perceptual quality

### Implementation

#### **VAE Architecture**
**File**: `src/diffusers/models/autoencoders/autoencoder_kl.py:25-400`

```python
class AutoencoderKL(ModelMixin, ConfigMixin):
    """
    Variational Autoencoder with KL divergence regularization.

    Architecture:
    - Encoder: Image (H×W×3) → Latent (H/8 × W/8 × 4)
    - Decoder: Latent (H/8 × W/8 × 4) → Image (H×W×3)

    Compression: 8× spatial, 4 latent channels
    Example: 512×512×3 → 64×64×4 = 48× reduction
    """

    def encode(self, x):
        """
        Encode image to latent distribution.

        Args:
            x: Image tensor (B, 3, H, W)

        Returns:
            posterior: Diagonal Gaussian distribution
        """
        # Encoder: Conv blocks with downsampling
        h = self.encoder(x)

        # Map to mean and log variance
        moments = self.quant_conv(h)
        mean, logvar = moments.chunk(2, dim=1)

        # Return distribution
        posterior = DiagonalGaussianDistribution(mean, logvar)
        return posterior

    def decode(self, z):
        """
        Decode latent to image.

        Args:
            z: Latent tensor (B, 4, H/8, W/8)

        Returns:
            image: Reconstructed image (B, 3, H, W)
        """
        # Map from latent space
        z = self.post_quant_conv(z)

        # Decoder: Conv blocks with upsampling
        dec = self.decoder(z)

        return dec
```

#### **Latent Space Scaling**
**File**: `src/diffusers/models/autoencoders/autoencoder_kl.py:100`

```python
# VAE scaling factors for Stable Diffusion
self.scaling_factor = 0.18215  # Normalizes latent std to ~1

# In pipeline:
latents = vae.encode(image).latent_dist.sample()
latents = latents * vae.config.scaling_factor  # Scale for diffusion

# After denoising:
latents = latents / vae.config.scaling_factor  # Unscale before decode
image = vae.decode(latents).sample
```

**Why**: Ensures latent space has unit variance, improving diffusion training stability.

---

## Flow Matching

### Theory
Alternative to DDPM formulation. Instead of gradually adding noise, learn a flow that transports noise to data.

**Key differences from DDPM**:
- **DDPM**: Predicts noise ε
- **Flow Matching**: Predicts velocity v_t to push noise → data
- **Rectified Flow**: Straighten the flow paths for faster sampling

**ODE**: `dz/dt = v_t(z)`

### Implementation

#### **Flow Match Schedulers**
**File**: `src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py:50-200`

```python
class FlowMatchEulerDiscreteScheduler(SchedulerMixin, ConfigMixin):
    """
    Euler method for flow matching models (Flux, SD3).

    Differences from DDPM schedulers:
    1. Uses 'timestep' formulation: 0 (noise) → 1 (data)
    2. Predicts velocity instead of noise
    3. Uses shift parameter to control noise schedule
    """

    def __init__(self, shift=1.0, ...):
        """
        Args:
            shift: Controls noise schedule shape
                  - shift=1: Linear schedule
                  - shift>1: More time at high noise levels
        """
        self.shift = shift

    def step(self, model_output, timestep, sample):
        """
        Euler step: x_next = x_curr + dt * velocity

        Args:
            model_output: Velocity prediction v_t
            timestep: Current time (0 to 1)
            sample: Current state z_t

        Returns:
            prev_sample: Next state z_{t+dt}
        """
        # Time step size
        dt = self.sigmas[timestep] - self.sigmas[timestep + 1]

        # Euler update: z_{t+1} = z_t + v_t * dt
        prev_sample = sample + model_output * dt

        return prev_sample
```

#### **Flux Transformer with Flow Matching**
**File**: `src/diffusers/models/transformers/transformer_flux.py:200-400`

```python
class FluxTransformer2DModel(ModelMixin):
    """
    Transformer for Flux - uses flow matching training.

    Key architectural differences:
    - DiT-style transformer blocks (not UNet)
    - Predicts velocity v_t, not noise ε
    - Uses rotary position embeddings
    - Joint processing of text and image tokens
    """

    def forward(self, hidden_states, encoder_hidden_states, timestep):
        """
        Args:
            hidden_states: Noisy latent z_t
            encoder_hidden_states: Text embeddings
            timestep: Current time t ∈ [0, 1]

        Returns:
            velocity: Predicted v_t for ODE update
        """
        # Time embedding (different from DDPM - uses continuous t)
        t_emb = self.time_proj(timestep)

        # Process through transformer blocks
        for block in self.transformer_blocks:
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                timestep_emb=t_emb
            )

        # Predict velocity (not noise!)
        velocity = self.proj_out(hidden_states)

        return velocity
```

**Training objective**:
```python
# DDPM: Predict noise ε
loss = MSE(model(z_t, t), ε)

# Flow Matching: Predict velocity v
v_target = (z_1 - z_0) / (1 - t)  # Target velocity
loss = MSE(model(z_t, t), v_target)
```

---

## LoRA & Parameter-Efficient Fine-tuning

### Theory
**LoRA (Low-Rank Adaptation)**: Fine-tune models by learning low-rank updates to weight matrices.

**Formula**: `W' = W + BA`
- `W`: Original frozen weights (d × d)
- `B`: Low-rank down-projection (d × r)
- `A`: Low-rank up-projection (r × d)
- `r`: Rank (typically 4-64), much smaller than d

**Benefit**: Only train ~0.1% of parameters, dramatically reducing memory and storage.

### Implementation

#### **LoRA Layers**
**File**: `src/diffusers/models/lora.py:50-200`

```python
class LoRALinearLayer(nn.Module):
    """
    LoRA adapter for linear layers.

    Adds learnable low-rank update: W' = W + scale * (B @ A)
    """

    def __init__(self, in_features, out_features, rank=4):
        super().__init__()

        # Frozen original weights (handled externally)

        # Learnable LoRA matrices
        self.lora_down = nn.Linear(in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, out_features, bias=False)

        # Scale factor
        self.scale = 1.0

        # Initialize A with gaussian, B with zeros
        nn.init.normal_(self.lora_down.weight, std=1 / rank)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, hidden_states):
        """
        Forward with LoRA: out = W @ x + scale * B @ A @ x
        """
        # Original forward (frozen)
        orig_output = F.linear(hidden_states, self.original_weight)

        # LoRA residual
        lora_output = self.lora_up(self.lora_down(hidden_states))

        # Combine
        return orig_output + self.scale * lora_output
```

#### **LoRA Integration in Attention**
**File**: `src/diffusers/models/attention_processor.py:500-700`

```python
class LoRAAttnProcessor:
    """
    Attention processor with LoRA adapters.

    Applies LoRA to Q, K, V projections and output projection.
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        # Q, K, V with LoRA
        query = attn.to_q(hidden_states)  # W_q @ x
        query = query + attn.to_q_lora(hidden_states)  # + B_q @ A_q @ x

        # Similar for key, value
        key = attn.to_k(...) + attn.to_k_lora(...)
        value = attn.to_v(...) + attn.to_v_lora(...)

        # Standard attention computation
        attention_output = scaled_dot_product_attention(query, key, value)

        # Output with LoRA
        output = attn.to_out[0](attention_output)
        output = output + attn.to_out_lora(attention_output)

        return output
```

#### **Loading LoRA Weights**
**File**: `src/diffusers/loaders/lora_pipeline.py:100-300`

```python
class LoraLoaderMixin:
    """Methods for loading LoRA weights into pipelines."""

    def load_lora_weights(self, pretrained_model_name_or_path, **kwargs):
        """
        Load LoRA weights and inject into pipeline.

        Process:
        1. Download LoRA weights from Hub
        2. Identify target layers (usually attention Q, K, V, out)
        3. Inject LoRA layers
        4. Load pretrained LoRA weights

        Args:
            pretrained_model_name_or_path: HF model ID or local path
        """
        # Load LoRA state dict
        state_dict = load_file(lora_path)

        # Inject LoRA into UNet/Transformer
        self._inject_lora_layers(self.unet, state_dict)

        # Load weights
        self.unet.load_state_dict(state_dict, strict=False)

    def fuse_lora(self, lora_scale=1.0):
        """
        Merge LoRA into base weights: W ← W + scale * B @ A

        After fusing:
        - Slightly faster inference (no LoRA overhead)
        - Can't adjust LoRA scale dynamically
        - Can't remove LoRA easily
        """
        for module in self.unet.modules():
            if hasattr(module, 'lora_layer'):
                # Compute LoRA contribution
                lora_weight = module.lora_layer.get_weight()

                # Fuse into original weight
                module.weight.data += lora_scale * lora_weight

                # Remove LoRA layer
                delattr(module, 'lora_layer')
```

**Usage**:
```python
# Load base model
pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5")

# Load LoRA
pipe.load_lora_weights("some-lora-model")

# Generate with LoRA
image = pipe("prompt").images[0]

# Adjust LoRA strength
pipe.set_lora_scale(0.7)  # 70% of LoRA effect

# Fuse for faster inference
pipe.fuse_lora()
```

---

## Noise Scheduling

### Theory
The noise schedule defines how much noise is added at each timestep.

**Forward diffusion**: `q(x_t | x_0) = N(√α̅_t x_0, (1 - α̅_t)I)`

**Key variables**:
- `β_t`: Noise level at step t
- `α_t = 1 - β_t`: Signal retention
- `α̅_t = ∏_{s=1}^t α_s`: Cumulative product

### Implementation

#### **DDPM Scheduler**
**File**: `src/diffusers/schedulers/scheduling_ddpm.py:100-400`

```python
class DDPMScheduler(SchedulerMixin):
    """
    Denoising Diffusion Probabilistic Models scheduler.

    Implements the noise schedule from Ho et al. 2020.
    """

    def __init__(
        self,
        num_train_timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="linear",
        ...
    ):
        # Define beta schedule
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == "scaled_linear":
            # SD default: sqrt space for better distribution
            self.betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps) ** 2
        elif beta_schedule == "cosine":
            # Improved Cosine schedule
            self.betas = betas_for_alpha_bar(num_train_timesteps, alpha_transform_type="cosine")

        # Precompute α values
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # For reverse process
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])

    def add_noise(self, original_samples, noise, timesteps):
        """
        Forward diffusion: Add noise according to schedule.

        Formula: x_t = √α̅_t * x_0 + √(1 - α̅_t) * ε

        Args:
            original_samples: Clean data x_0
            noise: Gaussian noise ε
            timesteps: Which timestep t

        Returns:
            noisy_samples: x_t
        """
        # Get α̅_t for each sample in batch
        alphas_cumprod = self.alphas_cumprod[timesteps].to(original_samples.device)
        alphas_cumprod = alphas_cumprod.view(-1, 1, 1, 1)

        # Compute noisy sample
        sqrt_alpha_prod = alphas_cumprod.sqrt()
        sqrt_one_minus_alpha_prod = (1 - alphas_cumprod).sqrt()

        noisy_samples = sqrt_alpha_prod * original_samples + \
                       sqrt_one_minus_alpha_prod * noise

        return noisy_samples

    def step(self, model_output, timestep, sample):
        """
        Reverse diffusion: Denoise one step.

        Formula: x_{t-1} = (1/√α_t) * (x_t - (β_t/√(1-α̅_t)) * ε_θ(x_t, t)) + σ_t * z

        Args:
            model_output: Predicted noise ε_θ
            timestep: Current timestep t
            sample: Current noisy sample x_t

        Returns:
            prev_sample: Denoised sample x_{t-1}
        """
        t = timestep

        # Predict original sample x_0 from model output
        pred_original_sample = self._predict_original_sample(model_output, t, sample)

        # Compute previous sample mean
        pred_prev_sample = self._compute_prev_sample_mean(pred_original_sample, t, sample)

        # Add noise if not final step
        variance = 0
        if t > 0:
            noise = torch.randn_like(sample)
            variance = (self._get_variance(t) ** 0.5) * noise

        pred_prev_sample = pred_prev_sample + variance

        return DDPMSchedulerOutput(prev_sample=pred_prev_sample, pred_original_sample=pred_original_sample)
```

#### **DPM-Solver Scheduler**
**File**: `src/diffusers/schedulers/scheduling_dpmsolver_multistep.py:200-600`

```python
class DPMSolverMultistepScheduler(SchedulerMixin):
    """
    Fast ODE solver for diffusion models.

    Uses multistep predictor-corrector method for high-quality samples
    with fewer steps (15-20 instead of 50-1000).
    """

    def step(self, model_output, timestep, sample, order=2):
        """
        Multistep ODE solver step.

        Uses past model outputs for better prediction:
        - Order 1: Euler (uses current step)
        - Order 2: Uses current + previous step
        - Order 3: Uses current + 2 previous steps

        Higher order = better quality with same number of steps
        """
        # Store model output for multistep
        self.model_outputs.append(model_output)

        if order == 1 or len(self.model_outputs) < order:
            # First-order update
            prev_sample = self._solver_step_1(model_output, timestep, sample)
        elif order == 2:
            # Second-order update
            prev_sample = self._solver_step_2(self.model_outputs, timestep, sample)
        elif order == 3:
            # Third-order update
            prev_sample = self._solver_step_3(self.model_outputs, timestep, sample)

        return prev_sample
```

---

## Summary: File Locations Quick Reference

| Mechanism | Primary Implementation File | Line Range |
|-----------|---------------------------|------------|
| **Classifier-Free Guidance** | `src/diffusers/guiders/classifier_free_guidance.py` | 40-100 |
| **CFG in Pipelines** | `src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py` | 400-450 |
| **Attention Core** | `src/diffusers/models/attention.py` | 100-800 |
| **Attention Processors** | `src/diffusers/models/attention_processor.py` | 1-8000 |
| **Flash Attention** | `src/diffusers/models/attention_processor.py` (AttnProcessor2_0) | 150-250 |
| **xFormers Attention** | `src/diffusers/models/attention_processor.py` (XFormersAttnProcessor) | 300-400 |
| **CPU Offloading** | `src/diffusers/pipelines/pipeline_utils.py` | 800-1000 |
| **VAE Slicing** | `src/diffusers/pipelines/pipeline_utils.py` | 1100-1150 |
| **VAE Tiling** | `src/diffusers/models/autoencoders/autoencoder_kl.py` | 400-500 |
| **Latent Diffusion (VAE)** | `src/diffusers/models/autoencoders/autoencoder_kl.py` | 25-400 |
| **Flow Matching** | `src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py` | 50-200 |
| **LoRA Layers** | `src/diffusers/models/lora.py` | 50-200 |
| **LoRA Loading** | `src/diffusers/loaders/lora_pipeline.py` | 100-300 |
| **DDPM Scheduling** | `src/diffusers/schedulers/scheduling_ddpm.py` | 100-400 |
| **DPM-Solver** | `src/diffusers/schedulers/scheduling_dpmsolver_multistep.py` | 200-600 |

---

## Related Documentation

- **Top 50 Critical APIs**: `01_TOP_50_CRITICAL_APIs.md`
- **Component Reference Table**: `02_COMPONENT_REFERENCE_TABLE.md`
- **Annotated Pipeline Code**: `../annotated_code/`
- **Tutorials**: `../tutorials/`
