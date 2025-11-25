# Tutorial 19: VAE Architecture Explained

**Level**: Advanced
**Time**: 20 minutes
**Prerequisites**: Tutorial 10 (Diffusion Theory), Tutorial 11 (Pipeline Components)

## VAE Overview

**Variational Autoencoder** in Stable Diffusion:
- **Encoder**: Image → Latent (compression)
- **Decoder**: Latent → Image (decompression)
- **Compression**: 8× spatial (512×512 → 64×64)

## Architecture

```
Encoder:
  Input: [3, 512, 512] RGB image
  → Conv layers + Downsampling blocks
  → Output: [8, 64, 64] latent distribution (mean + logvar)

Latent:
  Sample from distribution → [4, 64, 64]
  Apply scaling factor 0.18215

Decoder:
  Input: [4, 64, 64] latent
  → Upsampling blocks + Conv layers
  → Output: [3, 512, 512] RGB image
```

**File**: `src/diffusers/models/autoencoders/autoencoder_kl.py`

## Usage

```python
from diffusers import AutoencoderKL
import torch

vae = AutoencoderKL.from_pretrained("sd-vae-ft-mse").to("cuda")

# Encode
image_tensor = ...  # [1, 3, 512, 512], range [-1, 1]
latent = vae.encode(image_tensor).latent_dist.sample() * 0.18215

# Decode
reconstructed = vae.decode(latent / 0.18215).sample
```

## KL Divergence

"KL" = Kullback-Leibler divergence

Regularizes latent space:
```python
posterior = vae.encode(image).latent_dist
latent = posterior.sample()
kl_loss = posterior.kl().mean()  # Encourages latent ~ N(0, I)
```

## VAE Variants

**sd-vae-ft-mse**: Fine-tuned for better reconstruction
**sd-vae-ft-ema**: EMA version

```python
# Better quality VAE
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
pipe.vae = vae
```

## VAE Tiling

For high-resolution images:

```python
pipe.enable_vae_tiling()
image = pipe(prompt, height=2048, width=2048).images[0]
```

## Key Concepts

✅ VAE: Encoder + Decoder
✅ 8× spatial compression
✅ KL regularization for latent distribution
✅ Scaling factor: 0.18215
✅ Can swap VAE for better quality
✅ VAE tiling for high-res

## References

- **Implementation**: `src/diffusers/models/autoencoders/autoencoder_kl.py`
- **Better VAE**: https://huggingface.co/stabilityai/sd-vae-ft-mse
