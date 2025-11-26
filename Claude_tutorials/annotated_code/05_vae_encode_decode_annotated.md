# Annotated: VAE Encode/Decode

**File**: `src/diffusers/models/autoencoders/autoencoder_kl.py`

## VAE Role

**Encoder**: Compress image to latent (512×512 → 64×64)
**Decoder**: Decompress latent to image (64×64 → 512×512)

## AutoencoderKL Class (Annotated)

```python
class AutoencoderKL(ModelMixin, ConfigMixin):
    """
    Variational Autoencoder with KL divergence regularization.
    
    Used in Stable Diffusion for image ↔ latent conversion.
    """
    
    def __init__(
        self,
        in_channels: int = 3,          # RGB
        out_channels: int = 3,         # RGB
        down_block_types: Tuple[str] = (...),
        up_block_types: Tuple[str] = (...),
        block_out_channels: Tuple[int] = (128, 256, 512, 512),
        latent_channels: int = 4,      # Latent has 4 channels
        sample_size: int = 512,
    ):
        super().__init__()
        
        # ========== ENCODER ==========
        self.encoder = Encoder(
            in_channels=in_channels,
            out_channels=latent_channels,
            down_block_types=down_block_types,
            block_out_channels=block_out_channels,
        )
        # 512×512×3 → 64×64×8
        # (8 channels: 4 for mean, 4 for logvar)
        
        # ========== DECODER ==========
        self.decoder = Decoder(
            in_channels=latent_channels,
            out_channels=out_channels,
            up_block_types=up_block_types,
            block_out_channels=block_out_channels,
        )
        # 64×64×4 → 512×512×3
        
        # Quant and post-quant convolutions
        self.quant_conv = nn.Conv2d(2 * latent_channels, 2 * latent_channels, 1)
        self.post_quant_conv = nn.Conv2d(latent_channels, latent_channels, 1)
    
    def encode(self, x: torch.FloatTensor, return_dict: bool = True):
        """
        Encode image to latent distribution.
        
        Args:
            x: Image tensor [batch, 3, height, width], range [-1, 1]
        
        Returns:
            DiagonalGaussianDistribution with mean and logvar
        """
        
        # ========== STEP 1: ENCODER FORWARD ==========
        # Image → Latent features
        h = self.encoder(x)
        # Shape: [batch, 8, height//8, width//8]
        # 8 channels: 4 for mean, 4 for logvar
        
        # ========== STEP 2: QUANTIZATION CONV ==========
        moments = self.quant_conv(h)
        # Still [batch, 8, height//8, width//8]
        
        # ========== STEP 3: CREATE DISTRIBUTION ==========
        posterior = DiagonalGaussianDistribution(moments)
        # Splits into mean and logvar
        # mean: [batch, 4, height//8, width//8]
        # logvar: [batch, 4, height//8, width//8]
        
        if not return_dict:
            return (posterior,)
        
        return AutoencoderKLOutput(latent_dist=posterior)
    
    def decode(self, z: torch.FloatTensor, return_dict: bool = True):
        """
        Decode latent to image.
        
        Args:
            z: Latent tensor [batch, 4, height//8, width//8]
        
        Returns:
            Decoded image [batch, 3, height, width], range [-1, 1]
        """
        
        # ========== STEP 1: POST-QUANT CONV ==========
        z = self.post_quant_conv(z)
        # Shape: [batch, 4, height//8, width//8]
        
        # ========== STEP 2: DECODER FORWARD ==========
        # Latent → Image
        dec = self.decoder(z)
        # Shape: [batch, 3, height, width]
        # Range: [-1, 1] (tanh output)
        
        if not return_dict:
            return (dec,)
        
        return DecoderOutput(sample=dec)


class DiagonalGaussianDistribution:
    """
    Gaussian distribution parameterized by mean and logvar.
    """
    
    def __init__(self, parameters: torch.Tensor):
        # Split into mean and logvar
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        # Each: [batch, 4, height//8, width//8]
        
        # Clamp logvar for numerical stability
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        
        # Compute std from logvar
        self.std = torch.exp(0.5 * self.logvar)
    
    def sample(self, generator: Optional[torch.Generator] = None):
        """
        Sample from the distribution using reparameterization trick.
        
        z = mean + std * epsilon, where epsilon ~ N(0, 1)
        """
        # Reparameterization trick
        epsilon = torch.randn(
            self.mean.shape,
            generator=generator,
            device=self.mean.device,
            dtype=self.mean.dtype
        )
        
        # Sample: z = μ + σ * ε
        x = self.mean + self.std * epsilon
        return x
    
    def mode(self):
        """Return mean (deterministic)."""
        return self.mean
    
    def kl(self, other=None):
        """
        Compute KL divergence KL(this || N(0,1)).
        
        Used during VAE training to regularize latent space.
        """
        if other is None:
            # KL divergence with standard normal N(0, 1)
            return 0.5 * torch.sum(
                torch.pow(self.mean, 2) + self.std.pow(2) - 1.0 - self.logvar,
                dim=[1, 2, 3]
            )
```

## Encoding Flow

```python
# Input: RGB image [batch, 3, 512, 512], range [-1, 1]

image_tensor = preprocess(image)  # Normalize to [-1, 1]

# 1. Encode to distribution
posterior = vae.encode(image_tensor).latent_dist

# 2. Sample latent
latent = posterior.sample()  # [batch, 4, 64, 64]

# 3. Scale (important!)
latent = latent * 0.18215

# Now ready for diffusion
```

## Decoding Flow

```python
# Input: Latent [batch, 4, 64, 64]

# 1. Unscale
latent = latent / 0.18215

# 2. Decode
image = vae.decode(latent).sample  # [batch, 3, 512, 512]

# 3. Post-process
image = (image + 1.0) / 2.0  # [-1, 1] → [0, 1]
image = image.clamp(0, 1)

# 4. Convert to PIL
image = transforms.ToPILImage()(image[0])
```

## Scaling Factor 0.18215

**Why scale**?

- VAE output has arbitrary scale
- Scaling normalizes latent distribution
- Makes diffusion training more stable

```python
# Empirically determined constant
SCALING_FACTOR = 0.18215

# After encoding
latent = posterior.sample() * SCALING_FACTOR

# Before decoding
image = vae.decode(latent / SCALING_FACTOR).sample
```

## KL Divergence Regularization

During VAE training:

```python
# Reconstruction loss
recon_loss = F.mse_loss(reconstructed, target)

# KL divergence: encourages latent ~ N(0, 1)
kl_loss = posterior.kl().mean()

# Total VAE loss
vae_loss = recon_loss + kl_weight * kl_loss
```

**Purpose**: Makes latent space well-behaved for diffusion.

## Compression Ratio

```
Input:  512 × 512 × 3 = 786,432 values
Latent: 64 × 64 × 4 = 16,384 values

Compression: 786,432 / 16,384 = 48× smaller!
```

## References

- **Implementation**: `src/diffusers/models/autoencoders/autoencoder_kl.py`
- **Encoder**: `autoencoder_kl.py:Encoder`
- **Decoder**: `autoencoder_kl.py:Decoder`
- **Tutorial 19**: VAE Architecture Explained
