# Tutorial 20: UNet Architecture Walkthrough

**Level**: Advanced
**Time**: 25 minutes
**Prerequisites**: Tutorial 10 (Diffusion Theory), Tutorial 11 (Pipeline Components)

## UNet Overview

**UNet2DConditionModel** predicts noise in latent space.

**Architecture**:
- **Encoder (Downsampling)**: Extract features
- **Middle Block**: Process bottleneck features  
- **Decoder (Upsampling)**: Reconstruct spatial resolution
- **Skip connections**: Preserve details

## Structure

```
Input: [batch, 4, 64, 64] latent
       + timestep embedding
       + text embeddings [batch, 77, 768]

Encoder (Down Blocks):
  DownBlock 1: [4, 64, 64] → [320, 64, 64]
  DownBlock 2: [320, 64, 64] → [640, 32, 32] (downsample)
  DownBlock 3: [640, 32, 32] → [1280, 16, 16] (downsample)
  DownBlock 4: [1280, 16, 16] → [1280, 8, 8] (downsample)

Middle Block:
  [1280, 8, 8] → [1280, 8, 8]
  (ResNet + Attention + ResNet)

Decoder (Up Blocks):
  UpBlock 1: [1280, 8, 8] + skip → [1280, 16, 16] (upsample)
  UpBlock 2: [1280, 16, 16] + skip → [640, 32, 32] (upsample)
  UpBlock 3: [640, 32, 32] + skip → [320, 64, 64] (upsample)
  UpBlock 4: [320, 64, 64] + skip → [320, 64, 64]

Output Conv: [320, 64, 64] → [4, 64, 64] predicted noise
```

**File**: `src/diffusers/models/unets/unet_2d_condition.py`

## Components

### ResNet Blocks

Spatial processing with residual connections:

```python
class ResnetBlock2D:
    def forward(self, x, temb):
        # Convolution + time embedding + activation
        residual = x
        x = self.conv1(x)
        x = x + temb  # Add time embedding
        x = self.nonlinearity(x)
        x = self.conv2(x)
        return x + residual  # Skip connection
```

### Attention Blocks

Two types:

**Self-Attention**: Image features attend to each other
**Cross-Attention**: Image features attend to text embeddings

```python
class Attention:
    def forward(self, hidden_states, encoder_hidden_states=None):
        # Self-attention
        if encoder_hidden_states is None:
            Q = K = V = project(hidden_states)
        # Cross-attention
        else:
            Q = project(hidden_states)
            K, V = project(encoder_hidden_states)
        
        attention = softmax(Q @ K.T / sqrt(dim)) @ V
        return attention
```

## Time Embedding

Timestep → sinusoidal embedding → MLP:

```python
def get_timestep_embedding(timesteps, dim):
    # Sinusoidal position encoding
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
    args = timesteps[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return embedding
```

## Skip Connections

Encoder features → Decoder (preserves spatial details):

```python
# Encoder
down_block_res_samples = []
for down_block in encoder:
    x = down_block(x)
    down_block_res_samples.append(x)

# Decoder
for up_block in decoder:
    res_sample = down_block_res_samples.pop()
    x = up_block(x, res_sample)  # Concatenate skip
```

## Key Concepts

✅ UNet: Encoder → Middle → Decoder
✅ ResNet blocks for spatial processing
✅ Attention for text conditioning
✅ Skip connections preserve details
✅ Timestep embeddings condition on noise level
✅ ~860M parameters (SD 1.5)

## References

- **Implementation**: `src/diffusers/models/unets/unet_2d_condition.py`
- **Attention**: `src/diffusers/models/attention.py`
