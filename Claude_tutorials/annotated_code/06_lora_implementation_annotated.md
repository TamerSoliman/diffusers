# Annotated: LoRA Implementation

**File**: `src/diffusers/models/lora.py`

## LoRA Concept

**LoRA** (Low-Rank Adaptation) decomposes weight updates:

```
Original weight: W (d × d)
LoRA update: ΔW = B @ A

Where:
- B: (d × r) matrix
- A: (r × d) matrix  
- r: rank (typically 4-64)

Final weight: W' = W + ΔW = W + B @ A
```

**Key insight**: r << d, so much fewer parameters!

## LoRALinearLayer (Annotated)

```python
class LoRALinearLayer(nn.Module):
    """
    LoRA applied to a Linear layer.
    
    Adds low-rank decomposition: W' = W + alpha/rank * (B @ A)
    """
    
    def __init__(
        self,
        in_features: int,       # Input dimension
        out_features: int,      # Output dimension
        rank: int = 4,          # LoRA rank
        alpha: float = None,    # Scaling factor (default = rank)
    ):
        super().__init__()
        
        self.rank = rank
        self.alpha = alpha if alpha is not None else rank
        
        # ========== LORA MATRICES ==========
        
        # Down projection: (out_features × rank)
        self.down = nn.Linear(in_features, rank, bias=False)
        nn.init.normal_(self.down.weight, std=1 / rank)
        
        # Up projection: (rank × in_features)
        self.up = nn.Linear(rank, out_features, bias=False)
        nn.init.zeros_(self.up.weight)  # Initialize to zero (no change initially)
        
        # Scaling factor
        self.scale = self.alpha / self.rank
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply LoRA: output = hidden_states @ (W + scale * B @ A)
        
        Actually computed as:
        output = hidden_states @ W + scale * (hidden_states @ A @ B)
        """
        
        # Original linear layer output (W @ x)
        # Not shown here - added outside in LoRACompatibleLinear
        
        # LoRA path: scale * (down @ up) @ hidden_states
        # = scale * B @ A @ x
        lora_output = self.up(self.down(hidden_states))
        
        # Scale by alpha/rank
        lora_output = lora_output * self.scale
        
        return lora_output


class LoRACompatibleLinear(nn.Linear):
    """
    Linear layer that can be augmented with LoRA.
    
    Combines original weight W with LoRA update ΔW.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lora_layer = None  # Will be set when loading LoRA
    
    def set_lora_layer(self, lora_layer: LoRALinearLayer):
        """Attach LoRA layer."""
        self.lora_layer = lora_layer
    
    def forward(self, hidden_states: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        """
        Forward with optional LoRA.
        
        output = W @ x + scale * (B @ A @ x)
        """
        
        # ========== ORIGINAL LINEAR ==========
        # Standard linear: W @ x + b
        output = super().forward(hidden_states)
        
        # ========== ADD LORA (if present) ==========
        if self.lora_layer is not None:
            # Compute LoRA contribution: B @ A @ x
            lora_output = self.lora_layer(hidden_states)
            
            # Add to original output, scaled
            output = output + scale * lora_output
        
        return output
```

## Loading LoRA Weights

```python
def load_lora_weights(pipeline, lora_path):
    """
    Load LoRA weights into pipeline.
    
    Steps:
    1. Load LoRA state dict
    2. Find matching layers in UNet
    3. Attach LoRA layers
    """
    
    # ========== STEP 1: LOAD WEIGHTS ==========
    state_dict = torch.load(lora_path)
    # Keys like: "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.lora_down.weight"
    
    # ========== STEP 2: PARSE LAYER NAMES ==========
    lora_layers = {}
    for key, value in state_dict.items():
        if "lora_down" in key or "lora_up" in key:
            # Extract base layer name
            # "unet.down_blocks.0...to_q.lora_down.weight" → "unet.down_blocks.0...to_q"
            base_key = key.replace(".lora_down.weight", "").replace(".lora_up.weight", "")
            
            if base_key not in lora_layers:
                lora_layers[base_key] = {}
            
            if "lora_down" in key:
                lora_layers[base_key]["down"] = value
            else:
                lora_layers[base_key]["up"] = value
    
    # ========== STEP 3: ATTACH TO UNET ==========
    for layer_name, lora_weights in lora_layers.items():
        # Navigate to layer in UNet
        layer = get_layer_by_name(pipeline.unet, layer_name)
        
        # Create LoRA layer
        rank = lora_weights["down"].shape[0]  # Rank from down matrix shape
        in_features = lora_weights["down"].shape[1]
        out_features = lora_weights["up"].shape[1]
        
        lora_layer = LoRALinearLayer(
            in_features=in_features,
            out_features=out_features,
            rank=rank
        )
        
        # Load weights
        lora_layer.down.weight.data = lora_weights["down"]
        lora_layer.up.weight.data = lora_weights["up"]
        
        # Attach to original layer
        layer.set_lora_layer(lora_layer)
```

## LoRA Strength Control

```python
# ========== ADJUSTING LORA SCALE ==========

# Scale = 0.0: No LoRA effect (base model)
pipeline.set_lora_scale(0.0)

# Scale = 0.5: 50% LoRA effect
pipeline.set_lora_scale(0.5)

# Scale = 1.0: Full LoRA effect (default)
pipeline.set_lora_scale(1.0)

# Scale = 1.5: 150% LoRA effect (stronger)
pipeline.set_lora_scale(1.5)

# Implementation:
# output = W @ x + scale * (B @ A @ x)
```

## Training LoRA

```python
# Freeze base model
for param in unet.parameters():
    param.requires_grad = False

# Only train LoRA layers
lora_params = []
for name, module in unet.named_modules():
    if isinstance(module, LoRALinearLayer):
        for param in module.parameters():
            param.requires_grad = True
            lora_params.append(param)

# Optimizer only updates LoRA
optimizer = AdamW(lora_params, lr=1e-4)

# Training loop
for batch in dataloader:
    loss = compute_loss(batch)
    loss.backward()
    optimizer.step()  # Only updates LoRA weights
    optimizer.zero_grad()
```

## Parameter Efficiency

```python
# Example: SD 1.5 UNet
# Full model: 860M parameters

# LoRA with rank=4:
# Per linear layer: d × r + r × d = d × 2r
# If d=320, r=4: 320 × 8 = 2,560 parameters
# vs original: 320 × 320 = 102,400 parameters

# Total LoRA: ~400K parameters (0.05% of original!)
# File size: ~10 MB vs ~3.4 GB
```

## Multiple LoRAs

```python
# Load multiple LoRAs
pipeline.load_lora_weights("lora1.safetensors", adapter_name="style")
pipeline.load_lora_weights("lora2.safetensors", adapter_name="character")

# Use with different scales
pipeline.set_adapters(["style", "character"], [0.8, 1.0])

# Forward pass combines both:
# output = W @ x + 0.8 * (B1 @ A1 @ x) + 1.0 * (B2 @ A2 @ x)
```

## Fusing LoRA

```python
# Merge LoRA into base weights (faster inference)
pipeline.fuse_lora()

# Now W' = W + B @ A is the new base weight
# No LoRA overhead during forward pass

# Can't adjust scale anymore
# To undo: pipeline.unfuse_lora()
```

## References

- **Implementation**: `src/diffusers/models/lora.py`
- **Loading**: `src/diffusers/loaders/lora.py`
- **Tutorial 05**: LoRA Loading and Usage
- **Tutorial 07**: DreamBooth (trains LoRA)
- **Paper**: https://arxiv.org/abs/2106.09685
