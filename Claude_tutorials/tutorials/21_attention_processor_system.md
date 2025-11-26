# Tutorial 21: Attention Processor System

**Level**: Advanced
**Time**: 20 minutes
**Prerequisites**: Tutorial 06 (Attention Optimization), Tutorial 20 (UNet Architecture)

## Attention Processor Overview

Diffusers uses **pluggable attention processors** for flexibility.

## Processor Types

### AttnProcessor (Standard)

```python
class AttnProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        Q, K, V = project(hidden_states, encoder_hidden_states)
        attention = softmax(Q @ K.T / sqrt(dim)) @ V
        return attention
```

**File**: `src/diffusers/models/attention_processor.py:50-150`

### AttnProcessor2_0 (Flash Attention)

```python
class AttnProcessor2_0:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        Q, K, V = project(hidden_states, encoder_hidden_states)
        attention = F.scaled_dot_product_attention(Q, K, V)
        return attention
```

Automatic in PyTorch 2.0+

### XFormersAttnProcessor

```python
import xformers.ops

class XFormersAttnProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        Q, K, V = project(hidden_states, encoder_hidden_states)
        attention = xformers.ops.memory_efficient_attention(Q, K, V)
        return attention
```

### SlicedAttnProcessor

```python
class SlicedAttnProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        # Process attention in slices
        outputs = []
        for slice in slices(hidden_states):
            output = compute_attention(slice)
            outputs.append(output)
        return concat(outputs)
```

## Swapping Processors

```python
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor2_0

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Set all to Flash Attention
pipe.unet.set_attn_processor(AttnProcessor2_0())

# Or set specific processors
processors = {}
for name in pipe.unet.attn_processors.keys():
    if "attn2" in name:  # Cross-attention
        processors[name] = AttnProcessor2_0()
    else:  # Self-attention
        processors[name] = XFormersAttnProcessor()

pipe.unet.set_attn_processor(processors)
```

## Custom Processors

```python
class CustomAttnProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None):
        # Custom logic
        Q, K, V = project(...)
        
        # Modify attention computation
        attention_scores = Q @ K.T / sqrt(dim)
        attention_probs = softmax(attention_scores)
        
        # Custom modifications
        attention_probs = my_custom_function(attention_probs)
        
        output = attention_probs @ V
        return output

pipe.unet.set_attn_processor(CustomAttnProcessor())
```

## Key Concepts

✅ Pluggable attention system
✅ Different processors: Standard, Flash, xFormers, Sliced
✅ Can swap processors on-the-fly
✅ Custom processors for research

## References

- **Implementation**: `src/diffusers/models/attention_processor.py`
- **Tutorial 06**: Attention Optimization
