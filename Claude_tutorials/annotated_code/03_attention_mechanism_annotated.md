# Annotated: Attention Mechanism

**File**: `src/diffusers/models/attention.py`

## Attention in Diffusion Models

Two types of attention in Stable Diffusion:
1. **Self-attention**: Image features attend to each other
2. **Cross-attention**: Image features attend to text

## Basic Attention Implementation

```python
class Attention(nn.Module):
    """
    Multi-head attention layer used in UNet.
    
    Supports both self-attention and cross-attention.
    """
    
    def __init__(
        self,
        query_dim: int,           # Dimension of query (image features)
        heads: int = 8,            # Number of attention heads
        dim_head: int = 64,        # Dimension per head
        dropout: float = 0.0,
        cross_attention_dim: Optional[int] = None,  # For cross-attention (text dim)
    ):
        super().__init__()
        
        inner_dim = dim_head * heads  # Total dimension
        
        # Query, Key, Value projections
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        
        # For cross-attention: K and V come from different source
        context_dim = cross_attention_dim if cross_attention_dim is not None else query_dim
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        
        # Output projection
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )
        
        self.heads = heads
        self.scale = dim_head ** -0.5  # 1 / sqrt(dim_head) for scaled dot-product
    
    def forward(
        self,
        hidden_states,                    # Image features [batch, seq_len, dim]
        encoder_hidden_states=None,      # Text features [batch, 77, 768] (if cross-attn)
        attention_mask=None,
    ):
        """
        Forward pass for attention.
        
        Args:
            hidden_states: Image features [batch, height*width, channels]
            encoder_hidden_states: Text features (None for self-attention)
        """
        
        batch_size, sequence_length, _ = hidden_states.shape
        
        # ========== STEP 1: PROJECT TO Q, K, V ==========
        
        # Query always from hidden_states (image)
        query = self.to_q(hidden_states)
        # Shape: [batch, seq_len, inner_dim]
        
        # Self-attention: K and V also from hidden_states
        # Cross-attention: K and V from encoder_hidden_states (text)
        is_cross_attention = encoder_hidden_states is not None
        
        if is_cross_attention:
            # Cross-attention: image attends to text
            key = self.to_k(encoder_hidden_states)
            value = self.to_v(encoder_hidden_states)
            # Shape: [batch, 77, inner_dim] for SD with 77 text tokens
        else:
            # Self-attention: image attends to itself
            key = self.to_k(hidden_states)
            value = self.to_v(hidden_states)
            # Shape: [batch, seq_len, inner_dim]
        
        # ========== STEP 2: RESHAPE FOR MULTI-HEAD ==========
        
        # Split into multiple heads
        # [batch, seq, heads * dim_head] → [batch * heads, seq, dim_head]
        query = self.reshape_heads_to_batch_dim(query)
        key = self.reshape_heads_to_batch_dim(key)
        value = self.reshape_heads_to_batch_dim(value)
        
        # ========== STEP 3: SCALED DOT-PRODUCT ATTENTION ==========
        
        # Compute attention scores
        attention_scores = torch.matmul(query, key.transpose(-1, -2))
        # Shape: [batch * heads, seq_len_q, seq_len_k]
        # For self-attn: [batch * heads, seq_len, seq_len]
        # For cross-attn: [batch * heads, height*width, 77]
        
        # Scale by sqrt(dim_head) to prevent softmax saturation
        attention_scores = attention_scores * self.scale
        
        # Apply attention mask (if provided)
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask
        
        # Softmax to get attention weights
        attention_probs = attention_scores.softmax(dim=-1)
        # Each row sums to 1.0
        # attention_probs[i, j, k] = "how much position i attends to position k"
        
        # ========== STEP 4: APPLY ATTENTION TO VALUES ==========
        
        # Weighted sum of values based on attention weights
        hidden_states = torch.matmul(attention_probs, value)
        # Shape: [batch * heads, seq_len_q, dim_head]
        
        # ========== STEP 5: MERGE HEADS AND PROJECT OUTPUT ==========
        
        # Reshape back: [batch * heads, seq, dim_head] → [batch, seq, heads * dim_head]
        hidden_states = self.reshape_batch_dim_to_heads(hidden_states)
        
        # Final linear projection
        hidden_states = self.to_out(hidden_states)
        # Shape: [batch, seq_len, query_dim]
        
        return hidden_states
    
    def reshape_heads_to_batch_dim(self, tensor):
        """
        Reshape for multi-head attention.
        [batch, seq, heads * dim_head] → [batch * heads, seq, dim_head]
        """
        batch_size, seq_len, dim = tensor.shape
        tensor = tensor.reshape(batch_size, seq_len, self.heads, dim // self.heads)
        tensor = tensor.permute(0, 2, 1, 3).reshape(batch_size * self.heads, seq_len, dim // self.heads)
        return tensor
    
    def reshape_batch_dim_to_heads(self, tensor):
        """
        Reshape back from multi-head.
        [batch * heads, seq, dim_head] → [batch, seq, heads * dim_head]
        """
        batch_size, seq_len, dim = tensor.shape
        tensor = tensor.reshape(batch_size // self.heads, self.heads, seq_len, dim)
        tensor = tensor.permute(0, 2, 1, 3).reshape(batch_size // self.heads, seq_len, self.heads * dim)
        return tensor
```

## Self-Attention vs Cross-Attention

### Self-Attention

```python
# Image features attend to each other
Q = to_q(image_features)     # [batch, 4096, 320]
K = to_k(image_features)     # [batch, 4096, 320]
V = to_v(image_features)     # [batch, 4096, 320]

attention = softmax(Q @ K.T / sqrt(dim_head)) @ V
# Result: Each spatial position sees all other positions
```

**Purpose**: Capture spatial relationships within the image

### Cross-Attention

```python
# Image features attend to text
Q = to_q(image_features)      # [batch, 4096, 320]
K = to_k(text_embeddings)     # [batch, 77, 320]
V = to_v(text_embeddings)     # [batch, 77, 320]

attention = softmax(Q @ K.T / sqrt(dim_head)) @ V
# Result: Each image position attends to relevant text tokens
```

**Purpose**: Connect text prompt to image generation

## Attention Matrix Interpretation

```python
# attention_probs shape: [batch, seq_len_q, seq_len_k]

# For cross-attention: [batch, 4096, 77]
# attention_probs[i, j, k] = how much image position j attends to text token k

# Example:
# If generating "a red cat on a blue couch"
# Image positions corresponding to "cat" will attend strongly to tokens "red" and "cat"
# Image positions for "couch" will attend to "blue" and "couch"
```

## Memory Complexity

**Standard attention**: O(n²) memory for n tokens

```python
# For 64×64 latent (4096 spatial positions)
attention_matrix_size = 4096 × 4096 = 16,777,216 elements
memory = 16M × 4 bytes (FP32) = 64 MB per head
```

**With 8 heads**: 512 MB just for attention matrices!

This is why Flash Attention is important - it never materializes the full matrix.

## References

- **Implementation**: `src/diffusers/models/attention.py`
- **Flash Attention**: `src/diffusers/models/attention_processor.py:AttnProcessor2_0`
- **Paper**: "Attention Is All You Need" (https://arxiv.org/abs/1706.03762)
