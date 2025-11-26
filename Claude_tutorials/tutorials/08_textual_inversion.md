# Tutorial 08: Textual Inversion

**Level**: Intermediate to Advanced
**Time**: 30 minutes (reading) + 1-3 hours (training)
**Prerequisites**: Tutorial 01 (Basic Text-to-Image), Tutorial 07 (DreamBooth)

## What is Textual Inversion?

**Textual Inversion** learns a **new token embedding** that represents a specific concept, object, or style using just 3-5 images.

**Key Difference from DreamBooth**:
- **DreamBooth**: Fine-tunes the UNet (model weights)
- **Textual Inversion**: Only learns new embeddings (text encoder vocabulary)

**Paper**: "An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion" (NVIDIA, 2022)
**arXiv**: https://arxiv.org/abs/2208.01618

### How It Works

```
1. Start with a placeholder token: "<my-cat>"
2. Initialize embedding randomly (or from similar word like "cat")
3. Train only this embedding while keeping model frozen
4. Result: "<my-cat>" = vector that represents your specific cat
```

After training:
```python
image = pipe("a photo of <my-cat> on a couch").images[0]
```

## Textual Inversion vs DreamBooth

| Feature | Textual Inversion | DreamBooth LoRA |
|---------|-------------------|-----------------|
| **What's trained** | Text embedding | UNet weights |
| **File size** | ~3-10 KB | ~10-100 MB |
| **Training time** | 5-30 minutes | 10-60 minutes |
| **Images needed** | 3-5 | 5-10 |
| **Quality** | Good for simple concepts | Better for complex subjects |
| **Use case** | Styles, simple objects | Specific subjects/faces |
| **Flexibility** | Works across models | Model-specific |
| **Memory** | Very low | Low-medium |

**When to use Textual Inversion**:
- ✅ Learning artistic styles
- ✅ Simple objects or concepts
- ✅ Want tiny file size
- ✅ Limited training data (3-5 images)
- ✅ Want to combine with other techniques

**When to use DreamBooth**:
- ✅ Complex subjects (faces, pets)
- ✅ Need precise identity preservation
- ✅ Have 5+ high-quality images
- ✅ Want best quality

## Installation

```bash
# Clone diffusers repo
git clone https://github.com/huggingface/diffusers
cd diffusers

# Install dependencies
pip install -U -r examples/textual_inversion/requirements.txt
```

## Preparing Your Dataset

### Image Requirements

**Quantity**: 3-5 images (fewer than DreamBooth!)
- **Minimum**: 3 images
- **Recommended**: 4-5 images
- **Maximum useful**: ~5-7 images

**Quality**:
- ✅ High resolution (512×512+)
- ✅ Consistent style/concept
- ✅ Good lighting
- ✅ Varied compositions
- ❌ Mixed concepts
- ❌ Low resolution

### Dataset Structure

```
my_concept/
├── image1.jpg
├── image2.jpg
├── image3.jpg
├── image4.jpg
└── image5.jpg
```

All images should be in a single directory.

### Choosing a Placeholder Token

**Format**: Use angle brackets
```
<my-concept>
<xyz-cat>
<special-style>
<object-name>
```

**Important**:
- Must use `<token>` format (angle brackets)
- Token should be unique (not a common word)
- Will be added to text encoder vocabulary

## Basic Training Script

### Training Textual Inversion (SD 1.5)

```bash
export MODEL_NAME="stable-diffusion-v1-5/stable-diffusion-v1-5"
export DATA_DIR="path/to/my_concept"
export OUTPUT_DIR="path/to/output"

accelerate launch examples/textual_inversion/textual_inversion.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$DATA_DIR \
  --learnable_property="object" \
  --placeholder_token="<my-concept>" \
  --initializer_token="object" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --max_train_steps=3000 \
  --learning_rate=5.0e-04 \
  --scale_lr \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --output_dir=$OUTPUT_DIR
```

**File**: `examples/textual_inversion/textual_inversion.py`

### Parameter Explanation

| Parameter | What It Does | Typical Value |
|-----------|--------------|---------------|
| `pretrained_model_name_or_path` | Base model | "sd-v1-5" or "sdxl-1.0" |
| `train_data_dir` | Training images folder | Path to images |
| `placeholder_token` | Token to learn | "<my-concept>" |
| `initializer_token` | Starting point | "object", "style", etc. |
| `learnable_property` | What you're teaching | "object" or "style" |
| `resolution` | Training resolution | 512 (SD1.5), 1024 (SDXL) |
| `max_train_steps` | Training iterations | 3000-5000 |
| `learning_rate` | Step size | 5e-4 to 1e-3 |
| `scale_lr` | Scale LR by batch size | Flag (recommended) |

### Learnable Property Types

```bash
# For objects/subjects
--learnable_property="object" \
--initializer_token="object"  # or "cat", "person", etc.

# For artistic styles
--learnable_property="style" \
--initializer_token="style"  # or "painting", "art", etc.
```

## Training Examples

### Example 1: Training on an Object

```bash
# Dataset: 5 photos of a specific toy
export MODEL_NAME="stable-diffusion-v1-5/stable-diffusion-v1-5"
export DATA_DIR="my_toy_images"
export OUTPUT_DIR="my_toy_embedding"

accelerate launch examples/textual_inversion/textual_inversion.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$DATA_DIR \
  --learnable_property="object" \
  --placeholder_token="<my-toy>" \
  --initializer_token="toy" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --max_train_steps=3000 \
  --learning_rate=5.0e-04 \
  --scale_lr \
  --lr_scheduler="constant" \
  --output_dir=$OUTPUT_DIR \
  --save_steps=500 \
  --mixed_precision="fp16"
```

### Example 2: Training on an Artistic Style

```bash
# Dataset: 4-5 artworks in a specific style
export DATA_DIR="artist_style_images"
export OUTPUT_DIR="artist_style_embedding"

accelerate launch examples/textual_inversion/textual_inversion.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --train_data_dir=$DATA_DIR \
  --learnable_property="style" \
  --placeholder_token="<artist-style>" \
  --initializer_token="art" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --max_train_steps=4000 \
  --learning_rate=5.0e-04 \
  --scale_lr \
  --output_dir=$OUTPUT_DIR \
  --validation_prompt="a portrait in the style of <artist-style>" \
  --validation_epochs=250 \
  --num_validation_images=4 \
  --mixed_precision="fp16"
```

## Using Your Trained Embedding

### Loading the Embedding

```python
from diffusers import StableDiffusionPipeline
import torch

# Load base model
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load learned embedding
pipe.load_textual_inversion("path/to/output/learned_embeds.bin")

# Or load from HuggingFace Hub
# pipe.load_textual_inversion("username/my-concept")

# Use the token in prompts
image = pipe("a photo of <my-concept> on a table").images[0]
```

### Multiple Embeddings

```python
# Load multiple concepts
pipe.load_textual_inversion("path/to/concept1/learned_embeds.bin", token="<concept1>")
pipe.load_textual_inversion("path/to/concept2/learned_embeds.bin", token="<concept2>")

# Combine in one prompt
image = pipe("a photo of <concept1> and <concept2> together").images[0]
```

### Testing Different Prompts

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    torch_dtype=torch.float16
).to("cuda")

pipe.load_textual_inversion("path/to/output/learned_embeds.bin")

# Test various scenarios
prompts = [
    "a photo of <my-concept>",
    "<my-concept> on a beach",
    "<my-concept> in a forest",
    "oil painting of <my-concept>",
    "3D render of <my-concept>",
]

for i, prompt in enumerate(prompts):
    image = pipe(prompt, num_inference_steps=50).images[0]
    image.save(f"test_{i}.png")
```

## Hyperparameter Tuning

### Learning Rate

```bash
# Too low: Slow learning, may not converge
--learning_rate=1.0e-04

# Recommended range
--learning_rate=5.0e-04  # Good default
--learning_rate=1.0e-03  # Faster learning

# Too high: Instability, poor quality
--learning_rate=5.0e-03
```

**With scale_lr**: Learning rate is automatically adjusted based on batch size

### Training Steps

```bash
# Too few: Undertraining
--max_train_steps=1000

# Recommended
--max_train_steps=3000  # Simple concepts
--max_train_steps=5000  # Complex concepts/styles

# Too many: Overfitting
--max_train_steps=10000
```

**Rule of thumb**: 500-1000 steps per training image

### Initializer Token

**Good initialization speeds up training**:

```bash
# For a cat
--initializer_token="cat"

# For a person
--initializer_token="person"

# For an art style
--initializer_token="painting"

# Generic
--initializer_token="object"  # or "style"
```

**Impact**: Better initialization = fewer steps needed

## Memory Optimization

### For Limited VRAM (8 GB)

```bash
accelerate launch examples/textual_inversion/textual_inversion.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --train_data_dir=$DATA_DIR \
  --learnable_property="object" \
  --placeholder_token="<my-concept>" \
  --initializer_token="object" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --max_train_steps=3000 \
  --learning_rate=5.0e-04 \
  --scale_lr \
  --mixed_precision="fp16" \
  --gradient_checkpointing \
  --enable_xformers_memory_efficient_attention \
  --output_dir=$OUTPUT_DIR
```

**Key flags**:
- `--mixed_precision="fp16"`: Half precision
- `--gradient_checkpointing`: Trade compute for memory
- `--enable_xformers_memory_efficient_attention`: Efficient attention

## Monitoring Training

### Validation During Training

```bash
# Generate validation images during training
--validation_prompt="a photo of <my-concept>" \
--num_validation_images=4 \
--validation_epochs=250  # Every 250 steps
```

### Checkpointing

```bash
# Save checkpoints during training
--save_steps=500 \
--checkpointing_steps=500

# Resume from checkpoint
--resume_from_checkpoint="path/to/checkpoint-1500"
```

### TensorBoard Logging

```bash
# Enable logging
--report_to="tensorboard"

# View logs
tensorboard --logdir=path/to/output/logs
```

## Advanced: Multiple Vectors

By default, Textual Inversion learns **one embedding vector**. You can learn **multiple vectors** for more complex concepts:

```bash
# Learn multiple vectors (more expressive)
--num_vectors=3  # or 5

# Increases embedding capacity
# Useful for complex styles or multi-faceted concepts
```

**Trade-off**:
- More vectors = more expressive but slower training
- 1 vector: Simple concepts
- 3-5 vectors: Complex concepts/styles

## Combining with Other Techniques

### Textual Inversion + LoRA

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Load textual inversion embedding
pipe.load_textual_inversion("path/to/embedding.bin")

# Load LoRA
pipe.load_lora_weights("path/to/lora")

# Use both
image = pipe(
    "a photo of <my-concept> in artistic style",  # Textual Inversion
    # LoRA modifies generation
).images[0]
```

### Textual Inversion + ControlNet

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny")
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "sd-v1-5",
    controlnet=controlnet
).to("cuda")

# Load textual inversion
pipe.load_textual_inversion("path/to/embedding.bin")

# Use with ControlNet
image = pipe(
    prompt="<my-concept> in a room",
    image=canny_image,
).images[0]
```

## Sharing Your Embeddings

### Save to HuggingFace Hub

```python
from huggingface_hub import HfApi

api = HfApi()

# Upload embedding
api.upload_file(
    path_or_fileobj="path/to/learned_embeds.bin",
    path_in_repo="learned_embeds.bin",
    repo_id="your-username/my-concept",
    repo_type="model",
)
```

### Load from HuggingFace Hub

```python
# Load embedding from Hub
pipe.load_textual_inversion("username/my-concept")

# Use it
image = pipe("a photo of <my-concept>").images[0]
```

### Finding Community Embeddings

Browse embeddings on HuggingFace:
- https://huggingface.co/models?other=textual_inversion
- https://civitai.com (filter by "Textual Inversion")

## Troubleshooting

### Issue: Embedding Doesn't Affect Generation

**Symptoms**: Using `<token>` produces generic results

**Solutions**:
```bash
# Train for more steps
--max_train_steps=5000

# Increase learning rate
--learning_rate=1.0e-03

# Use multiple vectors
--num_vectors=3

# Better initialization
--initializer_token="cat"  # Instead of "object"
```

### Issue: Overfitting

**Symptoms**: Only reproduces training images

**Solutions**:
```bash
# Reduce training steps
--max_train_steps=2000

# Lower learning rate
--learning_rate=2.5e-04

# Use fewer vectors
--num_vectors=1
```

### Issue: Poor Quality

**Solutions**:
1. **Check training images**: Need consistent, high-quality images
2. **Use better initializer**: Match concept closely
3. **Train longer**: Try 4000-5000 steps
4. **Increase resolution**: Train at 768 instead of 512
5. **Try SDXL**: Better quality than SD 1.5

### Issue: Token Not Found in Generation

**Error**: `Token <my-concept> not found`

**Solution**: Ensure exact token match
```python
# Training:
--placeholder_token="<my-concept>"

# Generation: Must match exactly
pipe("a photo of <my-concept>")  # ✅ Correct
pipe("a photo of my-concept")    # ❌ Missing < >
```

## Best Practices

### ✅ DO:
- Use 3-5 consistent, high-quality images
- Choose descriptive placeholder tokens (`<token>`)
- Use good initializer tokens (similar concepts)
- Monitor validation images during training
- Test with various prompts after training
- Save checkpoints for recovery
- Start with recommended hyperparameters

### ❌ DON'T:
- Mix different concepts in training data
- Use common words as tokens without `< >`
- Train for too long (overfitting)
- Expect perfect results from 1-2 images
- Use very low resolution images
- Forget to load the embedding before generation

## Example: Training a Style Embedding

### Step 1: Collect Images

```bash
mkdir art_style_images
# Add 4-5 artworks in your target style
```

### Step 2: Train

```bash
export MODEL_NAME="stable-diffusion-v1-5/stable-diffusion-v1-5"
export DATA_DIR="art_style_images"
export OUTPUT_DIR="art_style_embedding"

accelerate launch examples/textual_inversion/textual_inversion.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$DATA_DIR \
  --learnable_property="style" \
  --placeholder_token="<art-style>" \
  --initializer_token="art" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --max_train_steps=4000 \
  --learning_rate=5.0e-04 \
  --scale_lr \
  --lr_scheduler="constant" \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention \
  --validation_prompt="a mountain landscape in <art-style> style" \
  --num_validation_images=4 \
  --validation_epochs=250 \
  --save_steps=500 \
  --output_dir=$OUTPUT_DIR \
  --report_to="tensorboard"
```

### Step 3: Use the Style

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load your style embedding
pipe.load_textual_inversion("art_style_embedding/learned_embeds.bin")

# Apply style to different subjects
subjects = [
    "a portrait of a woman",
    "a cityscape at night",
    "a fantasy castle",
    "a cat sitting on a windowsill"
]

for i, subject in enumerate(subjects):
    prompt = f"{subject} in <art-style> style"
    image = pipe(prompt, num_inference_steps=50).images[0]
    image.save(f"styled_{i}.png")
```

## Training Configuration Examples

### Quick Test (Fast, Low Quality)

```bash
accelerate launch examples/textual_inversion/textual_inversion.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --train_data_dir=$DATA_DIR \
  --learnable_property="object" \
  --placeholder_token="<test>" \
  --initializer_token="object" \
  --resolution=512 \
  --train_batch_size=1 \
  --max_train_steps=1000 \
  --learning_rate=5.0e-04 \
  --output_dir=$OUTPUT_DIR
```

### Recommended (Balanced)

```bash
accelerate launch examples/textual_inversion/textual_inversion.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --train_data_dir=$DATA_DIR \
  --learnable_property="object" \
  --placeholder_token="<my-concept>" \
  --initializer_token="object" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --max_train_steps=3000 \
  --learning_rate=5.0e-04 \
  --scale_lr \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention \
  --validation_prompt="a photo of <my-concept>" \
  --validation_epochs=250 \
  --save_steps=500 \
  --output_dir=$OUTPUT_DIR
```

### High Quality (Best Results)

```bash
accelerate launch examples/textual_inversion/textual_inversion.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --train_data_dir=$DATA_DIR \
  --learnable_property="object" \
  --placeholder_token="<my-concept>" \
  --initializer_token="object" \
  --resolution=768 \
  --train_batch_size=2 \
  --gradient_accumulation_steps=4 \
  --num_vectors=3 \
  --max_train_steps=5000 \
  --learning_rate=5.0e-04 \
  --scale_lr \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention \
  --gradient_checkpointing \
  --validation_prompt="a photo of <my-concept>" \
  --num_validation_images=4 \
  --validation_epochs=200 \
  --save_steps=250 \
  --checkpointing_steps=250 \
  --output_dir=$OUTPUT_DIR \
  --report_to="tensorboard"
```

## Next Steps

- **Tutorial 07**: DreamBooth Training - Compare with Textual Inversion
- **Tutorial 09**: Custom Diffusion - Multi-concept training
- **Tutorial 05**: LoRA Loading - Combine techniques
- **Tutorial 15**: Advanced Prompting - Use embeddings effectively
- **Reference**: `examples/textual_inversion/` - Training scripts

## Key Concepts Learned

✅ Textual Inversion learns new embeddings, not model weights
✅ Very small file size (KB vs MB)
✅ Requires only 3-5 images
✅ Best for styles and simple concepts
✅ Can be combined with LoRA, ControlNet, etc.
✅ Multiple vectors for complex concepts
✅ Easy to share and load from HuggingFace Hub
✅ Faster training than DreamBooth

## References

- **Training Script**: `examples/textual_inversion/textual_inversion.py`
- **Paper**: https://arxiv.org/abs/2208.01618
- **Project Page**: https://textual-inversion.github.io/
- **Hugging Face Guide**: https://huggingface.co/docs/diffusers/training/text_inversion
- **Concepts Library**: https://huggingface.co/sd-concepts-library
