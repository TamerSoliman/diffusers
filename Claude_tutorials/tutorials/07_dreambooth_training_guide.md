# Tutorial 07: DreamBooth Training Guide

**Level**: Advanced
**Time**: 45 minutes (reading) + 2-6 hours (training)
**Prerequisites**: Tutorial 01 (Basic Text-to-Image), Tutorial 05 (LoRA Usage)

## What is DreamBooth?

**DreamBooth** is a technique to fine-tune diffusion models on a **specific subject** (person, object, style) with just **3-10 images**.

**Paper**: "DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation" (Google Research, 2022)
**arXiv**: https://arxiv.org/abs/2208.12242

### Key Concept

Train the model to associate a **unique identifier** (e.g., "sks dog") with your specific subject:

```
Training images: 5 photos of your dog
Prompt: "a photo of sks dog"
Result: Model learns YOUR specific dog
```

After training:
```python
image = pipe("sks dog on a beach").images[0]  # Your dog on a beach
image = pipe("sks dog wearing a hat").images[0]  # Your dog with a hat
```

### DreamBooth vs Other Methods

| Method | Images Needed | Training Time | Use Case |
|--------|---------------|---------------|----------|
| **DreamBooth** | 3-10 | 10-60 min | Specific subject/style |
| **Textual Inversion** | 3-5 | 5-30 min | Simple concepts |
| **Custom Diffusion** | 10-20 | 30-120 min | Multiple concepts |
| **Full Fine-tuning** | 1000+ | Hours-days | Domain adaptation |

## Two Training Modes

### 1. Full DreamBooth (Original)

Fine-tunes the **entire UNet**:
- **Size**: ~2-5 GB checkpoint
- **Quality**: Best results
- **Speed**: Slower training
- **Use**: When quality is critical

### 2. DreamBooth LoRA (Recommended)

Fine-tunes **low-rank adapters** only:
- **Size**: ~10-100 MB
- **Quality**: Very good results
- **Speed**: Faster training
- **Use**: Most practical choice

**This tutorial focuses on DreamBooth LoRA** (practical and efficient)

## Installation

```bash
# Clone diffusers repo
git clone https://github.com/huggingface/diffusers
cd diffusers

# Install dependencies
pip install -U -r examples/dreambooth/requirements.txt

# For LoRA training
pip install peft

# Optional: xFormers for memory efficiency
pip install xformers
```

## Preparing Your Dataset

### Image Requirements

**Quantity**: 3-10 images of your subject
- **Minimum**: 3 images (usable but limited)
- **Recommended**: 5-7 images (good balance)
- **Maximum useful**: ~10 images (diminishing returns)

**Quality**:
- ✅ High resolution (512×512 minimum, 768×768+ better)
- ✅ Different angles/poses
- ✅ Good lighting
- ✅ Clear subject (no occlusions)
- ✅ Varied backgrounds
- ❌ Blurry images
- ❌ Heavy filters/edits
- ❌ Cropped/partial subject

### Dataset Structure

```
my_dataset/
├── instance_images/
│   ├── image_1.jpg
│   ├── image_2.jpg
│   ├── image_3.jpg
│   ├── image_4.jpg
│   └── image_5.jpg
└── class_images/  (optional, for prior preservation)
    ├── class_1.jpg
    ├── class_2.jpg
    └── ...
```

### Choosing an Identifier Token

**Bad**: Common words
```
"dog"  # Too generic, conflicts with existing concept
"my dog"  # Model already knows "dog"
```

**Good**: Unique identifiers
```
"sks dog"  # Unique prefix + class
"xyz cat"  # Rare token + class
"ohwx person"  # Unique identifier
```

**Best practice**: Use a rare 3-4 letter combination + class name

## Basic Training Script

### Training DreamBooth LoRA (SD 1.5)

```bash
export MODEL_NAME="stable-diffusion-v1-5/stable-diffusion-v1-5"
export INSTANCE_DIR="path/to/instance_images"
export OUTPUT_DIR="path/to/output"

accelerate launch examples/dreambooth/train_dreambooth_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="a photo of sks dog" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=500 \
  --rank=4
```

**File**: `examples/dreambooth/train_dreambooth_lora.py`

### Parameter Explanation

| Parameter | What It Does | Typical Value |
|-----------|--------------|---------------|
| `pretrained_model_name_or_path` | Base model to fine-tune | "sd-v1-5" or "sdxl-1.0" |
| `instance_data_dir` | Your training images | Path to images |
| `output_dir` | Where to save LoRA | Path to output |
| `instance_prompt` | Prompt for your images | "a photo of sks dog" |
| `resolution` | Training resolution | 512 (SD1.5), 1024 (SDXL) |
| `train_batch_size` | Images per batch | 1 (limited VRAM) to 4 |
| `max_train_steps` | Training iterations | 500-1000 |
| `learning_rate` | Step size | 1e-4 to 5e-4 |
| `rank` | LoRA rank | 4-64 (higher = more params) |

### LoRA Rank Selection

```bash
# Small rank (faster, smaller file, may underfit)
--rank=4

# Medium rank (balanced, recommended)
--rank=8  # or --rank=16

# Large rank (slower, larger file, may overfit)
--rank=32  # or --rank=64
```

**Trade-off**:
- **Rank 4**: ~10 MB, faster training, good for simple subjects
- **Rank 16**: ~40 MB, balanced, recommended default
- **Rank 64**: ~150 MB, more expressive, risk of overfitting

## Training with Prior Preservation

**Problem**: Model may forget the general class ("dog") while learning your specific dog

**Solution**: Prior preservation - train on general class images simultaneously

```bash
export CLASS_DIR="path/to/class_images"

accelerate launch examples/dreambooth/train_dreambooth_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --instance_data_dir=$INSTANCE_DIR \
  --class_data_dir=$CLASS_DIR \
  --output_dir=$OUTPUT_DIR \
  --with_prior_preservation \
  --prior_loss_weight=1.0 \
  --instance_prompt="a photo of sks dog" \
  --class_prompt="a photo of dog" \
  --resolution=512 \
  --train_batch_size=1 \
  --max_train_steps=800 \
  --learning_rate=1e-4 \
  --rank=16 \
  --num_class_images=100
```

### Generating Class Images

```bash
# Auto-generate class images during training
--with_prior_preservation \
--num_class_images=100  # Generate 100 "dog" images
```

Or generate manually first:

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Generate 100 class images
import os
os.makedirs("class_images", exist_ok=True)

for i in range(100):
    image = pipe(
        "a photo of dog",
        num_inference_steps=50
    ).images[0]
    image.save(f"class_images/dog_{i:03d}.jpg")
```

## Training SDXL DreamBooth LoRA

```bash
export MODEL_NAME="stabilityai/stable-diffusion-xl-base-1.0"
export INSTANCE_DIR="path/to/instance_images"
export OUTPUT_DIR="path/to/output"

accelerate launch examples/dreambooth/train_dreambooth_lora_sdxl.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="a photo of sks person" \
  --resolution=1024 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=1000 \
  --rank=16 \
  --mixed_precision="fp16"
```

**File**: `examples/dreambooth/train_dreambooth_lora_sdxl.py`

**SDXL differences**:
- Resolution: 1024 instead of 512
- More VRAM needed: 16 GB minimum
- Longer training: 1000-1500 steps
- Better quality results

## Memory Optimization

### For Limited VRAM (8-12 GB)

```bash
accelerate launch examples/dreambooth/train_dreambooth_lora.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="a photo of sks dog" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --gradient_checkpointing \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention \
  --learning_rate=1e-4 \
  --max_train_steps=500 \
  --rank=8
```

**Key flags**:
- `--gradient_checkpointing`: Trade compute for memory
- `--mixed_precision="fp16"`: Use half precision
- `--enable_xformers_memory_efficient_attention`: Memory-efficient attention
- `--gradient_accumulation_steps=4`: Effective batch size = 4

### For Very Limited VRAM (6-8 GB)

```bash
# Use gradient checkpointing + 8-bit Adam
accelerate launch examples/dreambooth/train_dreambooth_lora.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="a photo of sks dog" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --gradient_checkpointing \
  --use_8bit_adam \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention \
  --learning_rate=5e-5 \
  --max_train_steps=500 \
  --rank=4
```

## Using Your Trained LoRA

### Loading and Testing

```python
from diffusers import StableDiffusionPipeline
import torch

# Load base model
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load your LoRA
pipe.load_lora_weights("path/to/output")

# Generate with your subject
image = pipe("a photo of sks dog on a beach").images[0]
image.save("my_dog_on_beach.png")

# Try different scenarios
prompts = [
    "sks dog wearing a hat",
    "sks dog in a forest",
    "sks dog playing with a ball",
    "oil painting of sks dog"
]

for i, prompt in enumerate(prompts):
    image = pipe(prompt, num_inference_steps=50).images[0]
    image.save(f"output_{i}.png")
```

### Adjusting LoRA Strength

```python
# Load LoRA
pipe.load_lora_weights("path/to/output", adapter_name="my_subject")

# Test different strengths
strengths = [0.5, 0.7, 0.9, 1.0, 1.2]

for strength in strengths:
    pipe.set_adapters(["my_subject"], adapter_weights=[strength])

    image = pipe("sks dog on a beach").images[0]
    image.save(f"strength_{strength}.png")
```

## Hyperparameter Tuning

### Learning Rate

```bash
# Too low: Underfitting (model doesn't learn subject)
--learning_rate=1e-6

# Recommended range
--learning_rate=1e-4  # to --learning_rate=5e-4

# Too high: Overfitting/instability
--learning_rate=1e-3
```

**Guideline**:
- Start with `1e-4`
- If undertraining: increase to `2e-4` or `5e-4`
- If overfitting: decrease to `5e-5`

### Training Steps

```bash
# Too few: Doesn't learn subject well
--max_train_steps=200

# Recommended
--max_train_steps=500  # Simple subjects
--max_train_steps=800  # Complex subjects
--max_train_steps=1000  # With prior preservation

# Too many: Overfitting
--max_train_steps=2000
```

**Rule of thumb**: 100-150 steps per training image

### Text Encoder Training

```bash
# Don't train text encoder (faster, less overfitting)
# Default behavior

# Train text encoder (better subject binding, slower)
--train_text_encoder \
--learning_rate=5e-5  # Lower LR when training text encoder
```

**Trade-off**:
- ✅ Training text encoder: Better identity preservation
- ❌ Training text encoder: Slower, more VRAM, overfitting risk

## Monitoring Training

### TensorBoard Logging

```bash
# Enable logging
--report_to="tensorboard" \
--validation_prompt="a photo of sks dog" \
--validation_epochs=50

# View logs
tensorboard --logdir=path/to/output/logs
```

### Validation During Training

```bash
# Generate validation images every N steps
--validation_prompt="a photo of sks dog" \
--num_validation_images=4 \
--validation_epochs=100
```

### Checkpointing

```bash
# Save checkpoints every N steps
--checkpointing_steps=250

# Resume from checkpoint
--resume_from_checkpoint="path/to/checkpoint-500"
```

## Advanced Techniques

### Multiple Subjects in One LoRA

Train on multiple subjects with different identifiers:

```
instance_images/
├── subject1/
│   ├── img1.jpg
│   └── img2.jpg
└── subject2/
    ├── img1.jpg
    └── img2.jpg
```

```bash
# Note: This requires custom dataset handling
# See Custom Diffusion tutorial for multi-concept training
```

### Style Training

Train on an artistic style instead of a subject:

```bash
# Collect 5-10 images in the target style
# Use style-focused prompt
--instance_prompt="a painting in the style of sks"
```

Example usage:
```python
image = pipe("a cat in the style of sks").images[0]  # Cat in your style
```

### Text Encoder LoRA

```bash
# Train LoRA for text encoder too
--train_text_encoder \
--text_encoder_lr=5e-5 \
--rank=16
```

## Troubleshooting

### Issue: Model Doesn't Learn Subject

**Symptoms**: Generated images don't look like your subject

**Solutions**:
```bash
# Increase training steps
--max_train_steps=1000

# Increase learning rate
--learning_rate=2e-4

# Increase LoRA rank
--rank=32

# Train text encoder
--train_text_encoder
```

### Issue: Overfitting (Only Recreates Training Images)

**Symptoms**: Model only reproduces training images, no generalization

**Solutions**:
```bash
# Add prior preservation
--with_prior_preservation \
--prior_loss_weight=1.0 \
--num_class_images=100

# Reduce training steps
--max_train_steps=400

# Lower learning rate
--learning_rate=5e-5

# Reduce LoRA rank
--rank=8
```

### Issue: Out of Memory

**Solutions**:
```bash
# Enable all memory optimizations
--gradient_checkpointing \
--mixed_precision="fp16" \
--enable_xformers_memory_efficient_attention \
--use_8bit_adam \
--train_batch_size=1 \
--gradient_accumulation_steps=4

# Reduce resolution
--resolution=448  # Instead of 512
```

### Issue: Poor Quality Results

**Solutions**:
1. **Check training images**: Need 5+ high-quality, diverse images
2. **Increase steps**: Try 800-1000 steps
3. **Use prior preservation**: Prevents concept drift
4. **Try SDXL**: Better quality than SD 1.5
5. **Adjust LoRA strength**: Test 0.7-1.2 range

## Best Practices

### ✅ DO:
- Use 5-7 diverse, high-quality images
- Choose a unique identifier token ("sks", "xyz", etc.)
- Use prior preservation for better generalization
- Start with recommended hyperparameters
- Test different LoRA strengths after training
- Monitor validation images during training
- Use descriptive prompts during training

### ❌ DON'T:
- Use fewer than 3 training images
- Use common words as identifiers
- Train for too many steps (overfitting)
- Use low-quality or heavily edited images
- Expect perfect results from first training
- Skip validation/checkpointing
- Train on copyrighted characters without permission

## Example: Training on a Pet

### Step 1: Collect Images

```bash
mkdir -p my_pet_dataset/instance_images
# Add 5-7 photos of your pet to instance_images/
```

### Step 2: Train

```bash
export MODEL_NAME="stable-diffusion-v1-5/stable-diffusion-v1-5"
export INSTANCE_DIR="my_pet_dataset/instance_images"
export OUTPUT_DIR="my_pet_lora"

accelerate launch examples/dreambooth/train_dreambooth_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="a photo of sks dog" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --max_train_steps=500 \
  --rank=16 \
  --with_prior_preservation \
  --prior_loss_weight=1.0 \
  --class_prompt="a photo of dog" \
  --num_class_images=100 \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention \
  --validation_prompt="a photo of sks dog" \
  --validation_epochs=100 \
  --checkpointing_steps=250 \
  --report_to="tensorboard"
```

### Step 3: Use LoRA

```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

pipe.load_lora_weights("my_pet_lora")

# Generate
prompts = [
    "sks dog on a beach at sunset",
    "sks dog wearing a party hat",
    "sks dog in a field of flowers",
    "professional portrait photo of sks dog"
]

for i, prompt in enumerate(prompts):
    image = pipe(prompt, num_inference_steps=50).images[0]
    image.save(f"my_pet_{i}.png")
```

## Complete Training Configuration Examples

### Fast Training (Low VRAM, Quick Test)

```bash
accelerate launch examples/dreambooth/train_dreambooth_lora.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="a photo of sks subject" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=2 \
  --gradient_checkpointing \
  --mixed_precision="fp16" \
  --learning_rate=1e-4 \
  --max_train_steps=400 \
  --rank=8
```

### Balanced Training (Recommended)

```bash
accelerate launch examples/dreambooth/train_dreambooth_lora.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="a photo of sks subject" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --learning_rate=1e-4 \
  --max_train_steps=800 \
  --rank=16 \
  --with_prior_preservation \
  --prior_loss_weight=1.0 \
  --class_prompt="a photo of subject" \
  --num_class_images=100 \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention \
  --validation_prompt="a photo of sks subject" \
  --validation_epochs=100 \
  --checkpointing_steps=200
```

### High-Quality Training (More VRAM, Best Results)

```bash
accelerate launch examples/dreambooth/train_dreambooth_lora.py \
  --pretrained_model_name_or_path="sd-v1-5" \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="a photo of sks subject" \
  --resolution=768 \
  --train_batch_size=2 \
  --gradient_accumulation_steps=2 \
  --learning_rate=5e-5 \
  --max_train_steps=1000 \
  --rank=32 \
  --train_text_encoder \
  --text_encoder_lr=5e-6 \
  --with_prior_preservation \
  --prior_loss_weight=1.0 \
  --class_prompt="a photo of subject" \
  --num_class_images=200 \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention \
  --validation_prompt="a photo of sks subject" \
  --validation_epochs=50 \
  --checkpointing_steps=100 \
  --report_to="tensorboard"
```

## Next Steps

- **Tutorial 05**: LoRA Loading and Usage - Learn to use your trained LoRAs
- **Tutorial 08**: Textual Inversion - Alternative subject training method
- **Tutorial 09**: Custom Diffusion - Multi-concept training
- **Tutorial 22**: Training Script Anatomy - Deep dive into training code
- **Reference**: `examples/dreambooth/` - Training scripts

## Key Concepts Learned

✅ DreamBooth trains models on specific subjects with 3-10 images
✅ DreamBooth LoRA is practical (small files, fast training)
✅ Prior preservation prevents concept drift
✅ Key hyperparameters: learning rate, steps, rank
✅ Training workflow: prepare data → train → test → tune
✅ Memory optimizations for limited VRAM
✅ Monitoring with validation and checkpointing
✅ Common issues and solutions

## References

- **Training Scripts**: `examples/dreambooth/train_dreambooth_lora.py`
- **SDXL Training**: `examples/dreambooth/train_dreambooth_lora_sdxl.py`
- **Paper**: https://arxiv.org/abs/2208.12242
- **DreamBooth Page**: https://dreambooth.github.io/
- **Hugging Face Guide**: https://huggingface.co/docs/diffusers/training/dreambooth
