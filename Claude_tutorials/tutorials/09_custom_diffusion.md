# Tutorial 09: Custom Diffusion

**Level**: Advanced
**Time**: 40 minutes (reading) + 2-4 hours (training)
**Prerequisites**: Tutorial 07 (DreamBooth), Tutorial 08 (Textual Inversion)

## What is Custom Diffusion?

**Custom Diffusion** is a fine-tuning technique that can learn **multiple concepts simultaneously** while being more parameter-efficient than full DreamBooth.

**Paper**: "Multi-Concept Customization of Text-to-Image Diffusion" (Adobe Research, 2022)
**arXiv**: https://arxiv.org/abs/2212.04488

### Key Features

1. **Multi-concept training**: Learn multiple subjects/styles at once
2. **Parameter-efficient**: Only trains cross-attention layers
3. **Fast composition**: Combine concepts after training
4. **Flexible**: Can add new concepts without retraining

### How It Works

Unlike DreamBooth (trains full UNet) or Textual Inversion (trains embeddings):

**Custom Diffusion trains**:
- Cross-attention K and V projection layers
- Optionally: New text embeddings (like Textual Inversion)

**Result**: ~75 MB per concept (vs ~3 GB for full DreamBooth)

## Custom Diffusion vs Other Methods

| Method | Concepts | File Size | Training Time | Quality |
|--------|----------|-----------|---------------|---------|
| **Textual Inversion** | Single | ~10 KB | 30 min | ⭐⭐⭐ |
| **DreamBooth LoRA** | Single | ~100 MB | 60 min | ⭐⭐⭐⭐⭐ |
| **Custom Diffusion** | Multiple | ~75 MB/concept | 90 min | ⭐⭐⭐⭐ |
| **Full DreamBooth** | Single | ~5 GB | 120 min | ⭐⭐⭐⭐⭐ |

**When to use Custom Diffusion**:
- ✅ Training multiple concepts together
- ✅ Want to compose concepts flexibly
- ✅ Need balance between quality and file size
- ✅ Plan to add more concepts later

## Installation

```bash
# Clone diffusers repo
git clone https://github.com/huggingface/diffusers
cd diffusers

# Install dependencies
pip install -U -r examples/custom_diffusion/requirements.txt
```

## Single Concept Training

### Preparing Dataset

```
my_concept/
├── images/
│   ├── img1.jpg
│   ├── img2.jpg
│   ├── img3.jpg
│   ├── img4.jpg
│   └── img5.jpg
└── (optional) class_images/
    └── ...
```

**Image requirements**:
- **Quantity**: 4-10 images per concept
- **Quality**: High resolution (512×512+), good lighting
- **Variety**: Different angles, poses, backgrounds

### Basic Training Script

```bash
export MODEL_NAME="stable-diffusion-v1-5/stable-diffusion-v1-5"
export INSTANCE_DIR="path/to/images"
export OUTPUT_DIR="path/to/output"

accelerate launch examples/custom_diffusion/train_custom_diffusion.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="photo of a <new1> cat" \
  --resolution=512 \
  --train_batch_size=2 \
  --learning_rate=1e-5 \
  --lr_warmup_steps=0 \
  --max_train_steps=500 \
  --scale_lr \
  --modifier_token="<new1>" \
  --no_safe_serialization
```

**File**: `examples/custom_diffusion/train_custom_diffusion.py`

### Parameter Explanation

| Parameter | What It Does | Typical Value |
|-----------|--------------|---------------|
| `instance_data_dir` | Training images | Path to images |
| `instance_prompt` | Prompt template | "photo of a `<new1>` cat" |
| `modifier_token` | Unique token | "`<new1>`", "`<new2>`" |
| `resolution` | Training resolution | 512 (SD1.5), 768-1024 |
| `train_batch_size` | Batch size | 2-4 |
| `max_train_steps` | Training steps | 500-1000 |
| `learning_rate` | Learning rate | 1e-5 to 5e-5 |

### Modifier Tokens

**Format**: Use angle brackets like Textual Inversion
```
<new1>, <new2>, <new3>, etc.
```

**Purpose**: Unique identifiers for your concepts

## Multi-Concept Training

### Key Advantage: Train Multiple Concepts Simultaneously

```
multi_concept_dataset/
├── concept1/
│   └── images/
│       ├── img1.jpg
│       └── ...
└── concept2/
    └── images/
        ├── img1.jpg
        └── ...
```

### Multi-Concept Training Script

```bash
export MODEL_NAME="stable-diffusion-v1-5/stable-diffusion-v1-5"
export OUTPUT_DIR="multi_concept_output"

accelerate launch examples/custom_diffusion/train_custom_diffusion.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --output_dir=$OUTPUT_DIR \
  --concepts_list="concepts_list.json" \
  --resolution=512 \
  --train_batch_size=2 \
  --learning_rate=1e-5 \
  --max_train_steps=1000 \
  --scale_lr \
  --no_safe_serialization
```

### Concepts List Format

Create `concepts_list.json`:

```json
[
  {
    "instance_prompt": "photo of a <new1> dog",
    "class_prompt": "photo of a dog",
    "instance_data_dir": "path/to/dog_images",
    "class_data_dir": "path/to/dog_class_images"
  },
  {
    "instance_prompt": "photo of a <new2> cat",
    "class_prompt": "photo of a cat",
    "instance_data_dir": "path/to/cat_images",
    "class_data_dir": "path/to/cat_class_images"
  }
]
```

**Each concept needs**:
- `instance_prompt`: Your specific subject with unique token
- `instance_data_dir`: Training images for this concept
- `class_prompt`: (Optional) General class for prior preservation
- `class_data_dir`: (Optional) Class images directory

## Training with Prior Preservation

Like DreamBooth, Custom Diffusion supports prior preservation:

```bash
accelerate launch examples/custom_diffusion/train_custom_diffusion.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --instance_data_dir=$INSTANCE_DIR \
  --class_data_dir=$CLASS_DIR \
  --output_dir=$OUTPUT_DIR \
  --with_prior_preservation \
  --prior_loss_weight=1.0 \
  --instance_prompt="photo of a <new1> cat" \
  --class_prompt="photo of a cat" \
  --num_class_images=200 \
  --resolution=512 \
  --train_batch_size=2 \
  --learning_rate=1e-5 \
  --max_train_steps=800 \
  --modifier_token="<new1>"
```

**Benefits**:
- Prevents concept drift
- Better generalization
- Maintains model's general knowledge

## Using Your Trained Model

### Loading Custom Diffusion Weights

```python
from diffusers import DiffusionPipeline
import torch

# Load base model
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load custom diffusion weights
pipe.load_attn_procs("path/to/output")

# Use your concept
image = pipe("photo of a <new1> cat on a beach").images[0]
```

### Loading Multiple Concepts

```python
# Load base model
pipe = DiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Load multi-concept weights
pipe.load_attn_procs("path/to/multi_concept_output")

# Use both concepts in one image
image = pipe("photo of a <new1> dog and a <new2> cat").images[0]

# Or separately
image1 = pipe("photo of a <new1> dog in a park").images[0]
image2 = pipe("photo of a <new2> cat on a couch").images[0]
```

### Composing Concepts from Different Trainings

**Powerful feature**: Combine separately trained concepts

```python
from diffusers import DiffusionPipeline
import torch

pipe = DiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Load first concept
pipe.load_attn_procs("path/to/concept1_output", weight_name="pytorch_custom_diffusion_weights.bin")

# Load second concept (additive)
pipe.load_attn_procs("path/to/concept2_output", weight_name="pytorch_custom_diffusion_weights.bin")

# Use both
image = pipe("<new1> style <new2> character").images[0]
```

## Hyperparameter Tuning

### Learning Rate

```bash
# Conservative (prevents overfitting)
--learning_rate=1e-5

# Recommended default
--learning_rate=2e-5

# Faster learning (risk of overfitting)
--learning_rate=5e-5
```

**With `--scale_lr`**: Automatically scales by batch size and accumulation

### Training Steps

```bash
# Single concept
--max_train_steps=500  # Quick test
--max_train_steps=800  # Recommended
--max_train_steps=1000  # High quality

# Multiple concepts
--max_train_steps=1000  # 2 concepts
--max_train_steps=1500  # 3+ concepts
```

**Rule**: ~300-500 steps per concept

### Freezing Parameters

By default, Custom Diffusion trains:
- Cross-attention K/V projections
- New modifier tokens

```bash
# Also train text encoder (more expressive)
--modifier_token="<new1>" \
--freeze_model="crossattn"  # Only train cross-attention

# Or freeze everything except modifier tokens
--freeze_model="crossattn_kv"
```

## Memory Optimization

### For 8-12 GB VRAM

```bash
accelerate launch examples/custom_diffusion/train_custom_diffusion.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="photo of a <new1> cat" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=2 \
  --gradient_checkpointing \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention \
  --learning_rate=2e-5 \
  --max_train_steps=800 \
  --modifier_token="<new1>"
```

**Key optimizations**:
- `--gradient_checkpointing`: Memory-efficient backprop
- `--mixed_precision="fp16"`: Half precision training
- `--enable_xformers_memory_efficient_attention`: Efficient attention
- `--train_batch_size=1`: Smaller batches

## Monitoring Training

### Validation

```bash
# Generate validation images during training
--validation_prompt="photo of a <new1> cat" \
--num_validation_images=4 \
--validation_steps=100
```

### Checkpointing

```bash
# Save checkpoints
--checkpointing_steps=250

# Resume training
--resume_from_checkpoint="path/to/checkpoint-500"
```

### TensorBoard

```bash
# Enable logging
--report_to="tensorboard"

# View logs
tensorboard --logdir=path/to/output/logs
```

## Advanced: Fine-Grained Control

### Controlling Regularization

```bash
# Regularization weight (prior preservation)
--prior_loss_weight=1.0  # Balanced
--prior_loss_weight=0.5  # Less regularization (stronger concept)
--prior_loss_weight=2.0  # More regularization (less overfitting)
```

### Resolution Training

```bash
# Standard
--resolution=512

# High resolution (better quality, more VRAM)
--resolution=768

# Very high (SDXL-like)
--resolution=1024
```

### Dataloader Settings

```bash
# Enable data augmentation
--center_crop \
--random_flip

# Multiple workers (faster data loading)
--dataloader_num_workers=4
```

## Example: Training Two Concepts

### Step 1: Prepare Datasets

```bash
mkdir -p multi_concept
mkdir -p multi_concept/dog_images
mkdir -p multi_concept/cat_images

# Add 5-7 images of your dog to dog_images/
# Add 5-7 images of your cat to cat_images/
```

### Step 2: Create Concepts List

Create `concepts_list.json`:

```json
[
  {
    "instance_prompt": "photo of a <new1> dog",
    "class_prompt": "photo of a dog",
    "instance_data_dir": "multi_concept/dog_images",
    "class_data_dir": "multi_concept/dog_class"
  },
  {
    "instance_prompt": "photo of a <new2> cat",
    "class_prompt": "photo of a cat",
    "instance_data_dir": "multi_concept/cat_images",
    "class_data_dir": "multi_concept/cat_class"
  }
]
```

### Step 3: Train

```bash
export MODEL_NAME="stable-diffusion-v1-5/stable-diffusion-v1-5"
export OUTPUT_DIR="my_pets_custom_diffusion"

accelerate launch examples/custom_diffusion/train_custom_diffusion.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --output_dir=$OUTPUT_DIR \
  --concepts_list="concepts_list.json" \
  --with_prior_preservation \
  --prior_loss_weight=1.0 \
  --resolution=512 \
  --train_batch_size=2 \
  --gradient_accumulation_steps=1 \
  --learning_rate=2e-5 \
  --lr_warmup_steps=0 \
  --max_train_steps=1000 \
  --num_class_images=200 \
  --scale_lr \
  --mixed_precision="fp16" \
  --enable_xformers_memory_efficient_attention \
  --validation_prompt="photo of <new1> dog and <new2> cat together" \
  --num_validation_images=4 \
  --validation_steps=100 \
  --checkpointing_steps=250 \
  --report_to="tensorboard"
```

### Step 4: Use Trained Concepts

```python
from diffusers import DiffusionPipeline
import torch

pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load custom diffusion weights
pipe.load_attn_procs("my_pets_custom_diffusion")

# Generate with individual concepts
dog_image = pipe("photo of <new1> dog on a beach").images[0]
cat_image = pipe("photo of <new2> cat in a garden").images[0]

# Generate with both concepts
together = pipe("photo of <new1> dog and <new2> cat playing").images[0]

# Different scenarios
prompts = [
    "<new1> dog wearing a hat",
    "<new2> cat sleeping on a couch",
    "<new1> dog and <new2> cat in a living room",
    "oil painting of <new1> dog",
    "watercolor of <new2> cat"
]

for i, prompt in enumerate(prompts):
    image = pipe(prompt, num_inference_steps=50).images[0]
    image.save(f"output_{i}.png")
```

## Combining with Other Techniques

### Custom Diffusion + LoRA

```python
# Load Custom Diffusion
pipe.load_attn_procs("path/to/custom_diffusion")

# Also load LoRA
pipe.load_lora_weights("path/to/lora")

# Use both
image = pipe("photo of <new1> subject in artistic style").images[0]
```

### Custom Diffusion + ControlNet

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny")
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "sd-v1-5",
    controlnet=controlnet
).to("cuda")

# Load Custom Diffusion
pipe.load_attn_procs("path/to/custom_diffusion")

# Generate with both
image = pipe(
    prompt="<new1> subject in a room",
    image=canny_image,
).images[0]
```

## Troubleshooting

### Issue: Concepts Don't Mix Well

**Symptoms**: When using both `<new1>` and `<new2>`, one dominates

**Solutions**:
```bash
# Train longer
--max_train_steps=1500

# Increase prior preservation
--prior_loss_weight=1.5

# Use better class images
--num_class_images=300
```

### Issue: Overfitting

**Symptoms**: Only recreates training images

**Solutions**:
```bash
# Stronger regularization
--prior_loss_weight=2.0

# Fewer steps
--max_train_steps=500

# Lower learning rate
--learning_rate=1e-5
```

### Issue: Concept Not Learned

**Symptoms**: `<new1>` produces generic results

**Solutions**:
```bash
# Train longer
--max_train_steps=1200

# Higher learning rate
--learning_rate=5e-5

# More training images (8-10)

# Check modifier token matches
--modifier_token="<new1>"
# Prompt: "photo of a <new1> subject"
```

### Issue: Out of Memory

**Solutions**:
```bash
# Aggressive memory optimization
--train_batch_size=1 \
--gradient_accumulation_steps=4 \
--gradient_checkpointing \
--mixed_precision="fp16" \
--enable_xformers_memory_efficient_attention \
--resolution=512
```

## Best Practices

### ✅ DO:
- Use 5-8 diverse, high-quality images per concept
- Use descriptive modifier tokens (`<new1>`, `<new2>`)
- Enable prior preservation for better generalization
- Train multiple related concepts together
- Test individual concepts before composing
- Save checkpoints regularly
- Monitor validation images

### ❌ DON'T:
- Use too few images (<4 per concept)
- Mix unrelated concepts without enough steps
- Skip prior preservation
- Reuse tokens across different trainings
- Train too many concepts at once (>4)
- Forget to test composition
- Ignore validation results

## Comparison Summary

| Aspect | Textual Inversion | DreamBooth LoRA | Custom Diffusion |
|--------|-------------------|-----------------|------------------|
| **Trainable params** | Text embeddings | UNet LoRA | Cross-attn layers |
| **File size** | ~10 KB | ~100 MB | ~75 MB |
| **Quality** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Multi-concept** | ❌ | ❌ | ✅ |
| **Composability** | ✅ Good | ⚠️ Limited | ✅ Excellent |
| **Training time** | 30 min | 60 min | 90 min |
| **Best for** | Styles | Subjects | Multiple concepts |

## Next Steps

- **Tutorial 07**: DreamBooth Training - Compare approaches
- **Tutorial 08**: Textual Inversion - Lightweight alternative
- **Tutorial 05**: LoRA Usage - Combine techniques
- **Tutorial 12**: Custom Pipelines - Advanced composition
- **Reference**: `examples/custom_diffusion/` - Training scripts

## Key Concepts Learned

✅ Custom Diffusion trains cross-attention layers
✅ Can learn multiple concepts simultaneously
✅ Excellent composability - mix concepts freely
✅ ~75 MB per concept (efficient)
✅ Supports prior preservation
✅ Flexible: add new concepts without retraining
✅ Best for multi-concept projects
✅ Good balance of quality and efficiency

## References

- **Training Script**: `examples/custom_diffusion/train_custom_diffusion.py`
- **Paper**: https://arxiv.org/abs/2212.04488
- **Project Page**: https://www.cs.cmu.edu/~custom-diffusion/
- **Hugging Face Guide**: https://huggingface.co/docs/diffusers/training/custom_diffusion
- **Demo**: https://huggingface.co/spaces/nupurkmr9/custom-diffusion
