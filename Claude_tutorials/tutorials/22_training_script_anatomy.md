# Tutorial 22: Training Script Anatomy

**Level**: Advanced
**Time**: 30 minutes
**Prerequisites**: Tutorial 07 (DreamBooth), Tutorial 10 (Diffusion Theory)

## Training Script Structure

Typical diffusion training script:

```python
import torch
from diffusers import DDPMScheduler, UNet2DModel
from torch.utils.data import DataLoader

# 1. Setup
device = "cuda"
model = UNet2DModel(...).to(device)
noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
dataloader = DataLoader(dataset, batch_size=16)

# 2. Training loop
for epoch in range(num_epochs):
    for batch in dataloader:
        # Get clean images
        clean_images = batch["images"].to(device)
        
        # Sample noise
        noise = torch.randn_like(clean_images)
        
        # Sample random timestep
        timesteps = torch.randint(
            0, noise_scheduler.config.num_train_timesteps,
            (clean_images.shape[0],)
        ).to(device)
        
        # Add noise
        noisy_images = noise_scheduler.add_noise(
            clean_images, noise, timesteps
        )
        
        # Predict noise
        noise_pred = model(noisy_images, timesteps).sample
        
        # Compute loss
        loss = F.mse_loss(noise_pred, noise)
        
        # Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

**File**: `examples/train_unconditional.py`

## Key Components

### 1. Data Loading

```python
from datasets import load_dataset
from torchvision import transforms

dataset = load_dataset("path/to/dataset")

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])  # [-1, 1]
])

dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
```

### 2. Noise Scheduler

```python
from diffusers import DDPMScheduler

scheduler = DDPMScheduler(
    num_train_timesteps=1000,
    beta_schedule="linear"
)
```

### 3. Loss Function

Simple MSE between predicted and true noise:

```python
loss = F.mse_loss(noise_pred, noise)
```

### 4. Optimizer

AdamW is standard:

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    betas=(0.9, 0.999),
    weight_decay=0.01
)
```

### 5. Learning Rate Scheduling

```python
from torch.optim.lr_scheduler import CosineAnnealingLR

scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
```

## Accelerate Integration

For distributed training:

```python
from accelerate import Accelerator

accelerator = Accelerator(
    mixed_precision="fp16",
    gradient_accumulation_steps=4
)

model, optimizer, dataloader = accelerator.prepare(
    model, optimizer, dataloader
)

for batch in dataloader:
    with accelerator.accumulate(model):
        # Training step
        loss = compute_loss(...)
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()
```

## Checkpointing

```python
# Save
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
}, 'checkpoint.pth')

# Load
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
```

## Logging

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("logs")

for step, batch in enumerate(dataloader):
    loss = train_step(batch)
    writer.add_scalar("Loss/train", loss, step)
    
    if step % 100 == 0:
        # Log images
        with torch.no_grad():
            sample = model.sample()
            writer.add_images("samples", sample, step)
```

## Key Concepts

✅ Core loop: Sample noise → Add to image → Predict → MSE loss
✅ Random timestep sampling
✅ AdamW optimizer standard
✅ Accelerate for distributed training
✅ Checkpointing for recovery
✅ TensorBoard for monitoring

## References

- **Unconditional**: `examples/train_unconditional.py`
- **DreamBooth**: `examples/dreambooth/train_dreambooth_lora.py`
- **Text-to-Image**: `examples/text_to_image/train_text_to_image_lora.py`
