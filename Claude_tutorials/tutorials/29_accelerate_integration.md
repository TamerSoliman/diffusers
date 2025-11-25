# Tutorial 29: Accelerate Integration

**Level**: Intermediate
**Time**: 20 minutes
**Prerequisites**: Tutorial 22 (Training), Tutorial 23 (Distributed)

## Accelerate Overview

**Accelerate** simplifies:
- Multi-GPU training
- Mixed precision
- Distributed training
- Gradient accumulation

## Basic Setup

```python
from accelerate import Accelerator

accelerator = Accelerator()

# Prepare everything
model, optimizer, dataloader, scheduler = accelerator.prepare(
    model, optimizer, dataloader, scheduler
)

# Training loop
for batch in dataloader:
    outputs = model(batch)
    loss = compute_loss(outputs)
    
    accelerator.backward(loss)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
```

## Configuration

```bash
accelerate config
```

Options:
- Single GPU / Multi-GPU / TPU
- Mixed precision (fp16, bf16)
- Gradient accumulation steps

## In Diffusers Training

```python
from accelerate import Accelerator
from diffusers import UNet2DModel, DDPMScheduler

accelerator = Accelerator(
    gradient_accumulation_steps=4,
    mixed_precision="fp16"
)

model = UNet2DModel(...)
optimizer = AdamW(model.parameters())

model, optimizer = accelerator.prepare(model, optimizer)

# Training
for batch in dataloader:
    with accelerator.accumulate(model):
        noise = torch.randn_like(batch)
        timesteps = torch.randint(0, 1000, (batch.shape[0],))
        noisy = scheduler.add_noise(batch, noise, timesteps)
        
        pred = model(noisy, timesteps).sample
        loss = F.mse_loss(pred, noise)
        
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()
```

## Launching

```bash
# Single GPU
accelerate launch train.py

# Multi-GPU
accelerate launch --multi_gpu --num_processes=4 train.py

# With config
accelerate launch --config_file config.yaml train.py
```

## Best Practices

### ✅ DO:
- Use accelerator.prepare() on all components
- Use accelerator.backward() not loss.backward()
- Use accelerator.print() not print()
- Call accelerator.wait_for_everyone() for synchronization

### ❌ DON'T:
- Mix accelerate with manual DDP
- Call .to(device) after prepare()
- Use torch.cuda.synchronize() (use accelerator methods)

## Key Concepts

✅ Accelerate abstracts distributed training
✅ Single codebase for single/multi-GPU
✅ Automatic mixed precision
✅ Gradient accumulation built-in
✅ Simple configuration

## References

- **Accelerate Docs**: https://huggingface.co/docs/accelerate
- **Training Examples**: `examples/dreambooth/`, `examples/text_to_image/`
