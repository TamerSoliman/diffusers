# Tutorial 23: Distributed Training

**Level**: Advanced  
**Time**: 25 minutes
**Prerequisites**: Tutorial 22 (Training Script Anatomy)

## Distributed Training with Accelerate

**accelerate** simplifies multi-GPU training.

## Setup

```bash
pip install accelerate
accelerate config
```

Answer prompts:
- Multi-GPU training
- How many machines: 1
- GPUs per machine: (your count)
- Mixed precision: fp16

## Basic Usage

```python
from accelerate import Accelerator

accelerator = Accelerator()

# Prepare model, optimizer, dataloader
model, optimizer, dataloader = accelerator.prepare(
    model, optimizer, dataloader
)

# Training loop
for batch in dataloader:
    # Forward
    outputs = model(batch)
    loss = compute_loss(outputs)
    
    # Backward (handles multi-GPU automatically)
    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()
```

**File**: Uses `accelerate` library

## Gradient Accumulation

Simulate larger batch sizes:

```python
accelerator = Accelerator(gradient_accumulation_steps=4)

for batch in dataloader:
    with accelerator.accumulate(model):
        outputs = model(batch)
        loss = compute_loss(outputs)
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()
```

Effective batch size = batch_size × gradient_accumulation_steps × num_gpus

## Mixed Precision

```python
accelerator = Accelerator(mixed_precision="fp16")
# Automatically handles fp16 training
```

## Launch Script

```bash
accelerate launch train.py --args
```

## Multi-Node Training

For multiple machines:

```bash
# Configure
accelerate config

# Launch on each node
accelerate launch --multi_gpu --num_processes=16 train.py
```

## Best Practices

### ✅ DO:
- Use accelerate for easy multi-GPU
- Enable mixed precision
- Use gradient accumulation for memory
- Monitor GPU utilization

### ❌ DON'T:
- Mix accelerate with manual DDP
- Forget to call accelerate.prepare()
- Use print() (use accelerator.print())

## Key Concepts

✅ Accelerate handles multi-GPU automatically
✅ Gradient accumulation for larger batches
✅ Mixed precision for speed
✅ Multi-node support
✅ Simple API, minimal code changes

## References

- **Accelerate Docs**: https://huggingface.co/docs/accelerate
- **Examples**: `examples/dreambooth/train_dreambooth_lora.py`
