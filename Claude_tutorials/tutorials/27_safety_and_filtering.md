# Tutorial 27: Safety & Filtering

**Level**: Intermediate
**Time**: 15 minutes
**Prerequisites**: Tutorial 01, Tutorial 11

## Safety Checker

Stable Diffusion includes NSFW content detection.

## How It Works

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("sd-v1-5").to("cuda")

# Safety checker is active by default
output = pipe("a photo")
image = output.images[0]
nsfw_detected = output.nsfw_content_detected[0]

if nsfw_detected:
    print("Image was flagged and blurred")
```

**File**: `src/diffusers/pipelines/stable_diffusion/safety_checker.py`

## Disabling Safety Checker

```python
# Load without safety checker
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-v1-5",
    safety_checker=None
).to("cuda")

# Or disable after loading
pipe.safety_checker = None
```

**Warning**: Only disable for legitimate use cases.

## Custom Safety Checker

```python
class CustomSafetyChecker:
    def __call__(self, clip_input, images):
        # Custom logic
        safe_images = []
        has_nsfw = []
        
        for image in images:
            # Your filtering logic
            is_safe = your_check(image)
            safe_images.append(image if is_safe else blur(image))
            has_nsfw.append(not is_safe)
        
        return safe_images, has_nsfw

pipe.safety_checker = CustomSafetyChecker()
```

## Watermarking

```python
from diffusers.pipelines.stable_diffusion.watermark import StableDiffusionWatermarker

watermarker = StableDiffusionWatermarker()

# Add invisible watermark
watermarked_image = watermarker.apply_watermark(image)
```

## Best Practices

### ✅ DO:
- Keep safety checker enabled for public deployments
- Implement custom filtering for specific use cases
- Add watermarking for attribution

### ❌ DON'T:
- Disable safety checker without good reason
- Skip safety measures in production

## Key Concepts

✅ Safety checker detects NSFW content
✅ Can disable or customize
✅ Watermarking available
✅ CLIP-based classification

## References

- **Safety Checker**: `src/diffusers/pipelines/stable_diffusion/safety_checker.py`
- **Watermark**: `src/diffusers/pipelines/stable_diffusion/watermark.py`
