# Annotated: Scheduler Step Function

**File**: `src/diffusers/schedulers/scheduling_ddpm.py` (DDPM example)

## Scheduler Role

The scheduler defines HOW to remove noise at each timestep.

**Core function**: `step()` - goes from x_t to x_{t-1}

## DDPM Scheduler Step (Annotated)

```python
def step(
    self,
    model_output: torch.FloatTensor,   # Predicted noise from UNet
    timestep: int,                      # Current timestep t
    sample: torch.FloatTensor,         # Current noisy latent x_t
    generator=None,
    return_dict: bool = True,
) -> Union[DDPMSchedulerOutput, Tuple]:
    """
    Predict the sample from the previous timestep.
    
    Core denoising step: x_t → x_{t-1}
    """
    
    t = timestep
    
    # ========== STEP 1: GET NOISE SCHEDULE COEFFICIENTS ==========
    
    # Beta: variance schedule
    beta_t = self.betas[t]
    
    # Alpha: 1 - beta
    alpha_t = self.alphas[t]
    
    # Alpha cumulative product: product of all alphas up to t
    alpha_prod_t = self.alphas_cumprod[t]
    
    # Alpha for previous timestep
    alpha_prod_t_prev = self.alphas_cumprod[t - 1] if t > 0 else self.one
    
    # Beta tilde: variance for reverse process
    beta_prod_t = 1 - alpha_prod_t
    beta_prod_t_prev = 1 - alpha_prod_t_prev
    
    # Current "sigma" (noise level)
    current_alpha_t = alpha_prod_t / alpha_prod_t_prev
    current_beta_t = 1 - current_alpha_t
    
    # ========== STEP 2: PREDICT ORIGINAL SAMPLE (x_0) ==========
    
    # From noisy latent x_t and predicted noise, estimate original x_0
    # Formula: x_0 = (x_t - sqrt(1 - alpha_prod_t) * noise) / sqrt(alpha_prod_t)
    
    if self.config.prediction_type == "epsilon":
        # Model predicts noise (standard)
        pred_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
        
    elif self.config.prediction_type == "sample":
        # Model predicts x_0 directly
        pred_original_sample = model_output
        
    elif self.config.prediction_type == "v_prediction":
        # Model predicts velocity
        pred_original_sample = (alpha_prod_t**0.5) * sample - (beta_prod_t**0.5) * model_output
    
    # ========== STEP 3: CLIP PREDICTED x_0 (optional) ==========
    
    # Clip to valid range (prevents numerical instability)
    if self.config.clip_sample:
        pred_original_sample = pred_original_sample.clamp(
            self.config.clip_sample_range[0],
            self.config.clip_sample_range[1]
        )
    
    # ========== STEP 4: COMPUTE MEAN OF x_{t-1} ==========
    
    # Compute mean of previous sample x_{t-1}
    # Uses predicted x_0 and current x_t
    
    # Coefficient for x_0
    pred_original_sample_coeff = (alpha_prod_t_prev ** 0.5 * beta_t) / beta_prod_t
    
    # Coefficient for x_t
    current_sample_coeff = alpha_t ** 0.5 * beta_prod_t_prev / beta_prod_t
    
    # Mean of x_{t-1}
    pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff * sample
    
    # ========== STEP 5: ADD NOISE (Stochastic) ==========
    
    # DDPM is stochastic: add noise during sampling
    variance = 0
    if t > 0:
        device = model_output.device
        noise = torch.randn(
            model_output.shape,
            generator=generator,
            device=device,
            dtype=model_output.dtype
        )
        
        # Variance for this timestep
        variance_noise = self._get_variance(t)
        
        if self.config.variance_type == "fixed_small":
            variance = variance_noise ** 0.5 * noise
        elif self.config.variance_type == "fixed_large":
            variance = beta_t ** 0.5 * noise
        elif self.config.variance_type == "learned":
            # Some models learn variance
            variance = variance_noise ** 0.5 * noise
    
    # Final prediction: mean + variance
    pred_prev_sample = pred_prev_sample + variance
    
    # ========== STEP 6: RETURN ==========
    
    if not return_dict:
        return (pred_prev_sample,)
    
    return DDPMSchedulerOutput(prev_sample=pred_prev_sample, pred_original_sample=pred_original_sample)
```

## Key Equations

### 1. Predict Original Sample (x_0)

```python
x_0 = (x_t - sqrt(1 - alpha_prod_t) * noise) / sqrt(alpha_prod_t)

# Intuition: Remove estimated noise from x_t, then rescale
```

### 2. Compute Previous Sample Mean

```python
mean = coefficient_x0 * x_0 + coefficient_xt * x_t

# Weighted combination of predicted original and current sample
```

### 3. Add Variance (Stochastic Step)

```python
x_{t-1} = mean + sqrt(variance) * random_noise

# Stochastic: different each time
# Deterministic (DDIM): skip this step
```

## DDIM vs DDPM

### DDPM (Stochastic)

```python
# Adds noise at each step
x_{t-1} = mean + sqrt(variance) * noise

# Requires 1000 steps
# Different result each run (unless fixed seed)
```

### DDIM (Deterministic)

```python
# No added noise
x_{t-1} = sqrt(alpha_{t-1}) * x_0 + sqrt(1 - alpha_{t-1}) * noise_pred

# Can skip timesteps (20-50 steps)
# Same result with same seed
```

**File**: `src/diffusers/schedulers/scheduling_ddim.py`

## DPM-Solver++ (Fast)

```python
# Uses past predictions (multistep method)
# Order 1, 2, or 3
# 15-20 steps for good quality

# Key: Better numerical integration
```

**File**: `src/diffusers/schedulers/scheduling_dpmsolver_multistep.py`

## References

- **DDPM**: `src/diffusers/schedulers/scheduling_ddpm.py`
- **DDIM**: `src/diffusers/schedulers/scheduling_ddim.py`
- **DPM-Solver++**: `src/diffusers/schedulers/scheduling_dpmsolver_multistep.py`
- **Tutorial 02**: Understanding Schedulers
