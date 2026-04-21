## DeepCache Implementation Summary

### 1. UNet-Level DeepCache Integration

- **File:** `model/controlnet.py`
- DeepCache was implemented in `ControlledUnetModel`, which is the UNet used during diffusion inference.
- The forward pass was modified to support partial feature reuse across diffusion steps, following the DeepCache idea of reusing deeper UNet features instead of recomputing the entire network at every step.
- Two runtime parameters were introduced:
  - `cache_interval`: controls how often the cache is refreshed.
  - `cache_branch_id`: defines the UNet branch depth at which cached and recomputed features are separated.
- Cache management utilities were added, including cache reset, enable/disable controls, and runtime statistics.
- Runtime counters such as `full_passes`, `cache_hits`, and `cache_misses` were added to verify whether cached execution is actually taking place.

### 2. Propagation Through the Diffusion Model Wrapper

- **File:** `model/cldm.py`
- DeepCache support was propagated through the `ControlLDM` wrapper so that the higher-level model can control UNet caching during inference.
- Helper methods were added to:
  - enable DeepCache,
  - disable DeepCache,
  - reset the cache,
  - report cache status.
- DeepCache-related arguments are now forwarded from the wrapper to the underlying UNet during the forward pass.

### 3. Sampling-Time Cache Control

- **File:** `utils/sampler.py`
- The sampling loop was updated so that each diffusion step passes a `cache_step` and a cache identifier into the model.
- Separate cache keys were introduced for:
  - standard inference,
  - classifier-free guidance branches (`cond` and `uncond`),
  - tiled inference regions.
- This prevents incorrect reuse of cached features across different inference branches or image tiles.
- Cache reset is performed at the beginning and end of the sampling process.
- A runtime summary is printed after sampling to confirm whether DeepCache was active and whether cache reuse occurred.

### 4. Inference Runtime Activation

- **File:** `utils/inference.py`
- DeepCache activation was integrated into the inference setup stage.
- When a checkpoint is loaded, the inference pipeline now explicitly reports:
  - the checkpoint path being used,
  - whether DeepCache is enabled,
  - the selected cache interval and branch ID.
- This ensures that DeepCache usage is controlled at runtime rather than assumed to be embedded in the checkpoint itself.

### 5. Command-Line Interface Support

- **File:** `inference.py`
- New command-line arguments were added to expose DeepCache configuration at inference time:
  - `--deepcache`
  - `--cache_interval`
  - `--cache_branch_id`
- These options allow DeepCache to be enabled and configured directly from the inference command without modifying the model code.

### 6. Bash Inference Script Update

- **File:** `test.sh`
- The inference shell script was updated to run with DeepCache enabled by default.
- The script now passes:
  - `--deepcache`
  - `--cache_interval 3`
  - `--cache_branch_id 0`
- Additional comments were included to indicate the expected runtime logs, making it easier to verify that DeepCache is active during execution.


PSNR   : 23.7338
SSIM   : 0.7148
LPIPS  : 0.2259
NIQE   : 3.1800
MUSIQ  : 62.5827
MANIQA : 0.3666
CLIP-IQA: 0.4749