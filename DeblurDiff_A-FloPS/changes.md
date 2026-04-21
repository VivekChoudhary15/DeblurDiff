## A-FloPS Implementation Summary

### 1. Training-Free A-FloPS Sampler Integration

- **File:** `DeblurDiff_AdaptiveFlowPathSampler/utils/sampler.py`
- A new `AFloPSSampler` class was added alongside the original `SpacedSampler`.
- The implementation keeps the pretrained DeblurDiff model unchanged and modifies only the inference-time sampling process.
- The sampler uses the existing eps-prediction model output and converts it into a flow-matching-style velocity field.
- The diffusion schedule is converted into the quantities required by the A-FloPS paper:
  - `alpha`: computed from `sqrt(alpha_cumprod)`.
  - `sigma`: computed from `sqrt(1 - alpha_cumprod)`.
  - `flow_time`: computed as `1 / (1 + sigma / alpha)`.
- For each flow step, the sampler selects the nearest matching diffusion timestep using the flow-time mapping.
- For very early flow times below the minimum supported by the diffusion schedule, the sampler reuses the terminal diffusion timestep, following the paper's `t_min` handling.

### 2. Diffusion-to-Flow Velocity Conversion

- **File:** `DeblurDiff_AdaptiveFlowPathSampler/utils/sampler.py`
- The existing ControlLDM model is evaluated on the reparameterized diffusion-space latent:
  - `model_x = (alpha + sigma) * x_flow`
- The model's eps prediction is converted into a flow velocity using:
  - `velocity = ((alpha + sigma) / alpha) * (x_flow - eps)`
- This allows the original DeblurDiff checkpoint to be used directly without retraining or changing model weights.
- The implementation supports the existing conditioning path and classifier-free guidance through the current `predict_noise` method.
- Tiled prediction is also routed through the existing `predict_noise_tiled` method.

### 3. Adaptive Velocity Decomposition

- **File:** `DeblurDiff_AdaptiveFlowPathSampler/utils/sampler.py`
- The A-FloPS adaptive mechanism was implemented in `_adaptive_step`.
- After the first Euler step, each sampling step estimates a local adaptive coefficient:
  - `lambda = <delta_v, delta_x> / ||delta_x||^2`
- The adaptive coefficient is clamped to `[-1, 1]`, matching the stability constraint described in the paper.
- The velocity is decomposed into:
  - a linear drift term, `lambda * x`,
  - and a residual term, `velocity - lambda * x`.
- A second-order exponential-integrator-style update is used for the flow state.
- Small-`lambda` series expansions were added for numerical stability when the adaptive coefficient is close to zero.

### 4. Sampler Selection in the Inference Pipeline

- **File:** `DeblurDiff_AdaptiveFlowPathSampler/utils/pipeline.py`
- The pipeline now imports both:
  - `SpacedSampler`
  - `AFloPSSampler`
- A new `sampler_name` argument was added to the pipeline sampling path.
- The original sampler remains the default behavior:
  - `sampler_name == "spaced"` uses `SpacedSampler`.
  - `sampler_name == "aflops"` uses `AFloPSSampler`.
- This keeps the original DeblurDiff inference path intact while allowing A-FloPS to be selected only when requested.

### 5. Command-Line Interface Support

- **File:** `DeblurDiff_AdaptiveFlowPathSampler/inference.py`
- A new command-line argument was added:
  - `--sampler`
- Available choices are:
  - `spaced`
  - `aflops`
- The default is `spaced`, so existing inference commands continue to run with the original sampler unless A-FloPS is explicitly selected.
- Example A-FloPS usage:

```bash
python inference.py \
  --sampler aflops \
  --steps 10 \
  --input path/to/input.png \
  --model path/to/model.pth \
  --output path/to/output
```

### 6. Inference Loop Propagation

- **File:** `DeblurDiff_AdaptiveFlowPathSampler/utils/inference.py`
- The inference loop now forwards `self.args.sampler` into the pipeline.
- This connects the command-line sampler selection to the actual sampler object used during inference.
- No checkpoint loading logic was changed.
- No model architecture or training code was changed.

### 7. Current Support and Limitations

- A-FloPS is implemented as a training-free inference acceleration method.
- It does not require:
  - retraining,
  - fine-tuning,
  - new loss functions,
  - checkpoint conversion,
  - or architecture changes.
- The implementation currently raises `NotImplementedError` when `--guidance` is used with `--sampler aflops`.
- The reason is that the existing guidance code modifies DDPM posterior `x0` estimates, while A-FloPS uses deterministic flow velocity updates.
- Keeping this disabled avoids silently mixing incompatible update rules.
- Standard conditioning and classifier-free guidance through `cfg_scale` remain wired through the model prediction path.

### 8. Verification Performed

- The modified files were checked with Python bytecode compilation:

```bash
python -m py_compile \
  DeblurDiff_AdaptiveFlowPathSampler/inference.py \
  DeblurDiff_AdaptiveFlowPathSampler/utils/inference.py \
  DeblurDiff_AdaptiveFlowPathSampler/utils/pipeline.py \
  DeblurDiff_AdaptiveFlowPathSampler/utils/sampler.py
```

- The compilation check passed.
- Full inference was not run, because inference testing was intentionally left for the user.
- Running `python inference.py --help` in the current shell failed because the environment does not have `accelerate` installed:
  - `ModuleNotFoundError: No module named 'accelerate'`

