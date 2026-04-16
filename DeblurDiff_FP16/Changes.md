Component          Dtype    Reason
─────────────────────────────────────────────────────────────────────
CLIP               FP32     LayerNorm consistency (fixed error 1)
VAE encoder        FP32     GroupNorm-heavy, runs only once per image
VAE decoder        FP32     GroupNorm-heavy, runs only once per image
GroupNorm32        FP32     Already handled by GroupNorm32.forward()
─────────────────────────────────────────────────────────────────────
LKPN UNet          FP16     Inside diffusion loop — big speedup
ControlNet         FP16     Inside diffusion loop — big speedup
SD UNet            FP16     Inside diffusion loop — biggest speedup
Time embeddings    FP16     Cast from FP32 sinusoidal via .to(x.dtype)
─────────────────────────────────────────────────────────────────────

PSNR   : 23.7248
SSIM   : 0.7142
LPIPS  : 0.2278
NIQE   : 3.2082
MUSIQ  : 62.3321
MANIQA : 0.3647
CLIP-IQA: 0.4733