from omegaconf import OmegaConf
import torch
from utils.common import instantiate_from_config

config_path = "configs/train/train.yaml"
checkpoint_path = "checkpoint/model.pth"
output_path = "checkpoint/model_fp16.pth"

cfg = OmegaConf.load(config_path)
model = instantiate_from_config(cfg.model.cldm)

state_dict = torch.load(checkpoint_path, map_location="cpu")
model.load_state_dict(state_dict, strict=False)

# Fix 1: always call eval() before converting precision
model.eval()

# Fix 2: convert only the trainable parts to FP16
# GroupNorm layers inside VAE are numerically unstable in FP16 — keep them float32
model.lkpn = model.lkpn.half()
model.controlnet = model.controlnet.half()
# leave model.vae in float32 (GroupNorm stability)

# Fix 3: if you want the full model in FP16 anyway, at minimum
# keep normalization layers in float32
def convert_to_fp16_safe(m):
    for name, module in m.named_modules():
        if isinstance(module, (torch.nn.GroupNorm, torch.nn.LayerNorm, torch.nn.BatchNorm2d)):
            module.float()   # revert norm layers back to float32

model = model.half()          # convert everything
convert_to_fp16_safe(model)   # then restore norm layers to float32

torch.save(model.state_dict(), output_path)
print(f"Saved FP16 checkpoint: {output_path}")