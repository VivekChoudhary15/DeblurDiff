import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

import torchvision.transforms as transforms

# Metrics
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

import lpips
import pyiqa  # supports NIQE, MUSIQ, MANIQA, CLIP-IQA


# -------------------------
# Utility Functions
# -------------------------
def load_image(path):
    img = Image.open(path).convert("RGB")
    return img


def to_numpy(img):
    return np.array(img)


def to_tensor(img):
    transform = transforms.ToTensor()
    return transform(img).unsqueeze(0)


# -------------------------
# Main Evaluation Function
# -------------------------
def evaluate(gt_folder, pred_folder, device="cuda"):
    # Initialize metrics
    lpips_model = lpips.LPIPS(net='alex').to(device)

    niqe_metric = pyiqa.create_metric('niqe', device=device)
    musiq_metric = pyiqa.create_metric('musiq', device=device)
    maniqa_metric = pyiqa.create_metric('maniqa', device=device)
    clipiqa_metric = pyiqa.create_metric('clipiqa', device=device)

    psnr_list = []
    ssim_list = []
    lpips_list = []
    niqe_list = []
    musiq_list = []
    maniqa_list = []
    clipiqa_list = []

    files = sorted(os.listdir(gt_folder))

    for file in tqdm(files):
        if not file.endswith(".png"):
            continue

        gt_path = os.path.join(gt_folder, file)
        pred_path = os.path.join(pred_folder, file)

        if not os.path.exists(pred_path):
            print(f"Missing: {file}")
            continue

        # Load images
        gt_img = load_image(gt_path)
        pred_img = load_image(pred_path)

        gt_np = to_numpy(gt_img)
        pred_np = to_numpy(pred_img)

        # -------------------------
        # PSNR & SSIM
        # -------------------------
        psnr_val = psnr(gt_np, pred_np, data_range=255)
        ssim_val = ssim(gt_np, pred_np, channel_axis=2, data_range=255)

        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)

        # -------------------------
        # LPIPS
        # -------------------------
        gt_tensor = to_tensor(gt_img).to(device) * 2 - 1
        pred_tensor = to_tensor(pred_img).to(device) * 2 - 1

        lpips_val = lpips_model(gt_tensor, pred_tensor).item()
        lpips_list.append(lpips_val)

        # -------------------------
        # No-reference metrics
        # -------------------------
        pred_tensor_01 = to_tensor(pred_img).to(device)

        niqe_list.append(niqe_metric(pred_tensor_01).item())
        musiq_list.append(musiq_metric(pred_tensor_01).item())
        maniqa_list.append(maniqa_metric(pred_tensor_01).item())
        clipiqa_list.append(clipiqa_metric(pred_tensor_01).item())

    # -------------------------
    # Print Results
    # -------------------------
    print("\n===== FINAL RESULTS =====")
    print(f"PSNR   : {np.mean(psnr_list):.4f}")
    print(f"SSIM   : {np.mean(ssim_list):.4f}")
    print(f"LPIPS  : {np.mean(lpips_list):.4f}")
    print(f"NIQE   : {np.mean(niqe_list):.4f}")
    print(f"MUSIQ  : {np.mean(musiq_list):.4f}")
    print(f"MANIQA : {np.mean(maniqa_list):.4f}")
    print(f"CLIP-IQA: {np.mean(clipiqa_list):.4f}")


# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    pred_folder = "./results/"
    gt_folder = "./test/sharp"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if (device=="cuda"):
        print("Using GPU")
        
    evaluate(gt_folder, pred_folder, device)