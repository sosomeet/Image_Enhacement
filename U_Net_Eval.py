"""
U-Net image enhancement evaluation script aligned with revised training save structure.

Dataset structure:
    ./dataset/test/low_res
    ./dataset/test/high_res

Default model path:
    ./models_enhancement/best/model_best.pth

Supported model choices:
    --weights_choice best       -> ./models_enhancement/best/model_best.pth
    --weights_choice latest     -> ./models_enhancement/latest/model_latest.pth
    --weights_choice final      -> ./models_enhancement/final/model_final.pth
    --weights_choice checkpoint -> use --checkpoint_epoch or --model_path
    --weights_choice custom     -> use --model_path

Examples:
    python U_Net_Image_Enhancement_Eval_revised.py --amp
    python U_Net_Image_Enhancement_Eval_revised.py --weights_choice latest --amp
    python U_Net_Image_Enhancement_Eval_revised.py --weights_choice final --amp
    python U_Net_Image_Enhancement_Eval_revised.py --weights_choice checkpoint --checkpoint_epoch 5 --amp
    python U_Net_Image_Enhancement_Eval_revised.py --weights_choice custom --model_path ./models_enhancement/checkpoints/checkpoint_epoch_005.pth --amp
"""

from pathlib import Path
import argparse
import csv
import random
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from torchvision.utils import make_grid, save_image
from tqdm import tqdm


# -----------------------------
# Utility
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_image_files(directory: str) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    return sorted([p for p in Path(directory).glob("**/*") if p.suffix.lower() in exts])


def save_tensor_image(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = tensor.detach().cpu().clamp(0, 1)
    TF.to_pil_image(img).save(path)


def psnr_per_image(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    return 10.0 * torch.log10(1.0 / (mse + eps))


def ssim_per_image(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Lightweight global SSIM, no extra package required.
    pred, target: (B, C, H, W), range [0, 1]
    return: (B,)
    """
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    dims = (1, 2, 3)

    mu_x = pred.mean(dim=dims)
    mu_y = target.mean(dim=dims)

    sigma_x = ((pred - mu_x[:, None, None, None]) ** 2).mean(dim=dims)
    sigma_y = ((target - mu_y[:, None, None, None]) ** 2).mean(dim=dims)
    sigma_xy = ((pred - mu_x[:, None, None, None]) * (target - mu_y[:, None, None, None])).mean(dim=dims)

    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    return numerator / (denominator + eps)


def resolve_model_path(args) -> Path:
    models_dir = Path(args.models_dir)

    if args.weights_choice == "best":
        return models_dir / "best" / "model_best.pth"

    if args.weights_choice == "latest":
        return models_dir / "latest" / "model_latest.pth"

    if args.weights_choice == "final":
        return models_dir / "final" / "model_final.pth"

    if args.weights_choice == "checkpoint":
        if args.model_path:
            return Path(args.model_path)
        if args.checkpoint_epoch is None:
            raise ValueError("--weights_choice checkpoint requires --checkpoint_epoch or --model_path")
        return models_dir / "checkpoints" / f"checkpoint_epoch_{args.checkpoint_epoch:03d}.pth"

    if args.weights_choice == "custom":
        if not args.model_path:
            raise ValueError("--weights_choice custom requires --model_path")
        return Path(args.model_path)

    raise ValueError(f"Unknown weights_choice: {args.weights_choice}")


# -----------------------------
# Dataset
# -----------------------------

class PairedEnhancementDataset(Dataset):
    """
    low_res image  -> input
    high_res image -> target

    If low_res and high_res have different spatial sizes, low_res is resized
    to the high_res size using bicubic interpolation.
    """

    def __init__(self, low_dir: str, high_dir: str):
        self.low_dir = Path(low_dir)
        self.high_dir = Path(high_dir)

        low_files = list_image_files(low_dir)
        high_files = list_image_files(high_dir)

        high_map = {p.stem: p for p in high_files}
        self.pairs: List[Tuple[Path, Path]] = []

        for low_path in low_files:
            high_path = high_map.get(low_path.stem)
            if high_path is not None:
                self.pairs.append((low_path, high_path))

        if len(self.pairs) == 0:
            raise RuntimeError(
                f"No paired images found. Check matching filenames in {low_dir} and {high_dir}."
            )

    def __len__(self) -> int:
        return len(self.pairs)

    @staticmethod
    def _load_rgb(path: Path) -> Image.Image:
        return Image.open(path).convert("RGB")

    def __getitem__(self, idx: int):
        low_path, high_path = self.pairs[idx]

        low = self._load_rgb(low_path)
        high = self._load_rgb(high_path)

        if low.size != high.size:
            low = low.resize(high.size, Image.BICUBIC)

        low_tensor = TF.to_tensor(low)
        high_tensor = TF.to_tensor(high)

        return low_tensor, high_tensor, low_path.name


# -----------------------------
# Model
# -----------------------------

class UNetConv2(nn.Module):
    """Conv -> BN -> ReLU -> Conv -> BN -> ReLU"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetEnhancer(nn.Module):
    """Same U-Net enhancement structure used in U_Net_Image_Enhancement_Train_revised.py."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_channels: int = 32):
        super().__init__()
        b = base_channels

        self.conv_1 = UNetConv2(in_channels, b)
        self.conv_2 = UNetConv2(b, b * 2)
        self.conv_3 = UNetConv2(b * 2, b * 4)
        self.conv_4 = UNetConv2(b * 4, b * 8)

        self.mid_conv = UNetConv2(b * 8, b * 16)

        self.up_1 = nn.ConvTranspose2d(b * 16, b * 8, kernel_size=2, stride=2)
        self.up_2 = nn.ConvTranspose2d(b * 8, b * 4, kernel_size=2, stride=2)
        self.up_3 = nn.ConvTranspose2d(b * 4, b * 2, kernel_size=2, stride=2)
        self.up_4 = nn.ConvTranspose2d(b * 2, b, kernel_size=2, stride=2)

        self.conv_5 = UNetConv2(b * 16, b * 8)
        self.conv_6 = UNetConv2(b * 8, b * 4)
        self.conv_7 = UNetConv2(b * 4, b * 2)
        self.conv_8 = UNetConv2(b * 2, b)

        self.down = nn.MaxPool2d(kernel_size=2, stride=2)
        self.end = nn.Conv2d(b, out_channels, kernel_size=1, stride=1)

    @staticmethod
    def center_crop_like(src: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _, _, h, w = src.shape
        _, _, th, tw = target.shape
        top = max((h - th) // 2, 0)
        left = max((w - tw) // 2, 0)
        return src[:, :, top: top + th, left: left + tw]

    @staticmethod
    def pad_to_even(x: torch.Tensor) -> torch.Tensor:
        pad_h = x.size(2) % 2
        pad_w = x.size(3) % 2
        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded_x = F.pad(x, (92, 92, 92, 92), mode="reflect")

        conv_1 = self.conv_1(padded_x)
        pool1 = self.down(self.pad_to_even(conv_1))

        conv_2 = self.conv_2(pool1)
        pool2 = self.down(self.pad_to_even(conv_2))

        conv_3 = self.conv_3(pool2)
        pool3 = self.down(self.pad_to_even(conv_3))

        conv_4 = self.conv_4(pool3)
        pool4 = self.down(self.pad_to_even(conv_4))

        mid = self.mid_conv(pool4)

        up_1 = self.up_1(mid)
        up_1 = torch.cat([up_1, self.center_crop_like(conv_4, up_1)], dim=1)
        conv_5 = self.conv_5(up_1)

        up_2 = self.up_2(conv_5)
        up_2 = torch.cat([up_2, self.center_crop_like(conv_3, up_2)], dim=1)
        conv_6 = self.conv_6(up_2)

        up_3 = self.up_3(conv_6)
        up_3 = torch.cat([up_3, self.center_crop_like(conv_2, up_3)], dim=1)
        conv_7 = self.conv_7(up_3)

        up_4 = self.up_4(conv_7)
        up_4 = torch.cat([up_4, self.center_crop_like(conv_1, up_4)], dim=1)
        conv_8 = self.conv_8(up_4)

        out = self.end(conv_8)
        out = self.center_crop_like(out, x)
        return torch.sigmoid(out)


# -----------------------------
# Load weights
# -----------------------------

def load_model_weights(model: nn.Module, model_path: Path, device: torch.device) -> Dict[str, Any]:
    """
    Supports both:
      1. model state_dict: torch.save(model.state_dict(), path)
      2. checkpoint dict: torch.save({'model_state_dict': ...}, path)
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    metadata: Dict[str, Any] = {}

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        metadata["loaded_type"] = "checkpoint"
        metadata["epoch"] = checkpoint.get("epoch", None)
        metadata["best_val_loss"] = checkpoint.get("best_val_loss", None)
    else:
        model.load_state_dict(checkpoint)
        metadata["loaded_type"] = "state_dict"
        metadata["epoch"] = None
        metadata["best_val_loss"] = None

    return metadata


# -----------------------------
# Visualization
# -----------------------------

def save_comparison(low: torch.Tensor, pred: torch.Tensor, high: torch.Tensor, path: Path) -> None:
    """Save one row: low_res | prediction | high_res | error_map"""
    path.parent.mkdir(parents=True, exist_ok=True)

    low = low.detach().cpu().clamp(0, 1)
    pred = pred.detach().cpu().clamp(0, 1)
    high = high.detach().cpu().clamp(0, 1)

    error = torch.abs(pred - high)
    error = error / error.max().clamp_min(1e-8)

    grid = make_grid(torch.stack([low, pred, high, error], dim=0), nrow=4, padding=4)
    save_image(grid, path)


# -----------------------------
# Evaluation
# -----------------------------

@torch.no_grad()
def evaluate(args) -> None:
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    dataset = PairedEnhancementDataset(
        low_dir=args.low_dir,
        high_dir=args.high_dir,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = UNetEnhancer(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=args.base_channels,
    ).to(device)

    model_path = resolve_model_path(args)
    metadata = load_model_weights(model, model_path, device)
    model.eval()

    output_dir = Path(args.output_dir)
    visual_dir = output_dir / "visuals"
    pred_dir = output_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded model: {model_path}")
    print(f"Loaded type : {metadata.get('loaded_type')}")
    if metadata.get("epoch") is not None:
        print(f"Checkpoint epoch: {int(metadata['epoch']) + 1}")
    if metadata.get("best_val_loss") is not None:
        print(f"Best val loss  : {metadata['best_val_loss']}")
    print(f"Test samples: {len(dataset)}")

    total_l1 = 0.0
    total_mse = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_samples = 0
    rows: List[Dict[str, Any]] = []
    saved_visuals = 0

    amp_enabled = args.amp and device.type == "cuda"

    progress_bar = tqdm(loader, total=len(loader), desc="Evaluation")

    for batch_idx, (low, high, names) in enumerate(progress_bar):
        low = low.to(device, non_blocking=True)
        high = high.to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            pred = model(low)
            pred_clamped = pred.clamp(0, 1)
            high_clamped = high.clamp(0, 1)

            l1_each = torch.mean(torch.abs(pred_clamped - high_clamped), dim=(1, 2, 3))
            mse_each = torch.mean((pred_clamped - high_clamped) ** 2, dim=(1, 2, 3))
            psnr_each = psnr_per_image(pred, high)
            ssim_each = ssim_per_image(pred, high)

        batch_size = low.size(0)
        total_l1 += l1_each.sum().item()
        total_mse += mse_each.sum().item()
        total_psnr += psnr_each.sum().item()
        total_ssim += ssim_each.sum().item()
        total_samples += batch_size

        progress_bar.set_postfix({
            "PSNR": f"{psnr_each.mean().item():.2f}",
            "SSIM": f"{ssim_each.mean().item():.4f}",
        })

        for i in range(batch_size):
            name = names[i]
            stem = Path(name).stem

            if args.save_predictions:
                pred_path = pred_dir / f"{stem}_pred.png"
                save_tensor_image(pred[i], pred_path)
            else:
                pred_path = Path("")

            rows.append({
                "filename": name,
                "l1_loss": float(l1_each[i].item()),
                "mse_loss": float(mse_each[i].item()),
                "psnr": float(psnr_each[i].item()),
                "ssim": float(ssim_each[i].item()),
                "prediction_path": str(pred_path),
            })

            if saved_visuals < args.num_visuals:
                visual_path = visual_dir / f"{stem}_comparison.png"
                save_comparison(low[i], pred[i], high[i], visual_path)
                saved_visuals += 1

    avg_l1 = total_l1 / max(total_samples, 1)
    avg_mse = total_mse / max(total_samples, 1)
    avg_psnr = total_psnr / max(total_samples, 1)
    avg_ssim = total_ssim / max(total_samples, 1)

    csv_path = output_dir / "evaluation_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "l1_loss", "mse_loss", "psnr", "ssim", "prediction_path"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_path = output_dir / "evaluation_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Evaluation Results\n")
        f.write("------------------\n")
        f.write(f"Model path   : {model_path.resolve()}\n")
        f.write(f"Loaded type  : {metadata.get('loaded_type')}\n")
        f.write(f"Epoch        : {metadata.get('epoch')}\n")
        f.write(f"Best val loss: {metadata.get('best_val_loss')}\n")
        f.write(f"Test samples : {total_samples}\n")
        f.write(f"L1 Loss      : {avg_l1:.6f}\n")
        f.write(f"MSE Loss     : {avg_mse:.6f}\n")
        f.write(f"PSNR         : {avg_psnr:.4f} dB\n")
        f.write(f"SSIM         : {avg_ssim:.6f}\n")
        f.write(f"CSV          : {csv_path.resolve()}\n")
        f.write(f"Visuals      : {visual_dir.resolve()}\n")
        f.write(f"Predictions  : {pred_dir.resolve()}\n")

    print("\nEvaluation Results")
    print("------------------")
    print(f"Model path   : {model_path.resolve()}")
    print(f"Test samples : {total_samples}")
    print(f"L1 Loss      : {avg_l1:.6f}")
    print(f"MSE Loss     : {avg_mse:.6f}")
    print(f"PSNR         : {avg_psnr:.4f} dB")
    print(f"SSIM         : {avg_ssim:.6f}")
    print(f"CSV          : {csv_path.resolve()}")
    print(f"Summary      : {summary_path.resolve()}")
    print(f"Visuals      : {visual_dir.resolve()}")
    if args.save_predictions:
        print(f"Predictions  : {pred_dir.resolve()}")


# -----------------------------
# CLI / main
# -----------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate U-Net Image Enhancement model")

    parser.add_argument("--low_dir", type=str, default="./dataset/test/low_res")
    parser.add_argument("--high_dir", type=str, default="./dataset/test/high_res")
    parser.add_argument("--models_dir", type=str, default="./models_enhancement")
    parser.add_argument(
        "--weights_choice",
        type=str,
        default="best",
        choices=["best", "latest", "final", "checkpoint", "custom"],
    )
    parser.add_argument("--checkpoint_epoch", type=int, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./outputs/eval_enhancement")

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--out_channels", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_visuals", type=int, default=16)
    parser.add_argument("--save_predictions", action="store_true", help="Save every predicted image")
    parser.add_argument("--amp", action="store_true", help="Use mixed precision evaluation on CUDA")

    return parser.parse_args()


def main():
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
