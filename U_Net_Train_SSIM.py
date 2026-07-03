"""
U-Net image enhancement / super-resolution training script.

Dataset structure:
    ./dataset/train/low_res
    ./dataset/train/high_res

The script pairs images by filename stem.
Example:
    low_res/img001.png  <->  high_res/img001.png

Run:
    python U_Net_Image_Enhancement_Train_SSIM.py

Recommended for RTX 3060 Ti:
    python U_Net_Image_Enhancement_Train_SSIM.py --batch_size 4 --base_channels 32 --amp

Resume:
    python U_Net_Image_Enhancement_Train_SSIM.py --resume --amp

Inference:
    python U_Net_Image_Enhancement_Train_SSIM.py --mode infer --input ./dataset/train/low_res/sample.png --output ./outputs/sample_enhanced.png

Training loss:
    loss = l1_weight * L1 + mse_weight * MSE + ssim_weight * (1 - SSIM)

Model save structure:
    ./models_enhancement/
    ├── best/model_best.pth
    ├── latest/model_latest.pth
    ├── latest/checkpoint_latest.pth
    ├── checkpoints/checkpoint_epoch_001.pth
    ├── checkpoints/checkpoint_epoch_002.pth
    └── final/model_final.pth
"""

from pathlib import Path
import argparse
import random
from typing import List, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.transforms import functional as TF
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


def psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mse = F.mse_loss(pred.clamp(0, 1), target.clamp(0, 1))
    return 10.0 * torch.log10(1.0 / (mse + eps))


def ssim_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    data_range: float = 1.0,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiable SSIM loss for image enhancement.

    Returns:
        loss_ssim: 1 - SSIM
        ssim_value: SSIM similarity score

    pred, target: tensors in [0, 1], shape (B, C, H, W)
    """
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    padding = window_size // 2

    mu_x = F.avg_pool2d(pred, kernel_size=window_size, stride=1, padding=padding)
    mu_y = F.avg_pool2d(target, kernel_size=window_size, stride=1, padding=padding)

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.avg_pool2d(pred * pred, kernel_size=window_size, stride=1, padding=padding) - mu_x_sq
    sigma_y_sq = F.avg_pool2d(target * target, kernel_size=window_size, stride=1, padding=padding) - mu_y_sq
    sigma_xy = F.avg_pool2d(pred * target, kernel_size=window_size, stride=1, padding=padding) - mu_xy

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)

    ssim_map = numerator / (denominator + eps)
    ssim_value = ssim_map.mean().clamp(0.0, 1.0)
    loss_ssim = 1.0 - ssim_value

    return loss_ssim, ssim_value


def save_tensor_image(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = tensor.detach().cpu().clamp(0, 1)
    TF.to_pil_image(img).save(path)


def make_model_dirs(models_dir: Path):
    checkpoint_dir = models_dir / "checkpoints"
    best_dir = models_dir / "best"
    latest_dir = models_dir / "latest"
    final_dir = models_dir / "final"

    for d in [checkpoint_dir, best_dir, latest_dir, final_dir]:
        d.mkdir(parents=True, exist_ok=True)

    paths = {
        "checkpoint_dir": checkpoint_dir,
        "best_model": best_dir / "model_best.pth",
        "latest_model": latest_dir / "model_latest.pth",
        "latest_checkpoint": latest_dir / "checkpoint_latest.pth",
        "final_model": final_dir / "model_final.pth",
    }
    return paths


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

    def __init__(
        self,
        low_dir: str,
        high_dir: str,
        crop_size: int = 256,
        augment: bool = True,
    ):
        self.low_dir = Path(low_dir)
        self.high_dir = Path(high_dir)
        self.crop_size = crop_size
        self.augment = augment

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

    def _load_rgb(self, path: Path) -> Image.Image:
        return Image.open(path).convert("RGB")

    def _random_crop_pair(self, low: Image.Image, high: Image.Image):
        w, h = high.size
        if self.crop_size <= 0:
            return low, high

        if w < self.crop_size or h < self.crop_size:
            new_w = max(w, self.crop_size)
            new_h = max(h, self.crop_size)
            low = low.resize((new_w, new_h), Image.BICUBIC)
            high = high.resize((new_w, new_h), Image.BICUBIC)
            w, h = high.size

        left = random.randint(0, w - self.crop_size)
        top = random.randint(0, h - self.crop_size)
        box = (left, top, left + self.crop_size, top + self.crop_size)
        return low.crop(box), high.crop(box)

    def _center_crop_pair(self, low: Image.Image, high: Image.Image):
        if self.crop_size <= 0:
            return low, high

        w, h = high.size
        if w < self.crop_size or h < self.crop_size:
            new_w = max(w, self.crop_size)
            new_h = max(h, self.crop_size)
            low = low.resize((new_w, new_h), Image.BICUBIC)
            high = high.resize((new_w, new_h), Image.BICUBIC)

        low = TF.center_crop(low, [self.crop_size, self.crop_size])
        high = TF.center_crop(high, [self.crop_size, self.crop_size])
        return low, high

    def __getitem__(self, idx: int):
        low_path, high_path = self.pairs[idx]

        low = self._load_rgb(low_path)
        high = self._load_rgb(high_path)

        if low.size != high.size:
            low = low.resize(high.size, Image.BICUBIC)

        if self.augment:
            low, high = self._random_crop_pair(low, high)

            if random.random() < 0.5:
                low = TF.hflip(low)
                high = TF.hflip(high)
            if random.random() < 0.5:
                low = TF.vflip(low)
                high = TF.vflip(high)
        else:
            low, high = self._center_crop_pair(low, high)

        low = TF.to_tensor(low)
        high = TF.to_tensor(high)
        return low, high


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
    """
    U-Net structure kept from the segmentation script.
    Main changes:
      - output channels = 3, not num_classes
      - sigmoid output for image regression in [0, 1]
      - base_channels is configurable for 3060 Ti memory control
    """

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
# Checkpoint
# -----------------------------

def save_checkpoint(path: Path, model, optimizer, scaler, epoch: int, best_val_loss: float):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_val_loss": best_val_loss,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(path: Path, model, optimizer, scaler, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    start_epoch = int(checkpoint["epoch"]) + 1
    best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
    return start_epoch, best_val_loss


# -----------------------------
# Train / Validate
# -----------------------------

def train(args):
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    models_dir = Path(args.models_dir)
    sample_dir = Path(args.sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    model_paths = make_model_dirs(models_dir)
    checkpoint_dir = model_paths["checkpoint_dir"]
    best_model_path = model_paths["best_model"]
    latest_model_path = model_paths["latest_model"]
    latest_checkpoint_path = model_paths["latest_checkpoint"]
    final_model_path = model_paths["final_model"]

    train_base_dataset = PairedEnhancementDataset(
        low_dir=args.low_dir,
        high_dir=args.high_dir,
        crop_size=args.crop_size,
        augment=True,
    )
    val_base_dataset = PairedEnhancementDataset(
        low_dir=args.low_dir,
        high_dir=args.high_dir,
        crop_size=args.crop_size,
        augment=False,
    )

    total_len = len(train_base_dataset)
    train_len = int(total_len * args.train_ratio)
    val_len = total_len - train_len

    if train_len <= 0 or val_len <= 0:
        raise ValueError(
            f"Invalid split. total={total_len}, train={train_len}, val={val_len}. "
            "Adjust --train_ratio or add more data."
        )

    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(total_len, generator=generator).tolist()
    train_indices = indices[:train_len]
    val_indices = indices[train_len:]

    train_dataset = Subset(train_base_dataset, train_indices)
    val_dataset = Subset(val_base_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = UNetEnhancer(
        in_channels=3,
        out_channels=3,
        base_channels=args.base_channels,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    l1_loss = nn.L1Loss()
    mse_loss = nn.MSELoss()

    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume:
        resume_path = Path(args.resume_path) if args.resume_path else latest_checkpoint_path
        if resume_path.exists():
            start_epoch, best_val_loss = load_checkpoint(resume_path, model, optimizer, scaler, device)
            print(f"Loaded checkpoint: {resume_path}")
            print(f"Resume from epoch {start_epoch + 1}")
        else:
            print(f"Resume requested, but checkpoint not found: {resume_path}")
            print("Start new training.")

    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        for phase in ["train", "val"]:
            is_train = phase == "train"
            model.train() if is_train else model.eval()
            loader = train_loader if is_train else val_loader

            running_loss = 0.0
            running_psnr = 0.0
            running_ssim = 0.0
            n_samples = 0

            pbar = tqdm(loader, desc=phase.capitalize(), total=len(loader))

            for batch_idx, (low, high) in enumerate(pbar):
                low = low.to(device, non_blocking=True)
                high = high.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with torch.set_grad_enabled(is_train):
                    with torch.cuda.amp.autocast(enabled=(args.amp and device.type == "cuda")):
                        pred = model(low)
                        loss_l1 = l1_loss(pred, high)
                        loss_mse = mse_loss(pred, high)
                        loss_ssim, ssim_value = ssim_loss(
                            pred,
                            high,
                            window_size=args.ssim_window_size,
                            data_range=1.0,
                        )
                        loss = (
                            args.l1_weight * loss_l1
                            + args.mse_weight * loss_mse
                            + args.ssim_weight * loss_ssim
                        )

                    if is_train:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()

                batch_size = low.size(0)
                batch_psnr = psnr(pred.detach(), high.detach()).item()
                running_loss += loss.item() * batch_size
                running_psnr += batch_psnr * batch_size
                running_ssim += ssim_value.detach().item() * batch_size
                n_samples += batch_size

                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "L1": f"{loss_l1.item():.4f}",
                    "MSE": f"{loss_mse.item():.4f}",
                    "SSIM": f"{ssim_value.detach().item():.4f}",
                    "PSNR": f"{batch_psnr:.2f}",
                })

                if (not is_train) and batch_idx == 0 and ((epoch + 1) % args.save_sample_every == 0):
                    save_tensor_image(low[0], sample_dir / f"epoch_{epoch + 1:03d}_input.png")
                    save_tensor_image(pred[0], sample_dir / f"epoch_{epoch + 1:03d}_pred.png")
                    save_tensor_image(high[0], sample_dir / f"epoch_{epoch + 1:03d}_target.png")

            epoch_loss = running_loss / max(n_samples, 1)
            epoch_psnr = running_psnr / max(n_samples, 1)
            epoch_ssim = running_ssim / max(n_samples, 1)
            print(
                f"{phase.capitalize()} Loss: {epoch_loss:.6f} | "
                f"PSNR: {epoch_psnr:.2f} dB | "
                f"SSIM: {epoch_ssim:.4f}"
            )

            if phase == "val" and epoch_loss < best_val_loss:
                best_val_loss = epoch_loss
                torch.save(model.state_dict(), best_model_path)
                print(f"Saved best model: {best_model_path}")

        epoch_checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch + 1:03d}.pth"

        save_checkpoint(
            epoch_checkpoint_path,
            model,
            optimizer,
            scaler,
            epoch,
            best_val_loss,
        )
        save_checkpoint(
            latest_checkpoint_path,
            model,
            optimizer,
            scaler,
            epoch,
            best_val_loss,
        )
        torch.save(model.state_dict(), latest_model_path)

        print(f"Saved epoch checkpoint : {epoch_checkpoint_path}")
        print(f"Saved latest checkpoint: {latest_checkpoint_path}")
        print(f"Saved latest model     : {latest_model_path}")

    torch.save(model.state_dict(), final_model_path)
    print(f"\nTraining finished. Saved final model: {final_model_path}")


# -----------------------------
# Inference
# -----------------------------

@torch.no_grad()
def infer(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = UNetEnhancer(base_channels=args.base_channels).to(device)

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    image = Image.open(args.input).convert("RGB")
    x = TF.to_tensor(image).unsqueeze(0).to(device)

    pred = model(x)[0]
    save_tensor_image(pred, Path(args.output))
    print(f"Saved enhanced image: {args.output}")


# -----------------------------
# CLI
# -----------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="U-Net Image Enhancement Training")

    parser.add_argument("--mode", type=str, default="train", choices=["train", "infer"])

    parser.add_argument("--low_dir", type=str, default="./dataset/train/low_res")
    parser.add_argument("--high_dir", type=str, default="./dataset/train/high_res")
    parser.add_argument("--models_dir", type=str, default="./models_SSIM_enhancement")
    parser.add_argument("--sample_dir", type=str, default="./outputs/SSIM_samples")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Use mixed precision training")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint or --resume_path")
    parser.add_argument("--resume_path", type=str, default="", help="Optional checkpoint path for resume")

    parser.add_argument("--l1_weight", type=float, default=1.0)
    parser.add_argument("--mse_weight", type=float, default=0.1)
    parser.add_argument("--ssim_weight", type=float, default=0.2)
    parser.add_argument("--ssim_window_size", type=int, default=11)
    parser.add_argument("--save_sample_every", type=int, default=5)

    parser.add_argument("--weights", type=str, default="./models_enhancement/best/model_best.pth")
    parser.add_argument("--input", type=str, default="./dataset/train/low_res/sample.png")
    parser.add_argument("--output", type=str, default="./outputs/enhanced.png")

    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "train":
        train(args)
    else:
        infer(args)


if __name__ == "__main__":
    main()
