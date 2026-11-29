import argparse
import copy
import random
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import wandb

import quantize
from models.mobilenetv2 import MobileNetV2


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval().to(device)
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser(description="Run W&B PTQ sweep on MobileNetV2 CIFAR-10")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/mobilenetv2_cifar10.pth")
    parser.add_argument("--project", type=str, default="mobilenetv2-cifar10-ptq")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    calib_loader = DataLoader(
        torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=transform),
        batch_size=32, shuffle=True, num_workers=2
    )
    test_loader = DataLoader(
        torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=transform),
        batch_size=128, shuffle=False, num_workers=2
    )

    base_model = MobileNetV2(num_classes=10)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    base_model.load_state_dict(ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt)
    base_model.eval()
    fp32_bytes = quantize.model_size_bytes_fp32(base_model)

    configs = [
        (8, 8, True,  100.0),
        (8, 8, True,  99.99),
        (8, 8, False, 99.99),
        (6, 8, True,  99.99),
        (6, 6, True,  99.99),
        (4, 8, True,  100.0),
        (4, 8, True,  99.99),
        (4, 8, False, 99.99),
        (4, 6, True,  99.99),
        (3, 8, True,  99.99),
    ]

    for w_bits, a_bits, per_ch, pct in configs:
        run_name = f"W{w_bits}A{a_bits}_{'pc' if per_ch else 'pt'}_p{pct}"
        wandb.init(
            project=args.project,
            name=run_name,
            config={
                "weight_bits": w_bits,
                "act_bits": a_bits,
                "per_channel": int(per_ch),
                "act_percentile": pct,
            },
            reinit=True,
        )

        m = copy.deepcopy(base_model)
        quantize.swap_to_quant_modules(
            m, weight_bits=w_bits, act_bits=a_bits,
            per_channel=per_ch, act_percentile=pct
        )
        quantize.calibrate(m, calib_loader, device, num_batches=32)
        quantize.freeze_all_quant(m)

        acc = evaluate(m, test_loader, device)
        model_bytes = quantize.model_size_bytes_quant(m, weight_bits=w_bits)
        w_stats = quantize.weight_compression_stats(m)
        a_stats = quantize.activation_compression_stats(m, device)

        wandb.log({
            "test_accuracy": acc,
            "model_size_mb": model_bytes / 1024 / 1024,
            "model_compression_ratio": fp32_bytes / model_bytes,
            "weight_compression_ratio": w_stats["weight_compression_ratio"],
            "act_compression_ratio": a_stats["act_compression_ratio"],
        })
        wandb.finish()


if __name__ == "__main__":
    main()