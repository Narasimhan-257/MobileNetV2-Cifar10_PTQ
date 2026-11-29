import argparse
import random
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import quantize
from models.mobilenetv2 import MobileNetV2


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval().to(device)
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser(
        description="Post-Training Quantization (PTQ) evaluation for MobileNetV2 on CIFAR-10"
    )
    parser.add_argument("--checkpoint", type=str, default="checkpoints/mobilenetv2_cifar10.pth",
                        help="Path to trained FP32 MobileNetV2 checkpoint")
    parser.add_argument("--weight_quant_bits", type=int, default=8,
                        help="Bit-width for weights (use 32 for FP32 bypass)")
    parser.add_argument("--activation_quant_bits", type=int, default=8,
                        help="Bit-width for activations (use 32 for FP32 bypass)")
    parser.add_argument("--per_tensor", action="store_true",
                        help="Use per-tensor instead of per-channel weight quantization")
    parser.add_argument("--act_percentile", type=float, default=99.99,
                        help="Percentile for activation range calibration (100.0 = min-max)")
    parser.add_argument("--calib_batches", type=int, default=32,
                        help="Number of calibration batches from CIFAR-10 train split")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Evaluation batch size")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_per_channel = not args.per_tensor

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
        batch_size=args.batch_size, shuffle=False, num_workers=2
    )

    model = MobileNetV2(num_classes=10)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    fp32_bytes = quantize.model_size_bytes_fp32(model)

    if args.weight_quant_bits < 32 or args.activation_quant_bits < 32:
        quantize.swap_to_quant_modules(
            model,
            weight_bits=args.weight_quant_bits,
            act_bits=args.activation_quant_bits,
            per_channel=use_per_channel,
            act_percentile=args.act_percentile,
        )
        quantize.calibrate(model, calib_loader, device, num_batches=args.calib_batches)
        quantize.freeze_all_quant(model)
        quant_bytes = quantize.model_size_bytes_quant(model, weight_bits=args.weight_quant_bits)
        w_stats = quantize.weight_compression_stats(model)
        a_stats = quantize.activation_compression_stats(model, device)
    else:
        quant_bytes = fp32_bytes
        w_stats = {"weight_compression_ratio": 1.0, "weight_scale_overhead_bytes": 0}
        a_stats = {"act_compression_ratio": 1.0, "act_meta_overhead_bytes": 0}

    acc = evaluate(model, test_loader, device)
    print("\n================ PTQ Evaluation Summary ================")
    print(f"Config:               W{args.weight_quant_bits}A{args.activation_quant_bits} "
          f"({'per-channel' if use_per_channel else 'per-tensor'}, p={args.act_percentile})")
    print(f"Test Top-1 Accuracy:  {acc:.2f}%")
    print(f"FP32 Model Size:      {fp32_bytes / 1024 / 1024:.2f} MB")
    print(f"Quantized Model Size: {quant_bytes / 1024 / 1024:.2f} MB")
    print(f"Overall Model Ratio:  {fp32_bytes / quant_bytes:.2f}x")
    print(f"Weights-Only Ratio:   {w_stats['weight_compression_ratio']:.2f}x "
          f"(scale overhead: {w_stats['weight_scale_overhead_bytes'] / 1024:.2f} KB)")
    print(f"Activations Ratio:    {a_stats['act_compression_ratio']:.2f}x "
          f"(metadata overhead: {a_stats['act_meta_overhead_bytes']} bytes)")
    print("========================================================\n")


if __name__ == "__main__":
    main()