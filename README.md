# MobileNetV2 Compression on CIFAR-10 (Custom Post-Training Quantization)

From-scratch Post-Training Quantization (PTQ) pipeline for **MobileNetV2** on **CIFAR-10**, implemented without external compression APIs. It supports configurable $N$-bit uniform quantization for both weights and activations, percentile-based activation calibration, and exact in-memory compression analysis (including scale and zero-point metadata overheads).

---

## Repository Structure

```text
├── checkpoints/
│   └── mobilenetv2_cifar10.pth   # Trained FP32 baseline weights
├── models/
│   ├── __init__.py
│   └── mobilenetv2.py            # CIFAR-10 adapted MobileNetV2
├── train.py                      # FP32 baseline training script
├── quantize.py                   # Custom PTQ modules, calibration & memory stats
├── test.py                       # CLI evaluation and compression reporting script
├── sweep_wandb.py                # 10-run W&B quantization sweep script
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md
```

---

## Environment & Dependencies

* **Python:** 3.10+
* **PyTorch:** `torch>=2.0.0`
* **Torchvision:** `torchvision>=0.15.0`
* **NumPy:** `numpy>=1.24.0`
* **Weights & Biases:** `wandb>=0.16.0`
* **Matplotlib:** `matplotlib>=3.7.0`
* **Hardware:** NVIDIA GPU (e.g., Colab T4) or CPU

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Reproducibility & Seed Configuration

All scripts fix random seeds across Python `random`, `numpy`, and `torch` (`--seed 42` by default) and enforce deterministic cuDNN execution:

```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

---

## Compression Method Overview

* **Weights (`QuantConv2d`, `QuantLinear`):** Symmetric per-channel (or per-tensor) $N$-bit uniform quantization. `BatchNorm2d` parameters and layer biases remain in FP32.
* **Activations (`ActFakeQuant`):** Unsigned $N$-bit quantization after `ReLU`/`ReLU6` layers and signed $N$-bit quantization after `InvertedResidual` blocks, calibrated using the 99.99% percentile (or min-max) on 32 batches of CIFAR-10 training data.
* **In-Memory Accounting:**
  * **Weights & Overall Model:** Bit-packed weight storage `((n * bits + 7) // 8)` + 4 bytes/channel FP32 `w_scale` overhead + FP32 biases and BatchNorm parameters.
  * **Activations:** Measured via PyTorch forward hooks on all `ActFakeQuant` modules for a single `(1, 3, 32, 32)` input, including 8 bytes/layer (`scale` + `zero_point`) metadata overhead.

---

## Exact Commands to Reproduce Results

### 1. Train FP32 Baseline
```bash
python train.py --epochs 200 --batch_size 128 --lr 0.1 --weight_decay 5e-4 --seed 42
```

### 2. Evaluate FP32 Baseline (No Compression)
```bash
python test.py --checkpoint checkpoints/mobilenetv2_cifar10.pth --weight_quant_bits 32 --activation_quant_bits 32 --seed 42
```

### 3. Evaluate Quantized Models (PTQ)

* **W8A8 (8-bit weights, 8-bit activations, per-channel, 99.99% percentile):**
```bash
python test.py --checkpoint checkpoints/mobilenetv2_cifar10.pth --weight_quant_bits 8 --activation_quant_bits 8 --seed 42
```

* **W4A8 (4-bit weights, 8-bit activations, per-channel, 99.99% percentile):**
```bash
python test.py --checkpoint checkpoints/mobilenetv2_cifar10.pth --weight_quant_bits 4 --activation_quant_bits 8 --seed 42
```

* **W4A6 (4-bit weights, 6-bit activations, per-channel, 99.99% percentile):**
```bash
python test.py --checkpoint checkpoints/mobilenetv2_cifar10.pth --weight_quant_bits 4 --activation_quant_bits 6 --seed 42
```

* **Per-Tensor Ablation (W4A8 per-tensor):**
```bash
python test.py --checkpoint checkpoints/mobilenetv2_cifar10.pth --weight_quant_bits 4 --activation_quant_bits 8 --per_tensor --seed 42
```

### 4. Run W&B Quantization Sweep (10 Configurations)
```bash
wandb login
python sweep_wandb.py --checkpoint checkpoints/mobilenetv2_cifar10.pth --project mobilenetv2-cifar10-ptq --seed 42
```

---

## Key Results Summary

| Config | Top-1 Acc (%) | Model Size (MB) | Overall Ratio | Weights-Only Ratio | Activations Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Baseline)** | 93.34% | 8.53 | 1.00x | 1.00x | 1.00x |
| **W8A8 (per-channel, p=99.99)** | 93.30% | 2.30 | 3.72x | 3.90x | 4.00x |
| **W4A8 (per-channel, p=99.99)** | 92.37% | 1.25 | 6.85x | 7.53x | 4.00x |