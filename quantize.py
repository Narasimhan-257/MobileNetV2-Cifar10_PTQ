from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mobilenetv2 import InvertedResidual

FP32_BITS = 32


# ---------- Core Uniform Quantization Helpers ----------

def qparams_from_minmax(xmin, xmax, n_bits=8, unsigned=False, eps=1e-12):
    """
    Compute (scale, zero_point, qmin, qmax) for uniform quantization.
    - unsigned=True  -> [0, 2^b - 1] (used after ReLU/ReLU6)
    - unsigned=False -> symmetric [-2^(b-1) + 1, 2^(b-1) - 1]
    """
    if unsigned:
        qmin, qmax = 0, (1 << n_bits) - 1
        xmin = torch.zeros_like(xmin)
        scale = (xmax - xmin).clamp_min(eps) / float(qmax - qmin)
        zp = torch.round(-xmin / scale).clamp(qmin, qmax)
    else:
        qmax = (1 << (n_bits - 1)) - 1
        qmin = -qmax
        max_abs = torch.max(xmin.abs(), xmax.abs()).clamp_min(eps)
        scale = max_abs / float(qmax)
        zp = torch.zeros_like(scale)
    return scale, zp, int(qmin), int(qmax)


def quantize(x, scale, zp, qmin, qmax):
    q = torch.round(x / scale + zp)
    return q.clamp(qmin, qmax)


def dequantize(q, scale, zp):
    return (q - zp) * scale


# ---------- Activation Fake-Quantization Module ----------

class ActFakeQuant(nn.Module):
    """
    Per-tensor activation fake-quantization with min-max or percentile calibration.
    """
    def __init__(self, n_bits=8, unsigned=True, percentile=100.0):
        super().__init__()
        self.n_bits = n_bits
        self.unsigned = unsigned
        self.percentile = percentile
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
        self.register_buffer("n_obs", torch.tensor(0, dtype=torch.long))
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("zp", torch.tensor(0.0))
        self.frozen = False
        self.qmin, self.qmax = None, None

    @torch.no_grad()
    def observe(self, x):
        if self.percentile < 100.0:
            v = x.detach().reshape(-1)
            if not self.unsigned:
                v = v.abs()
            if v.numel() > 200_000:
                idx = torch.randint(0, v.numel(), (200_000,), device=v.device)
                v = v[idx]
            hi = torch.quantile(v, self.percentile / 100.0)
            lo = torch.zeros_like(hi) if self.unsigned else -hi

            n = self.n_obs.item()
            if n == 0:
                self.min_val = lo
                self.max_val = hi
            else:
                self.min_val = (self.min_val * n + lo) / (n + 1)
                self.max_val = (self.max_val * n + hi) / (n + 1)
            self.n_obs += 1
        else:
            self.min_val = torch.minimum(self.min_val, x.min())
            self.max_val = torch.maximum(self.max_val, x.max())

    @torch.no_grad()
    def freeze(self):
        if self.n_bits >= FP32_BITS:
            self.frozen = True
            return
        scale, zp, qmin, qmax = qparams_from_minmax(
            self.min_val, self.max_val, n_bits=self.n_bits, unsigned=self.unsigned
        )
        self.scale.copy_(scale)
        self.zp.copy_(zp)
        self.qmin, self.qmax = qmin, qmax
        self.frozen = True

    def forward(self, x):
        if self.n_bits >= FP32_BITS:
            return x
        if not self.frozen:
            self.observe(x)
            return x
        q = quantize(x, self.scale, self.zp, self.qmin, self.qmax)
        return dequantize(q, self.scale, self.zp)


# ---------- Weight Fake-Quantization Wrappers ----------

class QuantConv2d(nn.Conv2d):
    def __init__(self, *args, weight_bits=8, per_channel=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_bits = weight_bits
        self.per_channel = per_channel
        self.register_buffer("w_scale", torch.tensor(1.0))
        self.register_buffer("w_zp", torch.tensor(0.0))
        self.frozen = False
        self.qmin = None
        self.qmax = None

    @torch.no_grad()
    def freeze(self):
        if self.weight_bits >= FP32_BITS:
            self.w_int = None
            self.w_dq = self.weight.detach()
            self.frozen = True
            return

        w = self.weight.detach()
        if self.per_channel:
            w_flat = w.reshape(w.shape[0], -1)
            w_min = w_flat.min(dim=1).values
            w_max = w_flat.max(dim=1).values
            scale, zp, qmin, qmax = qparams_from_minmax(
                w_min, w_max, n_bits=self.weight_bits, unsigned=False
            )
            scale = scale.reshape(-1, 1, 1, 1)
            zp = zp.reshape(-1, 1, 1, 1)
        else:
            w_min, w_max = w.min(), w.max()
            scale, zp, qmin, qmax = qparams_from_minmax(
                w_min, w_max, n_bits=self.weight_bits, unsigned=False
            )

        self.w_scale = scale.to(self.weight.device)
        self.w_zp = zp.to(self.weight.device)
        self.qmin, self.qmax = qmin, qmax

        self.w_int = quantize(w, self.w_scale, self.w_zp, self.qmin, self.qmax).to(torch.int8)
        self.w_dq = dequantize(self.w_int.float(), self.w_scale, self.w_zp)
        self.frozen = True

    def forward(self, x):
        w = self.w_dq if self.frozen else self.weight
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


class QuantLinear(nn.Linear):
    def __init__(self, *args, weight_bits=8, per_channel=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_bits = weight_bits
        self.per_channel = per_channel
        self.register_buffer("w_scale", torch.tensor(1.0))
        self.register_buffer("w_zp", torch.tensor(0.0))
        self.frozen = False
        self.qmin = None
        self.qmax = None

    @torch.no_grad()
    def freeze(self):
        if self.weight_bits >= FP32_BITS:
            self.w_int = None
            self.w_dq = self.weight.detach()
            self.frozen = True
            return

        w = self.weight.detach()
        if self.per_channel:
            w_min = w.min(dim=1).values
            w_max = w.max(dim=1).values
            scale, zp, qmin, qmax = qparams_from_minmax(
                w_min, w_max, n_bits=self.weight_bits, unsigned=False
            )
            scale = scale.reshape(-1, 1)
            zp = zp.reshape(-1, 1)
        else:
            w_min, w_max = w.min(), w.max()
            scale, zp, qmin, qmax = qparams_from_minmax(
                w_min, w_max, n_bits=self.weight_bits, unsigned=False
            )

        self.w_scale = scale.to(self.weight.device)
        self.w_zp = zp.to(self.weight.device)
        self.qmin, self.qmax = qmin, qmax

        self.w_int = quantize(w, self.w_scale, self.w_zp, self.qmin, self.qmax).to(torch.int8)
        self.w_dq = dequantize(self.w_int.float(), self.w_scale, self.w_zp)
        self.frozen = True

    def forward(self, x):
        w = self.w_dq if self.frozen else self.weight
        return F.linear(x, w, self.bias)


# ---------- Model Surgery & Calibration ----------

def swap_to_quant_modules(
    model, weight_bits=8, act_bits=8, activations_unsigned=True,
    per_channel=True, act_percentile=100.0
):
    """
    Replace Conv2d/Linear with Quant* modules, insert unsigned ActFakeQuant
    after ReLU/ReLU6, and insert signed ActFakeQuant after InvertedResidual blocks.
    """
    for name, m in list(model.named_children()):
        swap_to_quant_modules(
            m, weight_bits, act_bits, activations_unsigned,
            per_channel, act_percentile
        )

        if isinstance(m, nn.Conv2d):
            q = QuantConv2d(
                m.in_channels, m.out_channels, m.kernel_size,
                stride=m.stride, padding=m.padding, dilation=m.dilation,
                groups=m.groups, bias=(m.bias is not None),
                weight_bits=weight_bits, per_channel=per_channel
            )
            q.weight.data.copy_(m.weight.data)
            if m.bias is not None:
                q.bias.data.copy_(m.bias.data)
            setattr(model, name, q)

        elif isinstance(m, nn.Linear):
            q = QuantLinear(
                m.in_features, m.out_features, bias=(m.bias is not None),
                weight_bits=weight_bits, per_channel=per_channel
            )
            q.weight.data.copy_(m.weight.data)
            if m.bias is not None:
                q.bias.data.copy_(m.bias.data)
            setattr(model, name, q)

        elif isinstance(m, (nn.ReLU, nn.ReLU6)):
            seq = nn.Sequential(OrderedDict([
                ("act", m),
                ("aq", ActFakeQuant(n_bits=act_bits, unsigned=activations_unsigned, percentile=act_percentile)),
            ]))
            setattr(model, name, seq)

        elif isinstance(m, InvertedResidual):
            seq = nn.Sequential(OrderedDict([
                ("block", m),
                ("aq", ActFakeQuant(n_bits=act_bits, unsigned=False, percentile=act_percentile)),
            ]))
            setattr(model, name, seq)


@torch.no_grad()
def calibrate(model, data_loader, device, num_batches=32):
    """Run unlabeled batches through the model to calibrate activation ranges."""
    model.eval()
    model.to(device)
    for i, batch in enumerate(data_loader):
        if i >= num_batches:
            break
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        model(x.to(device))


def freeze_all_quant(model):
    """Finalize quantization scales and zero-points across all quantized modules."""
    for mod in model.modules():
        if isinstance(mod, (QuantConv2d, QuantLinear, ActFakeQuant)):
            mod.freeze()


# ---------- In-Memory Compression Statistics ----------

def model_size_bytes_fp32(model):
    """Total in-memory size of all model parameters in FP32 (4 bytes each)."""
    return sum(p.numel() * 4 for p in model.parameters())


def model_size_bytes_quant(model, weight_bits=8):
    """
    Total in-memory quantized model size in bytes:
    - QuantConv2d / QuantLinear weights -> bit-packed weight_bits + FP32 scale overhead
    - Biases and BatchNorm parameters   -> FP32 (4 bytes each)
    """
    total = 0
    for mod in model.modules():
        if isinstance(mod, (QuantConv2d, QuantLinear)):
            bits = mod.weight_bits if mod.weight_bits < FP32_BITS else 32
            total += (mod.weight.numel() * bits + 7) // 8
            if bits < 32:
                total += mod.w_scale.numel() * 4
            if mod.bias is not None:
                total += mod.bias.numel() * 4
        elif isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
            if mod.weight is not None:
                total += mod.weight.numel() * 4
            if mod.bias is not None:
                total += mod.bias.numel() * 4
    return total


def print_compression(model, weight_bits=8):
    fp32_size = model_size_bytes_fp32(model)
    quant_size = model_size_bytes_quant(model, weight_bits)
    ratio = fp32_size / max(quant_size, 1)
    print("=== Compression Summary ===")
    print(f"FP32 model size:   {fp32_size / 1024 / 1024:.2f} MB")
    print(f"Quantized size:    {quant_size / 1024 / 1024:.2f} MB (weights={weight_bits}-bit)")
    print(f"Compression ratio: {ratio:.2f}x")
    print("===========================")


def weight_compression_stats(model):
    """Compute weights-only compression ratio including FP32 scale metadata overhead."""
    fp32_w = 0
    quant_w = 0
    scale_overhead = 0

    for mod in model.modules():
        if isinstance(mod, (QuantConv2d, QuantLinear)):
            n = mod.weight.numel()
            fp32_w += n * 4
            bits = mod.weight_bits if mod.weight_bits < FP32_BITS else 32
            quant_w += (n * bits + 7) // 8
            if bits < 32:
                scale_overhead += mod.w_scale.numel() * 4

    total_quant_w = quant_w + scale_overhead
    return {
        "fp32_weight_bytes": fp32_w,
        "quant_weight_bytes": quant_w,
        "weight_scale_overhead_bytes": scale_overhead,
        "total_quant_weight_bytes": total_quant_w,
        "weight_compression_ratio": fp32_w / max(total_quant_w, 1),
    }


@torch.no_grad()
def activation_compression_stats(model, device, input_shape=(1, 3, 32, 32)):
    """
    Measure in-memory activation size for a single input via forward hooks
    on all ActFakeQuant modules, including 8 bytes of scale/zp metadata per layer.
    """
    fp32_act = 0
    quant_act = 0
    meta_overhead = 0
    hooks = []

    def make_hook(mod):
        def hook_fn(module, inp, out):
            nonlocal fp32_act, quant_act, meta_overhead
            n = out.numel()
            fp32_act += n * 4
            bits = mod.n_bits if mod.n_bits < FP32_BITS else 32
            quant_act += (n * bits + 7) // 8
            if bits < 32:
                meta_overhead += 8  # 4 bytes FP32 scale + 4 bytes FP32 zero-point
        return hook_fn

    for mod in model.modules():
        if isinstance(mod, ActFakeQuant):
            hooks.append(mod.register_forward_hook(make_hook(mod)))

    model.eval().to(device)
    model(torch.randn(*input_shape, device=device))

    for h in hooks:
        h.remove()

    total_quant_act = quant_act + meta_overhead
    return {
        "fp32_act_bytes": fp32_act,
        "quant_act_bytes": quant_act,
        "act_meta_overhead_bytes": meta_overhead,
        "total_quant_act_bytes": total_quant_act,
        "act_compression_ratio": fp32_act / max(total_quant_act, 1),
    }