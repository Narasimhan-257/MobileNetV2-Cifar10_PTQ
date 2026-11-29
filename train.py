"""
train.py - Train MobileNet-v2 (CIFAR variant) on CIFAR-10 from scratch.

Usage:
    python train.py --epochs 60                 # fresh run
    python train.py --epochs 60 --resume        # continue after a Colab disconnect
"""
import argparse, os, random, time
import numpy as np
import torch
import torch.nn as nn
import wandb

from models.mobilenetv2 import MobileNetV2
from dataloader import get_cifar10


# ----------------------------- args -----------------------------
def get_args():
    p = argparse.ArgumentParser(description="MobileNet-v2 CIFAR-10 baseline training")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.07)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--width_mult", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--wandb_project", default="cs6886-a2")
    return p.parse_args()


# ----------------------------- seed -----------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# ------------------------- evaluation ---------------------------
@torch.no_grad()
def evaluate_with_loss(model, loader, criterion, device):
    """Return (avg_loss, top1_acc%) on `loader`.
    utils.evaluate() only gives accuracy; Q1(c) also needs test loss curves."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
        
    return total_loss / total, 100.0 * correct / total


# ------------------------- one epoch ----------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp):
    """Return (avg_train_loss, train_acc%)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
        
    return total_loss / total, 100.0 * correct / total


# ---------------------------- main ------------------------------
def main():
    args = get_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    last_path = os.path.join(args.ckpt_dir, "mbv2_last.pth")   # full state, for resume
    best_path = os.path.join(args.ckpt_dir, "mbv2_best.pth")   # weights only, for compression

    train_loader, test_loader = get_cifar10(batchsize=args.bs)

    model = MobileNetV2(num_classes=10, width_mult=args.width_mult, dropout=args.dropout).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters())/1e6:.3f} M")
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                weight_decay=args.wd, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)


    start_epoch, best_acc = 0, 0.0
    run_id = None

    # ---- resume (survives Colab disconnects) ----
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_acc, run_id = ck["epoch"] + 1, ck["best_acc"], ck.get("wandb_id")
        print(f"Resumed from epoch {start_epoch}, best_acc={best_acc:.2f}")

    run = wandb.init(project=args.wandb_project, name="baseline_mbv2", job_type="train",
                     config=vars(args), id=run_id, resume="allow")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer,
                                          scaler, device, args.amp)
        te_loss, te_acc = evaluate_with_loss(model, test_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        wandb.log({"epoch": epoch + 1, "train/loss": tr_loss, "train/acc": tr_acc,
                   "test/loss": te_loss, "test/acc": te_acc, "lr": lr,
                   "epoch_time_s": time.time() - t0})
        print(f"Ep {epoch+1:3d}/{args.epochs} | lr {lr:.4f} | "
              f"train {tr_loss:.3f}/{tr_acc:.2f}% | test {te_loss:.3f}/{te_acc:.2f}% | "
              f"{time.time()-t0:.0f}s", flush=True)
        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(model.state_dict(), best_path)
        torch.save({
            "model": model.state_dict(),          # all weights + BN running mean/var
            "optimizer": optimizer.state_dict(),  # SGD momentum buffers + current lr
            "scheduler": scheduler.state_dict(),  # how many cosine steps done so far
            "scaler": scaler.state_dict(),        # AMP's current loss-scale factor
            "epoch": epoch,                       # epoch just FINISHED (resume starts at epoch+1)
            "best_acc": best_acc,                 # so 'best' isn't overwritten by a worse epoch after resume
            "wandb_id": run.id,                   # resume logging into the SAME wandb run/curves
        }, last_path)
    wandb.summary["best_test_acc"] = best_acc
    print(f"Best test top-1: {best_acc:.2f}%")
    run.finish()


if __name__ == "__main__":
    main()
