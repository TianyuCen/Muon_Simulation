"""Configuration, reproducibility and output files shared by both experiments."""

import logging
import math
from pathlib import Path
import random

import numpy as np
import torch
import yaml


def read_config(filename, optimizer=None):
    path = Path(filename).expanduser().resolve()
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if optimizer is not None:
        cfg["optimizer"]["name"] = optimizer
    if cfg["optimizer"]["name"] not in {"adamw", "hybrid_muon"}:
        raise ValueError("optimizer.name must be adamw or hybrid_muon")

    # Paths are relative to the source YAML, independent of the working directory.
    paths = cfg["paths"]
    missing = [k for k in ("annotation", "image_root", "vit", "gpt2", "tokenizer", "output_dir")
               if not paths.get(k)]
    if missing:
        raise ValueError(f"请在本地配置的 paths 下填写 {', '.join(missing)}")
    for key, value in paths.items():
        resolved = (path.parent / Path(value).expanduser()).resolve()
        if key == "annotation" and not resolved.is_file():
            raise FileNotFoundError("paths.annotation 指向的文件不存在")
        if key not in ("annotation", "output_dir") and not resolved.is_dir():
            raise FileNotFoundError(f"paths.{key} 指向的目录不存在")
        paths[key] = str(resolved)

    train = cfg["training"]
    for key in ("epochs", "batch_size", "val_batch_size", "accumulation_steps"):
        if type(train[key]) is not int or train[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    if train["precision"] not in ("fp32", "bf16") or train["device"] not in ("cuda", "cpu"):
        raise ValueError("Use precision fp32 or bf16 and device cuda or cpu")
    if not 0 <= train["warmup_ratio"] < 1 or not train["max_grad_norm"] > 0:
        raise ValueError("Expected 0 <= warmup_ratio < 1 and max_grad_norm > 0")
    if cfg["data"]["num_workers"] < 0 or train["log_every"] < 0:
        raise ValueError("num_workers and log_every must be non-negative")
    return cfg


def save_config_snapshot(cfg, destination):
    """Record experiment settings without writing local paths or changing cfg."""
    snapshot = dict(cfg, paths=dict.fromkeys(cfg["paths"]))
    if "coco_dir" in cfg.get("evaluation", {}):
        snapshot["evaluation"] = dict(cfg["evaluation"], coco_dir=None)
    with destination.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(snapshot, stream, sort_keys=False, allow_unicode=True)


def setup_device(cfg):
    train = cfg["training"]
    device = torch.device(train["device"])
    if cfg["optimizer"]["name"] == "hybrid_muon" and not hasattr(torch.optim, "Muon"):
        raise RuntimeError("当前环境缺少 torch.optim.Muon，请安装 PyTorch 2.9.1。")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("未检测到可用的 CUDA，请检查驱动与 PyTorch 安装版本。")
        if train["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("当前 CUDA 设备不支持 BF16，请将 training.precision 设为 fp32。")
    seed = train["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return device


def build_schedulers(optimizers, total_steps, warmup_ratio):
    """Schedule by optimizer update, including the last partial accumulation window."""
    warmup = math.ceil(total_steps * warmup_ratio)

    def scale(step):
        # LambdaLR passes zero before the first optimizer update.
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return {name: torch.optim.lr_scheduler.LambdaLR(opt, scale)
            for name, opt in optimizers.items()}


def save_best(model, directory, epoch, val_loss):
    """Replace the previous best only after torch.save finishes successfully."""
    temporary = directory / "best.pt.tmp"
    torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss}, temporary)
    temporary.replace(directory / "best.pt")
    logging.info("Saved best.pt (epoch %d, val_loss %.6f)", epoch, val_loss)
