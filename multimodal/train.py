"""Train and validate the MIMIC-CXR visual-prefix model on one device."""

import argparse
import csv
from datetime import datetime
import logging
import math
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import ViTImageProcessor
import yaml

from dataset import ReportCollator, build_datasets
from model import load_model
from optimizer import build_optimizers
from tokenizer import load_tokenizer
from utils import build_schedulers, read_config, save_best, save_config_snapshot, setup_device


def run_epoch(model, loader, device, *, bf16=False, optimizers=None, schedulers=None,
              accumulation_steps=1, max_grad_norm=1.0, log_every=0):
    """One pass. Use the same token-weighted loss definition for training and validation."""
    training = optimizers is not None
    model.train(training)
    if training:
        model.zero_grad(set_to_none=True)
    if len(loader) == 0:
        raise ValueError("The split has no batches.")

    total_loss, total_tokens = 0.0, 0
    window_tokens, updates = 0, 0
    for batch_no, batch in enumerate(loader, 1):
        inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss_sum, count = model(**inputs)
            value = loss_sum.detach().item()
            tokens = count.item()
            if not math.isfinite(value) or tokens <= 0:
                raise FloatingPointError(f"Invalid loss or empty target in batch {batch_no}")
            total_loss += value
            total_tokens += tokens
            if not training:
                continue
            loss_sum.backward()
            window_tokens += tokens

        if batch_no % accumulation_steps and batch_no < len(loader):
            continue

        # Divide ONCE by the actual number of targets across the whole window.
        # A mean of micro-batch means overweights the shorter reports.
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(window_tokens)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
        for opt in optimizers.values():
            opt.step()
        updates += 1
        if log_every and updates % log_every == 0:
            rates = " ".join(f"{key}_lr={opt.param_groups[0]['lr']:.3g}"
                             for key, opt in optimizers.items())
            logging.info("batch %d/%d update %d train_loss=%.6f %s",
                         batch_no, len(loader), updates, total_loss / total_tokens, rates)
        if schedulers:
            for schedule in schedulers.values():
                schedule.step()
        model.zero_grad(set_to_none=True)
        window_tokens = 0
    return total_loss / total_tokens


def make_loaders(cfg, tokenizer):
    paths, data, train = cfg["paths"], cfg["data"], cfg["training"]
    processor = ViTImageProcessor.from_pretrained(
        paths["vit"], local_files_only=True, do_resize=True, size={"height": 224, "width": 224}
    )
    logging.info("Building Chen vocabulary and preprocessing train/val reports ...")
    train_set, val_set = build_datasets(
        paths["annotation"], paths["image_root"], processor,
        data["threshold"], data["chen_max_length"],
    )
    logging.info("Samples train=%d val=%d", len(train_set), len(val_set))
    common = dict(collate_fn=ReportCollator(tokenizer), num_workers=data["num_workers"],
                  pin_memory=train["device"] == "cuda")
    train_loader = DataLoader(
        train_set, batch_size=train["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(train["seed"]),
        persistent_workers=data["num_workers"] > 0, **common,
    )
    val_loader = DataLoader(val_set, batch_size=train["val_batch_size"], shuffle=False, **common)
    return train_loader, val_loader


def fit(cfg):
    paths, train = cfg["paths"], cfg["training"]
    device = setup_device(cfg)
    name = cfg["optimizer"]["name"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = Path(paths["output_dir"]) / name / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "train.log", encoding="utf-8")],
        force=True,
    )
    logging.info("torch %s | %s | %s | %s", torch.__version__, device.type, train["precision"], name)
    save_config_snapshot(cfg, run_dir / "config.yaml")

    tokenizer = load_tokenizer(paths["tokenizer"])
    model = load_model(paths["vit"], paths["gpt2"], tokenizer).to(device)
    optimizers = build_optimizers(model, cfg["optimizer"])
    train_loader, val_loader = make_loaders(cfg, tokenizer)
    epochs = train["epochs"]
    steps = math.ceil(len(train_loader) / train["accumulation_steps"])
    schedules = build_schedulers(optimizers, steps * epochs, train["warmup_ratio"])
    bf16 = train["precision"] == "bf16"
    best = math.inf
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "update", "train_loss", "val_loss"])
        for epoch in range(1, epochs + 1):
            logging.info("Epoch %d/%d | updates=%d", epoch, epochs, steps)
            train_loss = run_epoch(
                model, train_loader, device, bf16=bf16, optimizers=optimizers,
                schedulers=schedules, accumulation_steps=train["accumulation_steps"],
                max_grad_norm=train["max_grad_norm"], log_every=train["log_every"],
            )
            val_loss = run_epoch(model, val_loader, device, bf16=bf16)
            logging.info("epoch=%d train_loss=%.6f val_loss=%.6f", epoch, train_loss, val_loss)
            writer.writerow([epoch, steps * epoch, train_loss, val_loss])
            stream.flush()
            if val_loss < best:
                save_best(model, run_dir, epoch, val_loss)
                best = val_loss
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--optimizer", choices=("adamw", "hybrid_muon"),
                        help="Override optimizer.name for this run only.")
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        cfg = read_config(args.config, args.optimizer)
    except (KeyError, ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    fit(cfg)


if __name__ == "__main__":
    main()
