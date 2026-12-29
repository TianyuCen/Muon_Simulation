"""Full-data report run. Keep train.py's loss, optimizer and accumulation loop."""

import argparse
import csv
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import time

import torch
import transformers
from transformers import AutoConfig, GPT2LMHeadModel, ViTModel
import yaml

from model import ReportModel, _check_tokenizer
from optimizer import build_optimizers
from report_generation import generate_reports, make_loaders
from report_metrics import score_reports
from tokenizer import load_tokenizer
from train import run_epoch
from utils import build_schedulers, read_config, save_config_snapshot, setup_device


def read_protocol(filename):
    """Resolve the offline scorer before starting a training run."""
    path = Path(filename).expanduser().resolve()
    protocol = yaml.safe_load(path.read_text(encoding="utf-8"))
    evaluation = protocol.get("evaluation") if isinstance(protocol, dict) else None
    value = evaluation.get("coco_dir") if isinstance(evaluation, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Set evaluation.coco_dir in --protocol to the pycocoevalcap directory")
    root = (path.parent / Path(value).expanduser()).resolve()
    if root.name != "pycocoevalcap" or not root.is_dir():
        raise ValueError("evaluation.coco_dir must point to an existing pycocoevalcap directory")
    if not (root / "meteor" / "meteor-1.5.jar").is_file():
        raise ValueError("Missing meteor/meteor-1.5.jar under evaluation.coco_dir")
    if evaluation.get("selection") != "val_bleu_4" or evaluation.get("reference") != "chen":
        raise ValueError("This entry point requires validation BLEU-4 selection and Chen references")
    evaluation["coco_dir"] = str(root)
    return protocol


def load_model(vit, gpt2, tokenizer):
    """Use the local six-block DistilGPT2 checkpoint for this experiment."""
    vision_cfg = AutoConfig.from_pretrained(vit, local_files_only=True)
    text_cfg = AutoConfig.from_pretrained(gpt2, local_files_only=True)
    for config, expected in [
        (vision_cfg, dict(model_type="vit", image_size=224, patch_size=16, num_channels=3,
                          hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                          intermediate_size=3072, qkv_bias=True)),
        (text_cfg, dict(model_type="gpt2", vocab_size=50257, n_embd=768, n_layer=6,
                        n_head=12, n_positions=1024, tie_word_embeddings=True,
                        add_cross_attention=False)),
    ]:
        for key, value in expected.items():
            if getattr(config, key, None) != value:
                raise ValueError(f"Expected {key}={value} for the {expected['model_type']} checkpoint")
    if text_cfg.n_inner not in (None, 3072):
        raise ValueError("Expected DistilGPT2 with 3072 MLP units")
    _check_tokenizer(tokenizer, gpt2, text_cfg)
    vision, vi = ViTModel.from_pretrained(
        vit, config=vision_cfg, add_pooling_layer=False, local_files_only=True,
        output_loading_info=True,
    )
    decoder, di = GPT2LMHeadModel.from_pretrained(
        gpt2, config=text_cfg, local_files_only=True, output_loading_info=True,
    )
    for name, info in (("ViT", vi), ("DistilGPT2", di)):
        if info["missing_keys"]:
            raise ValueError(f"{name} missing parameters: {info['missing_keys']}")
    decoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    decoder.tie_weights()
    for config in (decoder.config, decoder.generation_config):
        config.bos_token_id = tokenizer.bos_token_id
        config.pad_token_id = tokenizer.pad_token_id
        config.eos_token_id = tokenizer.eos_token_id
    if decoder.lm_head.weight is not decoder.transformer.wte.weight:
        raise RuntimeError("Unshared DistilGPT2 input/output weights")
    logging.info("ViT layers=%d DistilGPT2 layers=%d vocabulary=%d",
                 vision_cfg.num_hidden_layers, text_cfg.n_layer, len(tokenizer))
    return ReportModel(vision, decoder)


def timestamp(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def peaks(device):
    if device.type == "cpu":
        return dict(peak_allocated_gb=0., peak_reserved_gb=0.)
    return dict(peak_allocated_gb=torch.cuda.max_memory_allocated(device) / 1e9,
                peak_reserved_gb=torch.cuda.max_memory_reserved(device) / 1e9)


def write_json(path, values):
    with path.open("x", encoding="utf-8") as f:
        json.dump(values, f, indent=2, ensure_ascii=False, allow_nan=False)


def record(stream, row):
    writer = csv.DictWriter(stream, fieldnames=list(row))
    if stream.tell() == 0:
        writer.writeheader()
    writer.writerow(row)
    stream.flush()


class UpdateLog:
    """Observe actual targets and updates, including the short last window."""

    def __init__(self, stream, device, optimizers, log_every, start):
        self.stream, self.device, self.optimizers = stream, device, optimizers
        self.log_every, self.start = log_every, start
        self.update = self.images = self.tokens = 0
        self.loss_sum = self.elapsed_train = 0.

    def begin(self, epoch):
        self.epoch, self.epoch_images = epoch, 0
        self.previous = self.epoch_start = timestamp(self.device)

    def forward(self, module, args, kwargs, outputs):
        loss, targets = outputs
        self.loss_sum += loss.detach().item()
        self.tokens += targets.item()
        self.images += kwargs["pixel_values"].shape[0]

    def step(self, optimizer, args, kwargs):
        now = timestamp(self.device)
        self.update += 1
        self.epoch_images += self.images
        loss = self.loss_sum / self.tokens
        seconds = now - self.previous
        row = dict(epoch=self.epoch, update=self.update, images=self.images, tokens=self.tokens,
                   train_loss=loss, step_ms=seconds * 1000, images_per_second=self.images / seconds,
                   wall_seconds=now - self.start,
                   cumulative_train_seconds=self.elapsed_train + (now - self.epoch_start),
                   **{f"{k}_lr": opt.param_groups[0]["lr"] for k, opt in self.optimizers.items()},
                   **peaks(self.device))
        record(self.stream, row)
        if self.update == 1 or (self.log_every and self.update % self.log_every == 0):
            logging.info("epoch=%d update=%d train_loss=%.6f adamw_lr=%.5g step_ms=%.1f "
                         "wall_s=%.1f peak_GB=%.3f", self.epoch, self.update, loss,
                         row["adamw_lr"], seconds * 1000, row["wall_seconds"],
                         row["peak_allocated_gb"])
        self.images = self.tokens = 0
        self.loss_sum = 0.
        self.previous = now


def evaluate(split, epoch, model, loader, tokenizer, device, cfg, run, start_wall):
    label = f"{split}-epoch-{epoch:03d}"
    start = timestamp(device)
    logging.info("%s scoring loss on %d images", label, len(loader.dataset))
    loss = run_epoch(model, loader, device, bf16=cfg["training"]["precision"] == "bf16")
    before_generation = timestamp(device)
    save_predictions = cfg["evaluation"].get("save_predictions") is True
    output_path = run / f"{label}.jsonl" if save_predictions else None
    rows = generate_reports(model, loader, tokenizer, device, cfg, output_path)
    before_metrics = timestamp(device)
    if len(rows) != len(loader.dataset):
        raise RuntimeError(f"{label}: generated {len(rows)} reports for {len(loader.dataset)} images")
    scores = score_reports(rows, cfg)
    if not all(math.isfinite(v) for v in scores.values()):
        raise FloatingPointError(f"Non-finite scores for {label}")
    end = timestamp(device)
    result = dict(loss=loss, ppl=math.exp(loss), **scores, images=len(rows),
                  loss_seconds=before_generation - start, loss_wall_seconds=before_generation - start_wall,
                  generation_seconds=before_metrics - before_generation,
                  scoring_seconds=end - before_metrics, seconds=end - start)
    logging.info("%s %s", label, result)
    write_json(run / f"{label}-metrics.json", result)
    return result


def fit(cfg):
    paths, train = cfg["paths"], cfg["training"]
    device = setup_device(cfg)
    name = cfg["optimizer"]["name"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = Path(paths["output_dir"]) / name / stamp
    run.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(run / "train.log", mode="x", encoding="utf-8")])
    logging.info("torch %s | transformers %s | %s | %s | %s", torch.__version__,
                 transformers.__version__, device.type, train["precision"], name)
    save_config_snapshot(cfg, run / "config.yaml")
    tokenizer = load_tokenizer(paths["tokenizer"])
    model = load_model(paths["vit"], paths["gpt2"], tokenizer).to(device)
    optimizers = build_optimizers(model, cfg["optimizer"])
    train_loader, val_loader, test_loader = make_loaders(cfg, tokenizer)
    epochs = train["epochs"]
    steps = math.ceil(len(train_loader) / train["accumulation_steps"])
    schedules = build_schedulers(optimizers, steps * epochs, train["warmup_ratio"])
    best_score, best_epoch, best_path = -math.inf, 0, None
    logging.info("epochs=%d steps_per_epoch=%d total_updates=%d generation=%s selection=val_bleu_4",
                 epochs, steps, steps * epochs, cfg["generation"])
    start = timestamp(device)
    with (run / "steps.csv").open("x", newline="", encoding="utf-8") as step_file, \
            (run / "metrics.csv").open("x", newline="", encoding="utf-8") as metrics:
        monitor = UpdateLog(step_file, device, optimizers, train["log_every"], start)
        for epoch in range(1, epochs + 1):
            logging.info("Epoch %d/%d", epoch, epochs)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            # The last optimizer steps once per whole accumulation window.
            last = list(optimizers.values())[-1]
            with model.register_forward_hook(monitor.forward, with_kwargs=True), \
                    last.register_step_post_hook(monitor.step):
                monitor.begin(epoch)
                train_loss = run_epoch(
                    model, train_loader, device, bf16=train["precision"] == "bf16",
                    optimizers=optimizers, schedulers=schedules,
                    accumulation_steps=train["accumulation_steps"],
                    max_grad_norm=train["max_grad_norm"],
                )
            train_seconds = timestamp(device) - monitor.epoch_start
            monitor.elapsed_train += train_seconds
            if monitor.update != steps * epoch or monitor.epoch_images != len(train_loader.dataset):
                raise RuntimeError("Update or image count does not match the training split")
            train_peaks = peaks(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            val = evaluate("val", epoch, model, val_loader, tokenizer, device, cfg, run, start)
            evaluated = timestamp(device)
            if val["bleu_4"] > best_score:
                best_score, best_epoch = val["bleu_4"], epoch
                best_path = run / f"best-epoch-{epoch:03d}.pt"
                with best_path.open("xb") as f:
                    torch.save(dict(model=model.state_dict(), epoch=epoch,
                                    val_loss=val["loss"], val_bleu_4=best_score), f)
                logging.info("Saved %s val_bleu_4=%.8f", best_path.name, best_score)
            now = timestamp(device)
            row = dict(epoch=epoch, update=monitor.update, train_loss=train_loss,
                       train_images=monitor.epoch_images, train_seconds=train_seconds,
                       cumulative_train_seconds=monitor.elapsed_train,
                       ms_per_step=1000 * train_seconds / steps,
                       images_per_second=monitor.epoch_images / train_seconds,
                       **train_peaks, **{f"val_{k}": v for k, v in val.items()},
                       val_peak_allocated_gb=peaks(device)["peak_allocated_gb"],
                       wall_seconds=now - start, checkpoint_seconds=now - evaluated,
                       best_epoch=best_epoch, best_val_bleu_4=best_score,
                       best_checkpoint=best_path.name)
            record(metrics, row)
            logging.info("epoch=%d update=%d train_loss=%.6f val_loss=%.6f val_bleu_4=%.8f "
                         "best_epoch=%d wall_seconds=%.2f", epoch, monitor.update, train_loss,
                         val["loss"], val["bleu_4"], best_epoch, row["wall_seconds"])

    logging.info("Reloading %s for test", best_path.name)
    saved = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"], strict=True)
    del saved
    test = evaluate("test", best_epoch, model, test_loader, tokenizer, device, cfg, run, start)
    summary = dict(best_epoch=best_epoch, best_val_bleu_4=best_score, best_checkpoint=best_path.name,
                   test=test, total_wall_seconds=timestamp(device) - start,
                   total_train_seconds=monitor.elapsed_train, total_updates=monitor.update)
    write_json(run / "summary.json", summary)
    logging.info("Completed %s", summary)
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("report_config.yaml"))
    parser.add_argument("--optimizer", choices=["adamw", "hybrid_muon"])
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        cfg = read_config(args.config, args.optimizer)
        protocol = read_protocol(args.protocol)
        cfg.update(generation=protocol["generation"], evaluation=protocol["evaluation"])
    except (KeyError, ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    fit(cfg)
