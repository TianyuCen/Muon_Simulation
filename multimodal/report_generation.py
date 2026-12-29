"""Ordered validation and test generation for the visual-prefix model."""

from contextlib import nullcontext
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader, SequentialSampler
from transformers import ViTImageProcessor

from dataset import ReportCollator, ReportDataset
from tokenizer import TokenizerChen


def make_loaders(cfg, tokenizer):
    """Fit Chen on training records and preserve validation and test order."""
    paths, data, train = cfg["paths"], cfg["data"], cfg["training"]
    limit = data["chen_max_length"]
    if data["threshold"] < 1 or limit < 2:
        raise ValueError("threshold must be positive and chen_max_length must be at least 2")
    processor = ViTImageProcessor.from_pretrained(
        paths["vit"], local_files_only=True, do_resize=True, size={"height": 224, "width": 224}
    )
    logging.info("Building Chen vocabulary and preprocessing train/val/test reports ...")
    with Path(paths["annotation"]).open(encoding="utf-8") as stream:
        splits = json.load(stream)
    chen = TokenizerChen(splits["train"], threshold=data["threshold"])
    logging.info("Samples train=%d val=%d test=%d",
                 len(splits["train"]), len(splits["val"]), len(splits["test"]))
    common = dict(collate_fn=ReportCollator(tokenizer), num_workers=data["num_workers"],
                  pin_memory=train["device"] == "cuda")

    def dataset(rows):
        return ReportDataset(rows, paths["image_root"], processor, chen, limit)

    train_loader = DataLoader(
        dataset(splits.pop("train")), batch_size=train["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(train["seed"]),
        persistent_workers=data["num_workers"] > 0, **common,
    )

    def ordered_loader(rows):
        loader = DataLoader(dataset(rows), batch_size=train["val_batch_size"],
                            shuffle=False, **common)
        # Keep metadata outside the tensor-only batches accepted by run_epoch.
        loader.references = [
            {"id": str(row["id"]), "reference": chen.decode(chen(row["report"])[1:limit])}
            for row in rows
        ]
        return loader

    return train_loader, ordered_loader(splits["val"]), ordered_loader(splits["test"])


def _generate_batch(model, images, tokenizer, generation):
    # Teacher-forced text and its mask must never enter the generation prompt.
    features = model.vision(pixel_values=images, return_dict=True).last_hidden_state
    prefix = model.projector(features)
    bos = torch.full((len(images), 1), tokenizer.bos_token_id, dtype=torch.long, device=images.device)
    prompt = torch.cat((prefix, model.decoder.get_input_embeddings()(bos)), dim=1)
    if prompt.size(1) + generation["max_new_tokens"] > model.decoder.config.max_position_embeddings:
        raise ValueError("Visual prefix, BOS and requested generation exceed GPT-2 context")
    mask = torch.ones(prompt.shape[:2], dtype=torch.long, device=images.device)
    # Decoder-only generate with inputs_embeds and no input_ids returns only new IDs.
    ids = model.decoder.generate(
        inputs_embeds=prompt, attention_mask=mask, use_cache=True,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id, **generation,
    )
    if ids.size(0) != len(images) or ids.size(1) > generation["max_new_tokens"]:
        raise RuntimeError(f"Unexpected generated token array shape {tuple(ids.shape)}")
    return tokenizer.batch_decode(ids.cpu().tolist(), skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)


@torch.inference_mode()
def generate_reports(model, loader, tokenizer, device, cfg, output_path=None):
    """Return reports in annotation order. Only persist rows for an explicit path."""
    if not isinstance(loader.sampler, SequentialSampler) or loader.drop_last:
        raise ValueError("Report generation needs a complete, sequential loader")
    if not loader.references or len(loader.references) != len(loader.dataset):
        raise ValueError("Missing references or incorrect reference count")
    device = torch.device(device)
    bf16 = cfg["training"]["precision"] == "bf16"
    path = Path(output_path) if output_path is not None else None
    results = []
    was_training = model.training
    model.eval()
    try:
        # DataLoader iterator creation consumes a seed. Preserve future training dropout.
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), (
            path.open("x", encoding="utf-8") if path is not None else nullcontext()
        ) as stream:
            for batch_no, batch in enumerate(loader, 1):
                images = batch["pixel_values"].to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    texts = _generate_batch(model, images, tokenizer, cfg["generation"])
                refs = loader.references[len(results):len(results) + len(images)]
                for ref, text in zip(refs, texts, strict=True):
                    row = {**ref, "prediction": text.strip()}
                    if stream is not None:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    results.append(row)
                if stream is not None:
                    stream.flush()
                if batch_no % 50 == 0 or batch_no == len(loader):
                    logging.info("Generation %s batch %d/%d (%d images)",
                                 path.name if path is not None else "in-memory",
                                 batch_no, len(loader), len(results))
    finally:
        model.train(was_training)
    if len(results) != len(loader.references):
        raise RuntimeError("Incomplete report generation")
    return results
