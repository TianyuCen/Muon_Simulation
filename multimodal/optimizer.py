"""Optimizer routing for the two experiments in section 5.2."""

import logging

import torch
from torch import nn
from transformers.pytorch_utils import Conv1D


def _hidden_weight_ids(model):
    # Scope by owning blocks and layer type. The tied LM head and embedding
    # tables are also matrices, but they are outside the Transformer blocks.
    blocks = (model.vision.encoder.layer, model.decoder.transformer.h)
    ids = {id(model.projector.weight)}
    for stack in blocks:
        for layer in stack.modules():
            if isinstance(layer, (nn.Linear, Conv1D)):
                ids.add(id(layer.weight))

    # ViT has Q, K, V, output and two MLP projections per block. GPT-2 uses
    # fused QKV, output and two MLP projections. Its Conv1D layout is [in, out].
    expected = 6 * len(blocks[0]) + 4 * len(blocks[1]) + 1
    if len(ids) != expected:
        raise RuntimeError(f"Expected {expected} hidden weight matrices, found {len(ids)}.")
    return ids


def _verify_groups(model, optimizers):
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    seen = set()
    counts = {}
    for name, optimizer in optimizers.items():
        counts[name] = 0
        for group in optimizer.param_groups:
            for p in group["params"]:
                if id(p) in seen:
                    raise RuntimeError(f"Parameter assigned twice while building {name}.")
                counts[name] += p.numel()
                seen.add(id(p))
    if seen != expected:
        raise RuntimeError("Optimizer groups do not cover exactly the trainable parameters.")
    breakdown = ", ".join(f"{name}={count:,}" for name, count in counts.items())
    logging.info("Trainable parameters: %s (%s)", f"{sum(counts.values()):,}", breakdown)


def build_optimizers(model, config):
    """Build AdamW or disjoint native Muon + AdamW optimizers from config['optimizer']."""
    name = config["name"]
    if name not in {"adamw", "hybrid_muon"}:
        raise ValueError("optimizer.name must be 'adamw' or 'hybrid_muon'.")
    hybrid = name == "hybrid_muon"
    if hybrid and not hasattr(torch.optim, "Muon"):
        raise RuntimeError("hybrid_muon requires native torch.optim.Muon. Install PyTorch 2.9.1.")

    muon_ids = _hidden_weight_ids(model) if hybrid else set()
    matrices, decay, no_decay = [], [], []
    # named_parameters removes aliases (in particular wte / lm_head) by identity.
    for key, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in muon_ids:
            matrices.append(p)
        elif p.ndim == 1 or key.endswith(".bias"):  # LayerNorm gains and all biases
            no_decay.append(p)
        else:
            decay.append(p)

    wd = float(config["weight_decay"])
    optimizers = {
        "adamw": torch.optim.AdamW(
            [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
            lr=float(config["lr"]), betas=tuple(map(float, config["betas"])), eps=float(config["eps"]),
        )
    }
    if hybrid:
        muon = config["muon"]
        optimizers["muon"] = torch.optim.Muon(
            matrices, lr=float(muon["lr"]), weight_decay=wd,
            momentum=float(muon["momentum"]), nesterov=muon["nesterov"],
            ns_steps=muon["ns_steps"], adjust_lr_fn=muon["adjust_lr_fn"],
        )
    _verify_groups(model, optimizers)
    return optimizers
