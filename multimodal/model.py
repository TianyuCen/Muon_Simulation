"""ViT visual prefix and a causal GPT-2 decoder for chest X-ray reports."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, GPT2LMHeadModel, GPT2TokenizerFast, ViTModel


class ReportModel(nn.Module):
    def __init__(self, vision: ViTModel, decoder: GPT2LMHeadModel):
        super().__init__()
        self.vision = vision
        self.projector = nn.Linear(vision.config.hidden_size, decoder.config.hidden_size)
        self.decoder = decoder

    def forward(self, pixel_values, input_ids, attention_mask):
        """Return summed report NLL and the number of targets, including EOS.

        Text rows are [BOS, ...report..., EOS, PAD, ...]. They can have different
        lengths, so gradient accumulation and validation use the token count.
        """
        if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape or input_ids.size(1) < 2:
            raise ValueError("Expected matching [batch, length] IDs and masks with BOS and EOS.")

        # Check the fixed ViT grid plus CLS before allocating the encoder activations.
        prefix_len = self.vision.embeddings.patch_embeddings.num_patches + 1
        context = self.decoder.config.max_position_embeddings
        if prefix_len + input_ids.size(1) > context:
            lengths = attention_mask.sum(dim=1)
            row = lengths.argmax().item()
            raise ValueError(
                f"GPT-2 context exceeded at batch row {row}: {prefix_len} visual + "
                f"{lengths[row].item()} text tokens (padded to {input_ids.size(1)}), "
                f"limit {context}. No second truncation was applied."
            )

        # GPT-2 adds position embeddings once for the combined sequence.
        features = self.vision(pixel_values=pixel_values, return_dict=True).last_hidden_state
        prefix = self.projector(features)
        batch = prefix.size(0)
        text = self.decoder.get_input_embeddings()(input_ids)
        full_mask = torch.cat((attention_mask.new_ones((batch, prefix_len)), attention_mask), dim=1)
        hidden = self.decoder.transformer(
            inputs_embeds=torch.cat((prefix, text), dim=1),
            attention_mask=full_mask,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state

        # BOS predicts the first report token. Avoid vocabulary logits for visual positions.
        logits = self.decoder.lm_head(hidden[:, prefix_len:-1])
        valid = attention_mask[:, 1:].bool()
        targets = input_ids[:, 1:].masked_fill(~valid, -100)
        loss_sum = F.cross_entropy(
            logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum"
        )
        return loss_sum, valid.sum()


def _check_architecture(vision_config, decoder_config):
    expected = {
        "model_type": "vit", "image_size": 224, "patch_size": 16, "num_channels": 3,
        "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
        "intermediate_size": 3072, "qkv_bias": True,
    }
    if any(getattr(vision_config, k, None) != v for k, v in expected.items()):
        raise ValueError("Expected a ViT-Base/16 checkpoint for 224x224 RGB images.")
    expected = {
        "model_type": "gpt2", "vocab_size": 50257, "n_embd": 768, "n_layer": 12,
        "n_head": 12, "n_positions": 1024, "tie_word_embeddings": True,
        "add_cross_attention": False,
    }
    if (any(getattr(decoder_config, k, None) != v for k, v in expected.items())
            or decoder_config.n_inner not in (None, 3072)):
        raise ValueError("Expected a pretrained GPT-2 Small decoder with a tied output head.")


def _check_tokenizer(tokenizer, gpt2_path, config):
    if tokenizer.vocab_size != config.vocab_size or tokenizer.eos_token_id != config.eos_token_id:
        raise ValueError("Tokenizer base vocabulary or EOS does not match GPT-2.")
    specials = (tokenizer.bos_token_id, tokenizer.pad_token_id)
    if len(set(specials)) != 2 or any(i is None or i < config.vocab_size for i in specials):
        raise ValueError("Add distinct [BOS] and [PAD] tokens to the GPT-2 tokenizer.")
    # The tokenizer may live in distilgpt2. Verify exact ID alignment if the
    # decoder directory also contains the original tokenizer files.
    directory = Path(gpt2_path)
    if (directory / "tokenizer.json").is_file() or (directory / "vocab.json").is_file():
        original = GPT2TokenizerFast.from_pretrained(directory, local_files_only=True)
        vocab = tokenizer.get_vocab()
        if any(vocab.get(word) != idx for word, idx in original.get_vocab().items()
               if idx < config.vocab_size):
            raise ValueError("Tokenizer and GPT-2 checkpoint assign different IDs to base tokens.")


def load_model(vit_path, gpt2_path, tokenizer):
    """Load local pretrained weights, leaving only the projector and new token rows fresh."""
    vision_config = AutoConfig.from_pretrained(vit_path, local_files_only=True)
    decoder_config = AutoConfig.from_pretrained(gpt2_path, local_files_only=True)
    _check_architecture(vision_config, decoder_config)
    _check_tokenizer(tokenizer, gpt2_path, decoder_config)

    vision, vision_info = ViTModel.from_pretrained(
        vit_path, config=vision_config, add_pooling_layer=False,
        local_files_only=True, output_loading_info=True,
    )
    decoder, decoder_info = GPT2LMHeadModel.from_pretrained(
        gpt2_path, config=decoder_config, local_files_only=True, output_loading_info=True,
    )
    for name, info in (("ViT", vision_info), ("GPT-2", decoder_info)):
        if info["missing_keys"]:
            raise ValueError(f"{name} checkpoint is missing parameters: {info['missing_keys']}")

    decoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    decoder.tie_weights()
    for config in (decoder.config, decoder.generation_config):
        config.bos_token_id = tokenizer.bos_token_id
        config.pad_token_id = tokenizer.pad_token_id
        config.eos_token_id = tokenizer.eos_token_id
    if decoder.lm_head.weight is not decoder.transformer.wte.weight:
        raise RuntimeError("GPT-2 output and input embeddings must share one parameter.")
    return ReportModel(vision, decoder)
