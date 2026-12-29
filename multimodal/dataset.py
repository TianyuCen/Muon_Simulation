"""MIMIC-CXR image/report pairs and dynamic batching for GPT-2."""

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from tokenizer import TokenizerChen


class ReportDataset(Dataset):
    def __init__(self, records, image_root, image_processor, chen, chen_max_length):
        self.image_root = Path(image_root)
        self.image_processor = image_processor

        # DataLoader can share CPU tensor storage with spawned workers. Retaining
        # all the source dictionaries or token lists would duplicate them.
        data = bytearray()
        offsets = [0]
        for row in records:
            paths = row["image_path"]
            if not isinstance(paths, list) or not paths or not paths[0]:
                raise ValueError(f"Missing image_path[0] at record {len(offsets) - 1}")
            ids = chen(row["report"])[:chen_max_length]
            text = chen.decode(ids[1:])
            data.extend("\0".join((str(row["id"]), paths[0], text)).encode("utf-8"))
            offsets.append(len(data))
        self._data = (
            torch.frombuffer(data, dtype=torch.uint8)
            if data else torch.empty(0, dtype=torch.uint8)
        )
        self._offsets = torch.tensor(offsets, dtype=torch.long)

    def __len__(self):
        return len(self._offsets) - 1

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, stop = self._offsets[index:index + 2].tolist()
        record = self._data[start:stop].numpy().tobytes().decode("utf-8")
        sample_id, relative_path, text = record.split("\0", 2)
        with Image.open(self.image_root / relative_path) as image:
            inputs = self.image_processor(images=image.convert("RGB"), return_tensors="pt")
        return {"image": inputs["pixel_values"][0], "text_input": text, "id": sample_id}


def build_datasets(annotation_path, image_root, image_processor, threshold=10, chen_max_length=100):
    """Read the single annotation file and share one train-only Chen vocabulary."""
    if threshold < 1 or chen_max_length < 2:
        raise ValueError("threshold must be positive and chen_max_length must be at least 2")
    with Path(annotation_path).open(encoding="utf-8") as handle:
        splits = json.load(handle)
    chen = TokenizerChen(splits["train"], threshold=threshold)
    train = ReportDataset(splits.pop("train"), image_root, image_processor, chen, chen_max_length)
    val = ReportDataset(splits["val"], image_root, image_processor, chen, chen_max_length)
    return train, val


class ReportCollator:
    """Add GPT-2 boundaries, then right-pad only to the longest report in the batch."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, samples):
        tokenizer = self.tokenizer
        bodies = tokenizer(
            [sample["text_input"] for sample in samples],
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
        width = max(map(len, bodies)) + 2
        ids = torch.full((len(samples), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for index, body in enumerate(bodies):
            row = [tokenizer.bos_token_id, *body, tokenizer.eos_token_id]
            ids[index, :len(row)] = torch.tensor(row, dtype=torch.long)
            mask[index, :len(row)] = 1
        return {
            "pixel_values": torch.stack([sample["image"] for sample in samples]),
            "input_ids": ids,
            "attention_mask": mask,
        }
