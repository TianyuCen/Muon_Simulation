# Chest X-ray report generation

Train a visual-prefix language model on MIMIC-CXR and compare AdamW with hybrid Muon. A ViT-Base/16 encoder produces 197 visual tokens per image. A linear projection maps them into the decoder's embedding space.

[Project overview](../README.md) · [Data access](#data-access) · [Configuration](#configuration) · [Training](#training) · [Outputs](#outputs)

Run all commands on this page from `multimodal/`. The examples use Bash.

## Choose an entry point

| | Report generation | Loss-based training |
| --- | --- | --- |
| Script | [`train_report.py`](train_report.py) | [`train.py`](train.py) |
| Decoder | DistilGPT2, 6 layers | GPT-2 Small, 12 layers |
| Data splits | `train`, `val`, `test` | `train`, `val` |
| Selection metric | Highest validation BLEU-4 | Lowest validation cross-entropy |
| Extra dependencies | Java and `pycocoevalcap` | None |

Use the report generation entry point for the [five-epoch comparison](HYBRID_RUN.md). Each script checks the decoder architecture before training.

## Installation

The reference runs used one NVIDIA A40 with 48 GB of memory per run. The example below installs the CUDA 12.6 build. Check the [PyTorch 2.9.1 installation options](https://pytorch.org/get-started/previous-versions/#v291) for a build compatible with your driver.

```bash
conda create -n mimic-muon python=3.11 -y
conda activate mimic-muon
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Hybrid training uses [`torch.optim.Muon`](https://docs.pytorch.org/docs/2.9/generated/torch.optim.Muon.html). The default configuration uses CUDA and BF16. For CPU execution, set `training.device` to `cpu` and `training.precision` to `fp32`.

## Data access

1. **Request access.** Follow the Files section of [MIMIC-CXR-JPG v2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) to complete PhysioNet credentialing, the required CITI training, and the data use agreement.
2. **Obtain the annotations.** With authorization, follow the MIMIC-CXR instructions in [Zhihong Chen et al.'s R2Gen repository](https://github.com/zhjohnchan/R2Gen#datasets) to request the preprocessed dataset. Its [training script](https://github.com/zhjohnchan/R2Gen/blob/main/train_mimic_cxr.sh) uses `annotation.json`. If you prepare your own annotations, the [MIMIC-CXR database](https://physionet.org/content/mimic-cxr/2.1.0/) provides the original reports under controlled access.
3. **Download the images.** Get the JPG files from [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) and preserve the directory tree under `files/`. The structured label CSVs do not supply the report text needed for training.

### Annotation format

Each split is a JSON array of records. The loader reads the same core fields as the [R2Gen dataset loader](https://github.com/zhjohnchan/R2Gen/blob/main/modules/datasets.py).

| Field | Expected value |
| --- | --- |
| `id` | Sample identifier |
| `report` | Reference report text |
| `image_path` | Nonempty list of relative image paths. The loader uses the first image. |

The loader opens `paths.image_root / image_path[0]`. If the path starts with `p10/` or another patient directory prefix, set `paths.image_root` to the downloaded `files/` directory. If it starts with `files/`, select the parent of that directory.

Preprocessing and split sizes can vary between annotation releases. Check your counts against the [reference splits](HYBRID_RUN.md#data-and-training-budget). The optional [patient-level analysis](analysis/README.md) also requires `subject_id` for validation and test records and `study_id` for test records.

## Configuration

Create a private copy of the [training template](config.yaml).

```bash
cp config.yaml config.local.yaml
```

Fill in the `null` values under `paths`. Relative paths resolve from the directory containing the corresponding YAML file. The scripts load Hugging Face checkpoints and tokenizer files locally.

| Key | What to supply |
| --- | --- |
| `paths.annotation` | Path to the authorized `annotation.json` file |
| `paths.image_root` | Image directory matching the relative paths in the annotations |
| `paths.vit` | ViT-Base/16 checkpoint for 224 × 224 RGB images, including `preprocessor_config.json` |
| `paths.gpt2` | DistilGPT2 for `train_report.py` or GPT-2 Small for `train.py` |
| `paths.tokenizer` | GPT-2 tokenizer matching the decoder. This can be the decoder directory if it contains the matching vocabulary and merges. |
| `paths.output_dir` | Private output directory. Defaults to `runs/` beside the training YAML. |

### Report scoring

For `train_report.py`, also create a local copy of the [evaluation protocol](report_config.yaml).

```bash
cp report_config.yaml report_config.local.yaml
java -version
```

Set `evaluation.coco_dir` to the directory named `pycocoevalcap` that contains the BLEU and ROUGE modules and `meteor/meteor-1.5.jar`. Make sure `java` is on your `PATH`. The protocol selects by `val_bleu_4` and uses `chen` references.

> [!IMPORTANT]
> By default, the scorer keeps individual reports in memory. The optional paired analysis requires `evaluation.save_predictions: true` **before both runs**. This writes sample IDs, references, and predictions to JSONL files. Keep these files, the dataset, local configurations, and checkpoints private.

## Training

The `--optimizer` flag overrides `optimizer.name` for one run. Use the same initialization, seed, and data split when comparing optimizers.

### Generate and score reports

Point `paths.gpt2` at **DistilGPT2**. To match the original experiment, apply the [reference batch settings](HYBRID_RUN.md#data-and-training-budget) to `config.local.yaml` first.

```bash
python train_report.py --config config.local.yaml --protocol report_config.local.yaml --optimizer adamw
python train_report.py --config config.local.yaml --protocol report_config.local.yaml --optimizer hybrid_muon
```

The script generates reports on the validation set after every epoch. It reloads the best checkpoint and evaluates the test set once. The default metrics are BLEU-1 through BLEU-4, METEOR, and ROUGE-L.

### Train using validation loss

Set `paths.gpt2` to the **GPT-2 Small** checkpoint directory and verify that `paths.tokenizer` matches it.

```bash
python train.py --config config.local.yaml --optimizer adamw
python train.py --config config.local.yaml --optimizer hybrid_muon
```

The template uses 8 images per batch and 8 accumulation steps, for an effective batch size of 64. If memory is limited, try 4 images and 16 accumulation steps. Adjust `training.val_batch_size` separately. Set `data.num_workers` to `0` to load data in the main process.

## Model and optimization

- **Image prefix.** The encoder retains the CLS token and 196 patch tokens. A `Linear(768, 768)` layer projects all 197 tokens into the decoder.
- **Text.** The Chen vocabulary uses only training reports. Words appearing fewer than 10 times map to `<unk>`. The default 100-token limit includes the initial marker, leaving at most 99 Chen tokens before GPT-2 tokenization. The 1,024-position context allows 825 body tokens after accounting for the prefix, BOS, and EOS.
- **Loss.** The decoder predicts the report and EOS. Training excludes the visual prefix, BOS, and padding from the loss. Each accumulation window uses its actual target-token count, including a partial final window.
- **Optimizer groups.** AdamW updates every parameter in the baseline. Hybrid Muon updates attention and MLP weight matrices and the visual projection with Muon. AdamW handles embeddings, tied output weights, patch convolution, normalization, biases, and the CLS token.
- **Schedule.** Both learning rates rise linearly to `1e-4` over the first 5% of updates and then follow a cosine decay schedule. When tuning both, update `optimizer.lr` and `optimizer.muon.lr`. Weight decay is `0.01` for eligible parameters. The global gradient norm limit is `1.0`.

## Outputs

Each run writes to `<output_dir>/<optimizer>/<timestamp>/`. The saved configuration clears local paths, so retain your private YAML files.

- `train_report.py` writes per-step and per-epoch metrics, versioned checkpoints, and `summary.json`. See the [output reference](REPORT_RUN.md).
- `train.py` writes `train.log`, `metrics.csv`, and `best.pt`. The checkpoint contains the model, epoch, and validation loss.

To restore a checkpoint, initialize the same model and tokenizer, then load the saved weights. Optimizer state is omitted.

```python
import torch

checkpoint = torch.load(path, map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model"])
```
