# Five-epoch AdamW and hybrid Muon comparison

The reference experiment fine-tuned the same ViT-Base/16 and DistilGPT2 checkpoints with two optimizer configurations. Both runs used [`train_report.py`](train_report.py), the same seed, and the same sample order. The only change to the training configuration was `--optimizer adamw` or `--optimizer hybrid_muon`.

[Training commands](README.md#generate-and-score-reports) · [Reported results](../README.md#reference-results) · [Metric definitions](REPORT_RUN.md)

## Data and training budget

The split contained 270,790 training images, 2,130 validation images, and 3,858 test images. Each epoch took 4,232 optimizer updates, with six images in the last batch. Five epochs produced 21,160 updates.

The public template uses smaller batches with gradient accumulation. To match the reference runs, edit these existing keys in `config.local.yaml`.

| Key | Template | Reference runs |
| --- | ---: | ---: |
| `training.batch_size` | 8 | 64 |
| `training.accumulation_steps` | 8 | 1 |
| `training.val_batch_size` | 8 | 64 |
| `data.num_workers` | 4 | 8 |

Both configurations process 64 images per full optimizer update. Their memory use and timing can differ.

## Shared settings

| Setting | Value |
| --- | --- |
| Architecture | 12-layer ViT-Base/16, linear projection, 6-layer DistilGPT2 |
| Hardware | One NVIDIA A40 per run |
| Precision | BF16 mixed precision with FP32 parameters |
| Random seed | 42 |
| Peak learning rate | `1e-4` for AdamW and Muon |
| Schedule | 1,058 warmup updates, then cosine decay |
| Weight decay | 0.01, excluding biases and normalization parameters |
| Global gradient norm limit | 1.0 |
| Muon | Momentum 0.95, Nesterov enabled, 5 Newton–Schulz iterations, `match_rms_adamw` scaling |

## Parameter allocation

The model has 168,303,360 trainable parameters. Hybrid Muon assigns 97 matrices to Muon and uses AdamW for the remaining parameters.

| Optimizer | Parameters updated by Muon | Parameters updated by AdamW | FP32 moment elements |
| --- | ---: | ---: | ---: |
| AdamW | 0 | 168,303,360 | 336,606,720 |
| Hybrid Muon | 127,991,808 | 40,311,552 | 208,614,912 |

The moment counts cover optimizer buffers only. For actual peak GPU allocation during training, read `peak_allocated_gb` from `metrics.csv`.

## Decoding and selection

Each epoch ends with validation loss computation and report generation. Decoding uses deterministic three-beam search with 5 to 128 new tokens. The visual prefix and BOS are outside this limit.

A checkpoint is saved only when validation BLEU-4 strictly improves. Ties retain the earlier epoch. Both reference runs selected epoch 4. Each run then reloaded that checkpoint for a single test evaluation.

## Interpreting the timings

The two runs used separate GPUs of the same model. The hybrid run had a lower mean step time and a higher median step time. Training times include data loading, so these measurements cannot isolate the cost of the optimizer update. Compare total elapsed time with the distribution of step times.
