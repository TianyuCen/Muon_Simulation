# Report generation outputs

[`train_report.py`](train_report.py) writes a separate directory for each run under `<output_dir>/<optimizer>/<timestamp>/`. Start with `summary.json` for the final test scores, then use `metrics.csv` to trace checkpoint selection.

[Training guide](README.md) · [Reference settings](HYBRID_RUN.md) · [Paired analysis](analysis/README.md)

## Files

| File | Contents |
| --- | --- |
| `config.yaml` | Training, optimizer, and evaluation settings with local paths cleared |
| `train.log` | Progress, losses, timing, and checkpoint events |
| `steps.csv` | One row per optimizer update, including image and target-token counts, loss, learning rates, timing, and memory |
| `metrics.csv` | One row per epoch, including validation scores and the best checkpoint so far |
| `best-epoch-*.pt` | Weights, epoch, validation loss, and validation BLEU-4 at each strict improvement |
| `*-metrics.json` | Aggregate metrics for one split and epoch |
| `summary.json` | Selected epoch and checkpoint, final test metrics, update count, and elapsed times |
| `*-epoch-*.jsonl` | Optional per-image IDs, references, and predictions. Written only with `evaluation.save_predictions: true`. |

Keep run directories private. The model checkpoints omit optimizer state, and the saved YAML omits the paths needed to reconstruct a local environment.

## Read the scores

Use `summary.json` → `best_epoch` to find the selected row in `metrics.csv`. Read validation perplexity from `val_ppl` in that row. The epoch with the lowest validation loss may differ from the one with the highest BLEU-4.

For final scores, read `summary.json` → `test`. The default protocol reports `loss`, `ppl`, `bleu_1` through `bleu_4`, `meteor`, and `rouge_l`. The [evaluation protocol](report_config.yaml) disables CIDEr by default.

## Compare runs

| Quantity | Calculation |
| --- | --- |
| Training loss over a window | Sum `train_loss × tokens` over the selected updates and divide by the sum of `tokens`. |
| Validation loss over time | Plot `val_loss` against `val_loss_wall_seconds / 3600`. The timestamp marks completion of the validation loss pass. |
| Mean training step time (ms) | Compute `1000 × total_train_seconds / total_updates` from `summary.json`. |
| Training throughput (images/s) | Sum `train_images` over epochs and divide by `total_train_seconds`. |
| Peak training memory (GB) | Take the maximum `peak_allocated_gb` across epochs. The code uses decimal GB. |
| Elapsed wall time | Use `total_wall_seconds` from the start of training through final test evaluation. |

For patient-level BLEU intervals and weight spectra, follow the [analysis guide](analysis/README.md).
