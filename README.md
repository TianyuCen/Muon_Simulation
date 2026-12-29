# Muon Optimization Experiments

This repository studies Muon at two scales. A small matrix problem shows how five Newton–Schulz iterations approximate the exact polar factor. A chest X-ray report generation experiment compares AdamW with a hybrid optimizer that applies Muon to selected weight matrices and AdamW to the remaining parameters.

[Run the simulation](#quick-start) · [Train a model](multimodal/README.md) · [Get the data](#data-access) · [Analyze runs](multimodal/analysis/README.md)

## Quick start

Run the matrix experiment from the repository root. It needs only Python and NumPy and runs on a CPU.

```bash
python -m pip install numpy
python simulation/simulate_quadratic.py --output-dir simulation/output
```

The script prints a comparison for nine step budgets and writes two files to `simulation/output/`. Open `quadratic_trace.dat` to follow the first 64 updates or `quadratic_rates.dat` to compare convergence across budgets. The [simulation guide](simulation/README.md) explains the objective and columns.

## Multimodal experiments

Both training scripts pair a ViT-Base/16 image encoder with a GPT-2 decoder. Choose the entry point that matches your checkpoint and evaluation goal.

| Entry point | Decoder | Checkpoint selection |
| --- | --- | --- |
| [`train_report.py`](multimodal/train_report.py) | DistilGPT2, 6 layers | Highest validation BLEU-4, followed by one test evaluation |
| [`train.py`](multimodal/train.py) | GPT-2 Small, 12 layers | Lowest validation cross-entropy |

Follow the [training guide](multimodal/README.md) to install dependencies, configure local checkpoints, and run both optimizers.

## Data access

| Resource | Where to get it | Configuration key |
| --- | --- | --- |
| Report annotations (`annotation.json`) | With PhysioNet authorization, follow the MIMIC-CXR instructions in [Chen et al.'s R2Gen repository](https://github.com/zhjohnchan/R2Gen#datasets). | `paths.annotation` |
| Chest X-rays (JPG) | Download the `files/` tree from [MIMIC-CXR-JPG v2.1.0 on PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.1.0/). | `paths.image_root` |

R2Gen is one source of compatible annotations. Check the [record format and split sizes](multimodal/README.md#data-access) before comparing results across releases.

> [!IMPORTANT]
> The repository excludes datasets, model weights, and private run artifacts. Keep local paths in `*.local.yaml` files. Do not commit images, clinical text, predictions, or checkpoints.

## Reference results

Both five-epoch DistilGPT2 runs selected epoch 4 by validation BLEU-4. The table shows test scores, peak GPU memory allocated during training, and elapsed time through the final evaluation.

| Optimizer | BLEU-4 | METEOR | ROUGE-L | Peak GPU allocation (GB) | Wall time (h) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AdamW | 0.11359 | 0.14334 | 0.28393 | 22.41 | 27.65 |
| Hybrid Muon | 0.11130 | 0.14348 | 0.28132 | 21.88 | 23.02 |

The hybrid run took 4.63 fewer hours than the AdamW run. The two runs used separate A40 GPUs, and the timings include data loading. 

See the [experiment settings](multimodal/HYBRID_RUN.md), [metric definitions](multimodal/REPORT_RUN.md), and [analysis guide](multimodal/analysis/README.md) for the comparison protocol and its limitations.
