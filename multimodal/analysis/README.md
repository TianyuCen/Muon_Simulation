# Analyze the paired MIMIC-CXR runs

These scripts rebuild the tables and figures for the [five-epoch comparison](../HYBRID_RUN.md). They require private experiment artifacts. Run the commands below from `multimodal/` in Bash.

> [!NOTE]
> The scripts check assumptions specific to the reference runs, including 21,160 updates, 2,130 validation images, 3,858 test images from 289 patients, 97 Muon matrices, and epoch 4 as the best checkpoint. For a new experiment, start with its [run metrics](../REPORT_RUN.md) and review these assumptions before reusing the analysis.

## 1. Compute aggregate statistics

Skip this step if you already have the matching `aggregates.json`. Otherwise, use the training environment and prepare the following inputs.

- The same annotation file used for training, including `subject_id` for validation and test records and `study_id` for test records.
- Both complete run directories with the selected checkpoints, epoch metrics, and per-image JSONL files for every validation epoch and the selected test epoch. To produce those files, set `evaluation.save_predictions: true` in the private protocol before training both models.

Set `ANNOTATION` to the annotation file and `ADAMW_RUN` and `HYBRID_RUN` to the individual run directories. Export `MUON_ANALYSIS_DIR` as an environment variable pointing to a private directory outside the checkout. Use absolute paths. The output file must be new.

```bash
python server_stats.py \
  --annotation "$ANNOTATION" \
  --adamw "$ADAMW_RUN" \
  --hybrid-muon "$HYBRID_RUN" \
  --output "$MUON_ANALYSIS_DIR/aggregates.json"
```

[`server_stats.py`](../server_stats.py) checks sample order, matching references, and checkpoint selection. It computes weight spectra and draws 20,000 paired bootstrap samples at the patient level. Each draw uses the same patient multiplicities for both models. The 95% interval spans the 2.5th and 97.5th percentiles of the BLEU differences.

The interval captures uncertainty from sampling test patients. It does not estimate variability across training seeds.

## 2. Rebuild the tables

Copy `steps.csv`, `metrics.csv`, and `summary.json` from each run into the corresponding directory under `MUON_ANALYSIS_DIR`.

```text
$MUON_ANALYSIS_DIR/
├── aggregates.json
├── adamw/
│   ├── steps.csv
│   ├── metrics.csv
│   └── summary.json
└── hybrid_muon/
    ├── steps.csv
    ├── metrics.csv
    └── summary.json
```

If you skip step 1, export `MUON_ANALYSIS_DIR` to point to your prepared inputs. When the variable is unset, [`analysis.py`](analysis.py) reads `analysis/inputs/`. A legacy `logs.tar.gz` in the input directory takes precedence over the two folders. That archive must contain the original run layouts, configurations, and matching launch manifests.

The table step requires only NumPy.

```bash
python analysis/analysis.py
```

The script writes seven CSV files to `analysis/output/tables/`.

| Table | Contents |
| --- | --- |
| `epochs.csv` | Training and validation metrics for each epoch |
| `test_and_selected_validation.csv` | Selected validation metrics, test scores, and paired BLEU intervals |
| `efficiency.csv` | Timing, throughput, and memory |
| `loss_intervals.csv` | Token-weighted training losses over selected update ranges |
| `generation.csv` | Report length, repetition, and modified n-gram precision |
| `entropy_97.csv` | Normalized spectral entropy for each of the 97 matrices |
| `singular_values.csv` | Relative singular values for the visual projection and the final decoder attention output projection |

## 3. Render the reference report

[`report.py`](report.py) requires ReportLab and four font files, `msyh.ttc`, `msyhbd.ttc`, `arial.ttf`, and `arialbd.ttf`. Set `MUON_FONT_DIR` to their directory. On Windows the script defaults to the system Fonts folder.

```bash
python -m pip install reportlab
python analysis/report.py
```

The script writes a four-page PDF, two standalone figures, and `Muon_results.zip` under `analysis/output/`. The ZIP contains only the seven tables and two figures.

The PDF uses Chinese commentary and some fixed values from the original experiment. Review the text and numbers before using it with other runs. Inspect generated files before sharing them.
