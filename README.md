# PlantVillage Compression Experiments

This workspace contains PlantVillage training, deep compression, and channel pruning experiments. The notebooks are organized so each cell can be run independently in order.
Source of the dataset:[PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)

## Setup

- Python 3.9+ is recommended.
- Install dependencies:

```
pip install -r requirements.txt
```

## Common Outputs

- Weights: saved in the workspace root as `best_model_*.pth` or `*_model_*.pth`.
- CSV and figures: saved in `artifacts/`.

## Notebook: project.ipynb (Baseline + Deep Compression)

Run cells in order. All optional pipelines are controlled by `RUN_*` flags.

1. **Cell 1 - Baseline pipeline**
	- Builds datasets/loaders, previews an augmented batch, trains a baseline model, evaluates on the test set, and saves baseline CSVs.
	- Prerequisites: dataset path in `cfg.data_path` must exist; no other cells are required first.
	- Outputs:
	  - `artifacts/baseline_training_curves.csv`
	  - `artifacts/baseline_summary.csv`
	  - `best_model_resnet50.pth` (or the model set by `selected_model`)

2. **Cell 2 - Optional retrain (InceptionResNetV2 + MobileNet)**
	- Set `RUN_RETRAIN_INCEPTION_MOBILENET=True` to train additional models used by multi-model compression.
	- Prerequisites: Cell 1 must run first so `cfg`, `classes`, `device`, `train_loader`, and `val_loader` exist.
	- Outputs:
	  - `best_model_inception_resnet_v2.pth`
	  - `best_model_mobilenet.pth`

3. **Cell 3 - Helper imports**
	- Loads plotting/report helpers used later.
	- No runtime state is required, but later report cells depend on it.

4. **Cell 4 - Macro compression sweep (Deep Compression)**
	- Set `RUN_DEEP_COMPRESSION_MACRO_SWEEP=True` to run a sweep across prune ratios and export a deployability tradeoff curve.
	- Prerequisites: Cell 1, Cell 2 if you want all three models, and the later compression helpers from Cell 3.
	- Requires baseline weights for each model in `COMPRESSION_MODELS`.
	- Outputs:
	  - `artifacts/deep_compression_macro_sweep.csv`
	  - `artifacts/deep_compression_macro_compression_summary.csv`
	  - `artifacts/deep_compression_macro_compression_tradeoff.png`

5. **Cell 5 - Plot macro sweep only**
	- Reads the sweep CSV and plots it without retraining.

6. **Cell 6 - Multi-model deep compression (fair control)**
	- Set `RUN_MULTI_COMPRESSION=True` to run full deep compression for multiple models.
	- Prerequisites: Cells 1-3, and ideally Cell 2 so all baseline weights are available.
	- Uses deterministic loaders and produces multi-model summary artifacts.
	- Outputs include:
	  - `artifacts/compression_multi_summary.csv`
	  - `artifacts/fair_compare_summary_multi_models.csv`
	  - `artifacts/compression_weight_index_trend_multi_models.png`

7. **Cell 7 - Parameter snapshot**
	- Writes a reproducible snapshot of deep compression hyperparameters.
	- Output: `artifacts/deep_compression_param_snapshot.csv`

8. **Cell 8 - Fair comparison summary plot**
	- Plots accuracy/loss comparisons across models from `artifacts/fair_compare_summary_multi_models.csv`.
	- Prerequisite: Cell 6 must have produced the fair comparison CSV.

9. **Cell 9 - Fair comparison delta plot**
	- Plots delta improvements from the same fair comparison CSV.
	- Prerequisite: Cell 6 must have produced the fair comparison CSV.

10. **Cell 10 - Three-model comparison**
	 - Set `RUN_THREE_MODEL_COMPARISON=True` to generate side-by-side comparison outputs.
	- Prerequisite: Cell 6 must have produced `artifacts/compression_multi_summary.csv`.
	 - Outputs:
		- `artifacts/compression_three_models_compare.csv`
		- `artifacts/compression_three_models_compare.png`

11. **Cell 11 - Table-4 style formatter**
	 - Aggregates layer-level compression stats into a report-friendly table.

## Notebook: project2.ipynb (Channel Pruning)

Run cells in order. All optional pipelines are controlled by `RUN_*` flags.

1. **Cell 1 - Data prep + deterministic eval loaders**
	- Builds datasets/loaders and deterministic evaluation loaders.
	- Prepares calibration batches for pruning.
	- Prerequisites: dataset path must exist; the pruning package import should succeed.

2. **Cell 2 - Channel pruning utilities**
	- Imports the pruning helpers.
	- This cell is required before any pruning pipeline cells.

3. **Cell 3 - Safe pruning note**
	- Informational cell; no action required.

4. **Cell 4 - Runtime device check**
	- Normalizes the runtime device for later pruning operations.
	- Run this after Cell 1 if you want device logging to reflect the current environment.

5. **Cell 5 - Plot macro compression tradeoff**
	- Reads an existing macro sweep CSV and plots it (no retrain).
	- Prerequisite: an existing `artifacts/channel_prune_macro_sweep.csv` from Cell 7.

6. **Cell 6 - Multi-model channel pruning pipeline**
	- Set `RUN_CHANNEL_PRUNING_MULTI=True` to run channel pruning across models.
	- Prerequisites: Cells 1-2, and baseline weights for each model in `CHANNEL_MODELS`.
	- Outputs:
	  - `artifacts/channel_prune_multi_summary.csv`
	  - `artifacts/channel_prune_weight_index_trend_multi_models.png`

7. **Cell 7 - Macro sweep (channel pruning)**
	- Set `RUN_CHANNEL_PRUNING_MACRO_SWEEP=True` to sweep prune ratios and build deployability curves.
	- Prerequisites: Cells 1-2 and baseline weights for each model.
	- Outputs:
	  - `artifacts/channel_prune_macro_sweep.csv`
	  - `artifacts/channel_prune_macro_compression_tradeoff.png`

8. **Cell 8 - Fair control (baseline vs continue-only vs channel-pruned)**
	- Set `RUN_CHANNEL_PRUNING_FAIR_CONTROL=True` to compute fair comparison tables and plots.
	- Prerequisites: Cells 1-2 and baseline weights for each model.
	- Outputs:
	  - `artifacts/channel_prune_fair_summary_multi_models.csv`
	  - `artifacts/channel_prune_fair_delta_multi_models.csv`
	  - `artifacts/channel_prune_fair_summary_multi_models.png`
	  - `artifacts/channel_prune_fair_delta_multi_models.png`

## Suggested Run Order

1. Run Cell 1 in project.ipynb.
2. Optionally run Cell 2 in project.ipynb if you want multi-model compression.
3. Run Cell 1 in project2.ipynb.
4. Run Cell 2 in project2.ipynb.
5. Enable only the pipeline cells you need by setting the matching `RUN_*` flag to `True`.

## Troubleshooting

- If a notebook cell cannot find a saved weight file, run the relevant training/retrain cell first.
- If `torch-pruning` is missing, install dependencies with `pip install -r requirements.txt`.
- If a plot cell says the CSV is missing, rerun the sweep or summary cell that generates that CSV.

## Notes

- The augmentation pipeline uses OpenCV for several transforms; ensure `opencv-python` is installed.
- `torch-pruning` is required for channel pruning in project2.ipynb.
