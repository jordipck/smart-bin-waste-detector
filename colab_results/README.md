# Colab progress results (validation set only)

Outputs from `notebooks/progress_runs.ipynb` run on Google Colab (Tesla T4), 14–15 Nov 2026.
The executed notebook is `notebooks/progress_runs_executed_colab.ipynb`.

- `results/progress_report.md`, `progress_table.md/.csv`: summary tables (val, 227 images)
- `results/benchmark.csv`, `benchmark_detail.json`, `operating_point.json`
- `results/chart_*.png`, `results/curves/`: charts and training curves for all 8 runs
- `results/runs/`: per-run val predictions
- `configs/`, `splits/`: the exact config and grouped split used

The TACO test set has not been read yet. Hailo-8L INT8 and Raspberry Pi 5 results are pending.
