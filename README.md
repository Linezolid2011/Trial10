# CrossPert Standalone (trial#10)

Self-contained version of CrossPert with true cross-attention. All STATE source
code is vendored locally — no external STATE dependency required.

## Directory layout

```
trial#10/
├── README.md
├── code/               # All source code
│   ├── model.py        # CrossPertModel (true cross-attention)
│   ├── train.py        # Lightning training script
│   ├── evaluate_tahoe.py
│   ├── callbacks.py    # LossPlotCallback
│   ├── plot_eval_results.py
│   ├── run_train.sh
│   ├── run_eval.sh
│   ├── run_all_eval.sh
│   └── state/          # Vendored STATE package (minimal)
├── configs/            # Dataset configs (TOML)
├── checkpoints/        # Training checkpoints (auto-created)
├── charts/             # Loss plots (auto-created)
└── results/            # Eval results (auto-created)
```

## Usage

```bash
# Train
./code/run_train.sh

# Evaluate a single checkpoint
./code/run_eval.sh [checkpoint_path] [output_dir]

# Evaluate all checkpoints + plot metric trends
./code/run_all_eval.sh
```

## What's vendored

Minimal subset of STATE copied into `code/state/`:
- `state/tx/models/base.py` — `PerturbationModel`, `LatentToGeneDecoder`
- `state/tx/models/utils.py` — `build_mlp`, `get_activation_class`, `get_transformer_backbone`, `GPT2BidirectionalModel`
- `state/tx/utils/__init__.py` — `get_loggers` (simplified, CSV only)

The `cell_load` package remains an installed pip dependency (it's in the venv).
