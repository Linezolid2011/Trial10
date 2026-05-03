# CrossPert v5 — True Cross-Attention (Standalone)

Self-contained version of trial#7 with all STATE source code vendored locally — no external STATE dependency required.

| Trial | Class | Attention Type | Mechanism |
|-------|-------|---------------|-----------|
| STATE (original) | — | GPT2 self-attention only | No cross-attention mechanism |
| #6 | `CrossAttentionRefinement` | Joint self-attention | `attn([x; ctrl], [x; ctrl], [x; ctrl])` |
| #7 / **#10** | `CrossAttention` | True cross-attention | `attn(x, ctrl, ctrl)` — queries from perturbed, keys/values from control |

### What v4 (trial#6) did

Concatenated perturbed and control representations along the sequence dimension, then ran self-attention on the combined sequence. Only the perturbed portion of the output was used, but every token still attended to every other token in both sequences. The `CrossPert` name implied cross-attention but the implementation was joint self-attention.

### What v5 (trial#7 / #10) does

Perturbed tokens query the control representation directly: `MultiheadAttention(Q=x_perturbed, K=control, V=control)`. Each perturbed token can selectively pull information from control tokens, while control tokens remain independent of the perturbed stream.

### Additional modifications to STATE

- **MSE auxiliary loss** (weight=0.1) — added on top of STATE's Sinkhorn (energy) loss to stabilize per-cell accuracy
- **Xavier initialization** — applied to all linear layers in the cross-attention module for better gradient flow at training start

### Files

- `code/model.py` — `CrossPertModel` with `CrossAttention` module
- `code/train.py` — Lightning training script
- `code/evaluate_tahoe.py` — Tahoe evaluation script
- `code/callbacks.py` — LossPlotCallback
- `code/plot_eval_results.py` — Metric trend charts across checkpoints
- `code/state/` — Vendored STATE package (minimal: PerturbationModel, GPT2BidirectionalModel, build_mlp)
- `configs/tahoe_ver2.toml` — Dataset config
- `code/run_train.sh` / `code/run_eval.sh` / `code/run_all_eval.sh` — Convenience scripts
