# Unseen Both: original Table 1 checkpoints

This example evaluates the **five original published CoCoBind checkpoints** on
the fixed Unseen Both interaction test set: 195 RNA–ligand pairs, 97 positive
and 98 negative. Fold 0–4 identify training/validation folds; all five models
are evaluated on the same held-out test CSV.

From the repository root, after the CPU installation in the main README:

```bash
python -m cocobind.reproduce --example unseen_both --device cpu
```

Expected metrics:

| Fold | AUROC | AUPRC | BEDROC20 |
|---|---:|---:|---:|
| 0 | 0.5484 | 0.5193 | 0.4118 |
| 1 | 0.6397 | 0.6923 | 0.9353 |
| 2 | 0.5975 | 0.6068 | 0.6432 |
| 3 | 0.5732 | 0.5346 | 0.4770 |
| 4 | 0.6111 | 0.6350 | 0.7536 |
| Mean ± sample SD | **0.5940 ± 0.0350** | **0.5976 ± 0.0717** | **0.6442 ± 0.2114** |

The runner verifies `manifest.json` and the shared benchmark feature manifest,
prepares the frozen features in the ignored `cache/` directory, runs model
inference, and checks sample IDs, labels, predicted probabilities and metrics
against `reference/`.
The five-fold summaries must match the paper to four decimals.
Outputs are saved under `outputs/example_unseen_both/`.

Use `--folds 0` for a single-model example or `--device cuda:0` for a GPU.
To use the standard evaluation CLI after preparing the cache:

```bash
python -m cocobind.reproduce --example unseen_both --prepare_only
python -m cocobind.eval --split unseen_both --fold 0 \
    --checkpoint checkpoints/paper_table1/unseen_both/fold0/best.pt \
    --config configs/paper_table1.yaml --device cpu \
    --output_dir outputs/example_single_eval --save_preds
```

The example shares `configs/paper_table1.yaml`, the frozen feature archives in
`resources/benchmark_features/`, and the five checkpoints in
`checkpoints/paper_table1/unseen_both/` with the complete Table 1 benchmark.
The DTI and native BS test inputs use 169 RNA and 66 molecular representations
from those archives. The bundled models use Table 1's consistency weight 0.10.
See the [reproduction guide](../../docs/REPRODUCIBILITY.md) for full training and
site evaluation.
