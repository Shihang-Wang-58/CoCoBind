# Original Table 1 CoCoBind checkpoints

The 20 `best.pt` files are the original checkpoints for the four splits and five
training/validation folds used for Table 1. Each checkpoint was selected using
validation interaction AUROC; every model in a split is evaluated on the same
fixed test table. The architecture and effective settings are in
`configs/paper_table1.yaml`. File hashes and selected epochs are recorded in
`manifest.json`.

After installing the core dependencies, run from the repository root:

```bash
python -m cocobind.prepare_features
python -m cocobind.reproduce --checkpoint_root checkpoints/paper_table1 \
    --config configs/paper_table1.yaml --device cpu
```

For the Unseen Both example only:

```bash
python -m cocobind.reproduce --example unseen_both --device cpu
```

See the [reproduction guide](../../docs/REPRODUCIBILITY.md) for training,
binding-site evaluation, and metric definitions.
