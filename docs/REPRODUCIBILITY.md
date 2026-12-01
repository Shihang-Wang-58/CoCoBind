# Reproducing CoCoBind

Run commands from the repository root. The repository provides the 20 original
Table 1 CoCoBind checkpoints, frozen benchmark features, and an
[Unseen Both example](../examples/unseen_both/README.md) with reference predictions.

## Resources

| Resource | Location |
|---|---|
| Benchmark CSV partitions | `data/unseen_*/{dti_data,bs_data}/` |
| Table 1 training configuration | `configs/paper_table1.yaml` |
| Binding-site training configuration | `configs/paper_sites.yaml` |
| Table 1 checkpoints, four splits × five folds | `checkpoints/paper_table1/` |
| Frozen features for 586 RNAs and 2,928 molecules | `resources/benchmark_features/` |
| Unseen Both example and reference predictions | `examples/unseen_both/` |
| Published Table 1 values | [table1_published.csv](table1_published.csv) |

Resource manifests provide SHA256 checksums for the checkpoints, feature archives,
and benchmark CSVs.

## Environment

Use Python 3.9 and PyTorch 2.2.1. For CPU evaluation:

```bash
conda create -n cocobind python=3.9 -y
conda activate cocobind
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-reproduce.txt
```

For CUDA 12.1, install PyTorch using
`--index-url https://download.pytorch.org/whl/cu121` and select `--device cuda:0`
in the commands below.

## Unseen Both example

```bash
python -m cocobind.reproduce --example unseen_both --device cpu
```

Expected results over five checkpoints, reported as mean ± sample SD:

| AUROC | AUPRC | BEDROC20 |
|---|---|---|
| 0.5940 ± 0.0350 | 0.5976 ± 0.0717 | 0.6442 ± 0.2114 |

The command verifies the bundled assets, runs inference, compares predictions with
the references, and saves results to `outputs/example_unseen_both/`.

## Evaluate the Table 1 checkpoints

```bash
python -m cocobind.prepare_features
python -m cocobind.reproduce --checkpoint_root checkpoints/paper_table1 \
    --config configs/paper_table1.yaml --device cpu --output_dir outputs/table1
```

Feature preparation verifies the archives and 88 CSV files, then creates
`cache/rna_embeddings/*.npy` and `cache/mol_features/ouroboros_features.pkl`.
Evaluation writes per-fold predictions, `fold_metrics.csv`, `summary.csv`, the
resolved configuration, and a `run.json` recording the evaluation settings.

Select a split and fold with `--splits unseen_both --folds 0`.
Each split has a fixed test CSV shared by all five checkpoints; fold numbers
identify the training and validation partitions.

## Train with the paper configuration

```bash
python -m cocobind.prepare_features
python -m cocobind.train --config configs/paper_table1.yaml \
    --split unseen_both --fold 0 --device cuda:0

# Train all four splits and five folds.
CONFIG=configs/paper_table1.yaml GPU=0 bash scripts/train.sh

# Evaluate the trained checkpoints.
python -m cocobind.reproduce --checkpoint_root outputs/base \
    --config configs/paper_table1.yaml --device cuda:0
```

The model uses frozen RNA-FM features (640 dimensions), Ouroboros M1c features
(2,048 dimensions), hidden dimension 128, seven molecular tokens, eight attention
heads, and dropout 0.05. Training uses AdamW, batch size 16, learning rate 0.0007,
weight decay 0.000015, 20 warmup epochs, up to 300 epochs, and patience 50.
Loss weights are 0.85 for sites, 0.10 for consistency, and 0.05 for contrastive
learning, with InfoNCE temperature 0.07. Checkpoints are selected by validation
AUROC.

## Binding-site evaluation

The paper's binding-site benchmark uses a separately trained variant with
consistency weight 0. Train and evaluate it with:

```bash
CONFIG=configs/paper_sites.yaml EXP_NAME=no_consistency GPU=0 bash scripts/train.sh
python -m cocobind.reproduce --task sites \
    --checkpoint_root outputs/no_consistency --config configs/paper_sites.yaml \
    --device cuda:0 --output_dir outputs/paper_sites
```

The evaluator uses the complete binding-site test tables: 36, 35, 35, and 22
samples for Unseen Pair, RNA, Compound, and Both, respectively.

For an individual checkpoint:

```bash
python -m cocobind.eval --task sites \
    --checkpoint outputs/no_consistency/unseen_both/fold0/best.pt \
    --config configs/paper_sites.yaml --split unseen_both --fold 0 \
    --device cuda:0 --save_site_preds
```

## Generate features for additional inputs

Install the encoder dependencies:

```bash
python -m pip install -r requirements-encoders.txt
```

### Ouroboros M1c

Download the [official Ouroboros weights](https://github.com/Wang-Lin-boop/Ouroboros)
and generate molecular features:

```bash
python scripts/download_ouroboros.py
python -m cocobind.precompute_mol_features --model ouroboros \
    --model_path ./Ouroboros/models/Ouroboros_M1c --data_root ./data \
    --output ./cache/mol_features/ouroboros_features.pkl \
    --batch_size 256 --device cuda
```

The download script verifies `MolEncoder.pt`, `Pooling.pt`, `encoder_config.json`,
and `pooling_config.json` against [ouroboros_m1c_sha256.json](ouroboros_m1c_sha256.json).
To use an existing archive, add `--archive ./Ouroboros_M1c.zip`.
Molecular feature keys use the exact SMILES strings in the input CSVs.

### RNA-FM

Generate RNA features with [RNA-FM](https://huggingface.co/multimolecule/rnafm):

```bash
python -m cocobind.precompute_rna_features --data_root ./data \
    --cache_dir ./cache/rna_features --model_name multimolecule/rnafm
```

`--model_name` also accepts a downloaded model directory. The command uppercases
RNA sequences, converts T to U, and truncates at 512 nucleotides. Each feature
array has shape `(sequence_length, 640)` and a filename equal to the MD5 of the
normalized sequence. Set `data.cache_dir` to the parent of `rna_embeddings/`
when using a generated RNA cache.

## Metric definitions

- **AUROC:** scikit-learn `roc_auc_score`.
- **AUPRC:** scikit-learn `average_precision_score`, stored as `int_aupr`.
- **BEDROC20:** RDKit `CalcBEDROC` with alpha 20, ranked by descending score;
  ties retain the original test CSV row order.
- **Site Top-k:** descending scores, with ties ordered by nucleotide position.
- **Across folds:** arithmetic mean and sample SD (`ddof=1`) over five checkpoints.
