# CoCoBind: Consistency-Contrastive Multitask Learning for RNA-Ligand Interaction and Binding Site Prediction

<p align="center">
  <img src="assets/model_architecture.png" alt="CoCoBind Model Architecture" width="800"/>
</p>

CoCoBind is a deep learning framework for simultaneously predicting **RNA-small molecule interactions** and **binding sites** on RNA. The model leverages:

- **RNA-FM** and **Ouroboros** for RNA and molecular representations
- **Cross-attention mechanism** for fusing molecular and RNA features
- **Consistency constraint** linking interaction and site predictions
- **Contrastive learning** improving modeling preferences
- **Multi-task learning** for joint optimization

## 🚀 Reproduce the published Unseen Both result

The repository includes **all 20 original Table 1 CoCoBind checkpoints** and
the complete frozen benchmark features. The Unseen Both example shares these
features and five checkpoints, with sample-level reference predictions,
per-fold metrics, and SHA256 checksums
([example details](examples/unseen_both/README.md)).
Clone the repository, create the environment, and run the example:

```bash
git clone https://github.com/Shihang-Wang-58/CoCoBind.git
cd CoCoBind
conda create -n cocobind python=3.9 -y
conda activate cocobind

# CPU example; install a CUDA build instead if desired.
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-reproduce.txt
python -m cocobind.reproduce --example unseen_both --device cpu
```

Expected result on the fixed 195-sample interaction test set (5-fold mean ± sample SD):

| AUROC | AUPRC | BEDROC20 |
|---|---|---|
| 0.5940 ± 0.0350 | 0.5976 ± 0.0717 | 0.6442 ± 0.2114 |

The five models use different training/validation folds and share one fixed test set.
The command runs inference, checks predictions against the references, and writes
per-fold predictions, metrics, `summary.csv` and environment information to
`outputs/example_unseen_both/`. The example uses the original frozen representations,
so RNA-FM and Ouroboros do not need to be loaded for this evaluation.

For one fold, add `--folds 0`.

## Evaluate all Table 1 CoCoBind checkpoints

After the same core installation, run:

```bash
python -m cocobind.prepare_features
python -m cocobind.reproduce --checkpoint_root checkpoints/paper_table1 \
    --config configs/paper_table1.yaml --device cpu --output_dir outputs/table1
```

This uses the original features for all 586 benchmark RNAs and 2,928 molecules,
checks model/data/feature hashes, and evaluates all four splits and five folds.

Expected evaluation results (mean ± sample SD):

| Split | AUROC | AUPRC | BEDROC20 |
|---|---|---|---|
| Unseen Pair | 0.7292 ± 0.0099 | 0.7042 ± 0.0198 | 0.7779 ± 0.0474 |
| Unseen RNA | 0.5935 ± 0.0142 | 0.5993 ± 0.0128 | 0.7138 ± 0.0224 |
| Unseen Compound | 0.6069 ± 0.0214 | 0.5779 ± 0.0294 | 0.6456 ± 0.0648 |
| Unseen Both | 0.5940 ± 0.0350 | 0.5976 ± 0.0717 | 0.6442 ± 0.2114 |

AUPRC uses average precision. BEDROC20 uses alpha 20 and retains the input CSV
row order for tied scores. The standard deviation uses `ddof=1` across the five
checkpoints. The published values are in [Table 1](docs/table1_published.csv).

## Train with the paper settings

Use [`configs/paper_table1.yaml`](configs/paper_table1.yaml) and follow the
[reproduction guide](docs/REPRODUCIBILITY.md) for all four splits, complete
binding-site evaluation, and optional encoder installation for new inputs.
The general configuration `cocobind/config.yaml` uses ECFP4; paper models use Ouroboros M1c.

```bash
# After python -m cocobind.prepare_features:
python -m cocobind.train --config configs/paper_table1.yaml \
    --split unseen_both --fold 0 --device cuda:0

# All 4 splits x 5 folds, with validation AUROC for checkpoint selection:
CONFIG=configs/paper_table1.yaml GPU=0 bash scripts/train.sh

# Aggregate checkpoints from training:
python -m cocobind.reproduce --checkpoint_root outputs/base \
    --config configs/paper_table1.yaml --device cuda:0
```

Pretrained **Ouroboros M1c encoder weights** can be obtained with
`python scripts/download_ouroboros.py`. This downloads the
[official archive](https://aideepmed.com/Ouroboros/Ouroboros_M1c.zip) and verifies
the four required files against the paper encoder checksums.
The [reproduction guide](docs/REPRODUCIBILITY.md) describes feature extraction,
training, evaluation, and metric definitions.

## 📁 Project Structure

```
CoCoBind/
├── checkpoints/paper_table1/ # All 20 original interaction checkpoints
├── resources/benchmark_features/ # Complete original frozen benchmark features
├── configs/                 # Effective paper training configurations
├── examples/unseen_both/    # Example instructions, manifest, reference predictions
├── docs/REPRODUCIBILITY.md  # Installation, training, and evaluation
├── cocobind/                # Main package
│   ├── __init__.py
│   ├── __main__.py          # CLI entry point
│   ├── config.yaml          # Default configuration
│   ├── data.py              # Data loading utilities
│   ├── eval.py              # Evaluation script
│   ├── featurizers.py       # RNA-FM and molecular featurizers
│   ├── losses.py            # Loss functions (MultiTaskLoss)
│   ├── metrics.py           # Evaluation metrics
│   ├── model.py             # Model architecture
│   ├── prepare_features.py  # Verify and unpack frozen benchmark features
│   ├── reproduce.py         # Example and fold aggregation runner
│   ├── precompute_rna_features.py # Frozen RNA-FM feature preparation
│   ├── train.py             # Training script
│   ├── training_utils.py    # Schedulers, EMA, optimizers
│   └── utils.py             # General utilities
├── scripts/
│   ├── download_ouroboros.py # Download and verify the pretrained M1c encoder
│   ├── train.sh             # Batch training with the paper configuration
│   ├── train.ps1            # General ECFP4 batch training (Windows)
│   └── eval.sh              # Batch evaluation
├── data/                    # Data directory
├── outputs/                 # Generated training and evaluation results
├── requirements-reproduce.txt # Core evaluation and training dependencies
├── requirements-encoders.txt # Optional dependencies for new input features
├── requirements.txt
└── README.md
```

## 📊 Data Preparation

### Dataset Structure

Organize your data as follows:

```
data/
├── unseen_pair/
│   ├── dti_data/
│   │   ├── train_fold0/
│   │   │   └── raw/interactions.csv
│   │   ├── val_fold0/
│   │   │   └── raw/interactions.csv
│   │   └── test_fold/
│   │       └── raw/interactions.csv
│   └── bs_data/
│       └── ... (same structure)
├── unseen_rna/
├── unseen_compound/
└── unseen_both/
```

### Data Format

Both DTI and binding site data use the same CSV format (`interactions.csv`):

```csv
,sequence,smiles,source,interactions,rna_type,oligomer_type,binding_site_index,rna_cluster,compound_cluster
0,GGACGCUUUCGAGCCGUCC,CCN1CCN(c2cc3c(...)CC1,PDB,1.0,other,monomer,"[0.0, 1.0, 1.0, 1.0, ...]",253,266
```

**Key columns:**

- `sequence`: RNA sequence (A/U/G/C)
- `smiles`: Small molecule SMILES string
- `interactions`: Binary label (1.0 for positive, 0.0 for negative)
- `binding_site_index`: Python list of 0/1 values indicating binding sites for each nucleotide position, e.g., `"[0.0, 1.0, 1.0, 0.0, ...]"`. Length equals sequence length. Only available for positive samples.

## ⚙️ Configuration

Key settings in [`configs/paper_table1.yaml`](configs/paper_table1.yaml):

```yaml
# Frozen molecular features
mol_encoder:
  type: ouroboros
  features_path: ./cache/mol_features/ouroboros_features.pkl

# Model architecture
model:
  d_model: 128          # Hidden dimension
  n_mol_tokens: 7       # Number of molecular tokens
  n_heads: 8            # Attention heads
  dropout: 0.05
  use_cross_attn: true  # Enable cross-attention

# Loss weights
loss:
  lambda_site: 0.85
  lambda_cons: 0.10
  lambda_ctr: 0.05
  cons_aggregation: noisy_or

contrastive:
  enabled: true

# Training
train:
  epochs: 300
  batch_size: 16
  lr: 0.0007
  weight_decay: 0.000015
  warmup_epochs: 20
  patience: 50          # Early stopping patience

eval:
  best_metric: int_auroc
```

The general ECFP4 defaults are in `cocobind/config.yaml`.
For the binding-site benchmark, use `configs/paper_sites.yaml` as described in the
[reproduction guide](docs/REPRODUCIBILITY.md#binding-site-evaluation).

## 🔬 Ablation Studies

After preparing the frozen benchmark features, use the paper configuration and
assign each variant its own experiment name:

### Without Consistency Constraint

```bash
python -m cocobind.train --config configs/paper_table1.yaml \
    --split unseen_pair --fold 0 --lambda_cons 0 --exp_name no_consistency
```

### Without Cross-Attention

```bash
python -m cocobind.train --config configs/paper_table1.yaml \
    --split unseen_pair --fold 0 --use_cross_attn false --exp_name no_cross_attention
```

### Different Molecular Encoders

```bash
# ECFP4 (2048 dimensions)
python -m cocobind.train --config configs/paper_table1.yaml \
    --split unseen_pair --fold 0 --mol_encoder ecfp4 --exp_name ecfp4

# Ouroboros M1c (2048 dimensions, paper model)
python -m cocobind.train --config configs/paper_table1.yaml \
    --split unseen_pair --fold 0 --exp_name ouroboros \
    --mol_encoder ouroboros \
    --mol_features_path cache/mol_features/ouroboros_features.pkl
```

### Precomputing Ouroboros Features

To generate features for additional inputs, use the CUDA 12.1 encoder environment
and download the pretrained M1c encoder:

```bash
python -m pip install torch==2.2.1+cu121 torchvision==0.17.1+cu121 torchaudio==2.2.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-encoders.txt
python scripts/download_ouroboros.py
```

For example, encode the benchmark molecules directly with Ouroboros.
`--output` accepts a directory or a `.pkl` file:

```bash
python -m cocobind.precompute_mol_features \
    --model ouroboros \
    --model_path ./Ouroboros/models/Ouroboros_M1c \
    --data_root ./data \
    --output cache/mol_features/generated_benchmark_ouroboros.pkl \
    --batch_size 256 \
    --device cuda
```

For a new RNA–molecule pair, use a bundled paper checkpoint and its configuration.
RNA-FM encodes new RNA sequences on first use; Ouroboros can encode the molecule
directly:

```bash
python -m cocobind.predict \
    --checkpoint checkpoints/paper_table1/unseen_both/fold0/best.pt \
    --config configs/paper_table1.yaml \
    --mol_encoder ouroboros \
    --mol_model_path ./Ouroboros/models/Ouroboros_M1c \
    --sequence "GGCUAGCUAUAGCUAGC" \
    --smiles "CC1=NC2=CC=CC=C2N1"
```

To reuse precomputed molecular features and encode any missing molecules with
Ouroboros, provide both paths:

```bash
python -m cocobind.predict \
    --checkpoint checkpoints/paper_table1/unseen_both/fold0/best.pt \
    --config configs/paper_table1.yaml \
    --mol_encoder ouroboros \
    --mol_features_path cache/mol_features/generated_benchmark_ouroboros.pkl \
    --mol_model_path ./Ouroboros/models/Ouroboros_M1c \
    --sequence "GGCUAGCUAUAGCUAGC" \
    --smiles "CC1=NC2=CC=CC=C2N1"
```

Use the molecular encoder and feature file that match the checkpoint's training configuration.

### Command-Line Virtual Screening

With the encoder dependencies and M1c weights installed, precompute library
features for repeated screening:

```bash
python -m cocobind.precompute_mol_features \
  --model ouroboros \
  --model_path ./Ouroboros/models/Ouroboros_M1c \
  --csv_files data/compound_library/MCE.csv \
  --output cache/mol_features/MCE_ouroboros.pkl \
  --batch_size 256 \
  --device cuda
```

Then screen with a bundled paper checkpoint and the library features:

```bash
python -m cocobind screen \
  --checkpoint checkpoints/paper_table1/unseen_both/fold0/best.pt \
  --config configs/paper_table1.yaml \
  --sequence UGGGACACCCCUCCCCAACGAGGGGCGAAUAUCUGGAAGGAUA \
  --library data/compound_library/MCE.csv \
  --mol_encoder ouroboros \
  --mol_features_path cache/mol_features/MCE_ouroboros.pkl \
  --mol_model_path ./Ouroboros/models/Ouroboros_M1c \
  --top_k 20 \
  --max_candidates 48504 \
  --output outputs/screening/MCE_Ouroboros.csv
```

`--max_candidates` is optional; remove it to score the full CSV. The script prints the top candidates to the terminal and writes the ranked table when `--output` is set.

### Web Model Selection and Screening

The FastAPI backend auto-discovers model folders under `models/` and compound libraries under `data/compound_library/`. The React Run page can switch between model versions and run library screening through:

- `GET /models`
- `GET /libraries`
- `POST /predict`
- `POST /predict_batch`
- `POST /screen`

Example: screen the MCE compound library against one RNA sequence:

```bash
# Start the backend first in another shell:
uvicorn deploy.backend.main:app --host 0.0.0.0 --port 8000

# ECFP4 model: no molecular-feature precompute is needed.
curl -X POST http://localhost:8000/screen \
  -H "Content-Type: application/json" \
  -d '{
    "rna_sequence": "UGGGACACCCCUCCCCAACGAGGGGCGAAUAUCUGGAAGGAUA",
    "model_id": "ECFP4",
    "library_id": "MCE",
    "top_k": 20,
    "max_candidates": 48504
  }'
```

For the Ouroboros model, precomputing the MCE library is recommended before web screening:

```bash
python -m cocobind.precompute_mol_features \
  --model ouroboros \
  --model_path ./Ouroboros/models/Ouroboros_M1c \
  --csv_files data/compound_library/MCE.csv \
  --output cache/mol_features/MCE_ouroboros.pkl \
  --batch_size 256 \
  --device cuda

export COCOBIND_OUROBOROS_MOL_FEATURES_PATH=cache/mol_features/MCE_ouroboros.pkl
uvicorn deploy.backend.main:app --host 0.0.0.0 --port 8000

curl -X POST http://localhost:8000/screen \
  -H "Content-Type: application/json" \
  -d '{
    "rna_sequence": "UGGGACACCCCUCCCCAACGAGGGGCGAAUAUCUGGAAGGAUA",
    "model_id": "Ouroboros",
    "library_id": "MCE",
    "top_k": 20,
    "max_candidates": 48504
  }'
```

If `COCOBIND_OUROBOROS_MOL_FEATURES_PATH` is not set, the backend will try the feature path in `models/Ouroboros/config_resolved.yaml`. If a molecule is missing and `./Ouroboros/models/Ouroboros_M1c` is available, it can compute the missing Ouroboros feature on demand, but that is much slower for large libraries.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 💌 Get in Touch

We welcome community contributions of extension tools based on the CoCoBind model, etc. If you have any questions, please feel free to contact Shihang Wang (Email: p2521371@mpu.edu.mo).

## 🙏 Acknowledgments

- [RNA-FM](https://github.com/ml4bio/RNA-FM) for pre-trained RNA representations
- [Ouroboros](https://github.com/Wang-Lin-boop/Ouroboros) for pre-trained molecular representations
- [DeepRNA-DTI](https://github.com/GIST-CSBL/DeepRNA-DTI) for the datasets used in this study

Thank you all for your attention to this work.

![Star History Chart](https://api.star-history.com/svg?repos=Shihang-Wang-58/CoCoBind&type=Date)
