# Original frozen benchmark features

These archives contain the original RNA-FM features for all 586 benchmark RNAs
and Ouroboros M1c features for all 2,928 benchmark SMILES strings. The frozen
encoders were not fine-tuned on benchmark inputs. The archives contain input
representations; interaction/site labels remain in the original `data/` CSVs.

From the repository root:

```bash
python -m cocobind.prepare_features
```

This verifies the three feature archives and all 88 benchmark CSVs against
`manifest.json`, then creates `cache/rna_embeddings/*.npy` and
`cache/mol_features/ouroboros_features.pkl`. The same cache supports evaluation
of all 20 original Table 1 checkpoints and training new models on every split.
The core dependencies in `requirements-reproduce.txt` are sufficient; encoder
packages and downloads are only needed when generating new representations.

RNA features are stored in `rna_part0.npz` and `rna_part1.npz`; molecular features
are stored in `molecules.npz`.
