"""Cache frozen RNA-FM embeddings for all benchmark sequences before training."""
import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from .featurizers import RNAFMFeaturizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument("--cache_dir", type=Path, default=Path("cache"))
    parser.add_argument("--model_name", default="multimolecule/rnafm",
                        help="Hugging Face model ID or a downloaded local model directory")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.max_len < 1 or args.threads < 1:
        parser.error("--max_len and --threads must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(args.threads)
    paths = sorted(args.data_root.glob("unseen_*/*/*/raw/interactions.csv"))
    if not paths:
        parser.error(f"No benchmark CSVs found under {args.data_root}")
    sequences = set()
    for path in paths:
        for seq in pd.read_csv(path, usecols=["sequence"]).sequence.dropna():
            sequences.add(str(seq).upper().replace("T", "U")[:args.max_len])
    featurizer = RNAFMFeaturizer(str(args.cache_dir / "rna_embeddings"), model_name=args.model_name)
    for seq in tqdm(sorted(sequences), desc="RNA-FM features"):
        features = featurizer(seq, args.max_len)
        if tuple(features.shape) != (len(seq), 640) or not torch.isfinite(features).all():
            raise RuntimeError(f"Invalid RNA-FM feature for a sequence of length {len(seq)}")
    metadata = {"model": args.model_name, "num_sequences": len(sequences),
                "num_csv_files": len(paths), "max_len": args.max_len,
                "feature_dim": 640, **featurizer.get_cache_stats()}
    (args.cache_dir / "rna_features_meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
