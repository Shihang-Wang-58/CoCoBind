"""Verify and unpack the original frozen benchmark features for paper evaluation/training."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from .utils import load_config


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_assets(bundle_dir):
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    for item in manifest["files"]:
        path = ROOT / item["path"]
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise RuntimeError(f"Missing or modified published asset: {item['path']}")
    return manifest


def prepare_bundle(bundle_dir, config):
    """Validate asset hashes, then materialize .npy/.pkl caches without encoders."""
    manifest = verify_assets(bundle_dir)
    cache = Path(config["data"]["cache_dir"]) / "rna_embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    rna_keys, mol_dict = set(), {}
    for name in manifest["feature_archives"]:
        with np.load(bundle_dir / name, allow_pickle=False) as archive:
            if "rna_sequences" in archive:
                sequences = archive["rna_sequences"].tolist()
                keys = [hashlib.md5(seq.encode()).hexdigest() for seq in sequences]
                lengths = dict(zip(keys, map(len, sequences)))
            else:
                keys = archive["rna_hashes"].tolist() if "rna_hashes" in archive else []
                lengths = {}
            for key in keys:
                if len(key) != 32 or any(c not in "0123456789abcdef" for c in key) or key in rna_keys:
                    raise RuntimeError(f"Invalid or duplicate RNA cache key: {key}")
                array = archive[f"rna_{key}"]
                if (array.ndim != 2 or array.shape[1] != 640 or not np.isfinite(array).all()
                        or (key in lengths and array.shape[0] != lengths[key])):
                    raise RuntimeError(f"Invalid RNA feature: {key}")
                np.save(cache / f"{key}.npy", array)
                rna_keys.add(key)
            if "mol_smiles" in archive:
                smiles = archive["mol_smiles"].tolist()
                features = archive["mol_features"]
                if features.shape != (len(smiles), 2048) or not np.isfinite(features).all():
                    raise RuntimeError("Invalid molecular feature matrix")
                mol_dict.update(zip(smiles, features))
    if (len(rna_keys) != manifest["n_rna_features"]
            or len(mol_dict) != manifest["n_molecular_features"]):
        raise RuntimeError("Feature counts differ from the published manifest")
    feature_path = Path(config["mol_encoder"]["features_path"])
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    with feature_path.open("wb") as handle:
        pickle.dump(mol_dict, handle, protocol=4)
    print(f"Verified bundle; prepared {len(rna_keys)} RNA features and {len(mol_dict)} molecular features.")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper_table1.yaml")
    parser.add_argument("--cache_dir", type=Path)
    parser.add_argument("--mol_features_path", type=Path)
    args = parser.parse_args()
    config = load_config(str(args.config))
    if args.cache_dir:
        config["data"]["cache_dir"] = str(args.cache_dir)
        config["mol_encoder"]["features_path"] = str(args.cache_dir / "mol_features/ouroboros_features.pkl")
    if args.mol_features_path:
        config["mol_encoder"]["features_path"] = str(args.mol_features_path)
    prepare_bundle(ROOT / "resources/benchmark_features", config)


if __name__ == "__main__":
    main()
