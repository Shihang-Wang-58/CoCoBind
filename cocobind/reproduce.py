"""Evaluate paper checkpoints and export fold results and mean +/- sample SD.

Quick example: python -m cocobind.reproduce --example unseen_both --device cpu
"""
import argparse
import logging
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .data import create_test_loader
from .eval import evaluate
from .losses import MultiTaskLoss
from .model import RNADTModel
from .prepare_features import prepare_bundle, sha256, verify_assets
from .utils import get_device, load_config, save_json, set_seed


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["unseen_pair", "unseen_rna", "unseen_compound", "unseen_both"]
INTERACTION_METRICS = {
    "AUROC": "int_auroc", "AUPRC": "int_aupr", "BEDROC20": "int_bedroc20",
}
SITE_METRICS = {
    "micro_AUROC": "site_micro_auroc", "micro_AUPRC": "site_micro_aupr",
    "macro_AUROC": "site_macro_auroc", "macro_AUPRC": "site_macro_aupr",
    **{f"P@{k}": f"site_topk{k}_precision" for k in [5, 10, 20]},
    **{f"R@{k}": f"site_topk{k}_recall" for k in [5, 10, 20]},
}


def verify_predictions(frame, reference, metrics, expected):
    """Check sample identity, label alignment, scores, and fold metrics."""
    reference = pd.read_csv(reference, float_precision="round_trip")
    for column in ["row_index", "sequence", "smiles", "y_true"]:
        if not np.array_equal(frame[column].to_numpy(), reference[column].to_numpy()):
            raise RuntimeError(f"Example prediction alignment failed: {column}")
    delta = float(np.max(np.abs(frame.y_prob.to_numpy() - reference.y_prob.to_numpy())))
    # Small CPU/CUDA and PyTorch differences are expected; record the actual delta.
    if delta > 2e-5:
        raise RuntimeError(f"Example probability difference {delta:.3g} exceeds 2e-5")
    for name, key in INTERACTION_METRICS.items():
        if abs(metrics[key] - expected[name]) > 2e-4:
            raise RuntimeError(f"Example {name} differs from reference: {metrics[key]}")
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=["unseen_both"])
    parser.add_argument("--checkpoint_root", type=Path,
                        help="Directory with <split>/fold0..4/best.pt")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--splits", nargs="+", choices=SPLITS)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--task", choices=["interaction", "sites"], default="interaction")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--prepare_only", action="store_true",
                        help="Only verify and unpack bundled example features")
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds):
        parser.error("--folds must be unique")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.example and (args.checkpoint_root or args.config or args.splits or args.task != "interaction"):
        parser.error("--example uses its bundled checkpoints, config, split and interaction task")
    if not args.example and (not args.checkpoint_root or args.prepare_only):
        parser.error("Provide --example or --checkpoint_root; --prepare_only requires --example")
    splits = [args.example] if args.example else (args.splits or SPLITS)
    if len(set(splits)) != len(splits):
        parser.error("--splits must be unique")
    example_dir = ROOT / "examples" / args.example if args.example else None
    manifest = verify_assets(example_dir) if args.example else None
    config_path = ROOT / manifest["config"] if args.example else (args.config or ROOT / "configs/paper_table1.yaml")
    config = load_config(str(config_path))
    if args.example:
        prepare_bundle(ROOT / manifest["feature_bundle"], config)
    if args.prepare_only:
        return
    checkpoint_root = ROOT / manifest["checkpoint_root"] if args.example else args.checkpoint_root
    if not args.example and checkpoint_root.resolve() == (ROOT / "checkpoints/paper_table1").resolve():
        verify_assets(checkpoint_root)
    checkpoints = {(split, fold): checkpoint_root / split / f"fold{fold}" / "best.pt"
                   for split in splits for fold in args.folds}
    for path in checkpoints.values():
        if not path.is_file():
            parser.error(f"Checkpoint not found: {path}")
    output = args.output_dir or Path("outputs") / ("example_unseen_both" if args.example else f"paper_{args.task}")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    set_seed(config["seed"])
    device = get_device(args.device)
    config["device"] = str(device)
    (output / "config_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    metric_names = INTERACTION_METRICS if args.task == "interaction" else SITE_METRICS
    criterion = MultiTaskLoss(
        lambda_site=config["loss"]["lambda_site"], lambda_cons=config["loss"]["lambda_cons"],
        lambda_ctr=config["loss"].get("lambda_ctr", 0.0),
        use_contrastive=config.get("contrastive", {}).get("enabled", False),
        cons_aggregation=config["loss"]["cons_aggregation"],
        site_only_positive=config["loss"].get("site_only_positive", True),
    )
    expected = pd.read_csv(example_dir / "reference/fold_metrics.csv") if args.example else None
    fold_rows, provenance = [], []
    for split in splits:
        loader, rna = create_test_loader(config, split, 0, str(device), args.task)
        for fold in args.folds:
            path = checkpoints[(split, fold)]
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model_cfg = {key: config["model"][key] for key in
                         ["d_model", "n_mol_tokens", "n_heads", "dropout", "use_cross_attn"]
                         if key in config["model"]}
            model = RNADTModel(d_rna=640, d_mol=loader.dataset.mol_featurizer.feature_dim,
                               **model_cfg).to(device)
            model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
            metrics, predictions = evaluate(model, loader, criterion, device,
                                            config["eval"]["topk_recall"], config["eval"]["topk_ratio"])
            frame = loader.dataset.dti_df[["sequence", "smiles"]].copy()
            frame.insert(0, "row_index", np.arange(len(frame)))
            frame["y_true"] = predictions["y_true"]
            frame["y_prob"] = predictions["y_prob"]
            result_dir = output / split / f"fold{fold}"
            result_dir.mkdir(parents=True, exist_ok=True)
            frame.to_csv(result_dir / "predictions.csv", index=False)
            save_json(metrics, str(result_dir / "metrics.json"))
            if args.task == "sites":
                save_json({"site_labels": predictions["site_labels"], "site_probs": predictions["site_probs"]},
                          str(result_dir / "site_predictions.json"))
            row = {"split": split, "fold": fold, "n_test_rows": len(frame),
                   **{name: metrics[key] for name, key in metric_names.items()}}
            if args.task == "sites":
                row["n_site_samples"] = metrics["site_n_samples"]
            if args.example:
                row["max_abs_probability_difference"] = verify_predictions(
                    frame, example_dir / f"reference/fold{fold}_predictions.csv", metrics,
                    expected.loc[expected.fold == fold].iloc[0],
                )
                if rna.cache_misses or loader.dataset.mol_featurizer.misses:
                    raise RuntimeError("The example must use only bundled frozen features")
            fold_rows.append(row)
            provenance.append({"split": split, "fold": fold,
                               "checkpoint_sha256": sha256(path),
                               "selected_epoch": checkpoint.get("epoch"),
                               "rna_cache": rna.get_cache_stats()})
            print(f"{split} fold {fold}: " + ", ".join(f"{name}={row[name]:.4f}" for name in metric_names))
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(output / "fold_metrics.csv", index=False)
    summary_rows = []
    for split, group in folds.groupby("split", sort=False):
        for name in metric_names:
            values = group[name].to_numpy(float)
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if len(values) > 1 else None
            formatted = f"{mean:.4f} ± {sd:.4f}" if sd is not None else f"{mean:.4f} (single fold)"
            summary_rows.append({"split": split, "metric": name, "n_folds": len(values),
                                 "mean": mean, "sample_sd_ddof1": sd, "formatted": formatted})
            print(f"{split} {name}: {formatted}")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "summary.csv", index=False)
    if args.example:
        if sorted(args.folds) == list(range(5)):
            for row in summary_rows:
                if row["formatted"] != manifest["paper_five_fold_summary"][row["metric"]]:
                    raise RuntimeError(f"Five-fold summary differs from the paper: {row}")
        print("Example verification passed (sample identity, predictions and metrics).")
    save_json({"task": args.task, "seed": config["seed"], "python": platform.python_version(),
               "torch": torch.__version__, "numpy": np.__version__, "device": str(device),
               "tie_rule": "score descending, input row / nucleotide position ascending",
               "example_verified": bool(args.example), "checkpoints": provenance}, str(output / "run.json"))
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
