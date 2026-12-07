"""Fine-tune with QLoRA, evaluate with the shared harness, save and register the adapter.

Usage:
    uv run poe train
    uv run poe train --set qlora.split_strategy=temporal qlora.style_augment_prob=0.5
    uv run poe train --config configs/qlora_qwen_small.yaml
    # quick pipeline check, kept out of the leaderboard and registry:
    uv run poe train --pilot
"""

from __future__ import annotations

import argparse

import mlflow
import torch

from fakenews.config import load_config
from fakenews.data.shortcuts import neutralize
from fakenews.evaluation.datasets import load_eval_data
from fakenews.evaluation.harness import EvalReport, train_evaluate_log
from fakenews.evaluation.leaderboard import write_leaderboard
from fakenews.evaluation.protocol import Classifier
from fakenews.training.qlora import QLoRAClassifier
from fakenews.training.registry import register_adapter
from fakenews.utils import find_project_root, seed_everything

PILOT_OVERRIDES = [
    "qlora.max_train_samples=2000",
    "qlora.epochs=1",
    "qlora.eval_every_steps=50",
    "eval.bootstrap_samples=200",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qlora_qwen.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides")
    parser.add_argument(
        "--pilot", action="store_true", help="2,000 titles, 1 epoch; not registered or ranked"
    )
    args = parser.parse_args()

    root = find_project_root()
    overrides = [*(PILOT_OVERRIDES if args.pilot else []), *args.set]
    config = load_config(root / args.config, overrides)
    seed_everything(config.seed)
    cfg = config.qlora
    data = load_eval_data(config.paths.resolve(root).processed_dir, cfg.split_strategy)

    val_titles = data.val["title"].tolist()
    if cfg.select_on == "style_neutral":
        val_titles = [neutralize(t) for t in val_titles]
    suffix = f"_aug{cfg.style_augment_prob:g}" if cfg.style_augment_prob else ""
    suffix += "_selraw" if cfg.select_on == "raw" else ""
    clf = QLoRAClassifier(
        cfg,
        validation=(val_titles, data.val["label"].tolist()),
        seed=config.seed,
        name="qlora_" + cfg.base_model.split("/")[-1].lower() + suffix,
    )

    def save_and_register(model: Classifier, report: EvalReport, run_id: str) -> None:
        assert isinstance(model, QLoRAClassifier)
        adapter_dir = model.save_adapter(root / "outputs" / "adapters" / run_id)
        mlflow.log_artifacts(str(adapter_dir), artifact_path="adapter")
        if args.pilot:
            return
        version = register_adapter(
            config.tracking.registered_model,
            run_id,
            tags={
                "base_model": cfg.base_model,
                "strategy": cfg.split_strategy,
                "data_version": report.data_version,
                "test_neutral_macro_f1": f"{report.metrics['test_neutral']['macro_f1']:.4f}",
            },
        )
        mlflow.set_tag("registry.version", version)
        print(f"registered {config.tracking.registered_model} v{version} as challenger")

    report = train_evaluate_log(
        clf,
        data,
        config,
        experiment="qlora",
        model_family="qlora",
        extra_tags={
            "phase": "4",
            "base_model": cfg.base_model,
            "style_augment_prob": str(cfg.style_augment_prob),
            "select_on": cfg.select_on,
            "pilot": str(args.pilot).lower(),
            "leaderboard": str(not args.pilot).lower(),
        },
        system_metrics=torch.cuda.is_available(),
        on_fitted=save_and_register,
        root=root,
    )

    print(
        f"\n{clf.name} [{cfg.split_strategy}]  "
        + "  ".join(f"{k}={v:.2f}" for k, v in clf.stats.items())
    )
    for name, m in report.metrics.items():
        if "macro_f1" in m:
            print(
                f"  {name:<16} macro F1 {m['macro_f1']:.3f} "
                f"[{m['macro_f1_ci_low']:.3f}, {m['macro_f1_ci_high']:.3f}]  ECE {m['ece']:.3f}"
            )
    if not args.pilot:
        print(f"leaderboard: {write_leaderboard(config, root)}")


if __name__ == "__main__":
    main()
