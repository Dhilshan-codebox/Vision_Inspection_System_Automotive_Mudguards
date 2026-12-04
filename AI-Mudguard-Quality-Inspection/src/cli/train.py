#!/usr/bin/env python3
"""
CLI Entry Point: Run Mudguard Backbone Model Training / Fine-Tuning.
Usage:
    mudguard-train --config configs/baseline_rgb.yaml --epochs 10 --batch-size 8
"""

import argparse
import os
from src.core.config import load_pipeline_config
from src.training.trainer import MudguardTrainer


def main():
    parser = argparse.ArgumentParser(description="Mudguard Multi-Head Backbone Training CLI")
    parser.add_argument("--config", type=str, default="configs/baseline_rgb.yaml", help="Path to pipeline YAML config")
    parser.add_argument("--data-dir", type=str, default="data/raw", help="Root directory of training data")
    parser.add_argument("--epochs", type=int, default=25, help="Maximum number of training epochs before early stopping")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size")
    parser.add_argument("--image-size", type=int, default=None, help="Training/evaluation square resolution (defaults to config)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate")
    parser.add_argument("--output-dir", type=str, default="models/checkpoints", help="Directory to store model checkpoints")
    parser.add_argument("--allow-dev-checkpoint", action="store_true", help="Write a clearly unpromoted development checkpoint for local experiments only")

    args = parser.parse_args()
    config = load_pipeline_config(args.config) if os.path.exists(args.config) else {}

    trainer = MudguardTrainer(
        config=config,
        data_root=args.data_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
    )

    print("=" * 60)
    print("       STARTING MUDGUARD MULTI-HEAD BACKBONE TRAINING")
    print("=" * 60)
    print(f"Config File : {args.config}")
    print(f"Data Root   : {args.data_dir}")
    print(f"Epochs      : {args.epochs} | Batch Size: {args.batch_size} | LR: {args.lr}")
    print(f"Output Dir  : {args.output_dir}")
    print("-" * 60)

    summary = trainer.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        allow_dev_checkpoint=args.allow_dev_checkpoint,
    )

    print("=" * 60)
    print(f"Training Status : {summary.get('status')}")
    print(f"Best Macro-F1   : {summary.get('best_macro_f1', 0.0):.4f}")
    print("=" * 60)
    return summary


if __name__ == "__main__":
    main()

