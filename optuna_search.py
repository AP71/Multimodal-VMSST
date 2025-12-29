import argparse
import json
import os
import time

import optuna
from optuna.integration import PyTorchLightningPruningCallback
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
import torch

from dataset.data_module import DataModule
from model.MultimodalVMSST_Trainer import MultimodalVMSST_Trainer


FIXED_PARAMS = {
    "input_dim": 1024,
    "latent_dim": 512,
    "encoder_hidden_dim": 1024,
    "decoder_hidden_dim": 2048,
    "warmup_epochs": 10,
    "weight_decay": 0.01,
}


def objective(trial: optuna.Trial, args) -> float:
    params = {
        "lr": trial.suggest_float("lr", 1e-5, 1e-3, log=True),

        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),

        "dropout": trial.suggest_float("dropout", 0.05, 0.3),
        "noise_dropout": trial.suggest_float("noise_dropout", 0.3, 0.8),

        "lambda_elbo": trial.suggest_float("lambda_elbo", 0.001, 0.1, log=True),
        "beta_kl": trial.suggest_float("beta_kl", 0.001, 0.1, log=True),

        "weight_alignment": trial.suggest_float("weight_alignment", 0.1, 10.0),
        "weight_pure": trial.suggest_float("weight_pure", 1.0, 50.0),
    }

    all_params = {**FIXED_PARAMS, **params}

    dataset_type = "flickr30k" if "flickr" in args.data_dir.lower() else "coco"

    model = MultimodalVMSST_Trainer(
        input_dim=all_params["input_dim"],
        latent_dim=all_params["latent_dim"],
        encoder_hidden_dim=all_params["encoder_hidden_dim"],
        decoder_hidden_dim=all_params["decoder_hidden_dim"],
        lr=all_params["lr"],
        warmup_epochs=all_params["warmup_epochs"],
        dropout=all_params["dropout"],
        noise_dropout=all_params["noise_dropout"],
        weight_decay=all_params["weight_decay"],
        lambda_elbo=all_params["lambda_elbo"],
        beta_kl=all_params["beta_kl"],
        weight_alignment=all_params["weight_alignment"],
        weight_pure=all_params["weight_pure"],
        max_epochs=args.epochs,
        dataset=dataset_type,
    )

    data_module = DataModule(
        data_dir=args.data_dir,
        batch_size=params["batch_size"],
        num_workers=args.num_workers,
    )

    callbacks = [
        PyTorchLightningPruningCallback(trial, monitor="val_R@1"),

        EarlyStopping(
            monitor="val_R@1",
            patience=args.patience,
            min_delta=0.5,
            mode="max",
            verbose=False,
        ),
    ]

    if args.save_checkpoints:
        checkpoint_dir = os.path.join(args.output_dir, f"trial_{trial.number}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        callbacks.append(
            ModelCheckpoint(
                dirpath=checkpoint_dir,
                filename="best-{epoch:02d}-{val_R@1:.2f}",
                monitor="val_R@1",
                mode="max",
                save_top_k=1,
            )
        )

    logger = None
    if args.use_wandb:
        logger = WandbLogger(
            project=f"VMSST-Optuna-{dataset_type}",
            name=f"trial_{trial.number}",
            config=all_params,
            reinit=True,
        )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="cuda" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=callbacks,
        logger=logger,
        enable_progress_bar=args.verbose,
        enable_model_summary=False,
        precision="16-mixed",
    )

    try:
        trainer.fit(model, datamodule=data_module)
    except optuna.TrialPruned:
        raise
    except Exception as e:
        print(f"Trial {trial.number} failed with error: {e}")
        raise optuna.TrialPruned()

    val_r1 = trainer.callback_metrics.get("val_R@1")
    
    if val_r1 is None:
        return 0.0
    
    return float(val_r1)


def create_study(args) -> optuna.Study:

    storage_path = os.path.join(args.output_dir, "optuna_study.db")
    storage = f"sqlite:///{storage_path}"

    sampler = optuna.samplers.TPESampler(seed=args.seed)

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=10,
    )
    
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage if args.persist else None,
        sampler=sampler,
        pruner=pruner,
        direction="maximize",
        load_if_exists=args.resume,
    )
    
    return study


def save_best_params(study: optuna.Study, output_dir: str):
    best_params = study.best_params
    best_value = study.best_value
    
    result = {
        "best_val_R@1": best_value,
        "best_params": best_params,
        "n_trials": len(study.trials),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    
    output_path = os.path.join(output_dir, "best_params.json")
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    
    print(f"\nBest parameters saved to: {output_path}")


def print_study_summary(study: optuna.Study):
    for key, value in study.best_params.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6g}")
        else:
            print(f"  {key}: {value}")
    
    print(f"\nTotal Trials: {len(study.trials)}")
    pruned = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
    complete = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    print(f"  Completed: {complete}")
    print(f"  Pruned: {pruned}")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Optuna hyperparameter optimization for MultimodalVMSST"
    )

    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Path to the preprocessed data directory"
    )
    parser.add_argument(
        "--n_trials", type=int, default=50,
        help="Number of optimization trials (default: 50)"
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Max epochs per trial (default: 50)"
    )
    parser.add_argument(
        "--patience", type=int, default=5,
        help="Early stopping patience (default: 5)"
    )
    parser.add_argument(
        "--study_name", type=str, default="multimodal_vmsst_optimization",
        help="Name of the Optuna study"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume an existing study"
    )
    parser.add_argument(
        "--persist", action="store_true", default=True,
        help="Save study to SQLite database (default: True)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="optuna_results",
        help="Directory for output files (default: optuna_results)"
    )
    parser.add_argument(
        "--save_checkpoints", action="store_true",
        help="Save model checkpoints for each trial"
    )
    parser.add_argument(
        "--num_workers", type=int, default=0,
        help="Number of data loader workers (default: 0)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--use_wandb", action="store_true",
        help="Enable Weights & Biases logging"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show training progress bars"
    )
    
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    pl.seed_everything(args.seed)
    
    print(f"\n{'='*60}")
    print("MULTIMODAL VMSST - OPTUNA HYPERPARAMETER OPTIMIZATION")
    print(f"{'='*60}")
    print(f"Data directory: {args.data_dir}")
    print(f"Number of trials: {args.n_trials}")
    print(f"Epochs per trial: {args.epochs}")
    print(f"Output directory: {args.output_dir}")
    print(f"{'='*60}\n")

    study = create_study(args)

    study.optimize(
        lambda trial: objective(trial, args),
        n_trials=args.n_trials,
        show_progress_bar=True,
    )

    print_study_summary(study)
    save_best_params(study, args.output_dir)
    
    print("Optimization complete!")


if __name__ == "__main__":
    main()
