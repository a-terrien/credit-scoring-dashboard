"""Command line of the training pipeline.

Examples (from 02_LOCAL_PROJECT):
    poetry run python -m credit_scoring.training --quick      # check that everything runs (~ minutes)
    poetry run python -m credit_scoring.training              # full training, alias "challenger"
    poetry run python -m credit_scoring.training --promote    # ... and replace the API model
"""
from __future__ import annotations

import argparse
from pathlib import Path

from credit_scoring.training.config import TrainingConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options (every option has the notebook's value by default)."""
    default = TrainingConfig()
    parser = argparse.ArgumentParser(
        prog="python -m credit_scoring.training",
        description="Entraîne le modèle de scoring, l'enregistre dans MLflow et l'exporte pour l'API.")
    parser.add_argument("--quick", action="store_true",
                        help=f"mode rapide : échantillon de {default.quick_sample} clients, pour vérifier le pipeline")
    parser.add_argument("--promote", action="store_true",
                        help="le nouveau modèle devient « champion » et remplace celui de l'API (artifacts/)")
    parser.add_argument("--train-path", type=Path, default=default.train_path, help="table des variables (parquet)")
    parser.add_argument("--new-clients-path", type=Path, default=default.new_clients_path,
                        help="nouveaux clients sans TARGET (parquet)")
    parser.add_argument("--raw-new-clients-csv", type=Path, default=default.raw_new_clients_csv,
                        help="application_test.csv (informations lisibles des clients)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="dossier d'export (défaut : artifacts/ avec --promote, sinon artifacts_candidate/)")
    parser.add_argument("--tracking-uri", default=default.tracking_uri, help="base MLflow")
    parser.add_argument("--artifact-root", type=Path, default=default.artifact_root,
                        help="dossier des artefacts MLflow")
    parser.add_argument("--experiment", default=default.experiment, help="nom de l'expérience MLflow")
    parser.add_argument("--registered-model", default=default.registered_model, help="nom du modèle dans le registre")
    parser.add_argument("--models", nargs="+", default=None, help="sous-ensemble d'algorithmes à comparer")
    parser.add_argument("--max-trials", type=int, default=None,
                        help="nombre maximal de combinaisons d'hyperparamètres par algorithme")
    parser.add_argument("--n-clients", type=int, default=default.n_clients, help="taille de l'échantillon exporté")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    """Entry point: build the configuration from the options and run the pipeline."""
    args = parse_args(argv)
    config = TrainingConfig(
        train_path=args.train_path, new_clients_path=args.new_clients_path,
        raw_new_clients_csv=args.raw_new_clients_csv, output_dir=args.output_dir, promote=args.promote,
        n_clients=args.n_clients, tracking_uri=args.tracking_uri, artifact_root=args.artifact_root,
        experiment=args.experiment, registered_model=args.registered_model,
        models=tuple(args.models) if args.models else None, max_trials=args.max_trials, quick=args.quick,
    )
    from credit_scoring.training.pipeline import run_training  # heavy imports (MLflow) only when running

    return run_training(config)


if __name__ == "__main__":
    main()
