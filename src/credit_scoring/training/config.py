"""Settings of the training pipeline (paths, sizes, MLflow names).

The default values reproduce the notebook ``09_models.ipynb`` exactly. Every value
can be changed from the command line (see ``python -m credit_scoring.training --help``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # 02_LOCAL_PROJECT/
DATA_DIR = PROJECT_ROOT / "data"


@dataclass
class TrainingConfig:
    """Everything the pipeline needs to know; one object is passed to every step."""

    # ---- input data (built by notebook 08_eda_final.ipynb from the Kaggle tables)
    train_path: Path = DATA_DIR / "output" / "df_train.parquet"  # clients with TARGET
    new_clients_path: Path | None = DATA_DIR / "output" / "df_test.parquet"  # clients without TARGET
    raw_new_clients_csv: Path | None = DATA_DIR / "input" / "application_test.csv"  # readable client info

    # ---- outputs
    # None = artifacts/ when the model is promoted, artifacts_candidate/ otherwise
    output_dir: Path | None = None
    promote: bool = False  # True: the new model becomes "champion" and replaces the API model
    n_clients: int = 1000  # size of the client sample exported for the API and the dashboard

    # ---- MLflow (local SQLite database + artifact folder, both excluded from Git)
    tracking_uri: str = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    artifact_root: Path = PROJECT_ROOT / "mlartifacts"
    experiment: str = "credit-scoring"
    registered_model: str = "credit-scoring-model"
    # Readable shortcuts to the version folders (None = do not build them)
    index_dir: Path | None = PROJECT_ROOT / "registre"

    # ---- method
    random_state: int = 42
    test_size: float = 0.2  # 80 % training / 20 % test, stratified
    tune_fraction: float = 0.3  # share of the training set used for the hyperparameter searches
    cv_folds: int = 3  # folds of the hyperparameter searches
    oof_folds: int = 5  # folds of the out-of-fold predictions used to choose the threshold
    models: tuple[str, ...] | None = None  # subset of algorithms to compare (None = all)
    max_trials: int | None = None  # cap on the hyperparameter combinations per algorithm (None = notebook)

    # ---- quick mode: small sample, to check that everything runs end to end
    quick: bool = False
    quick_sample: int = 12000

    extra_tags: dict = field(default_factory=dict)  # free tags added to the MLflow runs

    def __post_init__(self):
        if self.quick:
            self.tune_fraction = 0.6

    @property
    def resolved_output_dir(self) -> Path:
        """Folder where the model files for the API are written."""
        if self.output_dir is not None:
            return Path(self.output_dir)
        return PROJECT_ROOT / ("artifacts" if self.promote else "artifacts_candidate")

    @property
    def alias(self) -> str:
        """MLflow alias given to the new model version."""
        return "champion" if self.promote else "challenger"
