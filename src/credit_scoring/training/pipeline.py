"""Training pipeline: the steps of notebook ``09_models.ipynb`` as reusable functions.

Steps (each one is logged in MLflow):

1. load the feature table and split it (80 % training / 20 % test) + leakage checks;
2. compare the algorithms, each with SMOTE and with class weighting (3-fold CV),
   choosing with the business cost and the one-standard-error rule;
3. refine the hyperparameters of the best algorithm;
4. choose the decision threshold on out-of-fold predictions (never on the test set),
   fit the final model on the whole training set and evaluate it once on the test set;
5. register the model in the MLflow registry as a new numbered version (alias "challenger", or
   "champion" with ``promote``), with its provenance and the changes from the previous version;
6. reload it from the registry and export it, with a client sample, for the API.
"""
from __future__ import annotations

import os
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline as SkPipeline

from credit_scoring.training import export, versions
from credit_scoring.training.config import TrainingConfig
from credit_scoring.training.data import Datasets, leakage_report, load_features, split
from credit_scoring.training.metrics import FN_COST, FP_COST, SCORING, THRESHOLDS, best_threshold, cost_curve
from credit_scoring.training.models import (
    DUMMY,
    REFINE,
    around,
    build_models,
    choose_best,
    imbalance_method,
    readable_params,
)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # silence an MLflow start-up message
import mlflow  # noqa: E402  (after the environment variable)
from mlflow import MlflowClient  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402

# Types that skops must accept when MLflow serialises a HistGradientBoosting model
SKOPS_TRUSTED_TYPES = ["numpy.dtype", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def log(message: str) -> None:
    """Progress message (flushed immediately, so that it is visible in long runs)."""
    print(message, flush=True)


# ----------------------------------------------------------------------------- 0. MLflow
def setup_mlflow(config: TrainingConfig) -> None:
    """Point MLflow to the tracking database and create the experiment if needed."""
    mlflow.set_tracking_uri(config.tracking_uri)
    if mlflow.get_experiment_by_name(config.experiment) is None:
        mlflow.create_experiment(config.experiment, artifact_location=Path(config.artifact_root).resolve().as_uri())
    mlflow.set_experiment(config.experiment)


# ----------------------------------------------------------------------------- 2. comparison
def compare_models(data: Datasets, config: TrainingConfig, models: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Cross-validated search for every algorithm; returns the comparison tables and chosen params.

    One parent MLflow run "comparaison-modeles" contains one child run per algorithm,
    which itself contains one child run per trial.
    """
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    chosen_params, rows, imbalance_rows = {}, [], []

    with mlflow.start_run(run_name="comparaison-modeles", tags=config.extra_tags) as run:
        mlflow.log_params({"n_recherche": len(data.X_tune), "n_entrainement": len(data.X_train),
                           "n_test": len(data.X_test), "n_variables": len(data.feature_names),
                           "cv_plis": config.cv_folds, "cout_fn": FN_COST, "cout_fp": FP_COST})
        for name, spec in models.items():
            start = time.time()
            search = GridSearchCV(spec["pipe"], spec["grid"], scoring=SCORING, refit=False, cv=cv,
                                  n_jobs=spec["n_jobs"])
            search.fit(data.X_tune, data.y_tune)
            duration = time.time() - start
            res = pd.DataFrame(search.cv_results_)
            res["methode"] = [imbalance_method(p) for p in res["params"]]
            best = choose_best(res, n_splits=config.cv_folds)
            chosen_params[name] = res.loc[best, "params"]

            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params({"modele": name, **readable_params(chosen_params[name])})
                mlflow.log_metrics({
                    "cv_cout_metier": -res.loc[best, "mean_test_cout_metier"],
                    "cv_cout_metier_std": res.loc[best, "std_test_cout_metier"],
                    "cv_auc": res.loc[best, "mean_test_auc"],
                    "cv_accuracy": res.loc[best, "mean_test_accuracy"],
                    "temps_entrainement_s": res.loc[best, "mean_fit_time"],
                    "temps_recherche_s": duration,
                })
                for i, params in enumerate(res["params"]):  # every trial, for traceability
                    with mlflow.start_run(run_name=f"{name} – essai {i + 1}", nested=True):
                        mlflow.log_params({"modele": name, **readable_params(params)})
                        mlflow.log_metrics({"cv_cout_metier": -res.loc[i, "mean_test_cout_metier"],
                                            "cv_auc": res.loc[i, "mean_test_auc"],
                                            "cv_accuracy": res.loc[i, "mean_test_accuracy"],
                                            "temps_entrainement_s": res.loc[i, "mean_fit_time"]})

            rows.append({"Modèle": name, "Coût métier (CV)": -res.loc[best, "mean_test_cout_metier"],
                         "± écart-type": res.loc[best, "std_test_cout_metier"],
                         "AUC (CV)": res.loc[best, "mean_test_auc"],
                         "Accuracy (CV, seuil 0,5)": res.loc[best, "mean_test_accuracy"],
                         "Temps d'entraînement (s)": res.loc[best, "mean_fit_time"], "Essais": len(res),
                         "Méthode retenue": res.loc[best, "methode"]})
            for method, grp in res.groupby("methode"):  # best cost of each imbalance method
                imbalance_rows.append({"Modèle": name, "Méthode": method,
                                       "Meilleur coût métier (CV)": -grp["mean_test_cout_metier"].max(),
                                       "AUC correspondante": grp.loc[grp["mean_test_cout_metier"].idxmax(),
                                                                     "mean_test_auc"]})
            log(f"  {name:25s} coût {rows[-1]['Coût métier (CV)']:.4f} "
                f"({rows[-1]['Méthode retenue']}) en {duration:.0f} s")

        comparison = pd.DataFrame(rows).sort_values("Coût métier (CV)").reset_index(drop=True)
        imbalance = pd.DataFrame(imbalance_rows)
        mlflow.log_table(comparison, "comparaison_modeles.json")
        mlflow.log_table(imbalance, "comparaison_desequilibre.json")
        comparison.attrs["run_id"] = run.info.run_id
    return comparison, imbalance, chosen_params


# ----------------------------------------------------------------------------- 3. refinement
def refine_best(data: Datasets, config: TrainingConfig, models: dict, best_name: str, base_params: dict) -> dict:
    """Grid search around the chosen values of the most influential hyperparameters.

    The imbalance method chosen in step 2 is kept.
    """
    grid = {k: [v] for k, v in base_params.items()}
    for key in REFINE.get(best_name, []):
        grid[key] = around(base_params[key])
    if len(grid) == 0 or all(len(v) == 1 for v in grid.values()):
        return base_params  # nothing to refine (e.g. the dummy model)

    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    search = GridSearchCV(clone(models[best_name]["pipe"]), grid, scoring=SCORING, refit="cout_metier", cv=cv,
                          n_jobs=models[best_name]["n_jobs"])
    start = time.time()
    search.fit(data.X_tune, data.y_tune)
    res = pd.DataFrame(search.cv_results_)
    with mlflow.start_run(run_name=f"affinage – {best_name}", tags=config.extra_tags):
        mlflow.log_params({"modele": best_name, **readable_params(search.best_params_)})
        mlflow.log_metrics({"cv_cout_metier": -search.best_score_,
                            "cv_auc": res.loc[search.best_index_, "mean_test_auc"],
                            "temps_recherche_s": time.time() - start})
    log(f"  paramètres retenus : {readable_params(search.best_params_)} | coût (CV) {-search.best_score_:.4f}")
    return search.best_params_


# ----------------------------------------------------------------------------- 4. final model
def evaluate(y_true, proba, threshold: float) -> dict:
    """Test-set metrics for one threshold."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"Coût métier": (FN_COST * fn + FP_COST * fp) / len(pred), "AUC": roc_auc_score(y_true, proba),
            "Accuracy": accuracy_score(y_true, pred), "Rappel des défauts": tp / max(tp + fn, 1),
            "Taux de refus": pred.mean(), "VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp)}


def fit_final(data: Datasets, config: TrainingConfig, pipe, params: dict) -> dict:
    """Threshold on out-of-fold predictions, final fit on the whole training set, test evaluation.

    Returns a dict with the inference model (SMOTE removed), the threshold and the metrics.
    """
    final_pipe = clone(pipe).set_params(**params)
    start = time.time()
    # Out-of-fold probabilities: each training client is predicted by a model that has not seen it
    oof_proba = cross_val_predict(
        final_pipe, data.X_train, data.y_train, method="predict_proba",
        cv=StratifiedKFold(n_splits=config.oof_folds, shuffle=True, random_state=config.random_state),
        n_jobs=2)[:, 1]
    threshold, oof_cost = best_threshold(data.y_train, oof_proba)

    final_pipe.fit(data.X_train, data.y_train)
    train_time = time.time() - start
    proba_test = final_pipe.predict_proba(data.X_test)[:, 1]
    proba_train = final_pipe.predict_proba(data.X_train)[:, 1]

    evaluation = pd.DataFrame([{"Seuil": "Seuil par défaut (0,5)", **evaluate(data.y_test, proba_test, 0.5)},
                               {"Seuil": f"Seuil métier ({threshold:.2f})",
                                **evaluate(data.y_test, proba_test, threshold)}])
    business = evaluation.iloc[1]
    auc_train = roc_auc_score(data.y_train, proba_train)

    # SMOTE is only useful for training: the model served by the API does not contain it
    inference_model = SkPipeline([(n, s) for n, s in final_pipe.steps if n != "sampling"])
    assert np.allclose(inference_model.predict_proba(data.X_test)[:, 1], proba_test)

    return {
        "model": inference_model, "threshold": threshold, "evaluation": evaluation,
        "oof_proba": oof_proba, "proba_test": proba_test,
        "metrics": {"test_cout_metier": float(business["Coût métier"]), "test_auc": float(business["AUC"]),
                    "test_accuracy": float(business["Accuracy"]),
                    "test_rappel_defauts": float(business["Rappel des défauts"]),
                    "test_taux_refus": float(business["Taux de refus"]),
                    "train_auc": float(auc_train), "oof_cout_metier": oof_cost, "seuil": threshold,
                    "temps_entrainement_final_s": train_time},
    }


def evaluation_figure(data: Datasets, final: dict, path: Path) -> Path | None:
    """Save the business cost curve and the confusion matrix (skipped if matplotlib is missing)."""
    try:
        import matplotlib

        matplotlib.use("Agg")  # no window: the figure is only written to a file
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    threshold = final["threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(THRESHOLDS, cost_curve(data.y_train, final["oof_proba"]), label="Hors-pli (entraînement)")
    axes[0].plot(THRESHOLDS, cost_curve(data.y_test, final["proba_test"]), label="Test", ls="--")
    axes[0].axvline(threshold, color="black", ls=":", label=f"Seuil retenu ({threshold:.2f})")
    axes[0].set(xlabel="Seuil de décision", ylabel="Coût métier moyen par client", title="Coût métier selon le seuil")
    axes[0].legend()
    cm = confusion_matrix(data.y_test, (final["proba_test"] >= threshold).astype(int), labels=[0, 1])
    axes[1].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        axes[1].text(j, i, f"{v}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Accordé", "Refusé"],
                yticklabels=["Bon client", "Défaut"], xlabel="Décision du modèle", ylabel="Réalité",
                title=f"Matrice de confusion (test, seuil {threshold:.2f})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- 5. registry
def register(data: Datasets, config: TrainingConfig, best_name: str, params: dict, final: dict) -> dict:
    """Log the final model, register it as a new version and give it its alias."""
    model = final["model"]
    with mlflow.start_run(run_name="modele-final", tags=config.extra_tags) as run:
        mlflow.log_params({"modele": best_name, **readable_params(params), "n_entrainement": len(data.X_train),
                           "promotion": config.promote})
        mlflow.log_metrics(final["metrics"])
        mlflow.log_table(final["evaluation"], "evaluation_test.json")
        with tempfile.TemporaryDirectory() as tmp:
            figure = evaluation_figure(data, final, Path(tmp) / "evaluation_modele_final.png")
            if figure is not None:
                mlflow.log_artifact(str(figure))
        sample = data.X_test.head(100)
        signature = infer_signature(sample, model.predict_proba(sample)[:, 1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # MLflow warns about optional features (pip requirements...)
            # Readable name of the logged model (MLflow still stores it under an internal id m-...)
            slug = f"{best_name}-{readable_params(params)['desequilibre']}".lower().replace(" ", "-")
            info = mlflow.sklearn.log_model(model, name=f"credit-scoring-{slug}", signature=signature,
                                            input_example=data.X_test.head(3),
                                            registered_model_name=config.registered_model,
                                            skops_trusted_types=SKOPS_TRUSTED_TYPES)
    version = info.registered_model_version
    client = MlflowClient()
    name = config.registered_model
    client.set_registered_model_alias(name, config.alias, version)
    # Provenance: which code and which data produced this version
    tags = {"seuil": f"{final['threshold']:.2f}", "git_commit": versions.git_commit(),
            "donnees_empreinte": versions.file_fingerprint(Path(config.train_path)), "origine": "pipeline"}
    for key, value in tags.items():
        client.set_model_version_tag(name, version, key, value)

    # What changed compared with the previous version (the highest number below this one)
    new = versions.version_info(client, name, version)
    older = [v for v in versions.list_versions(client, name) if v["version"] < int(version)]
    previous = older[-1] if older else None
    changes = versions.diff_versions(previous, new)
    client.update_model_version(name, version, description=versions.describe(new, previous))
    client.set_model_version_tag(name, version, "nom", versions.version_label(new))
    if config.index_dir is not None:  # readable shortcuts in registre/ (aliases may have moved)
        versions.build_index(client, name, Path(config.index_dir))
    return {"version": str(version), "run_id": run.info.run_id, "changes": changes,
            "previous_version": str(previous["version"]) if previous else None,
            "git_commit": tags["git_commit"], "data_fingerprint": tags["donnees_empreinte"]}


# ----------------------------------------------------------------------------- orchestration
def run_training(config: TrainingConfig | None = None) -> dict:
    """Run the whole pipeline and return a summary (model, threshold, metrics, MLflow version, files)."""
    config = config or TrainingConfig()
    warnings.filterwarnings("ignore", category=UserWarning)
    start = time.time()
    setup_mlflow(config)
    models = build_models(config)

    log(f"1/6 Données : {config.train_path}{' (mode rapide)' if config.quick else ''}")
    X, y = load_features(config)
    data = split(X, y, config)
    new_clients = pd.read_parquet(config.new_clients_path) if config.new_clients_path else None
    leakage = leakage_report(data, new_clients)
    log(f"  {len(data.feature_names)} variables | entraînement {len(data.X_train)} | test {len(data.X_test)} | "
        f"recherche {len(data.X_tune)} | taux de défaut {y.mean():.2%}")
    log(f"  fuite de données : corrélation max {leakage['max_abs_corr']:.3f}, "
        f"suspectes {leakage['suspects'] or 'aucune'}, absentes {leakage['missing_for_new_clients'] or 'aucune'}")
    if leakage["missing_for_new_clients"]:
        raise ValueError(f"Variables absentes des nouveaux clients : {leakage['missing_for_new_clients'][:10]}")

    log(f"2/6 Comparaison de {len(models)} algorithmes (SMOTE et pondération, CV {config.cv_folds} plis)")
    comparison, imbalance, chosen = compare_models(data, config, models)
    candidates = comparison.loc[comparison["Modèle"] != DUMMY, "Modèle"]
    best_name = candidates.iloc[0] if len(candidates) else comparison["Modèle"].iloc[0]
    log(f"  meilleur algorithme : {best_name}")

    log("3/6 Affinage des hyperparamètres")
    params = refine_best(data, config, models, best_name, chosen[best_name])

    log(f"4/6 Seuil (prédictions hors-pli, {config.oof_folds} plis), modèle final et évaluation sur le test")
    final = fit_final(data, config, models[best_name]["pipe"], params)
    m = final["metrics"]
    log(f"  seuil {final['threshold']:.2f} | coût test {m['test_cout_metier']:.3f} | AUC test {m['test_auc']:.3f} "
        f"| rappel des défauts {m['test_rappel_defauts']:.0%} | taux de refus {m['test_taux_refus']:.0%}")

    log(f"5/6 Registre MLflow : {config.registered_model}, alias « {config.alias} »")
    registry = register(data, config, best_name, params, final)
    log(f"  version {registry['version']} (précédente : {registry['previous_version'] or 'aucune'})")
    for change in registry["changes"]:
        log(f"    - {change}")

    output_dir = config.resolved_output_dir
    log(f"6/6 Export pour l'API : {output_dir}")
    # Reload from the registry: what is exported is exactly what was registered
    served = mlflow.sklearn.load_model(f"models:/{config.registered_model}@{config.alias}")
    assert np.allclose(served.predict_proba(data.X_test)[:, 1], final["proba_test"]), "Le modèle du registre diffère"
    business = final["evaluation"].iloc[1]
    export.save_model(served, {
        "model_name": best_name,
        "best_params": {k: (v if isinstance(v, (int, float, str)) or v is None else str(v))
                        for k, v in readable_params(params).items()},
        "threshold": final["threshold"], "fn_cost": FN_COST, "fp_cost": FP_COST,
        "features": data.feature_names,
        "test_metrics": {"auc": float(business["AUC"]), "accuracy": float(business["Accuracy"]),
                         "business_cost": float(business["Coût métier"]),
                         "recall_defaults": float(business["Rappel des défauts"])},
        "trained_on": f"{len(data.X_train)} clients ({1 - config.test_size:.0%} de application_train)",
        "mlflow": {"registered_model": config.registered_model, "version": registry["version"],
                   "alias": config.alias, "run_id": registry["run_id"],
                   "previous_version": registry["previous_version"], "changes": registry["changes"],
                   "git_commit": registry["git_commit"], "data_fingerprint": registry["data_fingerprint"]},
    }, output_dir)
    n_clients = 0
    if new_clients is not None and config.raw_new_clients_csv:
        n_clients = export.save_clients(new_clients, Path(config.raw_new_clients_csv), data.feature_names,
                                        output_dir, config.n_clients, config.random_state)
    log(f"  {n_clients} clients exportés | terminé en {time.time() - start:.0f} s")

    return {"best_name": best_name, "params": readable_params(params), "threshold": final["threshold"],
            "metrics": m, "comparison": comparison, "imbalance": imbalance, "version": registry["version"],
            "alias": config.alias, "output_dir": output_dir, "n_clients": n_clients, "leakage": leakage,
            "previous_version": registry["previous_version"], "changes": registry["changes"]}
