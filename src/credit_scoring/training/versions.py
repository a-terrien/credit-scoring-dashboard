"""Model versioning: history of the registered models and changes between versions.

Every model produced by the pipeline (or by notebook 09) is a numbered version of the
MLflow registered model ``credit-scoring-model``: version 1 is the oldest, the highest
number the most recent. For each version this module gathers:

- when it was created and which aliases it carries ("champion", "challenger");
- what it contains: algorithm, hyperparameters, imbalance method, threshold;
- how good it is: test business cost, AUC, recall of defaults;
- where it comes from: training run, Git commit of the code, fingerprint of the data;

and lists what changed compared with the previous version. The pipeline writes this
list into the description of each new version (visible in the MLflow UI).

Command line (from 02_LOCAL_PROJECT):
    poetry run python -m credit_scoring.training.versions            # history, oldest first
    poetry run python -m credit_scoring.training.versions --diff 2 3 # changes from v2 to v3
    poetry run python -m credit_scoring.training.versions --annoter  # name + describe older versions
    poetry run python -m credit_scoring.training.versions --index    # readable shortcuts in registre/
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import unicodedata
from urllib.parse import unquote, urlparse
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
from mlflow import MlflowClient  # noqa: E402

from credit_scoring.training.config import PROJECT_ROOT, TrainingConfig  # noqa: E402

# Run parameters that are bookkeeping, not model settings
NOT_HYPERPARAMETERS = {"modele", "n_entrainement", "promotion"}
# Metrics compared between versions: (MLflow name, label, lower is better?)
METRICS = [("test_cout_metier", "coût métier test", True), ("test_auc", "AUC test", False),
           ("test_rappel_defauts", "rappel des défauts", False)]


# ----------------------------------------------------------------------------- provenance
def git_commit(root: Path = PROJECT_ROOT) -> str:
    """Short hash of the current Git commit, with "+modifs" if there are uncommitted changes."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("+modifs" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def file_fingerprint(path: Path, length: int = 12) -> str:
    """Short SHA-256 of a file: two versions trained on the same data have the same fingerprint."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:length]


# ----------------------------------------------------------------------------- reading the registry
def version_info(client: MlflowClient, model_name: str, version) -> dict:
    """Everything known about one version, from the registry and from its training run.

    Older versions (created before provenance tags existed) simply have no commit / data
    fingerprint; their settings and metrics still come from their training run.
    """
    mv = client.get_model_version(model_name, str(version))
    params, metrics = {}, {}
    if mv.run_id:
        run = client.get_run(mv.run_id)
        params, metrics = dict(run.data.params), dict(run.data.metrics)
    return {
        "version": int(mv.version),
        "created": datetime.fromtimestamp(mv.creation_timestamp / 1000),
        "aliases": sorted(getattr(mv, "aliases", []) or []),
        "model": params.get("modele", "?"),
        "hyperparameters": {k: v for k, v in params.items() if k not in NOT_HYPERPARAMETERS},
        "n_train": params.get("n_entrainement"),
        "threshold": metrics.get("seuil", float(mv.tags["seuil"]) if "seuil" in mv.tags else None),
        "metrics": {name: metrics.get(name) for name, _, _ in METRICS},
        "git_commit": mv.tags.get("git_commit"),
        "data_fingerprint": mv.tags.get("donnees_empreinte"),
        "run_id": mv.run_id,
        "description": mv.description or "",
        "label": mv.tags.get("nom"),
    }


def list_versions(client: MlflowClient, model_name: str) -> list[dict]:
    """All versions of the registered model, oldest first (empty list if the model does not exist)."""
    try:
        found = client.search_model_versions(f"name = '{model_name}'")
    except Exception:  # registry not created yet
        return []
    return [version_info(client, model_name, v.version) for v in sorted(found, key=lambda v: int(v.version))]


# ----------------------------------------------------------------------------- comparing versions
def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "—" if value is None else str(value)


def diff_versions(old: dict | None, new: dict) -> list[str]:
    """Human-readable list of what changed from ``old`` to ``new`` (``old`` None = first version)."""
    if old is None:
        return ["première version enregistrée"]
    changes = []
    if old["model"] != new["model"]:
        changes.append(f"algorithme : {old['model']} → {new['model']}")
    keys = sorted(set(old["hyperparameters"]) | set(new["hyperparameters"]))
    for key in keys:
        a, b = old["hyperparameters"].get(key), new["hyperparameters"].get(key)
        if a != b:
            changes.append(f"{key} : {_fmt(a)} → {_fmt(b)}")
    if old["threshold"] != new["threshold"]:
        changes.append(f"seuil : {_fmt(old['threshold'])} → {_fmt(new['threshold'])}")
    for name, label, lower_is_better in METRICS:
        a, b = old["metrics"].get(name), new["metrics"].get(name)
        if a is not None and b is not None and round(a, 4) != round(b, 4):
            better = (b < a) == lower_is_better
            changes.append(f"{label} : {a:.4f} → {b:.4f} ({b - a:+.4f}, {'mieux' if better else 'moins bien'})")
    if old["n_train"] != new["n_train"]:
        changes.append(f"clients d'entraînement : {_fmt(old['n_train'])} → {_fmt(new['n_train'])}")
    if old["data_fingerprint"] and new["data_fingerprint"] and old["data_fingerprint"] != new["data_fingerprint"]:
        changes.append(f"données : {old['data_fingerprint']} → {new['data_fingerprint']} (nouvelles données)")
    if old["git_commit"] and new["git_commit"] and old["git_commit"] != new["git_commit"]:
        changes.append(f"code : commit {old['git_commit']} → {new['git_commit']}")
    return changes or ["aucun changement de réglages ni de résultats (réentraînement à l'identique)"]


def describe(new: dict, old: dict | None) -> str:
    """Markdown description stored on a version in the registry (visible in the MLflow UI)."""
    header = f"Version {new['version']}" + (f", après la version {old['version']}" if old else "")
    lines = [f"**{header}** · {new['model']} · seuil {_fmt(new['threshold'])}", "", "Changements :"]
    lines += [f"- {c}" for c in diff_versions(old, new)]
    provenance = [f"commit `{new['git_commit']}`" if new["git_commit"] else None,
                  f"données `{new['data_fingerprint']}`" if new["data_fingerprint"] else None]
    if any(provenance):
        lines += ["", "Provenance : " + ", ".join(p for p in provenance if p)]
    return "\n".join(lines)


def version_label(info: dict) -> str:
    """Readable name of a version, e.g. "v3 · HistGradientBoosting · pondération · seuil 0.50"."""
    method = info["hyperparameters"].get("desequilibre", "")
    method = {"Pondération des classes": "pondération", "SMOTE": "SMOTE"}.get(method, method.lower() or "?")
    threshold = f"seuil {info['threshold']:.2f}" if info["threshold"] is not None else "seuil ?"
    return f"v{info['version']} · {info['model']} · {method} · {threshold}"


def annotate(client: MlflowClient, model_name: str, overwrite: bool = False) -> list[str]:
    """Give every version a readable name (tag "nom") and a description of its changes.

    Used once for the versions created before this module existed (notebook 09); the
    pipeline annotates new versions itself. Existing descriptions are kept unless ``overwrite``.
    Returns the names of the versions that were annotated.
    """
    done, previous = [], None
    for info in list_versions(client, model_name):
        label = version_label(info)
        client.set_model_version_tag(model_name, str(info["version"]), "nom", label)
        if overwrite or not info["description"]:
            client.update_model_version(model_name, str(info["version"]), description=describe(info, previous))
        done.append(label)
        previous = info
    return done


# ----------------------------------------------------------------------------- readable index
INDEX_DIR = PROJECT_ROOT / "registre"


def folder_name(info: dict) -> str:
    """Folder-safe readable name, e.g. "v3_CHAMPION_HistGradientBoosting_ponderation_seuil-0.50"."""
    method = info["hyperparameters"].get("desequilibre", "")
    method = {"Pondération des classes": "ponderation", "SMOTE": "SMOTE"}.get(method, method or "inconnu")
    parts = [f"v{info['version']}"] + [a.upper() for a in info["aliases"]] + [info["model"], method]
    if info["threshold"] is not None:
        parts.append(f"seuil-{info['threshold']:.2f}")
    ascii_name = unicodedata.normalize("NFKD", "_".join(parts)).encode("ascii", "ignore").decode()  # é -> e
    return re.sub(r"[^A-Za-z0-9._-]+", "-", ascii_name)


def local_folder(client: MlflowClient, model_name: str, version) -> Path | None:
    """Local folder where MLflow stores the files of a version (None if it is not on this disk)."""
    uri = client.get_model_version_download_uri(model_name, str(version))
    parsed = urlparse(uri)
    if parsed.scheme not in ("", "file"):
        return None
    path = Path(unquote(parsed.path))
    return path.parent if path.name == "artifacts" else path


def build_index(client: MlflowClient, model_name: str, index_dir: Path = INDEX_DIR) -> list[str]:
    """(Re)create ``index_dir`` with one readable shortcut (symbolic link) per version.

    MLflow names its folders with random ids (``mlartifacts/models/m-...``) and must keep
    them: the database finds the files by their exact path. The shortcuts only add readable
    names next to them; nothing in MLflow is changed. A ``LISEZMOI.md`` table is written too.
    Returns the names of the shortcuts created.
    """
    index_dir.mkdir(parents=True, exist_ok=True)
    for old in index_dir.iterdir():  # remove the previous shortcuts only (never real folders)
        if old.is_symlink() or old.name == "LISEZMOI.md":
            old.unlink()
    rows, names = [], []
    for info in reversed(list_versions(client, model_name)):  # newest first
        name = folder_name(info)
        target = local_folder(client, model_name, info["version"])
        if target is not None and target.exists():
            (index_dir / name).symlink_to(os.path.relpath(target, index_dir), target_is_directory=True)
            names.append(name)
        cost = info["metrics"].get("test_cout_metier")
        rows.append(f"| {info['version']} | {', '.join(info['aliases']) or '—'} | {info['created']:%Y-%m-%d %H:%M} | "
                    f"{name} | {_fmt(cost)} | `{target.name if target else '?'}` |")
    (index_dir / "LISEZMOI.md").write_text(
        f"# Versions du modèle « {model_name} »\n\n"
        "Raccourcis vers les dossiers que MLflow nomme avec des identifiants aléatoires "
        "(`mlartifacts/models/m-...`). Généré par `python -m credit_scoring.training.versions --index` ; "
        "ne pas modifier à la main.\n\n"
        "| Version | Alias | Créée le | Raccourci | Coût test | Dossier MLflow |\n|---|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n", encoding="utf-8")
    return names


# ----------------------------------------------------------------------------- command line
def history_table(versions: list[dict]) -> str:
    """Text table of the versions, oldest first."""
    head = (f"{'Version':>7}  {'Créée le':16}  {'Alias':18}  {'Modèle':22}  {'Seuil':>5}  {'Coût':>6}  "
            f"{'AUC':>6}  Commit")
    rows = [head, "-" * len(head)]
    for v in versions:
        rows.append(f"{v['version']:>7}  {v['created']:%Y-%m-%d %H:%M}  {', '.join(v['aliases']) or '—':18}  "
                    f"{v['model'][:22]:22}  {_fmt(v['threshold']):>5}  {_fmt(v['metrics']['test_cout_metier']):>6}  "
                    f"{_fmt(v['metrics']['test_auc']):>6}  {v['git_commit'] or '—'}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> str:
    """Print the version history, or the changes between two versions."""
    default = TrainingConfig()
    parser = argparse.ArgumentParser(prog="python -m credit_scoring.training.versions",
                                     description="Historique des versions du modèle et changements entre versions.")
    parser.add_argument("--tracking-uri", default=default.tracking_uri, help="base MLflow")
    parser.add_argument("--registered-model", default=default.registered_model, help="nom du modèle dans le registre")
    parser.add_argument("--diff", nargs=2, type=int, metavar=("ANCIENNE", "NOUVELLE"),
                        help="changements entre deux versions")
    parser.add_argument("--annoter", action="store_true",
                        help="donne un nom lisible et une description des changements à chaque version")
    parser.add_argument("--index", action="store_true",
                        help="crée registre/ : un raccourci au nom lisible vers le dossier de chaque version")
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    client = MlflowClient(tracking_uri=args.tracking_uri)
    if args.index:
        names = build_index(client, args.registered_model, args.index_dir)
        out = f"{args.index_dir} :\n" + "\n".join(f"  {n}/" for n in names)
    elif args.annoter:
        out = "Versions annotées :\n" + "\n".join(f"  - {label}" for label in annotate(client, args.registered_model))
    elif args.diff:
        old, new = (version_info(client, args.registered_model, v) for v in args.diff)
        out = f"Version {old['version']} → version {new['version']} :\n" + \
              "\n".join(f"  - {c}" for c in diff_versions(old, new))
    else:
        versions = list_versions(client, args.registered_model)
        if not versions:
            out = f"Aucune version enregistrée pour « {args.registered_model} »."
        else:
            out = history_table(versions)
            out += (f"\n\nPlus ancienne : version {versions[0]['version']} · "
                    f"plus récente : version {versions[-1]['version']}")
            for old, new in zip([None] + versions[:-1], versions):
                out += f"\n\nVersion {new['version']} :\n" + "\n".join(f"  - {c}" for c in diff_versions(old, new))
    print(out)
    return out


if __name__ == "__main__":
    main()
