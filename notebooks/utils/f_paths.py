# notebooks/utils/paths.py
from pathlib import Path
import os

# Racine du projet : 2 niveaux au-dessus de ce fichier → project/
# parents[0] = .../utils, parents[1] = .../notebooks, parents[2] = .../project
DEFAULT_ROOT = Path(__file__).resolve().parents[2]

# Permettre un override via variable d'env si besoin
ROOT = Path(os.getenv("PROJECT_ROOT", DEFAULT_ROOT))

# Dossiers utiles
PATH_DIR = ROOT / "data"
PATH_INPUT = PATH_DIR / "input"
PATH_IMAGE = PATH_DIR / "image"

# (optionnel) créer les dossiers si absents
for d in [PATH_DIR, PATH_INPUT, PATH_IMAGE]:
    d.mkdir(parents=True, exist_ok=True)
