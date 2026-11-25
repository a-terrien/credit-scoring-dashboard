# Constantes globales (ex-my_packages/__init__.py)
from .f_paths import PATH_INPUT, PATH_IMAGE  # noqa: F401

# Chaîne terminée par "/" comme dans l'ancien projet : les anciens notebooks
# font `path + "fichier.csv"`.
PATH_DATA = f"{PATH_INPUT}/"
RANDOM_STATE = 42
