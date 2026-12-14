"""Exporta la version con el alias "produccion" de "fallas-ssd" a archivos
que el contenedor del servicio lleva adentro (no necesita llegar a MLflow).

Desde psets/proyecto/:

    python -m servicio.exportar_modelo

Escribe servicio/modelo.joblib (no se sube a git: se regenera con este
script), servicio/modelo_version.txt y servicio/modelo_info.json (version,
umbral y corrida).
"""

import json
import logging
import pathlib

import joblib
import mlflow.sklearn
from mlflow import MlflowClient

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "fallas-ssd"
ALIAS = "produccion"
CARPETA = pathlib.Path(__file__).resolve().parent

version = MlflowClient().get_model_version_by_alias(NOMBRE, ALIAS)
modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE}@{ALIAS}")
joblib.dump(modelo, CARPETA / "modelo.joblib")
(CARPETA / "modelo_version.txt").write_text(str(version.version))
info = {"nombre": NOMBRE, "version": version.version, "umbral": float(version.tags["umbral"]), "run_id": version.run_id}
(CARPETA / "modelo_info.json").write_text(json.dumps(info, indent=2))
print(f"Exportada la version {version.version} ({version.run_id}), umbral {info['umbral']}, a {CARPETA / 'modelo.joblib'}")
