"""Registra una version nueva del modelo "fallas-ssd" en el registro de MLflow.

Desde psets/proyecto/, con MLflow respondiendo (MLFLOW_TRACKING_URI):

    # La corrida que elegi en modelado/experimentos_proyecto.ipynb (sin reentrenar):
    python -m servicio.registrar_modelo --run-id aa92ac4d64ec453d8880ddc9b7b524b4

    # Una variante nueva: entrena, mide y registra.
    python -m servicio.registrar_modelo --learning-rate 0.05 --max-iter 200

Cada version lleva como etiquetas su umbral de decision (elegido por costo en
modelado/validacion_proyecto.ipynb) y su AP en el corte de prueba. Ninguna
version reemplaza a otra.
"""

import argparse
import logging
import time

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import CORTE_PRUEBA, cargar_y_dividir, construir_preparacion, huella

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "fallas-ssd"
EXPERIMENTO = "fallas-ssd"
UMBRAL = 0.015


def entrenar_y_registrar(learning_rate, max_iter):
    X_ent, X_prueba, y_ent, y_prueba = cargar_y_dividir()
    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name=f"gradient boosting lr={learning_rate} iter={max_iter}") as corrida:
        modelo = Pipeline([
            ("preparar", construir_preparacion()),
            ("modelo", HistGradientBoostingClassifier(learning_rate=learning_rate, max_iter=max_iter, random_state=42)),
        ])
        inicio = time.perf_counter()
        modelo.fit(X_ent, y_ent)
        ap = average_precision_score(y_prueba, modelo.predict_proba(X_prueba)[:, 1])
        mlflow.log_params({**modelo.named_steps["modelo"].get_params(), "corte_prueba": CORTE_PRUEBA, "huella_datos": huella()})
        mlflow.log_metrics({"ap_prueba": ap, "segundos": time.perf_counter() - inicio})
        mlflow.sklearn.log_model(modelo, "modelo")
        return corrida.info.run_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", help="registra el modelo de una corrida existente, sin reentrenar")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--max-iter", type=int, default=100)
    argumentos = parser.parse_args()

    run_id = argumentos.run_id or entrenar_y_registrar(argumentos.learning_rate, argumentos.max_iter)
    cliente = MlflowClient()
    ap = cliente.get_run(run_id).data.metrics["ap_prueba"]
    version = mlflow.register_model(f"runs:/{run_id}/modelo", NOMBRE)
    cliente.set_model_version_tag(NOMBRE, version.version, "umbral", str(UMBRAL))
    cliente.set_model_version_tag(NOMBRE, version.version, "ap_prueba", f"{ap:.4f}")
    print(f"Version {version.version} de {NOMBRE}: corrida {run_id}, AP en prueba {ap:.4f}, umbral {UMBRAL}")


if __name__ == "__main__":
    main()
