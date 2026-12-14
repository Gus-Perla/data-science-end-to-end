"""Pone el alias "produccion" en una version de "fallas-ssd".

Desde psets/proyecto/:

    python -m servicio.promover 1

Mover el alias es todo lo que hace falta para cambiar de version o volver a
la anterior; despues hay que volver a exportar (python -m
servicio.exportar_modelo) y reconstruir la imagen del servicio.
"""

import logging
import sys

from mlflow import MlflowClient

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "fallas-ssd"
ALIAS = "produccion"

version = sys.argv[1]
cliente = MlflowClient()
cliente.set_registered_model_alias(NOMBRE, ALIAS, version)
actual = cliente.get_model_version_by_alias(NOMBRE, ALIAS)
print(f"{NOMBRE}@{ALIAS} es ahora la version {actual.version} (corrida {actual.run_id}, umbral {actual.tags.get('umbral')})")
for v in sorted(cliente.search_model_versions(f"name='{NOMBRE}'"), key=lambda v: int(v.version)):
    alias = ", ".join(cliente.get_model_version(NOMBRE, v.version).aliases) or "-"
    print(f"  version {v.version}: AP {v.tags.get('ap_prueba')}, umbral {v.tags.get('umbral')}, alias {alias}")
