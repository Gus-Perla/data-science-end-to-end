"""Simula el semestre que empieza el 2019-07-01: manda al servicio una muestra
de los discos de ese corte, como los mandaria el proceso por lotes del inicio
del semestre, y muestra /metricas y /deriva al final.

Desde psets/proyecto/, con servicio/modelo.joblib ya exportado:

    python -m monitoreo.simular_semestre

Usa TestClient: las peticiones pasan por el servicio completo (middleware,
registro y monitor de deriva) sin levantar uvicorn. Borra
monitoreo/predicciones.jsonl antes de empezar. Las fallas reales no se tocan
aqui: desempeno.py las une despues con el registro.
"""

import os
import pathlib

import pandas as pd
from fastapi.testclient import TestClient

RAIZ = pathlib.Path(__file__).resolve().parents[1]
RUTA_REGISTRO = RAIZ / "monitoreo" / "predicciones.jsonl"
DISCOS = 8000
CORTE = "2019-07-01"
CAMPOS = ["id_disco", "corte", "model", "app", "slot_id", "discos_en_nodo", "discos_en_rack",
          "fallas_previas_nodo", "fallas_6m_nodo", "fallas_previas_rack"]

if RUTA_REGISTRO.exists():
    os.remove(RUTA_REGISTRO)

import servicio.api as api  # noqa: E402  (despues de borrar el registro)

cliente = TestClient(api.app)
discos = pd.read_csv(RAIZ / "data" / "processed" / "ssd_semestres.csv")
discos = discos[discos["corte"] == CORTE].sample(DISCOS, random_state=1)
for disco in discos[CAMPOS].to_dict("records"):
    cliente.post("/predecir", json={clave: valor for clave, valor in disco.items() if not pd.isna(valor)})

# Dos peticiones mal formadas, como las de un inventario con un campo faltante.
for _ in range(2):
    cliente.post("/predecir", json={"corte": CORTE, "model": "C1"})

print(f"{DISCOS} discos del corte {CORTE} enviados al servicio (version {api.version_modelo})")
print("Metricas del sistema:", cliente.get("/metricas").json())
print("Deriva:", cliente.get("/deriva").json())
