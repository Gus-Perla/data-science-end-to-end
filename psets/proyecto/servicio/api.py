"""Servicio de prediccion de fallas de SSD.

Recibe un disco como lo conoce el inventario el dia de la prediccion y
responde la probabilidad de que falle en los proximos 6 meses, si va a la
lista de accion preventiva y que version del modelo lo calculo. Las features
derivadas se calculan con agregar_features de modelado/pipeline_proyecto.py,
la misma funcion del entrenamiento.

Desde psets/proyecto/, despues de exportar el modelo
(python -m servicio.exportar_modelo):

    uvicorn servicio.api:app --port 8000

Ademas de /predecir: /salud, /metricas (latencia y errores, Semana 13) y
/deriva (PSI de la ventana actual, Semana 14). Cada prediccion queda en
monitoreo/predicciones.jsonl para unirla despues con las fallas reales.
"""

import json
import os
import pathlib
import time
import uuid
from datetime import date, datetime

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from modelado.pipeline_proyecto import agregar_features, columnas_modelo
from servicio.deriva import MonitorDeDeriva

CARPETA = pathlib.Path(__file__).resolve().parent
RUTA_MODELO = os.environ.get("RUTA_MODELO", str(CARPETA / "modelo.joblib"))
RUTA_INFO = os.environ.get("RUTA_INFO", str(CARPETA / "modelo_info.json"))
RUTA_REFERENCIA = CARPETA / "referencia_deriva.json"
RUTA_REGISTRO = os.environ.get("RUTA_REGISTRO", str(CARPETA.parent / "monitoreo" / "predicciones.jsonl"))

# El modelo se carga una vez, al arrancar. modelo_info.json dice que version
# del registro es y con que umbral se aprobo (exportar_modelo.py lo escribe).
modelo = None
version_modelo = None
umbral = None
if os.path.exists(RUTA_MODELO) and os.path.exists(RUTA_INFO):
    modelo = joblib.load(RUTA_MODELO)
    with open(RUTA_INFO) as archivo:
        info = json.load(archivo)
    version_modelo = str(info["version"])
    umbral = float(info["umbral"])

monitor = None
if RUTA_REFERENCIA.exists():
    with open(RUTA_REFERENCIA) as archivo:
        referencia = json.load(archivo)
    monitor = MonitorDeDeriva(referencia, ventana=referencia["ventana"], umbral=referencia["umbral"])


class Metricas:
    """Una latencia y un codigo por cada peticion a /predecir."""

    def __init__(self):
        self.latencias_ms = []
        self.codigos = []

    def registrar(self, latencia_ms, codigo):
        self.latencias_ms.append(latencia_ms)
        self.codigos.append(codigo)

    def resumen(self):
        p50 = p95 = None
        if self.latencias_ms:
            p50 = round(float(np.percentile(self.latencias_ms, 50)), 2)
            p95 = round(float(np.percentile(self.latencias_ms, 95)), 2)
        return {
            "peticiones": len(self.codigos),
            "errores_validacion": sum(1 for codigo in self.codigos if codigo == 422),
            "errores_servidor": sum(1 for codigo in self.codigos if codigo >= 500),
            "latencia_p50_ms": p50,
            "latencia_p95_ms": p95,
        }


metricas = Metricas()
app = FastAPI(title="Fallas de SSD: prediccion a 6 meses")


@app.middleware("http")
async def medir(request: Request, call_next):
    if request.url.path != "/predecir":
        return await call_next(request)
    inicio = time.perf_counter()
    respuesta = await call_next(request)
    metricas.registrar((time.perf_counter() - inicio) * 1000, respuesta.status_code)
    return respuesta


class Disco(BaseModel):
    """Lo que el inventario sabe de un disco el dia de la prediccion."""
    id_disco: str | None = None
    corte: date
    model: str
    app: str
    slot_id: float | None = Field(default=None, ge=0)
    discos_en_nodo: int = Field(ge=1)
    discos_en_rack: int = Field(ge=1)
    fallas_previas_nodo: int = Field(ge=0)
    fallas_6m_nodo: int = Field(ge=0)
    fallas_previas_rack: int = Field(ge=0)


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo_cargado": modelo is not None, "version_modelo": version_modelo, "umbral": umbral}


@app.get("/metricas")
def ver_metricas():
    return metricas.resumen()


@app.get("/deriva")
def ver_deriva():
    if monitor is None:
        return {"discos_en_ventana": 0, "psi": {}, "alerta": False, "nota": "sin referencia_deriva.json"}
    return monitor.estado()


@app.post("/predecir")
def predecir(disco: Disco):
    datos = agregar_features(pd.DataFrame([disco.model_dump()]))
    probabilidad_exacta = float(modelo.predict_proba(columnas_modelo(datos))[0, 1])
    revisar = probabilidad_exacta >= umbral
    probabilidad = round(probabilidad_exacta, 4)
    id_prediccion = uuid.uuid4().hex

    registro = {
        "id_prediccion": id_prediccion,
        "momento": datetime.now().isoformat(),
        "version_modelo": version_modelo,
        "umbral": umbral,
        **disco.model_dump(mode="json"),
        "probabilidad_falla": probabilidad,
        "revisar": revisar,
    }
    pathlib.Path(RUTA_REGISTRO).parent.mkdir(parents=True, exist_ok=True)
    with open(RUTA_REGISTRO, "a") as archivo:
        archivo.write(json.dumps(registro) + "\n")
    if monitor is not None:
        monitor.registrar(disco.model_dump())

    return {"id_prediccion": id_prediccion, "probabilidad_falla": probabilidad, "revisar": revisar,
            "version_modelo": version_modelo}
