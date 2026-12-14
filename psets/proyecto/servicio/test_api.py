"""Pruebas del servicio. Desde la raiz del repositorio:

    pytest psets/proyecto -v

No usan servicio/modelo.joblib (en GitHub Actions no existe) ni el registro
de MLflow: reemplazan el modelo por uno pequeno que responde siempre la
proporcion de fallas con que se entreno (1 de 4), con una version inventada,
y escriben el registro de predicciones en una carpeta temporal.
"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

import servicio.api as api
from modelado.pipeline_proyecto import agregar_features, columnas_modelo, construir_preparacion
from servicio.deriva import MonitorDeDeriva

DISCO = {
    "id_disco": "C1-1234",
    "corte": "2019-07-01",
    "model": "C1",
    "app": "WSM",
    "slot_id": 3,
    "discos_en_nodo": 16,
    "discos_en_rack": 120,
    "fallas_previas_nodo": 2,
    "fallas_6m_nodo": 1,
    "fallas_previas_rack": 9,
}

REFERENCIA = {
    "model": {"categorias": ["A1", "C1"], "proporciones": [0.5, 0.5]},
    "fallas_previas_rack": {"cortes": [0.5, 2.5, 10.5], "proporciones": [0.7, 0.1, 0.1, 0.1]},
}


@pytest.fixture
def cliente(tmp_path):
    discos = agregar_features(pd.DataFrame([DISCO] * 4))
    modelo = Pipeline([("preparar", construir_preparacion()), ("modelo", DummyClassifier(strategy="prior"))])
    api.modelo = modelo.fit(columnas_modelo(discos), [1, 0, 0, 0])
    api.version_modelo = "7"
    api.umbral = 0.2
    api.RUTA_REGISTRO = str(tmp_path / "predicciones.jsonl")
    api.metricas = api.Metricas()
    api.monitor = MonitorDeDeriva(REFERENCIA, ventana=4, umbral=0.1)
    return TestClient(api.app)


def test_salud(cliente):
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"estado": "ok", "modelo_cargado": True, "version_modelo": "7", "umbral": 0.2}


def test_prediccion_valida_con_su_version(cliente):
    respuesta = cliente.post("/predecir", json=DISCO)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["probabilidad_falla"] == 0.25
    assert cuerpo["revisar"] is True
    assert cuerpo["version_modelo"] == "7"
    assert len(cuerpo["id_prediccion"]) == 32


def test_disco_sin_modelo_se_rechaza(cliente):
    disco = DISCO.copy()
    disco.pop("model")
    respuesta = cliente.post("/predecir", json=disco)
    assert respuesta.status_code == 422


def test_conteo_negativo_se_rechaza(cliente):
    respuesta = cliente.post("/predecir", json={**DISCO, "fallas_previas_nodo": -1})
    assert respuesta.status_code == 422


def test_cada_prediccion_queda_registrada(cliente):
    respuesta = cliente.post("/predecir", json=DISCO).json()
    with open(api.RUTA_REGISTRO) as archivo:
        lineas = [json.loads(linea) for linea in archivo]
    assert len(lineas) == 1
    assert lineas[0]["id_prediccion"] == respuesta["id_prediccion"]
    assert lineas[0]["id_disco"] == "C1-1234"
    assert lineas[0]["corte"] == "2019-07-01"
    assert lineas[0]["version_modelo"] == "7"
    assert lineas[0]["probabilidad_falla"] == 0.25


def test_metricas_separan_validacion_de_servidor(cliente):
    cliente.post("/predecir", json=DISCO)
    cliente.post("/predecir", json={"model": "C1"})
    resumen = cliente.get("/metricas").json()
    assert resumen["peticiones"] == 2
    assert resumen["errores_validacion"] == 1
    assert resumen["errores_servidor"] == 0
    assert resumen["latencia_p95_ms"] > 0


def test_alerta_de_deriva_con_una_ventana_alejada(cliente):
    # La referencia tiene 50% de discos C1; la ventana, 100%.
    for _ in range(4):
        cliente.post("/predecir", json=DISCO)
    estado = cliente.get("/deriva").json()
    assert estado["discos_en_ventana"] == 4
    assert estado["psi"]["model"] > 0.1
    assert estado["alerta"] is True


def test_sin_alerta_con_la_ventana_incompleta(cliente):
    cliente.post("/predecir", json=DISCO)
    assert cliente.get("/deriva").json()["alerta"] is False
