"""Pruebas de pipeline_proyecto.py. Desde la raiz del repositorio:

    pytest psets/proyecto -v

No leen data/: cada prueba arma sus propios discos escritos a mano, asi
corren igual en GitHub Actions, donde los datos no existen.
"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from pipeline_proyecto import (
    CATEGORICAS, NUMERICAS, OBJETIVO, agregar_features, columnas_modelo, construir_preparacion, dividir,
)


def discos_de_prueba():
    """Cuatro discos en dos cortes: uno sin slot, uno en un nodo grande con
    fallas previas, y dos normales."""
    return pd.DataFrame({
        "corte": ["2019-01-01", "2019-01-01", "2019-07-01", "2019-07-01"],
        "id_disco": ["C1-1", "A1-2", "C1-1", "B3-3"],
        "model": ["C1", "A1", "C1", "B3"],
        "app": ["WSM", "RM", "WSM", "none"],
        "slot_id": [3.0, np.nan, 3.0, 12.0],
        "discos_en_nodo": [16, 2, 16, 4],
        "discos_en_rack": [120, 30, 120, 60],
        "fallas_previas_nodo": [4, 0, 6, 1],
        "fallas_6m_nodo": [2, 0, 2, 1],
        "fallas_previas_rack": [10, 0, 14, 3],
        "falla_6m": [0, 0, 1, 0],
    })


def test_features_calculadas_a_mano():
    datos = agregar_features(discos_de_prueba())
    assert datos["tasa_fallas_nodo"].tolist() == [0.25, 0.0, 0.375, 0.25]
    assert datos["slot_conocido"].tolist() == [1, 0, 1, 1]
    assert datos["nodo_grande"].tolist() == [1, 0, 1, 0]


def test_agregar_features_no_modifica_la_entrada():
    original = discos_de_prueba()
    agregar_features(original)
    assert "tasa_fallas_nodo" not in original.columns


def test_el_objetivo_no_entra_al_modelo():
    columnas = columnas_modelo(agregar_features(discos_de_prueba())).columns
    assert OBJETIVO not in columnas
    assert "fecha_falla" not in columnas
    assert "corte" not in columnas
    assert list(columnas) == NUMERICAS + CATEGORICAS


def test_division_por_fecha_sin_mezclar_cortes():
    datos = agregar_features(discos_de_prueba())
    X_ent, X_prueba, y_ent, y_prueba = dividir(datos, "2019-07-01")
    assert len(X_ent) == 2 and len(X_prueba) == 2
    assert (datos.loc[X_ent.index, "corte"] < "2019-07-01").all()
    assert (datos.loc[X_prueba.index, "corte"] == "2019-07-01").all()


def test_la_preparacion_acepta_un_modelo_de_disco_que_no_vio():
    datos = agregar_features(discos_de_prueba())
    modelo = Pipeline([("preparar", construir_preparacion()), ("modelo", DummyClassifier(strategy="prior"))])
    modelo.fit(columnas_modelo(datos), datos[OBJETIVO])
    nuevo = datos.iloc[[0]].copy()
    nuevo["model"] = "D9"
    nuevo["app"] = "app_nueva"
    probabilidad = modelo.predict_proba(columnas_modelo(nuevo))[:, 1]
    assert probabilidad.shape == (1,)
    assert 0 <= probabilidad[0] <= 1
