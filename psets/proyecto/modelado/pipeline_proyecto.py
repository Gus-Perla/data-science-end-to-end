"""Preparacion de los datos del proyecto de fallas de SSD, lista para produccion.

Las features que decidi en features_proyecto.ipynb viven aqui, dentro de
funciones. Los notebooks de modelos y el servicio importan este archivo en
vez de copiar el codigo:

    from pipeline_proyecto import cargar_y_dividir, construir_preparacion

Para comprobar que corre de principio a fin, sin notebook (desde modelado/):

    python3 pipeline_proyecto.py
"""

import hashlib
import pathlib

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RUTA_DATOS = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed" / "ssd_semestres.csv"

OBJETIVO = "falla_6m"
# Lo que se sabe de cada disco el dia del corte (ver calidad/limpiar.py).
NUMERICAS = [
    "slot_id", "discos_en_nodo", "discos_en_rack",
    "fallas_previas_nodo", "fallas_6m_nodo", "fallas_previas_rack",
    "tasa_fallas_nodo", "slot_conocido", "nodo_grande",
]
CATEGORICAS = ["model", "app"]
YA_LISTAS = []

# Division por fecha: se entrena con los semestres anteriores y se prueba con
# el ultimo, como se usaria el modelo (predecir el semestre siguiente).
CORTE_PRUEBA = "2019-07-01"


def agregar_features(datos):
    """Devuelve una copia con las tres features de features_proyecto.ipynb."""
    datos = datos.copy()
    datos["tasa_fallas_nodo"] = datos["fallas_previas_nodo"] / datos["discos_en_nodo"]
    datos["slot_conocido"] = datos["slot_id"].notna().astype(int)
    datos["nodo_grande"] = (datos["discos_en_nodo"] > 12).astype(int)
    return datos


def columnas_modelo(datos):
    """Las columnas que recibe el modelo, en el orden de la preparacion."""
    return datos[NUMERICAS + CATEGORICAS + YA_LISTAS]


def dividir(datos, corte_prueba=CORTE_PRUEBA):
    """Entrenamiento: los cortes anteriores a corte_prueba. Prueba: ese corte."""
    entrenamiento = datos[datos["corte"] < corte_prueba]
    prueba = datos[datos["corte"] == corte_prueba]
    return (columnas_modelo(entrenamiento), columnas_modelo(prueba),
            entrenamiento[OBJETIVO], prueba[OBJETIVO])


def cargar(ruta=RUTA_DATOS):
    return agregar_features(pd.read_csv(ruta))


def cargar_y_dividir(ruta=RUTA_DATOS):
    return dividir(cargar(ruta))


def huella(ruta=RUTA_DATOS):
    """Los primeros 12 caracteres del MD5 del archivo de datos."""
    with open(ruta, "rb") as archivo:
        return hashlib.md5(archivo.read()).hexdigest()[:12]


def construir_preparacion():
    return ColumnTransformer([
        ("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), NUMERICAS),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAS),
        ("ya_listas", "passthrough", YA_LISTAS),
    ])


# Esto corre con "python3 pipeline_proyecto.py", pero no cuando un
# notebook hace "from pipeline_proyecto import ...".
if __name__ == "__main__":
    X_ent, X_prueba, y_ent, y_prueba = cargar_y_dividir()
    preparacion = construir_preparacion()
    X_ent_listo = preparacion.fit_transform(X_ent)
    X_prueba_listo = preparacion.transform(X_prueba)
    print("Entrenamiento:", X_ent_listo.shape, f"({y_ent.sum()} fallas)",
          "Prueba:", X_prueba_listo.shape, f"({y_prueba.sum()} fallas)")
    print(list(preparacion.get_feature_names_out()))
