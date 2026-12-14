"""Simulacion de deriva sobre los datos del proyecto (Semana 14, Sesion 1).

Desde psets/proyecto/, con servicio/modelo.joblib ya exportado:

    python -m monitoreo.simular_deriva

Mide el PSI de dos features (model y fallas_previas_rack) en ventanas de
VENTANA discos contra la flota del corte de entrenamiento mas reciente
(2019-01: lo ultimo que vio el modelo), y la AP del modelo en cada ventana, en
cuatro escenarios:

- normal: ventanas al azar del corte de entrenamiento mas reciente (2019-01);
- semestre real: ventanas del corte de prueba (2019-07), que llega despues;
- deriva de datos: renovacion de la flota, con 4 veces mas discos C1;
- deriva conceptual: un problema de firmware hace fallar 3% de los discos A1
  (que casi nunca fallan), sin que cambie ninguna feature.

Escribe monitoreo/deriva_simulacion.csv y la referencia que usa el servicio,
servicio/referencia_deriva.json, con el umbral elegido.
"""

import json
import pathlib

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from modelado.pipeline_proyecto import OBJETIVO, cargar, columnas_modelo
from servicio.deriva import proporciones_categoricas, proporciones_numericas, psi

RAIZ = pathlib.Path(__file__).resolve().parents[1]
VENTANA = 5000
REPETICIONES = 100
CORTES_RACK = [0.5, 2.5, 10.5]   # casillas: 0, 1-2, 3-10, mas de 10 fallas previas en el rack
UMBRAL = 0.10

datos = cargar()
modelo = joblib.load(RAIZ / "servicio" / "modelo.joblib")
entrenamiento = datos[datos["corte"] < "2019-07-01"]
ultimo_entrenamiento = datos[datos["corte"] == "2019-01-01"]
prueba = datos[datos["corte"] == "2019-07-01"]
CATEGORIAS = sorted(entrenamiento["model"].unique())
REF_MODELO = proporciones_categoricas(list(ultimo_entrenamiento["model"]), CATEGORIAS)
REF_RACK = proporciones_numericas(list(ultimo_entrenamiento["fallas_previas_rack"]), CORTES_RACK)


def medir(ventana, con_ap=True):
    # La AP de las ventanas normales no se mide: el corte 2019-01 se uso para
    # entrenar, y el modelo ya conoce esos discos.
    probabilidad = modelo.predict_proba(columnas_modelo(ventana))[:, 1] if con_ap else None
    return {
        "psi_model": psi(REF_MODELO, proporciones_categoricas(list(ventana["model"]), CATEGORIAS)),
        "psi_fallas_rack": psi(REF_RACK, proporciones_numericas(list(ventana["fallas_previas_rack"]), CORTES_RACK)),
        "ap": average_precision_score(ventana[OBJETIVO], probabilidad) if con_ap else np.nan,
        "tasa_fallas": ventana[OBJETIVO].mean(),
    }


def normal(semilla):
    return ultimo_entrenamiento.sample(VENTANA, replace=True, random_state=semilla)


def semestre_real(semilla):
    return prueba.sample(VENTANA, replace=True, random_state=semilla)


def renovacion_flota(semilla, peso=4):
    return prueba.sample(VENTANA, replace=True, weights=np.where(prueba["model"] == "C1", peso, 1), random_state=semilla)


def firmware_a1(semilla, tasa=0.03):
    ventana = prueba.sample(VENTANA, replace=True, random_state=semilla).copy()
    rng = np.random.default_rng(semilla)
    es_a1 = (ventana["model"] == "A1").to_numpy()
    ventana.loc[es_a1 & (rng.random(len(ventana)) < tasa), OBJETIVO] = 1
    return ventana


ESCENARIOS = {
    "normal (2019-01)": normal,
    "semestre real (2019-07)": semestre_real,
    "datos: flota con C1 x4": renovacion_flota,
    "conceptual: firmware A1": firmware_a1,
}

filas = []
for nombre, generar in ESCENARIOS.items():
    for semilla in range(REPETICIONES):
        filas.append({"escenario": nombre, "semilla": semilla, **medir(generar(semilla), con_ap=generar is not normal)})
detalle = pd.DataFrame(filas)
resumen = detalle.groupby("escenario", sort=False).agg(
    psi_model_promedio=("psi_model", "mean"), psi_model_max=("psi_model", "max"),
    psi_rack_promedio=("psi_fallas_rack", "mean"), psi_rack_max=("psi_fallas_rack", "max"),
    ap_promedio=("ap", "mean"), tasa_fallas=("tasa_fallas", "mean"),
).round(4)
alerta = (detalle["psi_model"] > UMBRAL) | (detalle["psi_fallas_rack"] > UMBRAL)
resumen[f"alerta_con_{UMBRAL}"] = alerta.groupby(detalle["escenario"], sort=False).mean().round(2)

umbrales = pd.DataFrame([
    {"umbral": u,
     "falsas_alarmas_normal": ((detalle["psi_model"] > u) | (detalle["psi_fallas_rack"] > u))[detalle["escenario"] == "normal (2019-01)"].mean(),
     "deteccion_flota_c1x4": ((detalle["psi_model"] > u) | (detalle["psi_fallas_rack"] > u))[detalle["escenario"] == "datos: flota con C1 x4"].mean()}
    for u in [0.02, 0.05, 0.10, 0.15, 0.25]
])

pd.set_option("display.width", 200)
print(resumen.to_string())
print()
print(umbrales.to_string(index=False))
resumen.to_csv(RAIZ / "monitoreo" / "deriva_simulacion.csv")

referencia = {
    "ventana": VENTANA,
    "umbral": UMBRAL,
    "model": {"categorias": CATEGORIAS, "proporciones": [round(float(p), 6) for p in REF_MODELO]},
    "fallas_previas_rack": {"cortes": CORTES_RACK, "proporciones": [round(float(p), 6) for p in REF_RACK]},
}
(RAIZ / "servicio" / "referencia_deriva.json").write_text(json.dumps(referencia, indent=2))
print("\nReferencia guardada en servicio/referencia_deriva.json")
