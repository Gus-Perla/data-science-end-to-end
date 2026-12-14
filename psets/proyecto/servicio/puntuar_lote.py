"""El patron de despliegue del proyecto: prediccion por lotes, una vez por
semestre (ver docs/despliegue.md).

Desde psets/proyecto/, con servicio/modelo.joblib ya exportado:

    python -m servicio.puntuar_lote 2019-07-01

Puntua todos los discos vivos del corte y escribe
monitoreo/lista_<corte>.csv, ordenada del disco mas riesgoso al menos
riesgoso, con la probabilidad, si va a la lista de accion preventiva y la
version del modelo. Usa el mismo modelo, umbral y features que el servicio.
"""

import json
import pathlib
import sys

import joblib
import pandas as pd

from modelado.pipeline_proyecto import RUTA_DATOS, agregar_features, columnas_modelo

CARPETA = pathlib.Path(__file__).resolve().parent


def puntuar(modelo, discos, umbral, version):
    probabilidad = modelo.predict_proba(columnas_modelo(agregar_features(discos)))[:, 1]
    salida = pd.DataFrame({
        "id_disco": discos["id_disco"].to_numpy(),
        "corte": discos["corte"].to_numpy(),
        "probabilidad_falla": probabilidad.round(4),
        "revisar": probabilidad >= umbral,
        "version_modelo": version,
    })
    return salida.sort_values("probabilidad_falla", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    corte = sys.argv[1]
    modelo = joblib.load(CARPETA / "modelo.joblib")
    info = json.loads((CARPETA / "modelo_info.json").read_text())
    discos = pd.read_csv(RUTA_DATOS)
    discos = discos[discos["corte"] == corte]
    lista = puntuar(modelo, discos, info["umbral"], str(info["version"]))
    ruta = CARPETA.parent / "monitoreo" / f"lista_{corte}.csv"
    lista.to_csv(ruta, index=False)
    print(f"Version {info['version']}, umbral {info['umbral']}: {len(lista)} discos puntuados, "
          f"{int(lista['revisar'].sum())} a la lista de accion preventiva, en {ruta}")
    print(lista.head(5).to_string(index=False))
