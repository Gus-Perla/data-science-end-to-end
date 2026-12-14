"""Limpieza: de las dos tablas crudas a la tabla que se modela.

    cd psets/proyecto/calidad && python limpiar.py

Lee data/raw/location_info_of_ssd.csv (la flota) y data/raw/ssd_failure_tag.csv
(las fallas), y escribe data/processed/ssd_semestres.csv.

El problema: al inicio de cada semestre, el equipo de operaciones decide que
discos reemplazar o respaldar de forma preventiva. El modelo predice, para
cada disco que sigue funcionando en esa fecha (el "corte"), si va a fallar en
los 6 meses siguientes.

Cada fila es un disco en un corte. Las columnas solo usan lo que se sabe en la
fecha del corte: el modelo, la aplicacion, la ubicacion y las fallas que ya
ocurrieron antes del corte. Los atributos SMART de ssd_failure_tag.csv NO se
usan: solo existen para los discos que ya fallaron, medidos al fallar (ver el
hallazgo 2 de modelado/explorar_proyecto.ipynb).

Decisiones de limpieza:
- Los cortes son 2018-07-01, 2019-01-01 y 2019-07-01 (las fallas van del
  2018-01-02 al 2019-12-31, y cada corte necesita 6 meses de futuro).
- Un disco que ya fallo antes del corte sale de la poblacion de ese corte.
- Las features de vecindario (discos y fallas por nodo y por rack) se calculan
  con la flota completa, antes de muestrear.
- La tabla final usa una muestra fija del 10% de los discos (semilla 42; el
  mismo disco esta en los tres cortes), para que los modelos entrenen en
  minutos. La tasa de falla de la muestra es la de la flota.
"""

import pathlib

import numpy as np
import pandas as pd

RAIZ = pathlib.Path(__file__).resolve().parents[1]
RUTA_FLOTA = RAIZ / "data" / "raw" / "location_info_of_ssd.csv"
RUTA_FALLAS = RAIZ / "data" / "raw" / "ssd_failure_tag.csv"
RUTA_SALIDA = RAIZ / "data" / "processed" / "ssd_semestres.csv"

CORTES = ["2018-07-01", "2019-01-01", "2019-07-01"]
HORIZONTE_MESES = 6
FRACCION_MUESTRA = 0.10
SEMILLA = 42


def leer():
    flota = pd.read_csv(RUTA_FLOTA)
    fallas = pd.read_csv(RUTA_FALLAS, usecols=["model", "disk_id", "failure_time"])
    fallas["failure_time"] = pd.to_datetime(fallas["failure_time"])
    flota = flota.merge(fallas, on=["model", "disk_id"], how="left", validate="one_to_one")
    flota["id_disco"] = flota["model"] + "-" + flota["disk_id"].astype(str)
    flota["rack_id"] = flota["rack_id"].astype("int64")
    return flota


def tabla_de_corte(flota, corte):
    """Una fila por disco vivo en el corte, con sus features y su objetivo."""
    corte = pd.Timestamp(corte)
    fin = corte + pd.DateOffset(months=HORIZONTE_MESES)
    hace_6m = corte - pd.DateOffset(months=HORIZONTE_MESES)

    fallo_antes = flota["failure_time"] < corte
    flota = flota.assign(
        fallo_antes=fallo_antes,
        fallo_6m_antes=(flota["failure_time"] >= hace_6m) & fallo_antes,
    )
    por_nodo = flota.groupby("node_id").agg(
        discos_en_nodo=("id_disco", "size"),
        fallas_previas_nodo=("fallo_antes", "sum"),
        fallas_6m_nodo=("fallo_6m_antes", "sum"),
    )
    por_rack = flota.groupby("rack_id").agg(
        discos_en_rack=("id_disco", "size"),
        fallas_previas_rack=("fallo_antes", "sum"),
    )
    vivos = flota[~fallo_antes].join(por_nodo, on="node_id").join(por_rack, on="rack_id")
    vivos["corte"] = corte.strftime("%Y-%m-%d")
    vivos["falla_6m"] = ((vivos["failure_time"] >= corte) & (vivos["failure_time"] < fin)).astype(int)
    vivos["fecha_falla"] = vivos["failure_time"].where(vivos["falla_6m"] == 1).dt.strftime("%Y-%m-%d")
    return vivos


def main():
    flota = leer()
    print(f"Flota: {len(flota)} discos, {flota['failure_time'].notna().sum()} fallas "
          f"({flota['failure_time'].min():%Y-%m-%d} a {flota['failure_time'].max():%Y-%m-%d})")
    rng = np.random.default_rng(SEMILLA)
    muestra = set(rng.choice(flota["id_disco"].to_numpy(), size=int(len(flota) * FRACCION_MUESTRA), replace=False))

    columnas = [
        "corte", "id_disco", "model", "app", "slot_id", "node_id", "rack_id",
        "discos_en_nodo", "discos_en_rack", "fallas_previas_nodo", "fallas_6m_nodo",
        "fallas_previas_rack", "falla_6m", "fecha_falla",
    ]
    tablas = []
    for corte in CORTES:
        tabla = tabla_de_corte(flota, corte)
        tabla = tabla[tabla["id_disco"].isin(muestra)][columnas]
        tablas.append(tabla)
        print(f"Corte {corte}: {len(tabla)} discos vivos en la muestra, "
              f"{tabla['falla_6m'].sum()} fallan en 6 meses ({tabla['falla_6m'].mean():.3%})")
    salida = pd.concat(tablas, ignore_index=True)
    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    salida.to_csv(RUTA_SALIDA, index=False)
    print(f"{len(salida)} filas en {RUTA_SALIDA}")


if __name__ == "__main__":
    main()
