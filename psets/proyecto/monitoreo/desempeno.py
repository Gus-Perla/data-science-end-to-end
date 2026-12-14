"""El desempeno del modelo en produccion: une cada prediccion registrada por
el servicio (monitoreo/predicciones.jsonl) con las fallas reales
(data/raw/ssd_failure_tag.csv), tal como se conocen a la fecha HOY.

Desde psets/proyecto/:

    python -m monitoreo.desempeno               # hoy: 2020-01-01, el semestre ya termino
    python -m monitoreo.desempeno 2019-10-01    # a mitad del semestre

La verdad llega tarde: un disco que se predijo el 1 de julio puede fallar
hasta el 31 de diciembre. Mientras tanto, el reporte separa:
- lo que se sabe el mismo dia: discos puntuados y tasa de discos marcados;
- lo que se va sabiendo cada mes: cuantas fallas ocurrieron y cuantas el
  modelo habia marcado (el recall hasta ese mes);
- el desempeno completo (AP y recall), solo cuando el semestre termino.
"""

import pathlib
import sys

import pandas as pd
from sklearn.metrics import average_precision_score

RAIZ = pathlib.Path(__file__).resolve().parents[1]
HOY = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2020-01-01")
RECALL_REFERENCIA = 0.429   # recall en prueba con el umbral 0.015 (modelado/validacion_proyecto.ipynb)
AP_REFERENCIA = 0.054
COSTO_FALLA_NO_ANTICIPADA = 500   # supuestos de docs/decision_modelo.md
COSTO_ACCION_PREVENTIVA = 10

predicciones = pd.read_json(RAIZ / "monitoreo" / "predicciones.jsonl", lines=True, dtype={"version_modelo": str})
fallas = pd.read_csv(RAIZ / "data" / "raw" / "ssd_failure_tag.csv", usecols=["model", "disk_id", "failure_time"])
fallas["id_disco"] = fallas["model"] + "-" + fallas["disk_id"].astype(str)
fallas["failure_time"] = pd.to_datetime(fallas["failure_time"])
fallas = fallas[fallas["failure_time"] < HOY]

unidos = predicciones.merge(fallas[["id_disco", "failure_time"]], on="id_disco", how="left")
unidos["corte"] = pd.to_datetime(unidos["corte"])
fin = unidos["corte"] + pd.DateOffset(months=6)
unidos["fallo"] = (unidos["failure_time"] >= unidos["corte"]) & (unidos["failure_time"] < fin)
unidos["mes_falla"] = unidos["failure_time"].dt.to_period("M").where(unidos["fallo"])

print(f"Al {HOY:%Y-%m-%d}:")
lote = unidos.groupby(["corte", "version_modelo"]).agg(
    discos=("id_prediccion", "size"),
    tasa_marcados=("revisar", "mean"),
    probabilidad_media=("probabilidad_falla", "mean"),
    fallas_conocidas=("fallo", "sum"),
)
lote["semestre_completo"] = [corte + pd.DateOffset(months=6) <= HOY for corte, _ in lote.index]
print("\nPor lote (corte y version):")
print(lote.round(4).to_string())

por_mes = unidos[unidos["fallo"]].groupby(["version_modelo", "mes_falla"]).agg(
    fallas=("fallo", "size"), marcadas=("revisar", "sum"))
por_mes["recall_del_mes"] = (por_mes["marcadas"] / por_mes["fallas"]).round(3)
por_mes["recall_acumulado"] = (por_mes.groupby(level=0)["marcadas"].cumsum()
                               / por_mes.groupby(level=0)["fallas"].cumsum()).round(3)
print("\nFallas que van llegando, por mes:")
print(por_mes.to_string())

print()
for (corte, version), grupo in unidos.groupby(["corte", "version_modelo"]):
    if corte + pd.DateOffset(months=6) > HOY:
        print(f"Lote {corte:%Y-%m-%d}, version {version}: semestre incompleto, el recall y la AP todavia no son definitivos.")
        continue
    ap = average_precision_score(grupo["fallo"], grupo["probabilidad_falla"])
    recall = grupo.loc[grupo["fallo"], "revisar"].mean()
    no_anticipadas = int((grupo["fallo"] & ~grupo["revisar"]).sum())
    acciones_de_mas = int((~grupo["fallo"] & grupo["revisar"]).sum())
    costo = no_anticipadas * COSTO_FALLA_NO_ANTICIPADA + acciones_de_mas * COSTO_ACCION_PREVENTIVA
    sin_modelo = int(grupo["fallo"].sum()) * COSTO_FALLA_NO_ANTICIPADA
    print(f"Lote {corte:%Y-%m-%d}, version {version}: AP {ap:.4f} (referencia {AP_REFERENCIA}), "
          f"recall con el umbral {recall:.3f} (referencia {RECALL_REFERENCIA}), {int(grupo['fallo'].sum())} fallas")
    print(f"  Costo de los errores: {costo} dolares con el modelo, {sin_modelo} sin hacer nada "
          f"(ahorro {sin_modelo - costo})")
