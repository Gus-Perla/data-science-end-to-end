"""Trae los datos crudos del proyecto a data/raw/.

    cd psets/proyecto/ingesta && python traer_datos.py

Fuente: el dataset publico de fallas de SSD de Alibaba (Alibaba Cloud,
"SSD failure dataset", 2018-2019), con dos tablas:

- ssd_failure_tag.csv: un registro por disco que fallo, con el momento de la
  falla, la aplicacion, la ubicacion (nodo, rack, sala) y los atributos SMART
  del disco al fallar.
- location_info_of_ssd.csv: un registro por cada disco de la flota (fallado o
  no), con su modelo, su aplicacion, su rack, su nodo y su slot.

En este repositorio los dos archivos llegaron comprimidos en
laboratorios/semana-08-sesion-02/plantilla-eda/. Este script los descomprime
en data/raw/ sin modificarlos.
"""

import pathlib
import zipfile

ORIGEN = pathlib.Path(__file__).resolve().parents[3] / "laboratorios" / "semana-08-sesion-02" / "plantilla-eda"
DESTINO = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
ARCHIVOS = ["ssd_failure_tag.csv", "location_info_of_ssd.csv"]

DESTINO.mkdir(parents=True, exist_ok=True)
for nombre in ARCHIVOS:
    with zipfile.ZipFile(ORIGEN / f"{nombre}.zip") as comprimido:
        # El zip trae tambien una carpeta __MACOSX de metadatos: se ignora.
        miembro = next(m for m in comprimido.namelist() if m.endswith(nombre) and "__MACOSX" not in m)
        (DESTINO / nombre).write_bytes(comprimido.read(miembro))
    print(f"{nombre}: {(DESTINO / nombre).stat().st_size / 1e6:.1f} MB en {DESTINO / nombre}")
