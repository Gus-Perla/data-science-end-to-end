# Predicción de fallas de discos SSD para mantenimiento preventivo

Un centro de datos con casi un millón de discos SSD pierde dinero y servicio cada vez que un disco falla sin aviso: hay que reconstruir el arreglo, despertar a un ingeniero de guardia y, en el peor caso, se pierden datos. Este proyecto le da al equipo de operaciones, al inicio de cada semestre, **una lista de los discos con más riesgo de fallar en los 6 meses siguientes**, para respaldarlos y vigilarlos antes de que fallen. El modelo estima esa probabilidad para cada disco que sigue funcionando, con lo que el inventario sabe de él ese día: su modelo, la aplicación que corre, su ubicación y las fallas previas de su servidor y su rack.

**Métrica de éxito:** el costo de los errores del semestre (500 dólares por falla no anticipada, 10 por vigilar un disco que no iba a fallar) tiene que ser menor que no hacer nada; con el umbral de decisión **0.015**, en el semestre de prueba el modelo anticipa el 43% de las fallas y baja ese costo un 30%. La métrica técnica para comparar modelos es la precisión promedio (AP), por ser una clase rara (menos del 1% de los discos falla por semestre).

## Datos

| Fuente | Qué contiene | Cómo se obtiene | Dónde queda |
|---|---|---|---|
| Alibaba Cloud, dataset público de fallas de SSD: tabla de la flota | 965 495 discos: modelo (11 modelos), aplicación, rack, nodo y slot | Comprimido en `laboratorios/semana-08-sesion-02/plantilla-eda/location_info_of_ssd.csv.zip`; lo descomprime `ingesta/traer_datos.py` | `data/raw/location_info_of_ssd.csv` |
| Alibaba Cloud, dataset público de fallas de SSD: tabla de fallas | 18 387 fallas del 2018-01-02 al 2019-12-31, con aplicación, ubicación y 31 atributos SMART al momento de fallar | Comprimido en `laboratorios/semana-08-sesion-02/plantilla-eda/ssd_failure_tag.csv.zip`; lo descomprime `ingesta/traer_datos.py` | `data/raw/ssd_failure_tag.csv` |

Los datos no están en el repositorio (`data/` está en `.gitignore`). Para regenerarlos desde cero, desde `psets/proyecto/`:

```
cd ingesta && python traer_datos.py && cd ..     # data/raw/: las dos tablas crudas
cd calidad && python limpiar.py && cd ..         # data/processed/ssd_semestres.csv
```

## Cómo correr el pipeline de datos

`calidad/limpiar.py` arma la tabla que se modela, `data/processed/ssd_semestres.csv` (287 644 filas): un disco vivo por fila en cada corte semestral (2018-07-01, 2019-01-01 y 2019-07-01), con features calculadas solo con lo que se sabe ese día, y el objetivo `falla_6m` (falla en los 6 meses siguientes). Las features de vecindario se calculan con la flota completa; la tabla final usa una muestra fija del 10% de los discos (semilla 42). Los SMART no se usan: solo existen para los discos que ya fallaron (ver `modelado/explorar_proyecto.ipynb`).

*Pendiente del PSet 2:* este proyecto todavía no tiene la infraestructura, el flow de Kestra ni el warehouse en DuckDB/dbt; los dos scripts de arriba son el pipeline completo por ahora.

## Cómo entrenar y evaluar el modelo

`modelado/pipeline_proyecto.py` lee `data/processed/ssd_semestres.csv`, agrega las tres features de `features_proyecto.ipynb` (`tasa_fallas_nodo`, `slot_conocido`, `nodo_grande`) y **divide por fecha**: entrenamiento con los cortes 2018-07-01 y 2019-01-01, prueba con el corte 2019-07-01. Todos los notebooks lo importan. Para comprobarlo solo: `cd modelado && python pipeline_proyecto.py`.

Los notebooks de `modelado/`, en orden:

1. `explorar_proyecto.ipynb`: la exploración y sus tres hallazgos.
2. `features_proyecto.ipynb`: las features, con su evidencia y una idea descartada.
3. `modelos_proyecto.ipynb`: línea base, regresión logística y ensamblajes; escribe `resultados_proyecto.csv`.
4. `comparar_proyecto.ipynb`: gradient boosting contra red neuronal y contra un LLM.
5. `experimentos_proyecto.ipynb`: registra cada modelo en MLflow (experimento `fallas-ssd`), marca el final y lo reproduce desde el registro; escribe `corridas_proyecto.csv`. **Necesita el servidor de MLflow** en el puerto 5050 (`bash .devcontainer/mlflow-server.sh` desde la raíz del repositorio) y `MLFLOW_TRACKING_URI` definida.
6. `validacion_proyecto.ipynb`: validación cruzada temporal, por nodo y al azar, y la métrica del negocio; escribe `validacion_proyecto.csv`.

Pruebas del pipeline: `pytest psets/proyecto -v` desde la raíz del repositorio (también corren en GitHub Actions).

## Modelo final

**Gradient boosting** (`HistGradientBoostingClassifier`), `run_id` **`aa92ac4d64ec453d8880ddc9b7b524b4`** en el experimento `fallas-ssd`, registrado como **versión 1 de `fallas-ssd`** con el alias `produccion`. AP en prueba **0.054** (línea base 0.022, azar 0.0077); con el umbral 0.015 anticipa 316 de 737 fallas y ahorra 30% del costo de los errores. En validación temporal empata con el bosque aleatorio (0.038 contra 0.037); se eligió por ser 5 veces más rápido. El razonamiento completo está en [`docs/decision_modelo.md`](./docs/decision_modelo.md).

## Cómo correr el servicio

El patrón del proyecto es **por lotes, una vez por semestre** ([`docs/despliegue.md`](./docs/despliegue.md)); el servicio en línea existe para que otros sistemas puedan pedir una predicción. Todo desde `psets/proyecto/`, con MLflow respondiendo:

```
# 1. Registrar la corrida elegida, ponerle el alias y exportarla (una sola vez por version)
python -m servicio.registrar_modelo --run-id aa92ac4d64ec453d8880ddc9b7b524b4
python -m servicio.promover 1
python -m servicio.exportar_modelo          # servicio/modelo.joblib y modelo_info.json (version 1, umbral 0.015)
python -m monitoreo.simular_deriva          # servicio/referencia_deriva.json (ya esta en el repositorio)

# 2a. El lote del semestre
python -m servicio.puntuar_lote 2019-07-01  # monitoreo/lista_2019-07-01.csv

# 2b. El servicio, en un contenedor
docker build -f servicio/Dockerfile -t servicio-fallas-ssd .
docker run -p 8000:8000 servicio-fallas-ssd

# (sin Docker: uvicorn servicio.api:app --port 8000)
```

El contenedor lleva adentro la versión del modelo que tenía el alias `produccion` al exportar (no necesita llegar a MLflow); `/salud` dice cuál es. Ejemplo:

```
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{"id_disco": "C1-11234", "corte": "2019-07-01", "model": "C1", "app": "WSM", "slot_id": 3, "discos_en_nodo": 16, "discos_en_rack": 120, "fallas_previas_nodo": 2, "fallas_6m_nodo": 1, "fallas_previas_rack": 9}'
```

```json
{"id_prediccion": "2b4f26dcf6814a5db173035fb16d2ecd", "probabilidad_falla": 0.2986, "revisar": true, "version_modelo": "1"}
```

Un disco sin un campo obligatorio (por ejemplo, `model`) o con un conteo imposible (`discos_en_nodo: 0`) recibe **422** sin llegar al modelo. Las otras rutas: `/salud`, `/metricas` (peticiones, errores y latencia p50/p95) y `/deriva` (PSI de la ventana actual y si hay alerta). El monitoreo y el criterio de retirada están en [`docs/monitoreo.md`](./docs/monitoreo.md) y [`docs/criterio_retirada.md`](./docs/criterio_retirada.md).
