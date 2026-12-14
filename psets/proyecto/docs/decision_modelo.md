# Decisión del modelo final

**Para:** quien tenga que decidir si este modelo pasa a producción sin haber estado en su desarrollo.

**El problema.** Al inicio de cada semestre, operaciones elige qué discos SSD de la flota reciben una acción preventiva (respaldo prioritario y revisión diaria de SMART). El modelo estima, para cada disco que sigue funcionando, la probabilidad de que falle en los 6 meses siguientes, con lo que se sabe de él ese día: modelo de disco, aplicación, slot, tamaño del nodo y del rack, y fallas previas de su nodo y su rack. Las fallas son raras: entre 0.44% y 0.77% de los discos por semestre.

## 1. El modelo elegido

**Gradient boosting** (`HistGradientBoostingClassifier` de scikit-learn, hiperparámetros por defecto, `random_state=42`), con la preparación de `modelado/pipeline_proyecto.py`.

- Corrida en MLflow: experimento `fallas-ssd`, `run_id` **`aa92ac4d64ec453d8880ddc9b7b524b4`**, etiqueta `candidato = final`.
- En el registro de modelos: `fallas-ssd`, **versión 1**, alias `produccion`, etiqueta `umbral = 0.015`.

## 2. Contra qué se comparó

Todos con la misma división (entrenamiento: cortes 2018-07-01 y 2019-01-01, 192 237 discos y 925 fallas; prueba: corte 2019-07-01, 95 407 discos y 737 fallas) y la misma huella de datos (`d2bf3ec47cb8`). La métrica es la precisión promedio (AP) en prueba, adecuada para una clase rara; una lista al azar tendría AP 0.0077.

| Modelo | AP prueba | AUC prueba | Recall en el 1% de mayor riesgo | Segundos |
|---|---|---|---|---|
| Línea base: tasa de falla por modelo de disco | 0.0223 | 0.798 | 0.010 | 0.2 |
| Regresión logística (C = 0.01) | 0.0468 | 0.881 | 0.034 | 1.7 |
| Red neuronal (32 neuronas) | 0.0461 | 0.889 | 0.031 | 9.1 |
| Bosque aleatorio (200 árboles, `min_samples_leaf=50`) | 0.0483 | 0.883 | **0.077** | 10.8 |
| **Gradient boosting** | **0.0540** | **0.889** | 0.068 | 2.2 |

Fuente: `modelado/corridas_proyecto.csv` (exportado del registro por `experimentos_proyecto.ipynb`). Un LLM con prompting acertó las 5 fallas de una muestra de 10 discos, pero no es comparable: no se puede puntuar la flota entera a un costo razonable (~99 dólares por semestre solo en tokens, con Claude Sonnet 5.5, ver `comparar_proyecto.ipynb`).

## 3. ¿La diferencia con el segundo es real?

**No.** Con validación cruzada temporal (el esquema que corresponde: entrenar con los semestres anteriores y validar con el siguiente), el gradient boosting saca AP **0.0383 ± 0.0157** y el bosque **0.0368 ± 0.0114**: la diferencia (0.0015) es diez veces menor que la variación entre pliegues. Con pliegues al azar o por nodo el bosque queda apenas arriba (0.080 contra 0.074), y esos esquemas son optimistas porque entrenan con semestres posteriores. Elijo el gradient boosting porque, con desempeño equivalente, **entrena 5 veces más rápido** y su modelo guardado es más liviano. Fuente: `modelado/validacion_proyecto.ipynb`.

## 4. El error más caro y la métrica del negocio

- Falla no anticipada: **500 dólares** (reconstrucción, ingeniero de guardia, servicio degradado, riesgo de pérdida de datos).
- Acción preventiva sobre un disco sano: **10 dólares** (respaldo y revisión, en su mayor parte automatizados).

El umbral de decisión se eligió por costo en validación: **0.015**. Aplicado al semestre de prueba, el modelo marca 5216 discos (5.5%) y anticipa **316 de 737 fallas (43%)**: el costo baja de 368 500 dólares (no hacer nada) a 259 500, **un ahorro de 109 000 dólares (30%)** en la muestra del 10% de la flota. La regla por modelo de disco con el mismo umbral **pierde** 13 060 dólares.

Supuesto crítico: si la acción preventiva costara 50 dólares (por ejemplo, reemplazar el disco), ningún umbral le gana a no hacer nada. El modelo sirve para priorizar respaldos y vigilancia, no para reemplazar discos sanos.

## 5. Costo y explicabilidad

Entrena en 2 segundos sobre 192 237 filas, y puntúa los 95 407 discos de un semestre en menos de 5 segundos en una CPU. No tiene coeficientes legibles, pero se puede explicar qué mira: por importancia por permutación, las columnas que más usa son `discos_en_nodo` y `model`, y después `fallas_previas_rack` (`comparar_proyecto.ipynb`). Para un disco concreto, la explicación útil para operaciones es su modelo, el tamaño de su nodo y las fallas recientes de su rack.

## 6. Cómo obtener exactamente el mismo número

Hace falta: el código en este commit (`calidad/limpiar.py`, `modelado/pipeline_proyecto.py`, el notebook), los datos crudos (`ingesta/traer_datos.py` los descomprime) y su limpieza con la misma semilla de muestreo (42, fracción 10%), la división por fecha (`CORTE_PRUEBA = "2019-07-01"`), los hiperparámetros y la semilla del modelo, y las versiones de `requirements.txt` (scikit-learn 1.5.2).

**Quedó en MLflow:** todos los hiperparámetros, el corte de prueba, la huella del archivo procesado (`d2bf3ec47cb8`), las columnas, las métricas y el pipeline entrenado (cargarlo desde el registro reproduce la AP 0.0539914951 exactamente). **No quedó:** el commit del código, la versión de las librerías y la semilla de muestreo de la limpieza (están en el código, no en la corrida). Si cambia una fila del archivo procesado, la huella lo delata.
