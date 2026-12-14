# Monitoreo del modelo de fallas de SSD

## Las métricas que se vigilan

| Métrica | Tipo | De dónde sale | Cuándo se conoce | Alerta si |
|---|---|---|---|---|
| Errores de servidor (5xx) | Sistema | `/metricas` (middleware de `servicio/api.py`) | En el momento | Más de 0 en una corrida del lote |
| Errores de validación (422) | Sistema | `/metricas` | En el momento | Más del 1% de los discos del lote (un inventario con campos faltantes o mal tipados) |
| Latencia p95 de `/predecir` | Sistema | `/metricas` | En el momento | Más de 200 ms (17 ms en la simulación) |
| Discos puntuados por lote | Sistema / datos | `servicio/puntuar_lote.py`, `monitoreo/desempeno.py` | El día del corte | Menos del 95% de la flota viva del inventario |
| Tasa de discos marcados | Modelo (indirecta) | `monitoreo/desempeno.py` (`tasa_marcados`) | El día del corte | Fuera de 3% a 9% (en prueba fue 5.5%) |
| PSI de `model` y de `fallas_previas_rack` | Datos (deriva) | `/deriva` (`servicio/deriva.py`), ventana de 5000 discos | El día del corte | PSI mayor que 0.10 en alguna de las dos |
| Recall acumulado del lote | Modelo | `monitoreo/desempeno.py` (por mes y por versión) | Cada mes, a medida que fallan discos | Menor que 0.30 con al menos 30 fallas conocidas |
| AP y recall del semestre | Modelo | `monitoreo/desempeno.py` | 6 meses después del corte | AP menor que 0.75 × 0.054, o recall menor que 0.75 × 0.429 |
| Costo de los errores del semestre | Negocio | `monitoreo/desempeno.py` con los costos de `docs/decision_modelo.md` | 6 meses después del corte | Mayor o igual que el costo de no hacer nada |

**La verdad tarda hasta 6 meses.** Un disco puntuado el 1 de julio puede fallar hasta el 31 de diciembre. Mientras tanto avisan, en este orden: la tasa de discos marcados y el PSI (el mismo día; no miran la verdad, así que una alerta dice que algo cambió, no que el modelo empeoró), y el recall acumulado mes a mes (ruidoso al principio, con pocas fallas). En la simulación del semestre 2019-07 (`python -m monitoreo.simular_semestre` y `python -m monitoreo.desempeno`, sobre 8000 discos), el 1 de octubre se conocían 33 de las 52 fallas, con recall acumulado de 0.576. El veredicto completo (AP 0.072, recall 0.577) solo existe desde el 1 de enero.

**Lo que ninguna métrica de sistema ve:** que el modelo deje de ordenar bien los discos. Una falla de firmware en un modelo de disco que casi nunca falla, o un lote de fabricación malo, hacen fallar discos que el modelo puntúa bajo; el servicio sigue respondiendo en 17 ms y sin errores. Solo lo muestra el recall cuando llegan las fallas.

## Deriva

La simulación está en `monitoreo/simular_deriva.py` (`python -m monitoreo.simular_deriva`, desde `psets/proyecto/`). Mide el PSI de `model` (la mezcla de modelos de disco) y de `fallas_previas_rack` (en casillas 0, 1-2, 3-10 y más de 10) en ventanas de 5000 discos, contra la flota del corte 2019-01 (el último que vio el modelo al entrenar), y la AP del modelo en cada ventana. 100 ventanas por escenario:

| Escenario | PSI `model` (máximo) | PSI `fallas_previas_rack` (máximo) | AP | Alerta con 0.10 |
|---|---|---|---|---|
| Normal: ventanas del corte 2019-01 | 0.0046 | 0.0019 | (no se mide: el modelo entrenó con esos discos) | 0% |
| Semestre real 2019-07 | 0.0048 | 0.0873 | 0.064 | 0% |
| Deriva de datos: renovación de flota, 4 veces más discos C1 | 0.4677 | 0.3087 | 0.070 | 100% |
| Deriva conceptual: un problema de firmware hace fallar 3% de los A1 | 0.0048 | 0.0873 | 0.040 | 0% |

**El umbral: 0.10.** Las ventanas normales no pasan de 0.005, pero el semestre real llega a 0.087 en `fallas_previas_rack`: las fallas se acumulan con el tiempo, así que esa feature crece sola de un semestre a otro sin que nada esté mal. Un umbral de 0.05 daría una alerta cada semestre por algo esperable; 0.10 deja pasar ese crecimiento normal y detecta el 100% de las renovaciones de flota simuladas. Con la referencia de todo el entrenamiento (2018 y 2019-01), el semestre real daba 0.15 en promedio (hasta 0.18): por eso la referencia es el último corte, y se actualiza cada vez que se reentrena.

**Lo que esta alerta no detecta:** la deriva conceptual. El problema de firmware baja la AP de 0.064 a 0.040 sin mover ninguna de las dos distribuciones. Tampoco ve cambios en features que no vigila (aplicación, tamaño del nodo). La renovación de flota, al revés, enciende la alerta sin dañar al modelo (AP 0.070): los C1 ya estaban en el entrenamiento.
