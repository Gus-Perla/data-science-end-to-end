# Despliegue del modelo de fallas de SSD

## Patrón: por lotes, una vez por semestre

**La decisión que habilita.** Al inicio de cada semestre, el equipo de operaciones del centro de datos arma la lista de discos que reciben una acción preventiva (respaldo prioritario y revisión diaria de SMART) y la reparte entre las ventanas de mantenimiento. La usa el equipo de operaciones, no un usuario final ni otra aplicación en tiempo real.

**Cuánto puede esperar.** **Días.** La lista se arma una vez por semestre y se trabaja durante semanas; que esté lista una hora o un día después del corte no cambia nada. La predicción es a 6 meses: ninguna falla que el modelo pueda anticipar ocurre en los próximos milisegundos.

**Cuántos casos, y si se conocen de antemano.** Todos los discos de la flota, unos 965 000 (95 407 en la muestra del 10% que usa el proyecto), y **se conocen de antemano**: están en el inventario. No aparece un disco que haya que puntuar en el momento.

**Qué datos necesitan las features, y si están disponibles.** Modelo, aplicación, slot, nodo y rack (inventario), y las fallas anteriores al corte de cada nodo y rack (registro de fallas). Todo existe el día del corte; no hace falta nada que llegue en tiempo real.

**Qué se pierde con el patrón descartado (en línea).** Con un servicio en línea se podría puntuar un disco nuevo en cuanto se instala, o recalcular el riesgo de un nodo en cuanto falla uno de sus discos (hoy esa información espera al semestre siguiente). Pero agrega un servicio siempre encendido, con latencia, monitoreo y guardia, para una decisión que se toma dos veces al año. Lo que sí se pierde con el lote, y se acepta: si un nodo empieza a fallar a mitad del semestre, sus vecinos no suben en la lista hasta el corte siguiente. Si eso resultara caro, el paso intermedio es correr el lote cada mes, no pasar a tiempo real.

**Cómo corre.** `python -m servicio.puntuar_lote <corte>` (desde `psets/proyecto/`) puntúa todos los discos del corte en menos de 5 segundos y deja `monitoreo/lista_<corte>.csv`, ordenada por riesgo, con el umbral y la versión del modelo. La API de `servicio/api.py` existe igual, con el mismo modelo y las mismas features, para que otro sistema (un tablero, una consulta puntual sobre un disco) pueda pedir una predicción.

## Versionado y registro

**El modelo en el registro.** MLflow, modelo registrado **`fallas-ssd`**.

| Versión | Corrida | Qué es | AP en prueba | Umbral | Alias |
|---|---|---|---|---|---|
| 1 | `aa92ac4d64ec453d8880ddc9b7b524b4` | Gradient boosting elegido en `modelado/experimentos_proyecto.ipynb` (ver `docs/decision_modelo.md`) | 0.0540 | 0.015 | **`produccion`** |
| 2 | `49a9832b9f254124a259fb0fd05e3551` | Variante: `learning_rate=0.05`, `max_iter=200` | 0.0543 | 0.015 | — |

**Con qué criterio se mueve el alias.** Una versión nueva pasa a `produccion` solo si: (1) en la validación temporal su AP supera la de la versión actual por más que la desviación entre pliegues (hoy ~0.015), o la iguala con un costo menor; (2) con su umbral, su costo en el último semestre completo es menor que el de la versión actual; (3) sus pruebas (`pytest psets/proyecto`) pasan. La versión 2 no cumple el primer punto (0.0543 contra 0.0540, dentro del ruido), así que sigue la 1. Lo decide el responsable del modelo, con el visto bueno del responsable de operaciones; la decisión queda en el registro (alias y etiquetas de la versión) y en este documento.

**Cómo sabe el servicio qué versión sirve.** `python -m servicio.exportar_modelo` exporta la versión con el alias `produccion` a `servicio/modelo.joblib` y escribe su número, su umbral y su `run_id` en `servicio/modelo_info.json` (y el número en `modelo_version.txt`). La imagen lleva esos archivos adentro: el contenedor no necesita llegar a MLflow. `/salud` responde la versión y el umbral, y cada predicción (y cada fila de `lista_<corte>.csv`) lleva `version_modelo`.

**Para volver a la versión anterior.**

1. `python -m servicio.promover <versión anterior>` (desde `psets/proyecto/`).
2. `python -m servicio.exportar_modelo`.
3. Reconstruir y relanzar la imagen (`docker build -f servicio/Dockerfile -t servicio-fallas-ssd .`), o volver a correr `python -m servicio.puntuar_lote <corte>`.
4. Comprobar en `/salud` (o en la columna `version_modelo` de la lista) que sirve la versión correcta, y anotar el motivo en este documento.

## Métricas del servicio

El servicio mide sus métricas de sistema en `/metricas` (peticiones, errores de validación, errores de servidor, latencia p50 y p95, medidos por un middleware) y guarda cada predicción en `monitoreo/predicciones.jsonl` para medir después el desempeño del modelo contra las fallas reales. El detalle de cada métrica, cuándo se conoce y con qué umbral alerta está en [`monitoreo.md`](./monitoreo.md).

**Por qué esas.** De sistema, los errores y los discos puntuados importan más que la latencia: el lote no tiene a nadie esperando, pero una lista incompleta deja discos sin vigilar sin que nadie lo note. La latencia se vigila igual porque la API la usan otros sistemas. De modelo, la métrica que importa es el recall (y el costo) del semestre, porque es lo que decide cuántas fallas se anticipan; como esa verdad tarda hasta 6 meses, se vigilan antes la tasa de discos marcados y el PSI (el mismo día) y el recall acumulado mes a mes.
