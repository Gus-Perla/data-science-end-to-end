# Semana 13, Sesión 2: Monitoreo en producción I: métricas de rendimiento

> Objetivo de la sesión: definir las métricas de monitoreo del modelo de tu proyecto en producción, distinguiendo métricas de sistema (latencia, disponibilidad) de métricas de modelo (desempeño).

**Lectura previa de esta sesión:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 8: Data Distribution Shifts and Monitoring.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los laboratorios de hoy son scripts. El Ejercicio 1 no necesita levantar uvicorn: `simular_noviembre.py` le manda las peticiones al servicio con `TestClient`, como las pruebas.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿por qué no alcanza con vigilar la salud y el volumen de peticiones del servicio? ¿Qué hay que medir además?**

Porque un modelo puede degradarse **sin que el servicio falle**: sigue respondiendo rápido, con código 200 y números de forma razonable, mientras sus predicciones se alejan de la realidad. El artículo explica que las condiciones de producción cambian aunque el código no cambie: *training-serving skew* (los datos de producción no se parecen a los de entrenamiento), **deriva de datos** (cambia la distribución de las entradas), **deriva de predicciones** (cambia la distribución de las salidas), **deriva de concepto** (cambia la relación entre entradas y resultado) y **problemas del pipeline de datos** (columnas renombradas, faltantes, tablas desactualizadas). Además de la salud del sistema hay que medir el **desempeño del modelo** contra la verdad cuando llega (precisión, recall, AU-ROC en clasificación; RMSE o MAE en regresión), los **KPI del negocio** que el modelo debería mover, y todo desglosado **por versión del modelo**.

**El artículo dice que la verdad (ground truth) a veces llega con demora, o no llega. ¿Qué propone medir mientras tanto?**

Señales indirectas (*proxies*), bajo la idea de que si el modelo se comporta como en el entrenamiento, probablemente rinde igual: la **deriva de los datos y de las features** de entrada, la **deriva de las predicciones** (la distribución de las salidas o, en clasificación, la proporción de positivos) y la deriva de la atribución de features, medidas con estadísticos como la divergencia de Jensen-Shannon, la prueba de Kolmogorov-Smirnov o el *Population Stability Index*. También propone vigilar el propio pipeline: caídas en la cantidad de predicciones exitosas, validaciones de datos y cambios de esquema. Cuando la verdad llega, se calcula el desempeño real (*backtest*).

## Pregunta de apertura

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

Se degrada **en silencio**: el servicio sigue sano para todas las métricas de sistema, pero el mundo cambió y el modelo no (cambió la relación entre los viajes y la tarifa, o la distribución de los viajes, o una feature llega mal calculada). Me enteraría solo si mido el **modelo**, no el servicio: guardando cada predicción con un identificador y su versión, uniéndola con la tarifa que se cobró cuando el viaje termina, y calculando el error por semana contra el error con que se aprobó el modelo, con una alerta si se aleja. Es exactamente lo que hace este laboratorio.

## Ejercicio 1: la tarifa, instrumentada

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa con la versión 1 del modelo (la red de 64 neuronas), ahora con dos agregados. Un middleware (una función que corre alrededor de cada petición) mide cuánto tarda cada predicción y con qué código responde; `/metricas` resume esas mediciones. Y cada predicción queda guardada en `predicciones.jsonl`, con un identificador que la app guarda junto al viaje. [`simular_noviembre.py`](./starter/ejercicio1/simular_noviembre.py) manda al servicio los 1156 viajes de noviembre y escribe `cobros.csv`, lo que el sistema de cobros anotó al terminar cada viaje: el identificador de la predicción y la tarifa cobrada (no lo modifiques). [`desempeno.py`](./starter/ejercicio1/desempeno.py) une las dos cosas y calcula el error por semana. Los 4 `TODO`: medir la latencia, resumir las métricas, guardar cada predicción y calcular el error por semana.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python simular_noviembre.py
python desempeno.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** los 1156 viajes recibieron su tarifa. ¿Qué dicen `/metricas` y `desempeno.py`? ¿Qué podrías afirmar sobre el servicio en noviembre?

Nada útil: `/metricas` responde `{}` (el middleware no mide ni el resumen devuelve nada) y `desempeno.py` termina con `No hay predicciones.jsonl: el servicio no esta guardando sus predicciones.` Lo único que se puede afirmar es que **el servicio respondió** a los 1156 viajes (cada uno recibió una tarifa). No se puede decir cuánto tardó, cuántas peticiones falló, ni si las tarifas fueron buenas: no hay registro para unirlo con lo cobrado. Que el servicio funcione no dice nada de si el modelo acierta.

**Respuesta 2 (TODO 1 y 2):** antes de correr la simulación, ¿qué latencia p95 esperas, y cuántos errores de validación? ¿Esperas que la latencia cambie entre la primera y la última semana del mes?

Esperaba una latencia p95 de unas **decenas de milisegundos** (una red pequeña sobre una fila, más la preparación con pandas) y **3 errores de validación**: las tres peticiones mal formadas que manda la simulación al final (solo `zona_origen`); ningún error de servidor. No esperaba que la latencia cambiara entre semanas: depende del tamaño del modelo y de la entrada, que son siempre los mismos, no de qué tan bien acierta. Así fue: **1159 peticiones, 3 errores de validación, 0 de servidor, p50 28.27 ms y p95 33.25 ms** (en esta máquina, con TestClient).

**Respuesta 3 (TODO 3):** el servicio devuelve `id_prediccion` y lo guarda en el registro. ¿Para qué lo necesita el sistema de cobros? ¿Qué pasaría si solo se guardaran la fecha y la tarifa estimada?

Para **unir cada cobro con la predicción exacta** que le corresponde: el sistema de cobros anota la tarifa real junto al `id_prediccion`, y `desempeno.py` une las dos tablas por esa clave. Con solo la fecha y la tarifa estimada, la unión sería ambigua o imposible: en noviembre hay muchos viajes que empiezan en el mismo minuto (los dos primeros del archivo son a las 00:14), varias peticiones para el mismo viaje si la app reintenta, y viajes cotizados que nunca se hacen. Se terminaría comparando cada cobro con la predicción de otro viaje, y el error medido sería basura.

**Respuesta 4 (TODO 4):** el MAE en prueba de la versión 1 fue 1.17. Antes de correr `desempeno.py`, ¿qué esperas para cada semana de noviembre?

Esperaba un MAE cercano a **1.17 en todas las semanas** (algo más por ruido, con ~300 viajes por semana), si noviembre se parece a los datos de entrenamiento. No fue así:

| semana | viajes | MAE | veces la referencia |
|---|---|---|---|
| 2026-11-02 | 291 | 1.1792 | 1.01 |
| 2026-11-09 | 318 | 1.3403 | 1.15 |
| 2026-11-16 | 308 | 4.2916 | 3.67 |
| 2026-11-23 | 239 | 4.3042 | 3.68 |

Las dos primeras semanas están en lo esperado; desde el 16 de noviembre el error se multiplica casi por 4. Además, el modelo **subestima** de forma sistemática: la tarifa cobrada supera a la estimada en 4.2 dólares en promedio esas semanas (contra ~0 antes).

**Lo que mostró el monitoreo:**

- **Sistema** (`/metricas`): 1159 peticiones, **3 errores de validación** (422), **0 errores de servidor**, latencia **p50 28.27 ms** y **p95 33.25 ms**.
- **Modelo** (`desempeno.py`): MAE de **1.18** (semana del 2), **1.34** (del 9), **4.29** (del 16) y **4.30** (del 23). Desde el 16 el error es 3.7 veces el de referencia (1.17).

Las métricas de sistema dicen que todo está bien; solo la métrica de modelo muestra el problema.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, cuando la verdad tarda tres semanas

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de fraude guardó los 5874 pagos que evaluó en noviembre en [`predicciones_fraude.csv`](./starter/ejercicio2/predicciones_fraude.csv): la probabilidad, si mandó el pago a revisión y cuánto tardó. Un fraude se confirma cuando el titular de la tarjeta reclama el cobro, entre 2 y 21 días después; los confirmados están en [`contracargos.csv`](./starter/ejercicio2/contracargos.csv). Hoy es 14 de diciembre. [`monitoreo_fraude.py`](./starter/ejercicio2/monitoreo_fraude.py) arma el reporte del mes. Los pasos 1 a 3 tienen `TODO`: la latencia p95 por día, la tasa de alertas por semana y los fraudes confirmados hasta hoy. Los pasos 4 (el recall de las semanas cuyos fraudes ya se confirmaron) y 5 (las alertas) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python monitoreo_fraude.py`.

**Respuesta 1:** el reporte da tres tipos de alerta. ¿Cuáles son de sistema y cuáles de modelo? ¿El día de la latencia alta coincide con alguna semana de recall bajo?

- **De sistema:** la latencia (`sistema: el 2026-11-10 la latencia p95 fue 78.2 ms`).
- **De modelo, indirecta:** la tasa de alertas (`la semana del 2026-11-16 mando a revision 0.05 de los pagos`, y la del 23, 0.046), contra 0.0758 de referencia.
- **De modelo:** el recall (`la semana del 2026-11-16 detecto 0.276 de los fraudes`), contra 0.661 de referencia.

**No coinciden:** el día de latencia alta es el 10 de noviembre, una semana con recall normal (0.736). El recall cae la semana del 16, cuando la latencia es normal (los días más lentos después del 10 rondan 6.5 ms). Son problemas independientes: uno del sistema y otro del modelo.

**Respuesta 2:** la tasa de alertas se puede calcular el mismo día; el recall, tres semanas después. ¿Qué semana mostró primero el problema la tasa de alertas, y cuándo lo confirmó el recall? ¿Por qué la tasa de alertas no alcanza para decir que el modelo empeoró?

La tasa de alertas mostró el problema **la misma semana del 16 de noviembre** (bajó de ~0.07 a 0.050), y se podía ver desde el primer día de esa semana. El recall lo confirmó recién cuando esa semana maduró: su domingo es el 22 y los fraudes tardan hasta 21 días, así que el **13 de diciembre**, unas tres semanas después. La tasa de alertas no alcanza para decir que el modelo empeoró porque **no mira la verdad**: una baja de alertas también puede significar que hay menos fraude (y el modelo está bien), que cambió la mezcla de pagos, o que hay más pagos de clientes conocidos. Solo dice que el modelo se comporta distinto; el recall dice si se equivoca más. En este caso, el recall confirmó que de 76 fraudes de esa semana detectó solo 21.

**Respuesta 3:** ¿por qué el reporte no muestra el recall de la semana del 23 de noviembre, si ya hay fraudes confirmados de esa semana?

Porque esa semana todavía **no está madura**: su domingo es el 29 de noviembre, y los fraudes pueden confirmarse hasta 21 días después, el **20 de diciembre** (de hecho, en `contracargos.csv` hay confirmaciones hasta esa fecha). Al 14 de diciembre hay 66 fraudes confirmados de esa semana, pero faltan los que todavía no se reclamaron. Calcular el recall con un denominador incompleto lo sesgaría: los fraudes que se reclaman más tarde podrían ser justamente los que el modelo no detectó, y el número no sería comparable con las semanas completas.

**Si terminas antes:** cambia `HOY` a `"2026-11-30"` y vuelve a correr. ¿Qué semanas tienen recall? ¿Desde qué día el reporte puede mostrar la caída del recall de la semana del 16?

Con `HOY = "2026-11-30"` solo tiene recall **la semana del 2 de noviembre** (0.767, 56 de 73): su domingo, el 8, más 21 días es el 29. Las alertas de latencia y de tasa de alertas sí aparecen, porque no dependen de la verdad. La caída del recall de la semana del 16 recién se puede mostrar **desde el 13 de diciembre** (domingo 22 + 21 días). Probé el 7 y el 8 de diciembre: solo aparecen las semanas del 2 y del 9; el 14 ya aparece la del 16 con 0.276.

## Ejercicio 3: el monitoreo de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio de las dos sesiones anteriores. Esta vez no hay plantilla.

### Entregable 1: el servicio, instrumentado

- Un middleware que mida la latencia y el código de cada predicción, y una ruta `/metricas` con, al menos, la cantidad de peticiones, los errores de validación, los errores de servidor y la latencia p50 y p95.
- Cada predicción queda en un registro (un archivo JSONL en `monitoreo/`, por ejemplo) con su identificador, el momento, la versión del modelo, la entrada y la salida. Lo que haga falta para unirla después con la verdad tiene que estar en ese registro.
- Pruebas en `servicio/test_api.py` que comprueben que una predicción queda registrada y que `/metricas` separa los errores de validación de los de servidor, con un registro temporal (`tmp_path`).

### Entregable 2: `monitoreo/desempeno.py`

Une el registro con la verdad de tu proyecto y calcula la métrica de la Semana 11 por período (día o semana) y por versión. Si en tu proyecto la verdad no llega, o llega muy tarde, define una métrica que se pueda calcular antes y explica qué te dice y qué no.

### Entregable 3: `docs/monitoreo.md`

Una tabla con cada métrica que vigilas: si es de sistema o de modelo, de dónde sale, cuándo se conoce y con qué umbral alerta.

**¿Cuánto tarda en llegar la verdad en tu proyecto, y qué métrica te avisa mientras tanto?**

**Hasta 6 meses**: un disco puntuado al inicio del semestre puede fallar hasta el último día. Mientras tanto avisan: el mismo día, la **tasa de discos marcados** (5.7% en la simulación, contra 5.5% en prueba) y el **PSI** de `/deriva`; después, mes a mes, el **recall acumulado** a medida que llegan las fallas (`monitoreo/desempeno.py`). En la simulación del semestre 2019-07 (8000 discos), al 1 de octubre se conocían 33 de las 52 fallas, con recall acumulado de 0.576; el veredicto completo (AP 0.072, recall 0.577, ahorro de 10 770 dólares en esa muestra) recién existe desde el 1 de enero. Detalle en [`docs/monitoreo.md`](../../psets/proyecto/docs/monitoreo.md).

**¿Qué falla de tu modelo no vería ninguna de tus métricas de sistema?**

Que deje de ordenar bien los discos. Por ejemplo, un lote de fabricación o un firmware malo que hace fallar discos de un modelo que casi nunca falla: el modelo les sigue dando probabilidades bajas, no los marca, y el servicio sigue respondiendo en 17 ms (p95), sin errores, con los mismos discos de siempre. Pasó algo parecido de verdad en 2019-07 con los C1 de la aplicación WPS: el modelo anticipó 3 de sus 24 fallas. Solo lo muestra el recall cuando llegan las fallas.

## Antes de la próxima sesión

**Lectura:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe el servicio son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió la **relación entre los viajes y la tarifa**, no los viajes: es **deriva de concepto**. La tarifa cobrada por kilómetro (mediana, sin tarifa fija) pasó de **3.35** en las dos primeras semanas a **4.01 y 4.07** desde el 16 de noviembre, un aumento de casi 20%, mientras que las distancias y la proporción de viajes de tarifa fija siguieron parecidas. Todo apunta a un aumento de tarifas: el modelo sigue cobrando con los precios de octubre y subestima unos 4 dólares por viaje. **No lo hubiera detectado mirando solo los viajes que llegan**: su distribución (zonas, distancias, horas) no cambió, así que un monitor de deriva de datos no daría ninguna alerta, y la distribución de las predicciones tampoco cambia. Solo se ve comparando las predicciones con la verdad (la tarifa cobrada), o sabiendo por el negocio que cambió el precio.
