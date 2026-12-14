# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

- **Deriva de datos** (*data drift*, o *covariate shift*): cambia la **distribución de las entradas** del modelo, P(X), aunque la relación entre entradas y resultado siga igual. Ejemplo: un modelo de crédito entrenado con clientes de 30 a 50 años empieza a recibir muchos clientes jóvenes por una campaña en redes sociales; o, en taxis, una semana de feriado con muchos más viajes al aeropuerto.
- **Deriva conceptual** (*concept drift*): cambia la **relación entre las entradas y lo que se predice**, P(y | X): las mismas entradas ahora corresponden a otro resultado. Ejemplo: durante la pandemia, el mismo historial de compras dejó de predecir lo mismo; los estafadores cambian de táctica y los patrones que antes indicaban fraude ya no lo indican; o la ciudad sube la tarifa por kilómetro y el mismo viaje cuesta más.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Porque el desempeño del modelo **llega tarde** (hace falta la verdad, que puede tardar días o semanas, o no llegar nunca) y, cuando cae, **no dice por qué**. La deriva de datos se puede medir en el momento, con solo las entradas, y sirve de alerta temprana, aunque no toda deriva de datos empeora al modelo. La deriva conceptual no se ve en las entradas: solo aparece al comparar con la verdad (o con conocimiento del negocio). Monitorear las dos permite detectar antes y saber qué hacer: si cambió lo que llega, puede bastar con reentrenar con datos que lo representen o revisar el pipeline; si cambió la relación, hay que reentrenar con datos nuevos etiquetados, porque los viejos enseñan una regla que ya no vale.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió **lo que se cobra por el mismo viaje**: la tarifa por kilómetro pasó de 3.35 a unos 4.0 (casi 20% más) desde el 16 de noviembre. Es **deriva conceptual**: el mismo viaje (mismas zonas, distancias y horas) ahora cuesta más, así que el modelo, que aprendió los precios de octubre, subestima unos 4 dólares por viaje. Mirando solo los viajes que llegan **no lo hubiera detectado**: su distribución no cambió, y el Ejercicio 1 lo confirma: una semana con aumento de 20% tiene un PSI (0.046 y 0.043) igual al de una semana normal. Solo se ve al unir las predicciones con las tarifas cobradas.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Esperaba un PSI **cercano a 0 pero no exactamente 0**: una muestra de 300 viajes nunca es idéntica a la referencia, así que hay algo de ruido (del orden de 0.03 a 0.05 con 10 casillas). En 200 semanas normales, el promedio fue **0.050** (distancia) y **0.035** (zona); el percentil 95, 0.092 y 0.080; y el **máximo, 0.1214 en distancia y 0.1091 en zona**. El MAE de esas semanas fue en promedio 1.16, con un máximo de 1.32.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

- **Feriado:** esperaba que el PSI **subiera** mucho (llegan más viajes desde JFK y más largos, así que cambian las dos distribuciones) y que el MAE se mantuviera parecido, porque el modelo ya conoce esos viajes. Así fue: con peso 4, PSI de **0.19 a 0.22** y MAE de **0.97 a 1.04**, incluso menor que una semana normal.
- **Aumento:** esperaba que el PSI **no se moviera** (los viajes son los mismos, solo cambia lo cobrado) y que el MAE **subiera mucho**. Así fue: PSI de **0.046 y 0.043** (como una semana normal) y MAE de **4.05 a 4.16** con un 20% de aumento; con +5% ya sube a 1.53 y con +10% a 2.25.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

**No, mejoró**: con peso 8, el PSI es 0.54 (distancia) y 0.42 (zona), más de diez veces el de una semana normal, pero el MAE baja a **0.94** (contra 1.19). Los viajes del aeropuerto son los más fáciles de predecir: la mayoría son de tarifa fija (exactamente 70), y el modelo los tiene como un patrón muy claro gracias a `es_tarifa_fija`. Además, esos viajes estaban en el entrenamiento: cambió **cuántos** llegan, no la regla que los relaciona con la tarifa. La deriva de datos solo daña al modelo si lleva a una zona donde aprendió mal o que nunca vio; un PSI alto avisa que algo cambió, no que el modelo empeoró.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

Elegiría **0.15**, justificado con dos números de la tabla: con 0.15 hay **0% de falsas alarmas** en las 200 semanas normales (el máximo normal fue 0.12), y detecta el **97.5%** de las semanas de feriado con peso 4. Con 0.10 la detección es del 100% pero hay 4% de falsas alarmas (unas dos por año con una ventana por semana); con 0.20 no hay falsas alarmas pero la detección cae a 71.5%. 0.15 queda justo por encima del máximo de la variación normal.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 (promedio 1.1639) |
| Feriado, aeropuerto ×4 (promedio de 10 semanas) | 0.2211 | 0.1965 | 1.0441 |
| Aumento de 20% (promedio de 10 semanas) | 0.0456 | 0.0426 | 4.0505 |

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

- **Normal:** `{'viajes_en_ventana': 300, 'psi': {'distancia_km': 0.0534, 'zona_origen': 0.0546}, 'alerta': False}`.
- **Feriado:** `{'viajes_en_ventana': 300, 'psi': {'distancia_km': 0.258, 'zona_origen': 0.2211}, 'alerta': True}`.
- **Aumento:** `{'viajes_en_ventana': 300, 'psi': {'distancia_km': 0.0578, 'zona_origen': 0.0477}, 'alerta': False}`.

No me sorprendió, porque coincide con la simulación del Ejercicio 1: alerta en el feriado (que el modelo maneja bien) y **silencio en el aumento**, que es la semana que más daña al modelo. Me faltó una alerta en el aumento, pero el monitor no puede darla: solo mira las entradas, y en esa semana las entradas no cambian. (Como la ventana guarda los últimos 300 viajes, cada estado corresponde exactamente a la semana recién enviada.)

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La del **desempeño** de la sesión pasada: el MAE por semana de `desempeno.py`, que une cada predicción con la tarifa cobrada. Ahí el aumento aparece claramente (el MAE pasó de 1.2 a 4.3, casi 4 veces la referencia). Tarda más porque necesita **la verdad**: la tarifa cobrada solo existe cuando el viaje termina, y hace falta juntar suficientes viajes (una semana, en ese reporte) para que el MAE sea confiable. El monitor de deriva, en cambio, calcula el PSI con cada viaje que llega, antes de saber cuánto se cobró. En el caso del fraude la espera es aún peor: hasta 21 días.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

| PSI > 0.15 (deriva) | MAE > 1.5 × 1.17 (desempeño) | Diagnóstico | Qué hace el equipo |
|---|---|---|---|
| No | No | **Nada** | Seguir monitoreando. |
| Sí | No | **Deriva de datos sin daño** (como el feriado) | Investigar la causa (¿un evento, un error del pipeline?), anotarlo y vigilar el MAE cuando llegue la verdad; no reentrenar todavía. |
| Sí | Sí | **Deriva de datos que daña al modelo** (llegan viajes que aprendió mal o no vio) | Revisar primero que no sea un error de datos; si es real, reentrenar con datos recientes que incluyan el nuevo tipo de viaje. |
| No | Sí | **Deriva conceptual** (como el aumento): lo que llega es igual, cambió la relación con la tarifa | Confirmar con el negocio (¿cambió el precio?), y reentrenar con los viajes y tarifas posteriores al cambio, o ajustar mientras tanto; las predicciones del modelo actual no son confiables. |

Mientras llega la verdad, el PSI es la única señal: una alerta de deriva sin MAE todavía se trata como "a vigilar", no como "el modelo está mal".

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

Una semana con muchos más viajes en **hora pico** (por ejemplo, un paro de transporte público en días de semana): la hora no es una de las dos features vigiladas. La simulé con el modelo del Ejercicio 1, dando 8 veces más probabilidad a los viajes de hora pico: el 80% de la semana fue en hora pico (contra ~30% normal), y aun así el PSI de distancia fue **0.076**, por debajo del umbral; el monitor no la vería. **No empeoró el modelo** (MAE 1.16), porque `es_hora_pico` está entre sus features y aprendió ese efecto. Lo mismo con una semana de casi todo **efectivo** (80%, PSI 0.061, MAE 1.20) o de fin de semana (PSI 0.065, MAE 1.07). Este tipo de deriva solo dañaría al modelo si llevara a combinaciones que no vio en entrenamiento; para verla habría que vigilar también la hora, el día y el método de pago.

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

**Deriva de datos:** la más probable es la **renovación de la flota** (entran modelos de disco nuevos o cambia la mezcla, por ejemplo más C1) y el crecimiento natural de `fallas_previas_rack` con el tiempo. En la simulación (`psets/proyecto/monitoreo/simular_deriva.py`), 4 veces más C1 da PSI de 0.42 en `model` y **no empeora** al modelo (AP 0.070 contra 0.064): esos discos ya estaban en el entrenamiento. Un modelo de disco nuevo sí lo empeoraría, porque el one-hot lo deja sin categoría.

**Deriva conceptual:** un **problema de firmware o de un lote de fabricación** que hace fallar discos que antes no fallaban. Simulado en A1 (3% de fallas extra): la AP baja de 0.064 a 0.040 y el PSI no se mueve. Ya pasó algo así en los datos reales: los C1 de WPS casi no fallaban en entrenamiento (0.24%) y en 2019-07 fallaron 23. El umbral elegido es **0.10**: las ventanas normales no pasan de 0.005, el crecimiento natural de un semestre llega a 0.087, y la renovación de flota se detecta siempre. La alerta está en `servicio/api.py` (`/deriva`, con `servicio/deriva.py`).

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

La trato como **"revisar", no como "reentrenar"**: averiguo qué cambió (¿llegó un lote de discos nuevos?, ¿un error del inventario, como una columna vacía o un rack mal registrado?), lo anoto, y sigo mirando el recall cuando lleguen las fallas, porque con 6 meses de demora "no cambia" puede significar "todavía no se ve". Si la causa es real y esperada (una renovación de flota con modelos de disco que el modelo ya conoce), actualizo la referencia del PSI al reentrenar. Si es un modelo de disco nuevo, ahí sí planifico reentrenar en cuanto haya fallas suyas. Es la condición 2 de [`docs/criterio_retirada.md`](../../psets/proyecto/docs/criterio_retirada.md).

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Con otro científico de datos puedo hablar del **cómo**: métricas técnicas, decisiones de modelado y sus límites. A quien paga la factura le importa el **qué y el para qué**: qué decisión mejora, cuánto dinero o riesgo representa, qué tan seguro estoy y qué necesito de él, en sus términos y sin jerga.

- **Al científico de datos:** "Servimos una red de 64 neuronas con MAE de 1.17 en prueba, monitoreada con PSI sobre distancia y zona (umbral 0.15) y con el MAE semanal contra las tarifas cobradas, que detectó deriva conceptual desde el 16 de noviembre."
- **A quien paga:** "La app le muestra al pasajero un precio que se equivoca en poco más de un dólar por viaje, y el sistema nos avisó a tiempo que, desde el aumento de tarifas de noviembre, estamos cotizando unos 4 dólares por debajo de lo que se cobra, así que hay que actualizar el modelo esta semana."
