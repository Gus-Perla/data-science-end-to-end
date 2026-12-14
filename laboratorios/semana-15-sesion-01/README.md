# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

La vida de un modelo se recorre en fases que van del **diseño y desarrollo** (definir el problema, preparar los datos, entrenar), la **validación** (probarlo contra criterios técnicos, de negocio y de cumplimiento antes de aprobarlo), el **despliegue**, el **monitoreo y mantenimiento** en producción (desempeño, deriva, sesgos, reentrenamientos y nuevas versiones) hasta el **retiro** (*decommissioning*). Un modelo se retira cuando queda **obsoleto** (su desempeño se degradó y reentrenarlo ya no lo arregla, o lo reemplaza uno mejor), cuando el **problema de negocio cambia o desaparece**, o cuando deja de **cumplir una norma** o una política (privacidad, equidad, regulación). Retirarlo es un proceso, no apagarlo: hay que tener listo el **reemplazo** (otro modelo, una regla o el proceso manual), **avisar** a quienes dependen de él, **archivar** el modelo, sus datos y su documentación para auditorías, **registrar la decisión y el motivo**, y cortar sus accesos e integraciones para que nadie lo siga usando por error.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

No. "Obsoleto" o "no cumple una norma" son **motivos**, no **criterios operativos**: no dicen con qué métrica, qué umbral, durante cuánto tiempo ni quién decide. Un lunes cualquiera, con el reporte de monitoreo en la mano, hace falta un criterio escrito **antes** de que pase algo: qué número dispara revisar, ajustar (reentrenar) o retirar; cuántos períodos seguidos tiene que cumplirse para no reaccionar al ruido; qué hacer con los períodos cuya verdad todavía no llegó; qué grupos se miran por separado; qué reemplaza al modelo si se apaga; y quién decide y quién se entera. Sin eso, la decisión depende de quién mire el reporte y de cuán grave le parezca.

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

La misma de la sesión pasada, más precisa: apagaría el modelo de fallas de discos SSD si, durante **dos períodos seguidos** con la verdad ya confirmada, detecta menos fallas que la regla que lo reemplazaría (cambiar discos por antigüedad o por umbrales simples de atributos SMART), o si sus falsas alarmas generan reemplazos innecesarios que cuestan más que las fallas que evita. También lo sacaría si empieza a recibir un modelo de disco que nunca vio o si dejan de llegar atributos que usa. Se volvería a la versión anterior o a la regla manual, y tendrían que enterarse el equipo de operaciones del centro de datos, el dueño del modelo y quien aprobó ponerlo en producción, con la decisión registrada en el registro de modelos.

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

**Esperaría a la siguiente semana para apagarlo**, pero **ajustaría ya** la semana del 16: el MAE (4.29) supera el umbral de ajuste (1.5 × 1.17 = 1.76), así que esa semana empieza el reentrenamiento. El criterio pide dos semanas seguidas con más de 25% de pasajeros afectados para retirar, y así lo aplica el script: la del 16 da `ajustar` y la del 23 (46%), `retirar`.

- **Si lo apago esa misma semana**, pierdo el servicio (la app vuelve a la tarifa de respaldo, menos precisa para los viajes normales) por una semana que podría ser una anomalía: un feriado, un error de datos o un problema del sistema de cobros. Arriesgo apagarlo por una falsa alarma.
- **Si espero a la siguiente**, se confirma que el problema persiste, pero durante otra semana casi la mitad de los pasajeros (unos 110 de 239 viajes) paga más de 20% sobre lo que vio, con el costo en reclamos y confianza. Por eso el ajuste no espera: se empieza a reentrenar desde la primera semana mala.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

No, no tiene por qué valer igual: un promedio de 4.4% puede esconder zonas mucho peores. Esperaba que estuviera peor alguna zona con **pocos viajes de entrenamiento** o con tarifas más variables, donde el modelo aprende menos. El script la encontró: **Harlem**, con **10.3%** de pasajeros pagando más de 20% sobre lo estimado (39 viajes), más del doble del total (4.4%). Es una de las zonas con menos viajes de entrenamiento (196 de 2975, contra 895 de Midtown) y su MAE ya era de 1.76 antes del aumento (el total, 1.18); además el modelo la subestimaba en promedio (los pasajeros pagaron 0.71 dólares más de lo estimado). Ninguna otra zona pasó el criterio: Queens y JFK tienen 0%, Upper East Side 6.8%. Con 39 viajes el dato es frágil (el mínimo es 30), pero es justamente el grupo donde un error cae sobre los pasajeros de un barrio en particular.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

Lo que el criterio deja escrito: el modelo **sale de producción ese día** y entra el **reemplazo** acordado de antemano, por ejemplo una tarifa por fórmula (banderazo más precio por km y por minuto con las tarifas vigentes, y la tarifa fija para JFK–Manhattan), que se puede actualizar en cuanto cambian los precios. Hay que avisar a operaciones, al equipo de la app y a atención al cliente (que va a recibir los reclamos), registrar la decisión y el motivo en el registro de modelos (quitar el alias `produccion`), y no volver a encenderlo hasta que una versión reentrenada con viajes posteriores al 16/11 pase los criterios de aprobación. El pasajero ve en la app un **precio estimado calculado con la fórmula** (idealmente un rango, "entre 18 y 22 dólares", o un aviso de que el precio final lo da el taxímetro), menos ajustado a su viaje que el del modelo, pero honesto con las tarifas actuales.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

**`esperar`**. Su recall ya está calculado (0.394, con 66 fraudes confirmados y un costo de 1717), pero la semana **no es madura**: su domingo es el 29 de noviembre y los fraudes pueden confirmarse hasta 21 días después, el 20 de diciembre. Al 14 de diciembre faltan reclamos por llegar, así que el recall y el costo son provisionales y casi seguro cambian (y los fraudes que llegan más tarde pueden ser justo los no detectados). Juzgarla ahora sería decidir con un número incompleto.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

Las **tarjetas extranjeras**: antes del cambio, el sistema mandó a revisión al **9.8%** de sus pagos legítimos (244 pagos), contra el **3.5%** del total (casi 3 veces). En la unidad de quien paga: de cada **100 compras legítimas con tarjeta extranjera, unas 10** van a revisión manual (un turista que espera, al que se le pide verificación o se le demora el cobro); en el total son **unas 3 o 4 de cada 100**, y entre las tarjetas nacionales, unas 3. Y no se gana más detección por eso: el recall en tarjetas extranjeras (0.73) fue casi igual al de las nacionales (0.75).

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

**Ajustar**, no retirar ni seguir igual. No hay que retirarlo: el modelo detecta los fraudes igual de bien en los dos grupos y el problema es un costo que cae desproporcionadamente sobre un grupo, no un fallo general. Pero tampoco seguir igual: los clientes extranjeros reciben casi tres veces más revisiones sin que eso detecte más fraude. Opciones: un umbral distinto por grupo, más datos o features que distingan mejor a un turista legítimo de un fraude, o un proceso de revisión más rápido para ese grupo. Lo tiene que decidir el **dueño del producto o de pagos junto con el equipo de riesgo** (y cumplimiento o legal, porque tratar distinto por origen de la tarjeta puede rozar la discriminación por nacionalidad), no solo el equipo de datos. Necesitan saber: cuántos clientes afecta y con qué consecuencia (tiempo de espera, compras abandonadas, reclamos), cuánto fraude hay en ese grupo y cuánto cambiaría el costo con cada opción, y que el recall no mejora por revisarlos más.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

Con `HOY = "2026-12-21"`, la semana del 23 pasa a ser **madura** (su domingo 29 + 21 días = 20 de diciembre) y se confirman más fraudes: pasa de 66 a **82 fraudes**, el recall de 0.394 a **0.402** y el costo de 1717 a **2056**. Ahora supera 2 × 867 = 1734, y como la semana del 16 también lo superaba (2359), se cumplen **dos semanas seguidas con daño**: la decisión pasa de `esperar` a **`retirar`**. Una semana de espera cambió la decisión porque llegaron los 16 fraudes que faltaban, y 9 de ellos no se habían detectado (los detectados pasaron de 26 a 33): cada uno suma 40 dólares al costo. Con los datos incompletos, el costo parecía estar debajo del umbral.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

La **condición 5 (por grupo)**: en el semestre 2019-07, el recall en la aplicación WPS fue **0.125** (3 de 24 fallas anticipadas), menos de la mitad del recall total (0.429), con más de 20 fallas en el lote. Con un solo lote corresponde **revisar** (y avisar al equipo de WPS); si se repite el próximo semestre, ajustar. Ninguna condición de ajuste o retiro general se cumple: el recall del lote (0.43 en prueba, 0.58 en la simulación de 8000 discos) está sobre 0.32 y el costo es 30% menor que no hacer nada. La de deriva tampoco: PSI de 0.064 en `fallas_previas_rack`, debajo de 0.10. Criterio completo: [`psets/proyecto/docs/criterio_retirada.md`](../../psets/proyecto/docs/criterio_retirada.md).

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

En la **aplicación (`app`) WPS**: cada aplicación es un servicio con sus propios usuarios internos, y cuando una falla no se anticipa, la degradación y el riesgo de perder datos los sufre ese servicio. WPS es el grupo con peor recall entre los que tienen suficientes fallas para juzgarlo (0.125, contra 0.431 en WSM y 0.639 en RM), y la causa es deriva conceptual en el grupo: el 61% de sus discos son C1, pero en entrenamiento los C1 de WPS casi no fallaban (0.24%), y en 2019-07 fallaron 23. Elegí la aplicación y no el modelo de disco porque el modelo de disco es una característica del hardware, no de quién sufre la falla; y no juzgo aplicaciones con menos de 20 fallas por lote (DB, WS, SS), porque una sola falla cambia su recall por completo.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.
