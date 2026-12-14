# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [x] Corrí `cargar.py` sin resolver y leí el período provisional.
- [x] TODO 1: el período sale de `arrival_date`.
- [x] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.
- [x] `comprobar.py` dice `Etapa 1: OK`.

**Respuesta 1 (TODO 1 y 2):** con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?

Con el período provisional, la validación empezaba el **1 de julio de 2015**: era una muestra al azar de 1 de cada 5 reservas (`id_reserva % 5 = 0`) desde el inicio de los datos hasta abril de 2017, mezclada en el tiempo con el entrenamiento (las dos iban de 2015-07-01 a 2017-04-30, con 19 416 y 77 615 reservas). Si el modelo se usa por primera vez en enero de 2017, al entrenar así sabría cosas **del futuro**: reservas con llegada de enero a abril de 2017 (y lo que les pasó: si se cancelaron), la temporada y los precios de 2017, el comportamiento de agentes y países en esos meses. La validación se vería mejor de lo que el modelo puede rendir de verdad. Con el corte por fecha queda: entrenamiento 78 589 reservas (2015-07-01 a 2016-12-31, 36.2% canceladas), validación 18 442 (2017-01-01 a 2017-04-30, 36.5%) y producción 22 177 (2017-05-01 a 2017-08-31, 40.6%).

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [x] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [x] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [x] Corrí `entrenar.py` y leí el costo de los dos modelos.
- [x] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [x] `comprobar.py` dice `Etapa 2: OK`.

**Respuesta 2 (antes del TODO 5):** costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?

**`reservation_status`**: vale `Canceled`, `No-Show` o `Check-Out`, es decir, **es la respuesta** escrita de otra forma. Con ella los dos modelos aciertan todo (costo 0, recall 1.0, precisión 1.0, contra 673 600 euros sin modelo). Su valor se conoce el día en que **la reserva se cancela** o el día en que **el huésped llega o se va** (`reservation_status_date`), siempre después del lunes en que hay que decidir: es fuga del objetivo, como la duración del viaje en el caso de los taxis.

**Respuesta 3 (después del TODO 5):** ¿qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?

Gana el **bosque aleatorio**, con umbral **0.5** y un costo en validación de **421 900 euros** (recall 0.581, precisión 0.849). La línea base (regresión logística) cuesta 444 100 con umbral 0.55. Frente a no sobrevender nunca (673 600 euros), el bosque **ahorra 251 700 euros, un 37.4%**, en los cuatro meses de validación. Contra la línea base, el ahorro extra es de 22 200 euros (5%).

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [x] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [x] TODO 7: la versión nueva tiene el alias `produccion`.
- [x] Vi la versión, su etiqueta `umbral` y su corrida en la pestaña **Models** de MLflow.
- [x] `comprobar.py` dice `Etapa 3: OK`.

**Respuesta 4:** en MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves?

Porque `registrar.py` solo mira la **última ejecución** de `entrenar.py` (filtra por el parámetro `ejecucion`, la fecha y hora de la corrida): las corridas con costo 0 son de la ejecución anterior, la que todavía tenía `reservation_status`. Si las hubiera considerado, habría registrado el modelo con fuga, que no se puede usar el lunes porque esa columna no existe todavía. Las columnas con que se entrenó el modelo de `produccion` están en la **corrida** de la versión: en la pestaña **Models**, la versión 1 de `cancelaciones-hotel` (alias `produccion`, etiqueta `umbral = 0.5`) enlaza a su corrida (`bosque`), y ahí el parámetro **`columnas`** lista las 22 columnas, sin `reservation_status`. Además, el artefacto `modelo` guarda el pipeline completo con su preparación.

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [x] TODO 8: la consulta trae las llegadas del lunes al domingo.
- [x] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [x] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.
- [x] `comprobar.py` dice `Etapa 4: OK`.

**Respuesta 5:** ¿cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?

La semana del 7 de agosto tiene **1089 llegadas** y el modelo (versión 1, umbral 0.5) marca **236 para sobrevender** (22%). Se decide en lote porque el área de ingresos revisa una vez por semana qué habitaciones volver a vender. Haría falta puntuar **en línea**, al momento de cada reserva, si la decisión se tomara en ese momento: por ejemplo, si el hotel quisiera pedir un depósito o una tarifa no reembolsable a las reservas con alta probabilidad de cancelar, ofrecer otra tarifa en el sitio web, o sobrevender dinámicamente en el motor de reservas con cada reserva nueva (sobre todo con llegadas a pocos días, que no esperan al lunes). Ahí la respuesta se necesita en milisegundos, mientras el cliente reserva.

**Respuesta 6 (TODO 10):** antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?

Decía **`PASSED`** (mientras las otras dos fallaban, porque `puntuar` todavía no devolvía las columnas). No prueba nada porque la prueba solo llama a `puntuar` dos veces y no tiene ningún `assert`: pasa siempre que no se lance una excepción, aunque `sobrevender` fuera siempre `False` (como en el código sin resolver) o ignorara el umbral. Una prueba que no puede fallar no protege nada. Con los `assert`, comprueba que con umbral 0.3 se sobrevenden las tres reservas (probabilidad 0.333) y con 0.4 ninguna.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [x] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [x] `con_decision`, sin `TODO`: sigue el docstring.
- [x] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.
- [x] `comprobar.py` dice `Etapa 5: OK`.

**Respuesta 7:** ¿qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?

| mes | recall | costo con modelo | costo sin modelo | PSI de `lead_time` | decisión |
|---|---|---|---|---|---|
| 2017-05 | 0.586 | 159 300 | 276 200 | 0.162 | mantener |
| 2017-06 | 0.596 | 151 400 | 243 800 | 0.234 | mantener |
| 2017-07 | 0.473 | 167 800 | 198 400 | 0.308 | **ajustar** |
| 2017-08 | 0.436 | 147 200 | 181 400 | 0.227 | **ajustar** |

- **Julio** dice `ajustar` por **las dos condiciones**: el PSI (0.308) pasa el umbral de 0.25, y el recall (0.473) baja de 0.85 × 0.581 = 0.494.
- **Agosto** dice `ajustar` solo por el **recall** (0.436); su PSI (0.227) queda debajo de 0.25.

Ningún mes dice `retirar`: el modelo siempre cuesta menos que no usarlo. En euros, de mayo a agosto ahorró **274 100 euros** (625 700 contra 899 800, un 30%). Pero el ahorro se achica: 116 900 en mayo, 92 400 en junio, y solo **30 600 en julio y 34 200 en agosto**. Sigue conviniendo, pero cada vez menos: hay que reentrenar antes de que llegue a `retirar`.

**Respuesta 8:** el PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?

En buena parte **mide el verano**. El entrenamiento mezcla todo el año, y en verano las reservas se hacen con mucha más anticipación: la mediana de `lead_time` del entrenamiento es 65 días, la de julio de 2016 es 118 y la de julio de 2017, 148. Compararía julio de 2017 contra **el mismo mes (o la misma temporada) del año anterior**: contra julio de 2016 el PSI es **0.096**, y contra julio-agosto de 2016, **0.072**, muy por debajo del umbral de 0.25 (contra todo el entrenamiento era 0.308). O sea, la alerta de deriva de julio fue sobre todo estacionalidad; la caída del recall, en cambio, sí es real y es la que justifica ajustar. Un PSI con referencia anual dispara cada verano aunque nada cambie.

**Respuesta 9:** ¿qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?

Salen para revisar **julio y agosto**: entre quienes llegaron, a los huéspedes de Portugal se los sobrevendió (y por lo tanto se los reubicó) más de 1.25 veces que al resto, con más de 300 reservas en cada grupo. En **julio**, de cada 100 huéspedes de Portugal que llegaron, a unos **13 se los reubicó** (tasa 0.128, de 578), contra unos **9 de cada 100** del resto (0.088, de 2748); en agosto, 9.6 contra 6.5. En mayo y junio pasaba al revés (Portugal 4.4 y 4.9, resto 6.7 y 9.0).

¿Dejaría `country`? **No sin decidirlo explícitamente.** El modelo usa el país porque las reservas desde Portugal se cancelan más en los datos históricos, pero el costo de ese patrón lo pagan los portugueses que sí llegan: los mandan a otro hotel más que a los demás. Para decidir necesito saber: cuánto empeora el costo y el recall sin `country` (reentrenando sin ella), si el efecto se puede explicar con variables de la reserva y no de la persona (canal, depósito, anticipación, grupos), qué dice la ley y la política del hotel sobre tratar distinto por nacionalidad, y qué consecuencia tiene una reubicación para el huésped (y si puede reclamar). Lo decide la **gerencia del hotel con el área de ingresos y cumplimiento/legal**, no el equipo de datos solo; nuestro trabajo es darles los números de las dos opciones.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

El modelo de cancelaciones le ahorró al hotel 274 100 euros entre mayo y agosto, pero desde julio ahorra un tercio de lo que ahorraba y tiene que actualizarse antes del próximo verano.

**El número que la sostiene, en euros, con su supuesto:**

De mayo a agosto, los errores de sobreventa costaron **625 700 euros con el modelo contra 899 800 sin sobrevender nada** (30% menos), suponiendo que **reubicar a un huésped cuesta 200 euros y una habitación vacía, 100**. El ahorro mensual cayó de 116 900 euros en mayo a 30 600 en julio y 34 200 en agosto.

**La limitación que tienen que conocer:**

El modelo aprendió con reservas de 2015 y 2016, y en julio y agosto de 2017 detecta menos de la mitad de las cancelaciones (43% a 47%, contra 58% al aprobarlo); además, en esos meses reubicó a los huéspedes que reservan desde Portugal casi 1.5 veces más que al resto (13 de cada 100 contra 9 en julio), porque usa el país de origen. Y los costos de 200 y 100 euros son estimaciones: si una reubicación costara más, convendría sobrevender menos.

**El pedido (qué decisión necesitas de ellos):**

Necesitamos su aprobación para dos cosas: reentrenar el modelo con las reservas de 2017 y ponerlo a prueba en septiembre antes de usarlo, y decidir con ustedes (y con el área legal) si el modelo puede seguir usando el país del huésped, sabiendo cuánto ahorro cuesta quitarlo. Mientras tanto, recomendamos seguir usándolo: aun en su peor mes ahorró 30 000 euros.

## Checklist final

- [x] `python comprobar.py` dice `OK` en las cinco etapas.
- [x] `pytest -v` pasa.
- [x] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [ ] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes:** agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?

Con `assigned_room_type` el bosque costaría **419 200 euros** en validación (umbral 0.45), contra 421 900 sin ella: 2700 euros menos. Pero el tipo de habitación **asignada** se conoce recién cuando el huésped **llega** (en el check-in se le asigna la habitación, a veces distinta de la reservada); una reserva cancelada casi nunca tiene una asignación distinta de la reservada (1.9% de las canceladas contra 21.6% de las que llegaron, en entrenamiento). Es otra fuga del objetivo, más sutil que `reservation_status`: el lunes esa columna no tiene el valor final. **No la usaría** para puntuar la semana. (Lo probé fuera de MLflow para no agregar corridas a la última ejecución registrada.)
