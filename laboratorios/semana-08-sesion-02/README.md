# Semana 8, Sesión 2: Exploración y visualización de datos

> Objetivo de la sesión: explorar el dataset de tu proyecto con estadística descriptiva y visualizaciones para identificar patrones, outliers y supuestos que romperían un modelo antes de entrenarlo.

**Lectura previa de esta sesión:** ["A Data Scientist's Essential Guide to Exploratory Data Analysis"](https://towardsdatascience.com/a-data-scientists-essential-guide-to-exploratory-data-analysis-25637eee0cf6/), Towards Data Science.

**Referencia de esta sesión:** [Machine Learning Zoomcamp, Módulo 1 (DataTalksClub)](https://github.com/DataTalksClub/machine-learning-zoomcamp).

## Requisitos antes de esta sesión

pandas y matplotlib ya vienen en el Codespace. En tu laptop, instálalos con `pip install -r requirements.txt` desde la raíz del repositorio. Verifica con:

```
python3 -c "import matplotlib; print(matplotlib.__version__)"
```

Los laboratorios de hoy son notebooks de Jupyter, como el diagnóstico de la Semana 4: cada gráfico aparece debajo de la celda que lo dibuja. Una exploración se lee para decidir qué hacer con los datos; por eso va en un notebook y no en un script.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué preguntas responde la exploración de datos antes de entrenar cualquier modelo?**

El artículo organiza la exploración en tres tareas, y cada una responde un grupo de preguntas:

1. **Vista general y estadística descriptiva:** ¿cuántas filas y columnas hay?, ¿de qué tipo es cada variable (numérica o categórica)?, ¿cuántos faltantes y cuántas filas duplicadas tiene?
2. **Evaluación y visualización de cada variable y de sus relaciones:** ¿cómo se distribuye cada variable?, ¿hay valores fuera de rango?, ¿qué variables se mueven juntas y cuáles están relacionadas con el objetivo?
3. **Calidad de los datos:** ¿hay faltantes, duplicados, categorías desbalanceadas, columnas llenas de ceros, columnas redundantes o muy correlacionadas, inconsistencias? ¿Hay alguna variable que filtre el objetivo (*data leakage*)?

En resumen: qué datos tengo, en qué estado están y qué preparación necesitan antes de modelar. El artículo también insiste en que esto no se hace una sola vez, sino que se repite en cada paso del preprocesamiento.

**El artículo distingue la exploración de una sola variable de la exploración de la relación entre dos. ¿Qué herramienta propone para cada una?**

- **Una sola variable (análisis univariado):** estadística descriptiva (media, desviación estándar, cuantiles, asimetría, curtosis) junto con un **histograma** si es numérica, y tabla de frecuencias con **gráfico de barras** si es categórica.
- **Relación entre dos (análisis multivariado):** el **gráfico de interacción** entre dos variables (una dispersión, por ejemplo `age` contra `hours.per.week`) y la **matriz de correlación**, que se muestra como mapa de calor y le pone un número a la fuerza de la relación (Spearman entre numéricas, V de Cramér entre categóricas).

El artículo automatiza todo con `ydata-profiling`, pero en este laboratorio hacemos lo mismo a mano con pandas y matplotlib: `describe()` + `hist` para una variable, `scatter` + `groupby` + `corr` para dos.

## Pregunta de apertura

Entrenas un modelo que predice la tarifa de un viaje en taxi. Sin que lo sepas, 15 de los 3000 viajes tienen una tarifa de 999.99 por un error de captura. ¿Qué le pasa al modelo? ¿Lo notarías mirando solo su resultado final?

Un modelo de regresión que minimiza el error cuadrático intenta acercarse a esos 15 puntos, porque cada uno aporta un error enorme (casi 1000 contra una tarifa típica de 22). La pendiente y el intercepto se desplazan hacia arriba y el modelo sobreestima las tarifas normales. Solo con esos 15 viajes, la media de la tarifa pasa de 26.52 a 31.39 y la desviación estándar a 70.99, más del triple de la mediana. Mirando solo el resultado final probablemente no lo notarías: verías un RMSE alto y pensarías que al modelo le faltan variables o que el problema es difícil. Para descubrirlo hay que mirar los datos antes de entrenar: un `describe()` con un máximo de 999.99 o un histograma con una barra aislada a la derecha.

## Ejercicio 1: resumen, distribución y atípicos

Notebook: [`starter/ejercicio1_explorar.ipynb`](./starter/ejercicio1_explorar.ipynb), sobre [`starter/viajes_taxi.csv`](./starter/viajes_taxi.csv): 3000 viajes en taxi de Nueva York, con fecha y hora de inicio, zona de origen y de destino, distancia, duración, pasajeros, método de pago, tarifa y propina. Ya lee el archivo y arma los gráficos; faltan 4 `TODO`. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1), antes de ver la solución:** en `describe()`, ¿qué dos valores de la tabla te harían sospechar de un error sin necesidad de graficar nada?

- El **máximo de la tarifa, 999.99**, cuando el percentil 75 es 32.55. Además, el valor tiene la forma típica de un valor de relleno, y explica por qué la media (31.39) está muy por encima de la mediana (22.60).
- El **mínimo de `duracion_min`, -74.0**. Una duración negativa es imposible.

(La columna `pasajeros` también avisa: su `count` es 2880 y no 3000, y su mínimo es 0.)

**Respuesta 2 (TODO 2):** mira el histograma después del TODO 2. ¿Por qué casi todo el histograma queda comprimido a la izquierda?

Porque el eje x tiene que llegar hasta 999.99 para mostrar los 15 viajes con tarifa de error, y con 50 barras cada una cubre unos 20 dólares: casi todas las tarifas reales (de 1.60 a 70, con mediana 22.60) caen en las primeras tres o cuatro barras, y las 15 de 999.99 quedan como una barra aislada en el extremo derecho, con el resto del eje vacío. El valor extremo define la escala del gráfico, como define la media (31.39) y la desviación (70.99).

**Respuesta 3 (TODO 3 y 4):** la regla del IQR marca más de 300 viajes con tarifa atípica. ¿Esperas que todos sean errores? ¿Cómo lo averiguarías?

No. La regla del IQR marca 334 viajes (todos por arriba de 32.55 + 1.5·18.56 ≈ 60.4), pero solo 15 son el error 999.99. Los otros 319 incluyen 302 viajes con tarifa exactamente 70.00, y el resto son viajes largos de verdad. Para averiguarlo, contaría con `value_counts()` las tarifas atípicas (un valor exacto repetido cientos de veces es una regla, no ruido) y cruzaría esas filas con las zonas de origen y destino y con la distancia. Si las tarifas altas corresponden a viajes largos o al aeropuerto, son reales y hay que conservarlas. Que un valor sea atípico no lo convierte en un error.

**Lo que confirmó la salida, TODO por TODO:**

- **TODO 1:** `describe()` muestra el máximo de `tarifa` en 999.99 (con media 31.39 y desviación 70.99, contra mediana 22.60), el mínimo de `duracion_min` en -74.0 y `pasajeros` con 2880 valores y mínimo 0.
- **TODO 2:** el histograma queda comprimido a la izquierda, con una barra aislada en 999.99.
- **TODO 3:** Q1 = 13.99, Q3 = 32.55, IQR = 18.56, **límite superior 60.40**: **334 viajes** atípicos.
- **TODO 4:** de los 334, **15** tienen la tarifa de error 999.99, **302** tienen una tarifa exacta de 70.00 y **17** son tarifas altas de viajes largos (la siguiente más frecuente, 64.16, aparece una sola vez). Además hay **10** duraciones negativas.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: relaciones entre variables

Solo o en pareja. Notebook: [`starter/ejercicio2_relaciones.ipynb`](./starter/ejercicio2_relaciones.ipynb), sobre el mismo `viajes_taxi.csv`. Quita solo los errores que el Ejercicio 1 ya confirmó y completa los 5 `TODO`: dispersión de distancia contra tarifa, propina por método de pago, correlaciones con la tarifa, y pasajeros vacíos o en 0. La última celda imprime una comprobación por TODO: completa los 5 hasta que todas digan `OK`.

**Hallazgo 1: qué muestra el gráfico de distancia contra tarifa, además de la tendencia general.**

Después de quitar los 25 errores confirmados (15 tarifas de 999.99 y 10 duraciones negativas) quedan 2975 viajes. La tendencia general es una recta muy limpia (correlación de 0.96), pero el gráfico muestra dos patrones que no la siguen:

- **Una línea horizontal en tarifa = 70:** son **300 viajes** con tarifa exactamente 70.00, todos entre JFK y Manhattan (Midtown, Lower Manhattan, Upper East y West Side, Harlem), con distancias entre 13 y 45 km. Es la tarifa fija del aeropuerto: el precio no depende de la distancia. Los otros 73 viajes de JFK (hacia Brooklyn, Queens o dentro del aeropuerto) sí cobran por taxímetro. No son errores y no hay que quitarlos, pero un modelo lineal con solo la distancia los predice mal: hay que darle una variable que indique "viaje JFK–Manhattan".
- **Una columna vertical en distancia = 0:** son **25 viajes** con `distancia_km = 0` pero con duraciones de 3.9 a 81 minutos y tarifas de 7.23 a 70.00 (mediana 25.18). En 23 de ellos el origen y el destino son zonas distintas. La distancia no se registró, y estos viajes sí son un error de captura: hay que quitarlos o tratarlos como faltantes, porque le enseñarían al modelo que distancia 0 puede costar 30.

![Distancia contra tarifa](./plantilla-ejercicio2/figuras/distancia_vs_tarifa.png)

**Hallazgo 2: qué pasa con la propina según el método de pago, y si crees que describe a los pasajeros o al sistema que registra los datos.**

| método de pago | viajes | propina promedio | viajes con propina 0 |
|---|---|---|---|
| efectivo | 888 | 0.00 | 888 (100%) |
| tarjeta | 2027 | 4.73 | 0 (0%) |

**Todos** los viajes en efectivo tienen propina 0 y **ninguno** con tarjeta la tiene. Esto describe al sistema, no a los pasajeros: es imposible que 888 de 888 personas que pagan en efectivo no dejen propina. El taxímetro solo registra la propina cuando se cobra con tarjeta, y la que se da en efectivo nunca entra al sistema. Por eso, en efectivo, `propina = 0` significa "dato no registrado", no "no dejó propina". Un modelo de propinas entrenado con todo el dataset aprendería que pagar en efectivo hace que la gente no deje propina, una conclusión falsa. Lo correcto es modelar la propina solo con viajes pagados con tarjeta.

Además, `groupby` ignora en silencio los **60 viajes con `metodo_pago` vacío** (888 + 2027 = 2915, no 2975). Hay que decidir explícitamente qué hacer con ellos.

**Hallazgo 3: la duración tiene una correlación con la tarifa tan alta como la distancia. Si el modelo tiene que estimar la tarifa en el momento en que alguien pide el taxi, ¿puede usar la duración?**

| variable | correlación con la tarifa |
|---|---|
| distancia_km | 0.960 |
| duracion_min | 0.956 |
| propina | 0.633 |
| pasajeros | -0.051 |

No. La duración real del viaje solo se conoce cuando el viaje termina, igual que la tarifa. Usarla sería **fuga de información** (*data leakage*), que es justo lo que el artículo advierte al revisar las correlaciones con el objetivo: una variable que se correlaciona "demasiado bien" puede ser un *leaker*. El modelo se vería excelente en la evaluación y fallaría en producción, porque en el momento de pedir el taxi esa columna no existe. Lo mismo pasa con la **propina** (0.633): se decide después de conocer la tarifa y se calcula sobre ella. Al pedir el taxi sí se conocen el origen, el destino, la hora y una distancia estimada por la ruta. Si el tiempo importa, se puede usar una duración *estimada* (por ejemplo, el promedio histórico para ese par de zonas a esa hora), nunca la real.

Por último, `pasajeros` casi no se relaciona con la tarifa (-0.051) y tiene problemas de calidad: **119 viajes vacíos y 19 en 0**. No aporta información y, si se usa, hay que imputar o descartar esas 138 filas.

## Ejercicio 3: explora el dataset de tu proyecto

Usa el archivo que tu pipeline de la Semana 7 deja listo para modelar. Copia la plantilla [`plantilla-eda/explorar_proyecto.ipynb`](./plantilla-eda/explorar_proyecto.ipynb) a `psets/proyecto/modelado/`: el notebook es tu entregable, con el código, lo que mostró y lo que concluyes en el mismo lugar.

### Paso 1: resumen y variable objetivo (5 minutos)

Reemplaza la ruta del archivo y el nombre de la columna que tu modelo va a predecir. Corre los pasos 1 a 3: filas, columnas, faltantes por columna, la distribución del objetivo y cuántos atípicos marca el IQR.

### Paso 2: relaciones (10 minutos)

Completa el paso 4: la relación entre tu objetivo y la variable que esperas que más influya.

### Paso 3: tres hallazgos que afectarían el modelado (10 minutos)

En el paso 5 del notebook, para cada hallazgo: una celda de código con el número o el gráfico que lo confirma, y debajo, en la celda de texto, qué encontraste y qué cambia en el modelo por su causa (una fila que quitas, una columna que no puedes usar, una variable que hay que transformar). Antes de hacer commit, reinicia el kernel y corre todo.

**Ruta de tu notebook de exploración en tu fork:**

[`psets/proyecto/modelado/explorar_proyecto.ipynb`](../../psets/proyecto/modelado/explorar_proyecto.ipynb), sobre `psets/proyecto/data/processed/ssd_semestres.csv` (lo generan `ingesta/traer_datos.py` y `calidad/limpiar.py` a partir de los dos archivos de SSD de `plantilla-eda/`). Los tres hallazgos: la tasa de fallas crece con el tiempo (0.44% → 0.77% por semestre: división por fecha y métricas para clase rara), los atributos SMART solo existen para los discos que ya fallaron (no se pueden usar) y las fallas se concentran en algunos nodos (2.87% contra 0.50%: feature de vecindario).

## Antes de la próxima sesión

**Lectura:** ["Feature Engineering that Makes Business Sense"](https://towardsdatascience.com/feature-engineering-that-makes-business-sense-419b9403236e/), Towards Data Science.

La tarifa fija de JFK y la hora del día no existen como columnas del dataset de taxis. ¿Cómo le darías esa información a un modelo?

Creando columnas derivadas de las que sí existen, con conocimiento del negocio: una columna binaria `es_tarifa_fija` que vale 1 cuando el viaje va de JFK a Manhattan o al revés (para que el modelo no tenga que adivinar ese precio desde la distancia), y de `fecha_hora_inicio` la hora, el día de la semana, si es fin de semana y si es hora pico (y la hora como seno y coseno, para que 23 y 0 queden cerca). Todas existen en el momento de pedir el taxi.
