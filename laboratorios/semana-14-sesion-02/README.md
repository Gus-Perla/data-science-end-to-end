# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Hay que saber **quién es** (su rol, su nivel técnico y cuánto sabe del problema), **qué le importa** (sus objetivos, qué decisión tiene que tomar, cuáles son sus métricas de negocio) y **qué espera de la reunión**: un dato para decidir, una justificación, una explicación del método. Con eso se elige el nivel de detalle y el ángulo del mensaje. Sobre la jerga técnica, la recomendación es **evitarla o traducirla**: hablar en el lenguaje de la audiencia (dinero, clientes, tiempo, riesgo), explicar con analogías y ejemplos concretos, y si hace falta un término técnico, definirlo en una frase. El detalle técnico queda para quien lo pida, en un anexo.

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

Un lugar **explícito**: hay que decirlas, no esconderlas. Mostrar las limitaciones de los datos y del modelo, y la incertidumbre de los resultados (rangos, supuestos, condiciones en que el resultado deja de valer), da **credibilidad** y evita que la audiencia tome decisiones con más confianza de la que el análisis permite. Pero se dicen en el lenguaje de la audiencia y conectadas con la decisión ("esto vale mientras no cambien los precios", "el ahorro podría estar entre X e Y"), no como una lista técnica de advertencias.

## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

**Para un científico de datos:** "Servimos una red de 64 neuronas con MAE de 1.17 en prueba, monitoreada con el MAE semanal contra las tarifas cobradas y con PSI sobre distancia y zona, y desde el 16 de noviembre tiene deriva conceptual: el MAE subió a 4.3 sin deriva en las entradas."

**Para quien paga:** "Desde el aumento de tarifas del 16 de noviembre, casi la mitad de los pasajeros paga más de 20% sobre el precio que la app le mostró, y hay que actualizar el modelo esta semana para dejar de generar reclamos."

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

Le diría **el porcentaje de pasajeros que pagan más de 20% de lo que se les mostró** (`pagan_20_mas`): pasó de **3%** y **6%** en las dos primeras semanas a **47%** y **46%** desde el 16 de noviembre. Es lo que ella entiende y le importa: cada uno de esos viajes es un pasajero que puede reclamar. Como complemento, la `diferencia`: en promedio cada pasajero paga **4.23 dólares más** de lo estimado (antes, 0.16 y -0.07). El MAE (4.29) no le dice si el error es a favor o en contra del pasajero ni qué consecuencia tiene.

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

| | Técnico | Ejecutivo |
|---|---|---|
| **Métrica** | MAE en dólares por viaje | % de pasajeros que pagaron más de 20% sobre lo estimado |
| **Título** | Descriptivo: qué se mide ("Error absoluto medio por semana y tipo de tarifa") | La conclusión: "Desde el 16/11, casi la mitad de los pasajeros paga 20% más de lo que le mostramos" |
| **Series** | Dos (taxímetro y tarifa fija), barras agrupadas | Una sola |
| **Referencia** | Línea punteada con el MAE de prueba (1.17) | Ninguna: la comparación son las barras grises de antes |
| **Colores** | Uno por serie (azul y gris), sin significado de alerta | Gris para lo normal, rojo para las dos semanas del problema |
| **Etiquetas** | Eje con la unidad, leyenda | Valor escrito encima de cada barra, sin leyenda, sin bordes superiores |
| **Detalle** | Muestra que la tarifa fija sigue bien (0.2 a 0.4) y que el problema es el taxímetro (4.6 a 4.8) | Esconde ese detalle: solo importa cuántos pasajeros se ven afectados |

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

**Título:** El MAE de la versión 1 se multiplicó por 3.7 desde el 16/11 solo en viajes por taxímetro, sin deriva en las entradas: es deriva conceptual.

![Gráfico técnico](./starter/ejercicio1/grafico_tecnico.png)

- Unimos las 1156 predicciones de noviembre con la tarifa cobrada: MAE semanal de 1.18 y 1.34 hasta el 15/11, y de 4.29 y 4.30 después (referencia de prueba: 1.17).
- El error está en el taxímetro (4.75 y 4.62); la tarifa fija sigue en 0.2 a 0.3, y el sesgo es de +4.2 dólares (subestimamos).
- El PSI de distancia y zona no se movió: cambió el precio por km (de 3.35 a 4.0, ~20%), no los viajes. Hay que reentrenar con viajes posteriores al 16/11.
- Limitación: solo hay dos semanas después del cambio (547 viajes), y no sabemos si el aumento fue único o seguirá.

**Diapositiva ejecutiva** (para la gerente de operaciones):

**Título:** Desde el aumento de tarifas del 16/11, casi la mitad de los pasajeros paga 20% más de lo que la app les muestra.

![Gráfico ejecutivo](./starter/ejercicio1/grafico_ejecutivo.png)

- Qué pasó: el precio que mostramos se quedó con las tarifas de octubre; desde el 16/11 cada pasajero paga en promedio 4.2 dólares más de lo anunciado (antes, casi lo mismo).
- Qué cuesta: 47% de los pasajeros recibe un cobro 20% mayor al que vio, unos 1000 a 1300 dólares por semana de diferencia y el riesgo de reclamos y pérdida de confianza.
- Qué recomendamos: actualizar el modelo con los viajes de las dos últimas semanas (unos días de trabajo) y avisarnos de cada cambio de tarifa antes de que entre en vigor.
- Qué necesitamos de usted: la confirmación del aumento y su fecha, y aprobación para publicar la versión nueva.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

"La semana del 2026-11-16, el fraude que no detectamos y las revisiones costaron 2359 dolares, 2.7 veces una semana normal."

Le falta lo que la convierte en una decisión: **por qué pasó**, **qué recomendamos hacer**, **qué se necesita de ella** (presupuesto, aprobación, una persona) y **cuánto se pierde si no se hace nada** (unos 6000 dólares más al mes). También le falta decir que la cifra depende de suposiciones (40 dólares por fraude) y que las semanas siguientes todavía no están confirmadas. Una cifra sola genera preocupación, no una decisión.

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

Desde la semana del 16 de noviembre, el sistema antifraude detecta solo 1 de cada 4 fraudes, cuando antes detectaba 3 de cada 4. Esa semana el fraude que no detectamos y las revisiones costaron 2359 dólares, 2.7 veces una semana normal (867), y si sigue así son unos 6000 dólares más por mes. Recomendamos reentrenar el modelo con los fraudes confirmados de noviembre y, mientras tanto, bajar el umbral para mandar más pagos a revisión. Necesitamos su aprobación para el cambio y unas 10 horas más por semana del equipo de revisión mientras dura. El riesgo que queda es que la semana del 23 todavía no está confirmada (los reclamos llegan hasta el 20 de diciembre) y que el nuevo modelo tarde unas semanas en demostrar que funciona.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

En los dos, pero distinto. En el **técnico**, como supuesto explícito del cálculo, con su origen (Semana 11) y un análisis de sensibilidad. En el **ejecutivo**, en una frase al final, porque es justamente la incertidumbre que puede cambiar su decisión: "la estimación supone que cada fraude nos cuesta 40 dólares; si fuera la mitad, el problema sigue siendo 2.5 veces una semana normal". Si el costo real fuera **20 dólares**, la semana del 16 costaría **1259** dólares contra 507 de una semana normal (**2.5 veces**) y un mes así, **3008 dólares más** (en lugar de 5968). La recomendación **no cambia**: el problema sigue siendo grande en relación con lo normal, porque los fraudes no detectados casi se triplicaron (de 17-19 a 55). Lo que cambia es la urgencia, y cuánto conviene gastar en revisión manual extra mientras se reentrena.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

**109 000 dólares de ahorro por semestre** (368 500 sin hacer nada contra 259 500 con la lista), y su traducción a "4 de cada 10 fallas anticipadas" y "cerca de 1 millón en la flota completa". Sale de la métrica del negocio de `modelado/validacion_proyecto.ipynb`: los supuestos de 500 dólares por falla no anticipada y 10 por disco vigilado, aplicados a la matriz de confusión del semestre de prueba con el umbral 0.015. La técnica muestra la AP (0.054) y la validación temporal; el costo en dólares solo está en la ejecutiva. Las diapositivas: `psets/proyecto/docs/resultados_tecnico.pdf` y `resultados_ejecutivo.pdf` (las genera `docs/diapositivas.py`).

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

Que **el modelo solo compensa si la acción preventiva es barata**. En la técnica: "Con una acción de 50 USD, ningún umbral le gana a no hacer nada." En la ejecutiva: "Usar la lista cada semestre para respaldar y vigilar, no para reemplazar discos: si cada acción costara 50 USD o más, la lista no compensa." También dejé, en las dos, el caso de WPS: en la técnica como "deriva conceptual en WPS: recall 0.125 (3 de 24)"; en la ejecutiva como "en el servicio WPS anticipó solo 3 de 24: lo estamos revisando".

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

Apagaría (o sacaría de producción) el modelo de mi proyecto, que predice fallas de discos SSD, si su desempeño con la verdad que va llegando cae por debajo de la **línea base** o de la regla que se usaba antes (por ejemplo, si detecta menos fallas que reemplazar discos por antigüedad, o si sus falsas alarmas cuestan más que las fallas que evita) durante un período sostenido, o si recibe datos que no puede manejar: un modelo de disco nuevo que no vio, o atributos SMART que dejan de llegar. En ese caso, se vuelve a la versión anterior o a la regla manual. Tendrían que enterarse el equipo de operaciones del centro de datos (que usa las alertas para cambiar discos), el dueño del modelo y quien aprobó ponerlo en producción, y quedar registrado en el registro de modelos con el motivo.
