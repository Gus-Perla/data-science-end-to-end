# Criterio de retirada del modelo de fallas de SSD

Este criterio se escribe antes de que pase nada, para que la decisión de ajustar o apagar el modelo no dependa de quién mire el reporte. Las métricas salen de lo que ya registra el monitoreo (`docs/monitoreo.md`): `monitoreo/desempeno.py`, `/metricas` y `/deriva`. El período es el **lote** (un corte semestral) y, dentro de él, el **mes**, a medida que llegan las fallas.

## Qué reemplaza al modelo si se apaga

**La regla de antes:** priorizar los discos de los modelos con más fallas históricas (C1, C2, B3, A3) y los nodos que ya tuvieron una falla. Es la línea base del PSet 3 (AP 0.022 contra 0.054 del modelo). **Qué pierde operaciones mientras tanto:** en el semestre de prueba, esa regla con el mismo umbral marcaba 2326 discos y anticipaba 20 fallas; el modelo anticipa 316 marcando 5216. Sin el modelo, se vuelve a enterar de la mayoría de las fallas cuando ocurren: unos 109 000 dólares más por semestre en la muestra del 10% (con los supuestos de 500 y 10 dólares).

## Las condiciones

| # | Condición | Métrica (fuente) | Umbral | Períodos seguidos | Respuesta | Riesgo que la justifica |
|---|---|---|---|---|---|---|
| 1 | El lote no corrió completo o con errores | Errores de servidor y discos puntuados (`/metricas`, `puntuar_lote.py`) | Algún 5xx, o menos del 95% de la flota | 1 | **Revisar** (y volver a correr) antes de repartir la lista | Operativo: una lista incompleta deja discos sin vigilar sin que nadie lo sepa |
| 2 | Cambió lo que llega | PSI de `model` o de `fallas_previas_rack` (`/deriva`) | Mayor que 0.10 | 1 | **Revisar**: averiguar si es una renovación de flota o un error del inventario; no se reentrena por esto solo | Operativo: es la única señal del día del corte, pero en la simulación una deriva así no dañó al modelo |
| 3 | El modelo detecta menos fallas que al aprobarlo | Recall del lote con el umbral (`desempeno.py`) | Menor que 0.75 × 0.429 = 0.32, con al menos 30 fallas conocidas | 1 lote | **Ajustar**: reentrenar con los cortes más recientes y elegir el umbral de nuevo | Operativo: cada falla no anticipada cuesta ~500 dólares |
| 4 | El modelo ya no compensa | Costo de los errores con el modelo contra no hacer nada (`desempeno.py`) | Mayor o igual | **2 lotes seguidos** | **Retirar**: volver a la regla de antes | Operativo: el modelo cuesta más de lo que ahorra |
| 5 | Un grupo de clientes recibe el error | Recall por aplicación (`app`) del lote | Menor que la mitad del recall total, en una aplicación con al menos 20 fallas en el lote | 2 lotes seguidos | **Revisar**, y si se repite, **ajustar** para ese grupo (features o umbral propios) | Ético y operativo: ver abajo |

**Por qué estos números de períodos.** Un lote es medio año y tiene entre 700 y 1000 fallas en la flota completa (unas 50 a 75 en la muestra del 10%): el recall de un solo lote ya es confiable, así que ajustar (que es barato y reversible) se decide con uno. Retirar deja a operaciones sin la lista durante un semestre: se exigen dos lotes seguidos, para no apagar el modelo por un semestre raro (como 2019-07, que tuvo 50% más fallas que el anterior). La condición 3 puede dispararse antes de que termine el semestre si ya hay 30 fallas conocidas; la 4, no: el costo solo se conoce con el semestre completo.

## La condición por grupo

**El grupo:** la aplicación que corre en el disco (`app`). Cada aplicación es un servicio con sus propios usuarios internos: cuando el modelo no anticipa la falla de un disco de una aplicación, la degradación y el riesgo de pérdida de datos los sufre ese servicio, no la flota en promedio.

**Lo que ya pasa.** En el semestre de prueba (2019-07), el recall total fue 0.429, pero en **WPS** fue **0.125**: de 24 discos que fallaron, el modelo marcó 3. En WSM (531 fallas) fue 0.431 y en RM 0.639. La causa es un cambio dentro del grupo: el 61% de los discos de WPS son C1 (el modelo de disco más riesgoso), pero en los semestres de entrenamiento los C1 de WPS casi no fallaban (0.24%, contra 1.8% de los C1 de RM), así que el modelo aprendió que "C1 en WPS" es de bajo riesgo. En 2019-07 fallaron 23 C1 de WPS, con una probabilidad mediana de 0.0056, por debajo del umbral. Es deriva conceptual en un solo grupo, invisible en el total. Con el criterio (mínimo 20 fallas por aplicación en el lote), WPS ya cumple la condición 5 en un lote. Las aplicaciones con menos de 20 fallas en el lote (DB, WS, SS, DAE, NAS) no se juzgan: con 1 a 11 fallas, el recall cambia por completo con una sola falla.

**Quién puede reclamar:** el equipo responsable del servicio WPS, que es quien sufre las caídas. Por eso la revisión incluye avisarle.

## Quién decide y quién se entera

| Respuesta | Quién decide | Quién se entera |
|---|---|---|
| Revisar | El responsable del modelo (equipo de datos) | Operaciones; en la condición 5, el equipo de la aplicación afectada |
| Ajustar | El responsable del modelo, con el visto bueno de operaciones | Operaciones; se registra en `docs/despliegue.md` y en el registro de MLflow (versión nueva) |
| Retirar | El responsable de operaciones del centro de datos, con el responsable del modelo | Todos los equipos que usan la lista; se quita el alias `produccion` en el registro y se anota el motivo |

**Para volver a producción,** una versión nueva tiene que cumplir el criterio de `docs/despliegue.md` (mejor AP en validación temporal por más que la variación entre pliegues, menor costo que la versión actual en el último semestre completo, pruebas en verde) y, si se retiró por la condición 4, tener costo menor que no hacer nada en los dos últimos semestres completos.

## Lo que este criterio no ve

- **Un problema que empieza a mitad de un semestre.** Si un lote de fabricación malo empieza a fallar en septiembre, las condiciones 3 y 4 lo ven recién con 30 fallas o al cerrar el semestre: el modelo sigue repartiendo una lista vieja durante meses. El PSI no ayuda, porque los discos no cambian (es deriva conceptual).
- **Un cambio en el costo de las acciones.** Si la acción preventiva pasa a ser reemplazar discos (50 dólares o más), el modelo deja de compensar aunque su recall siga igual; la condición 4 lo vería, pero un semestre tarde. Hay que revisar los supuestos de costo cada vez que cambie la acción.
- **Errores que se compensan.** El recall total puede mantenerse mientras se degrada en un grupo chico (menos de 20 fallas por lote), que la condición 5 no juzga.
