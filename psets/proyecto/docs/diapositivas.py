"""Genera las dos diapositivas de resultados (Semana 14, Sesion 2), con los
numeros de modelado/ y monitoreo/:

    cd psets/proyecto/docs && python diapositivas.py

Escribe resultados_tecnico.pdf (para el equipo de datos) y
resultados_ejecutivo.pdf (para el responsable de operaciones del centro de
datos, que decide si se usa el modelo).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

GRIS, AZUL, ROJO, VERDE, TEXTO = "#A0A0A0", "#3B6EA8", "#C44E52", "#4C9A6A", "#222222"
resultados = pd.read_csv("../modelado/resultados_proyecto.csv")


def lienzo():
    figura = plt.figure(figsize=(13.33, 7.5))
    figura.patch.set_facecolor("white")
    return figura


def texto(figura, x, y, contenido, tamano=13, **kwargs):
    figura.text(x, y, contenido, fontsize=tamano, color=TEXTO, va="top", ha="left", **kwargs)


# ---------------------------------------------------------------- tecnica
figura = lienzo()
texto(figura, 0.04, 0.95, "El gradient boosting triplica la AP de la línea base (0.054 contra 0.022),\n"
      "pero con validación temporal la diferencia con el bosque aleatorio no es real", 20, weight="bold")

eje = figura.add_axes([0.05, 0.14, 0.42, 0.58])
orden = ["linea base (tasa por modelo)", "logistica C=0.01", "bosque sin limite", "bosque min_samples_leaf=50", "gradient boosting"]
etiquetas = ["Línea base\n(tasa por modelo\nde disco)", "Logística\nC=0.01", "Bosque\nsin límite", "Bosque\nhoja ≥ 50", "Gradient\nboosting"]
fila = resultados.set_index("modelo").loc[orden]
colores = [GRIS, AZUL, AZUL, AZUL, VERDE]
barras = eje.bar(etiquetas, fila["ap_prueba"], color=colores)
for barra, valor in zip(barras, fila["ap_prueba"]):
    eje.text(barra.get_x() + barra.get_width() / 2, valor + 0.001, f"{valor:.3f}", ha="center", fontsize=11)
eje.axhline(0.0077, linestyle="--", color="black")
eje.text(-0.45, 0.0085, "al azar (0.0077)", ha="left", fontsize=10)
eje.set_ylabel("AP en el corte de prueba (2019-07-01)")
eje.set_title("Precisión promedio en prueba: 95 407 discos, 737 fallas", fontsize=12)
for lado in ["top", "right"]:
    eje.spines[lado].set_visible(False)

texto(figura, 0.52, 0.76,
      "Qué se midió y cómo\n"
      "• Falla en 6 meses de cada disco vivo al inicio del semestre\n  (0.44% a 0.77% de positivos).\n"
      "• Entrenamiento: cortes 2018-07 y 2019-01 (192 237 discos).\n  Prueba: corte 2019-07 (95 407 discos).\n"
      "• Validación temporal: GB 0.038 ± 0.016, bosque 0.037 ± 0.011.\n"
      "  Al azar o por nodo dan el doble (0.074 a 0.080): ven el futuro.\n\n"
      "Qué se concluye\n"
      "• Final: gradient boosting, run aa92ac4d…, versión 1 del registro.\n"
      "• Umbral por costo (FN 500, FP 10 USD): 0.015 → recall 0.43,\n  ahorro de 30% frente a no hacer nada.\n"
      "• Monitoreo 2019-07 (8000 discos): recall 0.58, p95 17 ms, PSI < 0.10.\n\n"
      "Limitaciones\n"
      "• Sin SMART (solo existe para discos ya fallados): AP baja.\n"
      "• Con una acción de 50 USD, ningún umbral le gana a no hacer nada.\n"
      "• Deriva conceptual en WPS: recall 0.125 (3 de 24) en 2019-07.\n"
      "• Muestra del 10% de la flota; datos de 2018-2019.", 12.5, linespacing=1.45)
figura.savefig("resultados_tecnico.pdf")
plt.close(figura)

# ---------------------------------------------------------------- ejecutiva
figura = lienzo()
texto(figura, 0.04, 0.95, "La lista del modelo anticipa 4 de cada 10 fallas de disco\n"
      "y reduce en 30% lo que nos cuestan las fallas", 24, weight="bold")

eje = figura.add_axes([0.06, 0.14, 0.40, 0.56])
estrategias = ["No hacer nada", "Regla actual:\nmodelos de disco\nque más fallan", "Lista del modelo"]
costos = [368_500, 381_560, 259_500]
barras = eje.bar(estrategias, [c / 1000 for c in costos], color=[GRIS, GRIS, VERDE])
for barra, valor in zip(barras, costos):
    eje.text(barra.get_x() + barra.get_width() / 2, valor / 1000 + 6, f"{valor / 1000:,.0f} mil USD", ha="center", fontsize=13)
eje.set_ylabel("Costo de las fallas en un semestre (miles de USD)")
eje.set_title("Semestre jul-dic 2019, 1 de cada 10 discos de la flota", fontsize=12)
eje.set_ylim(0, 450)
for lado in ["top", "right"]:
    eje.spines[lado].set_visible(False)

texto(figura, 0.52, 0.80,
      "Qué pasó\n"
      "Al inicio del semestre, el modelo eligió 5 de cada 100 discos\npara respaldo "
      "y vigilancia diaria. Ahí estaban 316 de los 737 discos\nque fallaron después.\n\n"
      "Qué vale\n"
      "109 mil USD menos en el semestre, en 1 de cada 10 discos\n"
      "de la flota (cerca de 1 millón en toda la flota, si se\ncomporta igual).\n"
      "Supuesto: una falla imprevista cuesta 500 USD,\ny vigilar un disco, 10 USD.\n\n"
      "Qué recomendamos\n"
      "Usar la lista cada semestre para respaldar y vigilar,\nno para reemplazar discos: "
      "si cada acción costara 50 USD\no más, la lista no compensa.\n\n"
      "Qué necesitamos de usted\n"
      "Aprobar la lista desde el próximo semestre, y confirmar\n"
      "cuánto cuestan de verdad una falla imprevista y vigilar un disco.\n\n"
      "Qué no hace\n"
      "No avisa de fallas inmediatas: 6 de cada 10 fallas siguen\nsin anticiparse. "
      "En el servicio WPS anticipó solo 3 de 24:\nlo estamos revisando.", 12, linespacing=1.3)
figura.savefig("resultados_ejecutivo.pdf")
plt.close(figura)
print("resultados_tecnico.pdf y resultados_ejecutivo.pdf escritos")
