"""Monitor de deriva de datos del servicio (Semana 14, Sesion 1).

Guarda los ultimos `ventana` discos que recibio el servicio y compara, con el
PSI, la distribucion de dos features contra la de entrenamiento
(servicio/referencia_deriva.json, que escribe monitoreo/simular_deriva.py):

- model: la mezcla de modelos de disco de la flota (categorica);
- fallas_previas_rack: cuantas fallas ya tuvo el rack del disco (numerica,
  en casillas fijas: 0, 1-2, 3-10 y mas de 10).
"""

import numpy as np

MINIMO = 0.0001


def proporciones_numericas(valores, cortes):
    """Proporcion de valores en cada casilla; `cortes` son los limites
    interiores. Los None no cuentan."""
    presentes = [valor for valor in valores if valor is not None]
    if not presentes:
        return np.zeros(len(cortes) + 1)
    conteo, _ = np.histogram(presentes, bins=[-np.inf] + list(cortes) + [np.inf])
    return conteo / conteo.sum()


def proporciones_categoricas(valores, categorias):
    """Proporcion de valores en cada categoria; un valor nuevo cuenta en el
    total pero en ninguna casilla."""
    if not valores:
        return np.zeros(len(categorias))
    return np.array([sum(1 for valor in valores if valor == categoria) for categoria in categorias]) / len(valores)


def psi(referencia, actual):
    referencia = np.clip(np.asarray(referencia, dtype=float), MINIMO, None)
    actual = np.clip(np.asarray(actual, dtype=float), MINIMO, None)
    return float(np.sum((actual - referencia) * np.log(actual / referencia)))


class MonitorDeDeriva:
    def __init__(self, referencia, ventana=5000, umbral=0.10):
        self.referencia = referencia
        self.ventana = ventana
        self.umbral = umbral
        self.modelos = []
        self.fallas_rack = []

    def registrar(self, disco):
        self.modelos.append(disco.get("model"))
        self.fallas_rack.append(disco.get("fallas_previas_rack"))
        self.modelos = self.modelos[-self.ventana:]
        self.fallas_rack = self.fallas_rack[-self.ventana:]

    def estado(self):
        if not self.modelos:
            return {"discos_en_ventana": 0, "psi": {}, "alerta": False}
        ref_modelo = self.referencia["model"]
        ref_rack = self.referencia["fallas_previas_rack"]
        valores = {
            "model": round(psi(ref_modelo["proporciones"],
                               proporciones_categoricas(self.modelos, ref_modelo["categorias"])), 4),
            "fallas_previas_rack": round(psi(ref_rack["proporciones"],
                                             proporciones_numericas(self.fallas_rack, ref_rack["cortes"])), 4),
        }
        llena = len(self.modelos) >= self.ventana
        return {
            "discos_en_ventana": len(self.modelos),
            "psi": valores,
            "alerta": bool(llena and any(valor > self.umbral for valor in valores.values())),
        }
