"""
Asignación de tareas a personas con evolución diferencial guiada por una red libre de
escala (variante Barabási Best de Llanos-Mosquera et al., 2022), aplicada al Deck.

El modelo de lenguaje del módulo genera las subtareas de un proyecto. Este módulo decide
QUIÉN hace cada una:

  1. Afinidad (PLN): para cada par tarea-persona se calcula qué tan parecida es la tarea a
     lo que esa persona ya hizo, con similitud TF-IDF sobre el historial del Deck.
  2. Optimización (algoritmos evolutivos + redes): una evolución diferencial cuya población
     vive en una red Barabási-Albert busca la asignación que maximiza la afinidad total y
     penaliza la concentración de trabajo, la sobrecarga y asignar fuera del equipo.
  3. Confianza (bootstrap): el algoritmo se ejecuta R veces remuestreando el historial de
     cada persona; la confianza de cada asignación es la fracción de ejecuciones que
     eligieron a esa misma persona (estabilidad de la decisión ante datos ligeramente
     distintos).

Uso como librería:
    hist = Historial.desde_json("dataset_deck.json")
    res  = asignar(hist, tablero_id=1, tareas=["Formulario de cotización", "Despliegue en subdominio"])

Uso como script (evaluación leave-one-out sobre los proyectos reales):
    python asignacion_barabasi.py --dataset dataset_deck.json --tableros 1 3
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────────────────────────────────────
# 1. Historial y afinidad persona-tarea (procesamiento de lenguaje natural)
# ─────────────────────────────────────────────────────────────────────────────

STOP_ES = ("de la el los las un una unos unas y o a en del al para por con sin que se su sus lo "
           "le como mas más es son ser este esta esto estos estas the of to and in on for").split()


@dataclass
class Historial:
    personas: Dict[int, dict]
    tableros: Dict[int, dict]
    tarjetas: List[dict]
    excluir: set = field(default_factory=set)   # ids de tarjetas ocultas (evaluación leave-one-out)

    @classmethod
    def desde_json(cls, ruta: str) -> "Historial":
        d = json.load(open(ruta, encoding="utf-8"))
        return cls({p["id"]: p for p in d["personas"]}, {b["id"]: b for b in d["tableros"]}, d["tarjetas"])

    def visibles(self):
        return [t for t in self.tarjetas if t["id"] not in self.excluir and t["asignados"]]

    def candidatos(self, tablero_id: int) -> List[int]:
        """Personas del equipo dueño del tablero + quienes ya tuvieron tarjetas en él
        (misma regla que el constructor de contexto del módulo)."""
        equipo = self.tableros[tablero_id]["equipo_id"]
        en_tablero = {a for t in self.visibles() if t["tablero_id"] == tablero_id for a in t["asignados"]}
        return sorted(p for p, v in self.personas.items()
                      if v["activo"] and (v["equipo_id"] == equipo or p in en_tablero))

    def carga_abierta(self) -> Dict[int, int]:
        c = Counter(a for t in self.visibles() if not t["completada"] for a in t["asignados"])
        return {p: c.get(p, 0) for p in self.personas}


def _texto(t: dict) -> str:
    return f"{t['titulo']} {t.get('descripcion', '')[:300]}"


class Afinidad:
    """A[t, p] ∈ [0, 1]: combinación de tres señales, todas calculadas localmente.

    - sim_tarea:    media de las k mayores similitudes coseno TF-IDF entre la tarea nueva y las
                    tarjetas que la persona tuvo asignadas (vecinos más cercanos, k = 3).
    - sim_proyecto: similitud entre el proyecto nuevo y los proyectos (tarjetas padre) en los
                    que la persona trabajó: captura el dominio (contabilidad, trading, web…).
    - tablero:      fracción del trabajo de la persona que ocurrió en este tablero.
    """
    PESOS = (0.55, 0.30, 0.15)

    def __init__(self, hist: Historial, tablero_id: int, candidatos: List[int],
                 proyecto_texto: str = "", k: int = 3):
        self.cand = candidatos
        vis = hist.visibles()
        por_persona = defaultdict(list)
        for t in vis:
            for a in t["asignados"]:
                por_persona[a].append(t)
        padres = {t["id"]: t for t in hist.tarjetas if t["id"] not in hist.excluir}

        corpus = [_texto(t) for t in vis] + [proyecto_texto or "-"]
        # palabras (1-2 gramas) + caracteres (3-5 gramas) para tolerar variantes y errores de tipeo
        self.vec_w = TfidfVectorizer(stop_words=STOP_ES, ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(corpus)
        self.vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True).fit(corpus)
        self.k = k
        self.hist_textos = {p: [_texto(t) for t in por_persona.get(p, [])] for p in candidatos}
        self.proy_textos = {p: list({_texto(padres[t["padre_id"]]) for t in por_persona.get(p, [])
                                     if t["padre_id"] in padres}) for p in candidatos}
        total = {p: max(len(por_persona.get(p, [])), 1) for p in candidatos}
        self.tablero = np.array([sum(t["tablero_id"] == tablero_id for t in por_persona.get(p, [])) / total[p]
                                 for p in candidatos])
        self.proyecto_texto = proyecto_texto

    def _sim(self, a: Sequence[str], b: Sequence[str]) -> np.ndarray:
        if not a or not b:
            return np.zeros((len(a), len(b)))
        sw = cosine_similarity(self.vec_w.transform(a), self.vec_w.transform(b))
        sc = cosine_similarity(self.vec_c.transform(a), self.vec_c.transform(b))
        return 0.5 * sw + 0.5 * sc

    def matriz(self, tareas: List[str], rng=None) -> np.ndarray:
        """Con `rng`, el historial de cada persona se remuestrea con reemplazo (bootstrap):
        así se mide qué tan robusta es una asignación a la variación de los datos."""
        T, P = len(tareas), len(self.cand)
        sim_t = np.zeros((T, P))
        sim_p = np.zeros(P)
        if not hasattr(self, "_cache"):
            self._cache = {}
        for j, p in enumerate(self.cand):
            if self.hist_textos[p]:
                key = (p, tuple(tareas))
                if key not in self._cache:
                    self._cache[key] = self._sim(tareas, self.hist_textos[p])
                s = self._cache[key]
                if rng is not None:
                    s = s[:, rng.integers(0, s.shape[1], s.shape[1])]
                top = np.sort(s, axis=1)[:, -self.k:]
                sim_t[:, j] = top.mean(axis=1)
            if self.proyecto_texto and self.proy_textos[p]:
                key = (p, "proyecto")
                if key not in self._cache:
                    self._cache[key] = self._sim([self.proyecto_texto], self.proy_textos[p])[0]
                sp = self._cache[key]
                if rng is not None:
                    sp = sp[rng.integers(0, len(sp), len(sp))]
                sim_p[j] = sp.max()
        w1, w2, w3 = self.PESOS
        A = w1 * sim_t + w2 * sim_p[None, :] + w3 * self.tablero[None, :]
        return np.clip(A, 0, 1)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Función objetivo (fitness, a minimizar)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Objetivo:
    A: np.ndarray                 # afinidad T × P
    abiertas: np.ndarray          # tareas abiertas actuales de cada candidato (P)
    fuera_equipo: np.ndarray      # 1 si el candidato no es del equipo del tablero (P)
    lam_concentracion: float = 0.0   # barrido en el informe: >0 reparte más pero acierta menos
    lam_capacidad: float = 0.05
    lam_equipo: float = 0.05
    capacidad: int = 12           # tareas abiertas a partir de las cuales una persona se considera sobrecargada

    def __call__(self, asignacion: np.ndarray) -> float:
        T, P = self.A.shape
        afinidad = self.A[np.arange(T), asignacion].mean()
        n = np.bincount(asignacion, minlength=P)
        concentracion = float(np.sum((n / T) ** 2))                     # índice de Herfindahl, de 1/P a 1
        exceso = np.maximum(0, self.abiertas + n - self.capacidad) - np.maximum(0, self.abiertas - self.capacidad)
        capacidad = float(exceso.sum()) / T                              # tareas nuevas por encima de la capacidad
        equipo = float(self.fuera_equipo[asignacion].mean())
        return -afinidad + self.lam_concentracion * concentracion + self.lam_capacidad * capacidad + self.lam_equipo * equipo


# ─────────────────────────────────────────────────────────────────────────────
# 3. Evolución diferencial guiada por red Barabási Best (codificación random-key)
# ─────────────────────────────────────────────────────────────────────────────

def decodificar(x: np.ndarray, T: int, P: int) -> np.ndarray:
    """Random-key: el individuo es un vector real de T·P posiciones; la persona de la tarea t
    es la columna con el valor más alto en la fila t. Permite usar DE (continua) en un
    problema discreto sin modificar sus operadores."""
    return x.reshape(T, P).argmax(axis=1)


def ruleta_mejor(vecinos: np.ndarray, fitness: np.ndarray, rng) -> int:
    f = fitness[vecinos]
    peso = (f.max() - f) + 1e-12 + 1e-3 * (f.max() - f.min() + 1e-12)
    return int(vecinos[rng.choice(len(vecinos), p=peso / peso.sum())])


def de_barabasi_best(objetivo: Objetivo, *, NP=40, generaciones=80, F=0.5, CR=0.9, m=2,
                     recableos=1, usar_red=True, rng=None, semilla_inicial=None):
    """Devuelve (mejor_asignacion, mejor_fitness, historia_del_mejor)."""
    rng = rng or np.random.default_rng()
    T, P = objetivo.A.shape
    D = T * P
    pob = rng.random((NP, D))
    if semilla_inicial is not None:                    # un individuo arranca en la solución voraz
        pob[0] = 0.0
        pob[0].reshape(T, P)[np.arange(T), semilla_inicial] = 1.0
    asig = [decodificar(x, T, P) for x in pob]
    fit = np.array([objetivo(a) for a in asig])

    red = nx.barabasi_albert_graph(NP, m, seed=int(rng.integers(1 << 31)))
    vec = {i: np.array(list(red.neighbors(i))) for i in red.nodes}
    historia = []
    for _ in range(generaciones):
        for i in range(NP):
            if usar_red:
                vecinos = vec[i]
                b = ruleta_mejor(vecinos, fit, rng)
                cand = vecinos[vecinos != b]
                if len(cand) < 2:
                    cand = np.setdiff1d(np.arange(NP), [i, b])
            else:                                      # DE tradicional (control): cualquier individuo
                b = int(rng.choice(np.setdiff1d(np.arange(NP), [i])))
                cand = np.setdiff1d(np.arange(NP), [i, b])
            r1, r2 = rng.choice(cand, size=2, replace=False)
            v = np.clip(pob[b] + F * (pob[r1] - pob[r2]), 0.0, 1.0)
            mascara = rng.random(D) <= CR
            mascara[rng.integers(D)] = True
            u = np.where(mascara, v, pob[i])
            au = decodificar(u, T, P)
            fu = objetivo(au)
            if fu < fit[i]:
                pob[i], fit[i], asig[i] = u, fu, au
        if usar_red and recableos:
            nx.double_edge_swap(red, nswap=recableos, max_tries=recableos * 100, seed=int(rng.integers(1 << 31)))
            vec = {i: np.array(list(red.neighbors(i))) for i in red.nodes}
        historia.append(float(fit.min()))
    k = int(fit.argmin())
    return asig[k], float(fit[k]), historia


# ─────────────────────────────────────────────────────────────────────────────
# 4. Líneas base
# ─────────────────────────────────────────────────────────────────────────────

def voraz(objetivo: Objetivo) -> np.ndarray:
    """Cada tarea a la persona de mayor afinidad, sin mirar restricciones."""
    return objetivo.A.argmax(axis=1)


def voraz_secuencial(objetivo: Objetivo) -> np.ndarray:
    """Heurística con restricciones: asigna las tareas una por una (de la más a la menos
    clara) a la persona que menos empeora el fitness en ese momento."""
    T, P = objetivo.A.shape
    orden = np.argsort(-(np.sort(objetivo.A, axis=1)[:, -1] - np.sort(objetivo.A, axis=1)[:, -2] if P > 1 else objetivo.A[:, 0]))
    asig = objetivo.A.argmax(axis=1).copy()
    hecho = []
    for t in orden:
        mejor, mejor_f = None, math.inf
        for p in range(P):
            asig[t] = p
            parcial = asig[hecho + [t]]
            sub = Objetivo(objetivo.A[hecho + [t]], objetivo.abiertas, objetivo.fuera_equipo,
                           objetivo.lam_concentracion, objetivo.lam_capacidad, objetivo.lam_equipo, objetivo.capacidad)
            f = sub(parcial)
            if f < mejor_f:
                mejor, mejor_f = p, f
        asig[t] = mejor
        hecho.append(int(t))
    return asig


# ─────────────────────────────────────────────────────────────────────────────
# 5. API: asignar con confianza
# ─────────────────────────────────────────────────────────────────────────────

def asignar(hist: Historial, tablero_id: int, tareas: List[str], proyecto_texto: str = "", *,
            corridas: int = 20, semilla: int = 2026, usar_red: bool = True, **params) -> dict:
    """1) Afinidad con el historial completo y una corrida de DE Barabási Best → asignación final.
    2) `corridas` réplicas con el historial remuestreado (bootstrap), cada una optimizada con
       DE Barabási Best → confianza = fracción de réplicas que eligen a la misma persona."""
    cand = hist.candidatos(tablero_id)
    afin = Afinidad(hist, tablero_id, cand, proyecto_texto)
    abiertas_d = hist.carga_abierta()
    equipo = hist.tableros[tablero_id]["equipo_id"]
    obj_kw = {k: v for k, v in params.items() if k.startswith("lam_") or k == "capacidad"}
    de_params = {k: v for k, v in params.items() if k in ("NP", "generaciones", "F", "CR", "m", "recableos")}
    abiertas = np.array([abiertas_d[p] for p in cand])
    fuera = np.array([float(hist.personas[p]["equipo_id"] != equipo) for p in cand])
    rng = np.random.default_rng(semilla)

    A = afin.matriz(tareas)
    obj = Objetivo(A, abiertas, fuera, **obj_kw)
    g = voraz(obj)
    mejor, fit, historia = de_barabasi_best(obj, rng=rng, usar_red=usar_red, semilla_inicial=g, **de_params)

    replicas = []
    for _ in range(corridas):
        ob = Objetivo(afin.matriz(tareas, rng=rng), abiertas, fuera, **obj_kw)
        a, _, _ = de_barabasi_best(ob, rng=rng, usar_red=usar_red, semilla_inicial=voraz(ob), **de_params)
        replicas.append(a)
    replicas = np.array(replicas) if replicas else np.array([mejor])
    T = len(tareas)
    confianza = np.array([np.mean(replicas[:, t] == mejor[t]) for t in range(T)])
    return {
        "candidatos": cand,
        "afinidad": A,
        "asignacion": [cand[j] for j in mejor],
        "indices": mejor,
        "confianza": confianza.tolist(),
        "fitness": fit,
        "fitness_voraz": float(obj(g)),
        "historia": historia,
        "objetivo": obj,
        "voraz": [cand[j] for j in g],
    }


def etiqueta_confianza(c: float) -> str:
    return "alta" if c >= 0.8 else "media" if c >= 0.5 else "baja"
