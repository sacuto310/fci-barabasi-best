"""
Reproducción de: Llanos-Mosquera, Muriel-López, Triana-Madrid y Bucheli-Guerrero (2022).
"Algoritmos evolutivos guiados por redes complejas libres de escala".
Revista Científica 44(2), 228-241. https://doi.org/10.14483/23448350.18039

Variante reproducida: Evolutivo-SF Barabási Best
  Evolución diferencial (DE, Storn 1996) en la que cada individuo de la población es
  un nodo de una red libre de escala (modelo Barabási-Albert). Cada individuo solo se
  reproduce con sus VECINOS en la red, y el vecino se elige por ruleta favoreciendo al
  de mejor fitness ("Best"). Tras cada generación la red se recablea preservando la
  distribución de grados.

Uso:
    python de_barabasi.py                      # experimento completo del paper (50 y 100 repeticiones)
    python de_barabasi.py --reps 10 --plot     # corrida rápida
    python de_barabasi.py --F 0.5 --CR 0.9     # cambiar parámetros de DE (por defecto F=0.1, CR=0.5)
    python de_barabasi.py --help

Salidas (carpeta resultados/):
    tabla_resultados.csv   cinco mejores promedios por función y nº de repeticiones (como Tablas 2-5)
    comparacion_paper.csv  valor final obtenido vs. valor publicado en la Tabla 6
    curvas.csv             fitness promedio por generación (para las gráficas)
    convergencia_<funcion>.png  gráficas log-log como las Figuras 4-7
    red_barabasi.png       la red libre de escala que guía la población
"""
import argparse
import csv
import math
import os
import time

import networkx as nx
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 1. Funciones de prueba (Ecuaciones 1-4 del paper). Todas tienen mínimo global 0.
# ─────────────────────────────────────────────────────────────────────────────

def ackley(x):
    n = len(x)
    return (-20.0 * math.exp(-0.2 * math.sqrt(np.sum(x ** 2) / n))
            - math.exp(np.sum(np.cos(2 * math.pi * x)) / n) + 20.0 + math.e)


def beale(x):
    a, b = x[0], x[1]
    return (1.5 - a + a * b) ** 2 + (2.25 - a + a * b ** 2) ** 2 + (2.625 - a + a * b ** 3) ** 2


def camel(x):
    # Ecuación 3 del paper: corresponde a la función "three-hump camel" (mínimo 0 en el origen).
    a, b = x[0], x[1]
    return 2 * a ** 2 - 1.05 * a ** 4 + a ** 6 / 6 + a * b + b ** 2


def sphere(x):
    return float(np.sum(x ** 2))


# dominio de búsqueda: Ackley, Beale y Camel según el texto; Sphere según la Figura 1(d)
FUNCIONES = {
    "Ackley": (ackley, (-32.0, 32.0)),
    "Beale":  (beale,  (-4.5, 4.5)),
    "Camel":  (camel,  (-5.0, 5.0)),
    "Sphere": (sphere, (-10.0, 10.0)),
}

# Valores publicados para Barabási Best (Tablas 2-5): cinco mejores promedios, en orden descendente
PAPER_BARABASI_BEST = {
    ("Ackley", 50):  [0.072218, 0.066759, 0.065971, 0.064897, 0.064897],
    ("Ackley", 100): [0.066868, 0.062414, 0.059840, 0.059308, 0.058757],
    ("Beale", 50):   [0.027503, 0.026668, 0.026603, 0.026247, 0.026214],
    ("Beale", 100):  [0.056356, 0.056174, 0.055723, 0.055711, 0.055055],
    ("Camel", 50):   [0.000058, 0.000056, 0.000055, 0.000055, 0.000055],
    ("Camel", 100):  [0.000037, 0.000037, 0.000035, 0.000035, 0.000032],
    ("Sphere", 50):  [0.000017, 0.000015, 0.000015, 0.000015, 0.000014],
    ("Sphere", 100): [0.000020, 0.000019, 0.000018, 0.000015, 0.000014],
}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Selección del vecino "Best": ruleta proporcional a la calidad (minimización)
# ─────────────────────────────────────────────────────────────────────────────

def ruleta_mejor(vecinos, fitness, rng):
    """Elige un vecino con probabilidad proporcional a su calidad. Como se minimiza,
    la calidad de cada vecino es (peor fitness del vecindario - su fitness) + epsilon:
    el mejor vecino tiene la mayor probabilidad y el peor conserva una mínima."""
    f = fitness[vecinos]
    peso = (f.max() - f) + 1e-12 + 1e-3 * (f.max() - f.min() + 1e-12)
    return vecinos[rng.choice(len(vecinos), p=peso / peso.sum())]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Una ejecución del algoritmo (Figura 3 del paper)
# ─────────────────────────────────────────────────────────────────────────────

def ejecutar(funcion, limites, *, NP, D, generaciones, F, CR, m, k, recableos, rng):
    """Devuelve la lista con el mejor fitness de la población al final de cada generación."""
    lo, hi = limites
    # Población inicial: distribución normal (texto del paper), recortada al dominio
    poblacion = np.clip(rng.normal(0.0, 1.0, size=(NP, D)), lo, hi)
    fitness = np.array([funcion(x) for x in poblacion])

    # Red libre de escala con un nodo por individuo (asociación individuo i ↔ nodo i)
    red = nx.barabasi_albert_graph(NP, m, seed=int(rng.integers(1 << 31)))
    vecindario = {i: np.array(list(red.neighbors(i))) for i in red.nodes}

    historia = []
    for _ in range(generaciones):
        for i in range(NP):                      # for i ← 1 to n
            vecinos = vecindario[i]
            if len(vecinos) == 0:
                continue
            for _ in range(k):                   # for i ← 1 to k
                # individuoB ← vecino elegido por el criterio "Best" (ruleta)
                b = ruleta_mejor(vecinos, fitness, rng)
                # Vector donante DE/rand/1 (Ecuación 5) con base en B y diferencia entre
                # otros dos individuos del vecindario (o de la población si no alcanzan)
                candidatos = vecinos[vecinos != b]
                if len(candidatos) < 2:
                    candidatos = np.setdiff1d(np.arange(NP), [i, b])
                r1, r2 = rng.choice(candidatos, size=2, replace=False)
                v = np.clip(poblacion[b] + F * (poblacion[r1] - poblacion[r2]), lo, hi)
                # Cruce binomial (Ecuación 6): al menos un componente viene de v
                mascara = rng.random(D) <= CR
                mascara[rng.integers(D)] = True
                u = np.where(mascara, v, poblacion[i])
                # Reemplazo: el hijo sustituye al padre solo si lo mejora (minimización)
                fu = funcion(u)
                if fu < fitness[i]:
                    poblacion[i], fitness[i] = u, fu
        # Recableado: intercambio de extremos a-b, c-d → a-c, b-d (preserva grados)
        if recableos > 0:
            nx.double_edge_swap(red, nswap=recableos, max_tries=recableos * 100,
                                seed=int(rng.integers(1 << 31)))
            vecindario = {i: np.array(list(red.neighbors(i))) for i in red.nodes}
        historia.append(float(fitness.min()))
    return historia


def experimento(nombre, repeticiones, args, semilla):
    funcion, limites = FUNCIONES[nombre]
    rng = np.random.default_rng(semilla)
    curvas = np.array([
        ejecutar(funcion, limites, NP=args.pop, D=args.dim, generaciones=args.gens,
                 F=args.F, CR=args.CR, m=args.m, k=args.k, recableos=args.rewire, rng=rng)
        for _ in range(repeticiones)
    ])
    return curvas.mean(axis=0)   # promedio del mejor fitness por generación


# ─────────────────────────────────────────────────────────────────────────────
# 4. Gráficas
# ─────────────────────────────────────────────────────────────────────────────

def graficar(resultados, carpeta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for nombre in FUNCIONES:
        fig, ejes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
        for eje, reps, letra in zip(ejes, (50, 100), "ab"):
            curva = resultados.get((nombre, reps))
            if curva is None:
                eje.set_visible(False)
                continue
            gen = np.arange(1, len(curva) + 1)
            eje.loglog(gen, curva, color="#1f77b4", label=f"{nombre}_barabasi_best (reproducción)")
            publicado = PAPER_BARABASI_BEST.get((nombre, reps))
            if publicado:
                eje.loglog(gen[-5:], publicado, "o", color="#d62728", ms=4, label="paper, Tabla (últimas 5)")
            eje.set_title(f"({letra}) {nombre}, {reps} repeticiones")
            eje.set_xlabel("Iteración (generación)")
            eje.set_ylabel("Fitness promedio")
            eje.grid(True, which="both", alpha=.3)
            eje.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(carpeta, f"convergencia_{nombre.lower()}.png"), dpi=130)
        plt.close(fig)

    # La red libre de escala: nodos dimensionados por grado para ver los hubs
    red = nx.barabasi_albert_graph(50, 2, seed=7)
    grados = dict(red.degree())
    fig = plt.figure(figsize=(6, 6))
    pos = nx.spring_layout(red, seed=7)
    nx.draw_networkx_edges(red, pos, alpha=.35)
    nx.draw_networkx_nodes(red, pos, node_size=[30 + 25 * grados[n] for n in red.nodes],
                           node_color=[grados[n] for n in red.nodes], cmap="viridis")
    plt.title("Red Barabási-Albert (n=50, m=2): tamaño ∝ grado")
    plt.axis("off")
    fig.savefig(os.path.join(carpeta, "red_barabasi.png"), dpi=130)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Programa principal
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Reproducción de DE guiada por red Barabási (Best)")
    ap.add_argument("--reps", type=int, nargs="+", default=[50, 100], help="repeticiones j (paper: 50 y 100)")
    ap.add_argument("--pop", type=int, default=50, help="tamaño de población NP (paper: 50)")
    ap.add_argument("--gens", type=int, default=50, help="generaciones (paper: 50)")
    ap.add_argument("--dim", type=int, default=2, help="dimensión D (paper: 2)")
    ap.add_argument("--F", type=float, default=0.1, help="factor de escala F de DE (paper: 'razón de mutación' 0.1; ver calibración en README)")
    ap.add_argument("--CR", type=float, default=0.5, help="tasa de cruce CR (no reportada; 0.5 por calibración, ver README)")
    ap.add_argument("--m", type=int, default=2, help="aristas por nodo nuevo en Barabási-Albert (no reportado)")
    ap.add_argument("--k", type=int, default=1, help="hijos por individuo y generación (no reportado)")
    ap.add_argument("--rewire", type=int, default=1, help="recableos por generación (no reportado)")
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--out", default="resultados")
    ap.add_argument("--plot", action="store_true", help="generar gráficas (por defecto sí con el experimento completo)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print(f"DE guiada por red Barabási Best | NP={args.pop} D={args.dim} G={args.gens} "
          f"F={args.F} CR={args.CR} m={args.m} k={args.k} recableos={args.rewire}")
    resultados = {}
    t0 = time.time()
    for idx, nombre in enumerate(FUNCIONES):
        for reps in args.reps:
            t = time.time()
            resultados[(nombre, reps)] = experimento(nombre, reps, args, args.seed + 1000 * idx + reps)
            print(f"  {nombre:<7} j={reps:<4} final={resultados[(nombre, reps)][-1]:.6f}  ({time.time() - t:.1f}s)")

    # Tabla tipo 2-5: cinco mejores promedios (últimas 5 generaciones), en orden descendente
    with open(os.path.join(args.out, "tabla_resultados.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["funcion", "repeticiones", "#", "promedio_reproduccion", "promedio_paper"])
        for (nombre, reps), curva in resultados.items():
            ultimos = sorted(curva[-5:], reverse=True)
            paper = PAPER_BARABASI_BEST.get((nombre, reps), [None] * 5)
            for i, (a, b) in enumerate(zip(ultimos, paper), 1):
                w.writerow([nombre, reps, i, f"{a:.6f}", "" if b is None else f"{b:.6f}"])

    # Comparación con el valor final publicado
    filas = []
    for (nombre, reps), curva in resultados.items():
        pub = PAPER_BARABASI_BEST.get((nombre, reps))
        filas.append([nombre, reps, curva[-1], pub[-1] if pub else None])
    with open(os.path.join(args.out, "comparacion_paper.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["funcion", "repeticiones", "final_reproduccion", "final_paper", "razon_reproduccion/paper"])
        for nombre, reps, a, b in filas:
            w.writerow([nombre, reps, f"{a:.6f}", "" if b is None else f"{b:.6f}",
                        "" if not b else f"{a / b:.2f}"])

    with open(os.path.join(args.out, "curvas.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["funcion", "repeticiones"] + [f"g{g}" for g in range(1, args.gens + 1)])
        for (nombre, reps), curva in resultados.items():
            w.writerow([nombre, reps] + [f"{v:.8f}" for v in curva])

    print("\nComparación con el paper (valor final, Barabási Best):")
    print(f"  {'función':<8}{'j':>5}{'reproducción':>15}{'paper':>12}{'razón':>8}")
    for nombre, reps, a, b in filas:
        print(f"  {nombre:<8}{reps:>5}{a:>15.6f}{(b or float('nan')):>12.6f}{(a / b if b else float('nan')):>8.2f}")

    if args.plot or set(args.reps) >= {50, 100}:
        graficar(resultados, args.out)
    print(f"\nListo en {time.time() - t0:.0f}s. Resultados en ./{args.out}/")


if __name__ == "__main__":
    main()
