"""
Evaluación leave-one-out del optimizador de asignación (DE guiada por red Barabási Best).

Para cada proyecto real (tarjeta padre con >= 2 subtareas asignadas) de los tableros elegidos:
  1. Se ocultan el proyecto y sus subtareas del historial.
  2. Se piden asignaciones para los títulos reales de las subtareas.
  3. Se compara con quién las hizo realmente.

Métodos comparados (misma afinidad, misma función objetivo):
  - voraz:            persona de mayor afinidad por tarea, sin restricciones
  - voraz_secuencial: heurística que respeta las penalizaciones tarea a tarea
  - de_sin_red:       evolución diferencial tradicional (control, sin red)
  - de_barabasi_best: la propuesta
  - llm:              GPT-4o del módulo actual (resultados del backtest anterior; evaluó sus propias subtareas)

Uso:
    python evaluar.py --dataset dataset_deck.json --tableros 1 3 --corridas 20
"""
import argparse
import csv
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np

from asignacion_barabasi import (Historial, Afinidad, Objetivo, asignar, de_barabasi_best, voraz,
                                 voraz_secuencial, etiqueta_confianza)


def proyectos(hist, tableros, min_sub=2):
    hijos = defaultdict(list)
    for t in hist.tarjetas:
        if t["padre_id"]:
            hijos[t["padre_id"]].append(t)
    por_id = {t["id"]: t for t in hist.tarjetas}
    out = []
    for pid, subs in hijos.items():
        padre = por_id.get(pid)
        if not padre or padre["tablero_id"] not in tableros:
            continue
        subs = [s for s in subs if s["asignados"]]
        if len(subs) >= min_sub:
            out.append((padre, subs))
    return sorted(out, key=lambda x: x[0]["id"])


def metricas(asig_ids, subs):
    real = [set(s["asignados"]) for s in subs]
    pool = set().union(*real)
    acierto = np.mean([a in r for a, r in zip(asig_ids, real)])
    precision_pool = np.mean([a in pool for a in asig_ids])
    n = Counter(asig_ids)
    concentracion = sum((v / len(asig_ids)) ** 2 for v in n.values())
    return float(acierto), float(precision_pool), float(concentracion), len(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset_deck.json")
    ap.add_argument("--tableros", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--corridas", type=int, default=20, help="réplicas bootstrap para la confianza")
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--lam-conc", type=float, default=0.0, help="peso de la penalización por concentración de trabajo")
    ap.add_argument("--lam-cap", type=float, default=0.05, help="peso de la penalización por sobrecarga")
    ap.add_argument("--lam-eq", type=float, default=0.05, help="peso de la penalización por asignar fuera del equipo")
    ap.add_argument("--sin-control", action="store_true", help="omitir DE sin red y las curvas de convergencia (más rápido)")
    ap.add_argument("--out", default="resultados_asignacion")
    ap.add_argument("--backtests", nargs="*", default=["backtest-tech.json", "backtest-marketing.json"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    hist = Historial.desde_json(args.dataset)
    tabl = {b["id"]: b["titulo"] for b in hist.tableros.values()}
    lista = proyectos(hist, args.tableros)
    print(f"{len(lista)} proyectos evaluables en {[tabl[t] for t in args.tableros]}")

    # LLM: precisión de asignación (pool) del backtest anterior, modo con contexto
    llm = {}
    for f in args.backtests:
        if os.path.exists(f):
            for r in json.load(open(f, encoding="utf-8"))["rows"]:
                if r.get("mode") == "full" and r.get("assignee_pool_precision") is not None:
                    llm[r["project_id"]] = r["assignee_pool_precision"]

    filas, calibracion, convergencia, fit_rows = [], [], defaultdict(list), []
    t0 = time.time()
    for k, (padre, subs) in enumerate(lista, 1):
        hist.excluir = {padre["id"]} | {s["id"] for s in subs}
        tareas = [f"{s['titulo']} {s.get('descripcion', '')[:200]}".strip() for s in subs]
        proyecto = f"{padre['titulo']} {padre.get('descripcion', '')[:400]}"
        res = asignar(hist, padre["tablero_id"], tareas, proyecto, corridas=args.corridas,
                      semilla=args.semilla + padre["id"], lam_concentracion=args.lam_conc,
                      lam_capacidad=args.lam_cap, lam_equipo=args.lam_eq)
        cand, obj = res["candidatos"], res["objetivo"]

        # mismas condiciones para las líneas base y el control
        rng = np.random.default_rng(args.semilla + 7 * padre["id"])
        g = voraz(obj)
        vs = voraz_secuencial(obj)
        if args.sin_control:
            sin_red, fit_sr = res["indices"], res["fitness"]
        else:
            sin_red, fit_sr, hist_sr = de_barabasi_best(obj, rng=rng, usar_red=False, semilla_inicial=g)
            # convergencia sin sembrar la solución voraz (para ver al optimizador trabajar desde cero)
            _, _, h_bb = de_barabasi_best(obj, rng=np.random.default_rng(1 + padre["id"]), usar_red=True)
            _, _, h_sr = de_barabasi_best(obj, rng=np.random.default_rng(1 + padre["id"]), usar_red=False)
            convergencia["barabasi_best"].append(np.array(h_bb) - obj(g))
            convergencia["sin_red"].append(np.array(h_sr) - obj(g))

        metodos = {
            "voraz": [cand[j] for j in g],
            "voraz_secuencial": [cand[j] for j in vs],
            "de_sin_red": [cand[j] for j in sin_red],
            "de_barabasi_best": res["asignacion"],
        }
        fits = {"voraz": obj(g), "voraz_secuencial": obj(vs), "de_sin_red": fit_sr, "de_barabasi_best": res["fitness"]}
        for m, a in metodos.items():
            ac, pp, conc, npers = metricas(a, subs)
            filas.append({"proyecto_id": padre["id"], "tablero": tabl[padre["tablero_id"]], "subtareas": len(subs),
                          "candidatos": len(cand), "metodo": m, "acierto": ac, "precision_pool": pp,
                          "concentracion": conc, "personas_usadas": npers, "fitness": fits[m]})
        if padre["id"] in llm:
            filas.append({"proyecto_id": padre["id"], "tablero": tabl[padre["tablero_id"]], "subtareas": len(subs),
                          "candidatos": len(cand), "metodo": "llm", "acierto": None,
                          "precision_pool": llm[padre["id"]], "concentracion": None, "personas_usadas": None,
                          "fitness": None})
        real = [set(s["asignados"]) for s in subs]
        for a, c, r in zip(res["asignacion"], res["confianza"], real):
            calibracion.append({"confianza": c, "etiqueta": etiqueta_confianza(c), "acierto": int(a in r)})
        ac_bb = [f for f in filas if f["proyecto_id"] == padre["id"] and f["metodo"] == "de_barabasi_best"][0]
        ac_g = [f for f in filas if f["proyecto_id"] == padre["id"] and f["metodo"] == "voraz"][0]
        print(f"[{k}/{len(lista)}] #{padre['id']} {tabl[padre['tablero_id']][:10]} T={len(subs):<2} P={len(cand):<2} "
              f"acierto voraz={ac_g['acierto']:.2f} barabasi={ac_bb['acierto']:.2f} | "
              f"conc voraz={ac_g['concentracion']:.2f} barabasi={ac_bb['concentracion']:.2f}")

    # ── Guardar ──
    with open(os.path.join(args.out, "por_proyecto.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    with open(os.path.join(args.out, "calibracion.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(calibracion[0].keys()))
        w.writeheader(); w.writerows(calibracion)

    # ── Resumen ──
    def prom(m, campo, tablero=None):
        v = [f[campo] for f in filas if f["metodo"] == m and f[campo] is not None and (tablero is None or f["tablero"] == tablero)]
        return (float(np.mean(v)), len(v)) if v else (None, 0)

    metodos = ["voraz", "voraz_secuencial", "de_sin_red", "de_barabasi_best", "llm"]
    resumen = {}
    for tb in [None] + [tabl[t] for t in args.tableros]:
        clave = tb or "todos"
        resumen[clave] = {m: {c: prom(m, c, tb)[0] for c in ("acierto", "precision_pool", "concentracion", "fitness")}
                          | {"n": prom(m, "precision_pool", tb)[1]} for m in metodos}
    # mismo conjunto de proyectos que el LLM, para comparar justo
    ids_llm = {f["proyecto_id"] for f in filas if f["metodo"] == "llm"}
    resumen["vs_llm_mismos_proyectos"] = {
        m: float(np.mean([f["precision_pool"] for f in filas if f["metodo"] == m and f["proyecto_id"] in ids_llm]))
        for m in metodos if any(f["metodo"] == m and f["proyecto_id"] in ids_llm for f in filas)}
    resumen["vs_llm_mismos_proyectos"]["n"] = len(ids_llm)
    cal = defaultdict(list)
    for c in calibracion:
        cal[c["etiqueta"]].append(c["acierto"])
    resumen["calibracion"] = {k: {"tareas": len(v), "acierto": float(np.mean(v))} for k, v in cal.items()}
    # victorias en fitness DE Barabási vs DE sin red y vs voraz secuencial
    por_p = defaultdict(dict)
    for f in filas:
        if f["fitness"] is not None:
            por_p[f["proyecto_id"]][f["metodo"]] = f["fitness"]
    def gana(a, b):
        w = sum(1 for d in por_p.values() if d[a] < d[b] - 1e-9)
        e = sum(1 for d in por_p.values() if abs(d[a] - d[b]) <= 1e-9)
        return {"gana": w, "empata": e, "pierde": len(por_p) - w - e}
    resumen["fitness_barabasi_vs"] = {"voraz_secuencial": gana("de_barabasi_best", "voraz_secuencial"),
                                     "de_sin_red": gana("de_barabasi_best", "de_sin_red")}
    conv = {k: np.mean(np.vstack(v), axis=0).tolist() for k, v in convergencia.items()}
    resumen["convergencia_desde_cero_media"] = {k: {"g1": v[0], "g20": v[19], "g40": v[39], "g80": v[-1]} for k, v in conv.items()}
    resumen["parametros"] = {"lam_concentracion": args.lam_conc, "lam_capacidad": args.lam_cap,
                             "lam_equipo": args.lam_eq, "corridas": args.corridas}
    json.dump(resumen, open(os.path.join(args.out, "resumen.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump(conv, open(os.path.join(args.out, "convergencia.json"), "w"), indent=0)

    print(f"\n== RESUMEN ({time.time() - t0:.0f}s)")
    for clave in ["todos"] + [tabl[t] for t in args.tableros]:
        print(f"-- {clave}")
        for m in metodos:
            r = resumen[clave][m]
            fmt = lambda x: "  -  " if x is None else f"{x:.3f}"
            print(f"   {m:<18} n={r['n']:<3} acierto={fmt(r['acierto'])} pool={fmt(r['precision_pool'])} "
                  f"concentración={fmt(r['concentracion'])} fitness={fmt(r['fitness'])}")
    print("-- mismos proyectos que el LLM:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in resumen["vs_llm_mismos_proyectos"].items()})
    print("-- calibración de la confianza:", resumen["calibracion"])
    print("-- fitness Barabási Best vs:", resumen["fitness_barabasi_vs"])
    print("-- convergencia desde cero (fitness - fitness voraz):", resumen["convergencia_desde_cero_media"])


if __name__ == "__main__":
    main()
