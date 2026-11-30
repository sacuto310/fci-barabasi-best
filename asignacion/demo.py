"""Demo rápida: asigna personas a unas subtareas de ejemplo con Barabási Best.
Uso:  python demo.py            (desde la carpeta asignacion/)
Edita TABLERO, PROYECTO y TAREAS para probar otros casos."""
from asignacion_barabasi import Historial, asignar, etiqueta_confianza

TABLERO = 1   # 1 = Tech Board, 3 = Marketing Board
PROYECTO = "Landing page para cotizador de seguros con formulario y despliegue"
TAREAS = [
    "Diseñar formulario de cotización",
    "Conectar formulario con el backend",
    "Desplegar en subdominio con SSL",
    "Pruebas de la landing en móvil",
]

hist = Historial.desde_json("dataset_deck.json")
r = asignar(hist, TABLERO, TAREAS, PROYECTO, corridas=10)
nombre = lambda p: hist.personas[p].get("nombre") or f"persona {p}"
print(f"\nTablero {hist.tableros[TABLERO]['titulo']} · candidatos: {len(r['candidatos'])}")
print(f"Fitness Barabási Best {r['fitness']:.4f} | voraz {r['fitness_voraz']:.4f}\n")
for t, p, c, v in zip(TAREAS, r["asignacion"], r["confianza"], r["voraz"]):
    cambio = "" if p == v else f"   (voraz habría elegido a {nombre(v)})"
    print(f"- {t:40s} → {nombre(p):20s} confianza {c:.0%} ({etiqueta_confianza(c)}){cambio}")
print("\nMejor fitness por generación (cada 10):", [round(h, 4) for h in r["historia"][::10]])
