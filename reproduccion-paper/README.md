# Reproducción: evolución diferencial guiada por una red libre de escala (Barabási Best)

Reproducción en Python de la variante **Evolutivo-SF Barabási Best** del artículo:

> Llanos-Mosquera, J. M., Muriel-López, G. L., Triana-Madrid, J. D. y Bucheli-Guerrero, V. A. (2022).
> *Algoritmos evolutivos guiados por redes complejas libres de escala.* Revista Científica, 44(2), 228-241.
> https://doi.org/10.14483/23448350.18039

y propuesta de su aplicación a un proceso de la empresa: **asignar las tareas de un proyecto a las personas del equipo**.

---

## 1. Qué hace el algoritmo, en una frase

Es una **evolución diferencial (DE)** donde los individuos de la población no se cruzan con cualquiera: cada uno es un **nodo de una red libre de escala** y solo se reproduce con sus **vecinos**. Entre los vecinos elige preferentemente al de mejor fitness (**"Best"**: ruleta). La red se **recablea** en cada generación para no estancarse.

La idea del paper es que la topología de la red controla cómo circula la información buena por la población. En una red Barabási hay unos pocos nodos muy conectados (*hubs*) y muchos con pocas conexiones (Figura `resultados/red_barabasi.png`). Una buena solución que cae en un hub se propaga rápido; los nodos periféricos mantienen diversidad.

## 2. Cómo se ejecuta

```bash
pip install numpy networkx matplotlib
python de_barabasi.py              # experimento del paper: 4 funciones × (50 y 100 repeticiones), ~80 s
python de_barabasi.py --reps 10    # prueba rápida
python de_barabasi.py --help       # todos los parámetros
```

Salidas en `resultados/`:

| Archivo | Contenido |
|---|---|
| `tabla_resultados.csv` | Cinco mejores promedios por función y nº de repeticiones, junto a los publicados (formato de las Tablas 2-5) |
| `comparacion_paper.csv` | Valor final obtenido frente al publicado en la Tabla 6 |
| `estadistica_robusta.csv` | Media, mediana, cuartiles, máximo y tasa de éxito del valor final |
| `curvas.csv` | Fitness promedio por generación |
| `convergencia_<función>.png` | Curvas log-log como las Figuras 4-7, con los valores del paper superpuestos |
| `red_barabasi.png` | La red libre de escala que guía la población |

## 3. Paso a paso y dónde está en el código

El script sigue el pseudocódigo de la Figura 3 del paper.

| Paso | Paper | Código (`de_barabasi.py`) |
|---|---|---|
| 1. Población inicial | NP individuos aleatorios con distribución normal | `rng.normal(0, 1)` recortado al dominio de cada función |
| 2. Red | Red libre de escala con tantos nodos como individuos, cada individuo asociado a un nodo | `nx.barabasi_albert_graph(NP, m)` |
| 3. Elegir pareja | `individuoB` ← vecino de `individuoA` "por un criterio dado"; en la variante Best, favoreciendo al de mejor puntuación | `ruleta_mejor()`: probabilidad proporcional a (peor fitness del vecindario − fitness del vecino) |
| 4. Mutación | Ecuación 5: v = x₁ + F (x₂ − x₃) | Base x₁ = vecino B elegido; x₂, x₃ = otros dos vecinos al azar |
| 5. Cruce | Ecuación 6: cruce binomial con tasa CR y al menos un componente j_rand | `mascara = rng.random(D) <= CR; mascara[j_rand] = True` |
| 6. Reemplazo | El hijo sustituye al padre si lo mejora; el tamaño de población se mantiene | `if fu < fitness[i]` (minimización) |
| 7. Recableado | Dos aristas a-b, c-d se reconectan como a-c, b-d preservando la distribución de grados | `nx.double_edge_swap(red, nswap=1)` |
| 8. Medición | Mejor fitness de cada generación, promediado sobre j repeticiones | `historia.append(fitness.min())`, luego `curvas.mean(axis=0)` |

### Funciones de prueba (Ecuaciones 1-4)

| Función | Dominio | Mínimo global |
|---|---|---|
| Ackley | [−32, 32]² | 0 en (0, 0) |
| Beale | [−4,5; 4,5]² | 0 en (3; 0,5) |
| Camel (three-hump) | [−5, 5]² | 0 en (0, 0) |
| Sphere | [−10, 10]² (según Figura 1d) | 0 en (0, 0) |

## 4. Parámetros y decisiones de reproducción

El paper reporta tres parámetros (Tabla 1). Los demás no aparecen; aquí se dice qué valor se tomó y por qué.

| Parámetro | Paper | Valor usado | Justificación |
|---|---|---|---|
| Repeticiones j | 50 y 100 | 50 y 100 | Tabla 1 |
| Generaciones | 50 | 50 | Tabla 1 |
| Población NP | 50 en Resultados, 100 en Conclusiones | 50 | Resultados, que es donde están las tablas |
| "Razón de mutación" | 0,1 | **F = 0,1** | Ver calibración abajo |
| Tasa de cruce CR | no reportada | **0,5** | Ver calibración abajo |
| Dimensión D | 2 (Ackley lo indica: i = 1, 2) | 2 | Todas las figuras son superficies 2D |
| m de Barabási-Albert | no reportado | 2 | Valor estándar; grado mínimo 2, máximo ≈ 11, medio ≈ 3,8 con NP = 50 |
| k (hijos por individuo) | aparece en el pseudocódigo, sin valor | 1 | DE clásica: un hijo por individuo y generación |
| Recableos por generación | no reportado | 1 | Mínimo que mantiene la red dinámica |
| Semilla | no reportada | 2022 | Reproducibilidad |

**Calibración de F y CR.** "Razón de mutación 0,1" puede ser F (factor de mutación) o CR. Se probaron 11 combinaciones con 20 repeticiones y se midió la distancia, en órdenes de magnitud, entre el valor final obtenido y el publicado:

| F | CR | Error medio (log₁₀) |
|---|---|---|
| 0,5 | 0,1 | 5,45 |
| 0,8 | 0,9 | 5,52 |
| 0,1 | 0,1 | 5,86 |
| 0,1 | 0,3 | 3,79 |
| 0,1 | 0,4 | 2,45 |
| **0,1** | **0,5** | **0,81** |
| 0,1 | 0,6 | 0,91 |
| 0,1 | 0,7 | 0,83 |
| 0,1 | 0,9 | 1,26 |
| 0,1 | 1,0 | 1,43 |

Con los valores clásicos de Storn (F = 0,5 a 0,8) el algoritmo converge cinco órdenes de magnitud más que lo publicado. Con F = 0,1 las magnitudes coinciden, así que la "razón de mutación" del paper corresponde casi con seguridad al factor F. CR = 0,5 es el valor que mejor reproduce los resultados.

**Inconsistencias encontradas en el artículo** (no afectan la idea, pero deben declararse):

- El pseudocódigo (Figura 3) reemplaza si `fitness(C) > fitness(A)`. En minimización debe ser `<`.
- La Ecuación 3 es la función *three-hump camel* (tres mínimos locales, uno global), pero el texto la describe como de seis mínimos locales con dos globales, que corresponde a la *six-hump camel*. Se usó la ecuación tal como está escrita.
- El pie de la Figura 7 dice "Beale", pero la gráfica es de Sphere.
- El tamaño de población cambia entre secciones (50 / 100).

## 5. Resultados

### Valor final promedio (lo que reporta el paper, Tabla 6)

| Función | j | Reproducción | Paper | Razón |
|---|---|---|---|---|
| Ackley | 50 | 0,000853 | 0,064897 | 0,01 |
| Ackley | 100 | 0,000697 | 0,058757 | 0,01 |
| Beale | 50 | 0,259701 | 0,026214 | 9,91 |
| Beale | 100 | 0,148846 | 0,055055 | 2,70 |
| Camel | 50 | 0,000002 | 0,000055 | 0,04 |
| Camel | 100 | 0,000186 | 0,000032 | 5,83 |
| Sphere | 50 | 0,000008 | 0,000014 | 0,55 |
| Sphere | 100 | 0,000008 | 0,000014 | 0,60 |

Sphere se reproduce casi exactamente. Ackley y Camel quedan iguales o mejor que el paper. Beale queda peor.

### Por qué los promedios difieren: estadística robusta

El paper reporta solo promedios. En optimización, el valor final de cada corrida tiene una distribución muy asimétrica: la mayoría llega al óptimo y unas pocas se quedan atrapadas en un mínimo local. Esas pocas dominan el promedio.

| Función | j | Media | Mediana | Peor corrida | Éxito (< 10⁻³) |
|---|---|---|---|---|---|
| Ackley | 100 | 7,0·10⁻⁴ | 1,5·10⁻¹⁰ | 1,6·10⁻² | 92 % |
| Beale | 100 | 1,5·10⁻¹ | 8,6·10⁻² | 1,37 | 14 % |
| Camel | 100 | 1,9·10⁻⁴ | 6,9·10⁻¹⁷ | 1,8·10⁻² | 99 % |
| Sphere | 100 | 8,4·10⁻⁶ | 1,1·10⁻¹⁸ | 2,8·10⁻⁴ | 100 % |

Lecturas:

1. En Ackley, Camel y Sphere el algoritmo encuentra el óptimo en el 92-100 % de las corridas, con medianas entre 10⁻¹⁰ y 10⁻¹⁸. El promedio de Camel con 100 repeticiones (1,9·10⁻⁴) lo produce **una sola** corrida que terminó en 1,8·10⁻². Por eso la diferencia con el paper puede ser de un orden de magnitud en cualquier dirección: depende de cuántas corridas atascadas tocaron en cada experimento.
2. Beale es difícil de verdad: su mínimo está en (3; 0,5), lejos de donde nace la población (normal centrada en 0), y con F = 0,1 los pasos son cortos. La curva se estanca hacia la generación 15 (ver `convergencia_beale.png`): es la convergencia prematura que el recableado busca evitar, y aquí un recableo por generación no basta.
3. Recomendación metodológica que deja la reproducción: reportar la **mediana y la tasa de éxito** junto con el promedio. Un promedio aislado no permite comparar algoritmos estocásticos.

## 6. Relación con los contenidos del curso

| Tema del curso | Dónde aparece |
|---|---|
| **Algoritmos genéticos y optimización** | La DE es un algoritmo evolutivo: población, mutación diferencial (F), cruce binomial (CR), selección por reemplazo y función de fitness. Se minimizan funciones de prueba estándar con mínimos locales. |
| **Análisis de redes** | La población se organiza como una red compleja. El modelo Barabási-Albert produce una red libre de escala por conexión preferencial, con distribución de grados de ley de potencia y hubs. El recableado (double edge swap) altera la red preservando la distribución de grados. Se contrasta con las redes de pequeño mundo (Watts-Strogatz) que el paper usa como referencia. |
| **Inteligencia artificial / reconocimiento de patrones** | La selección "Best" por ruleta es una política de explotación-exploración. El análisis estadístico (mediana, cuartiles, tasa de éxito) evalúa la robustez de un método estocástico. |

## 7. Propuesta: aplicar Barabási Best a la asignación de tareas en la empresa

**Problema.** En el tablero de proyectos de la empresa (Deck), quien planifica decide a mano quién hace cada tarea. El módulo actual usa un modelo de lenguaje que sugiere personas por analogía con el historial, pero no puede garantizar el balance de carga y su confianza es una etiqueta autodeclarada. En la evaluación sobre proyectos reales acertó la persona en el 42 % de los casos en el equipo de tecnología.

**Por qué este algoritmo.** Asignar T tareas a P personas es un problema **combinatorio** (asignación generalizada). Los autores dejan explícitamente como trabajo futuro llevar la DE guiada por redes Barabási a problemas combinatorios (TSP, mochila). Esta propuesta lo aplica a un problema real de la empresa.

**Cómo se adapta, pieza por pieza:**

| Elemento del paper | En el problema de asignación |
|---|---|
| Individuo (vector de D reales) | Matriz T × P de reales; la persona de cada tarea es la de mayor valor en su fila (*random-key encoding*), forma estándar de usar DE en problemas discretos |
| Función de fitness (Ackley, Beale…) | −Σ afinidad(tarea, persona) + λ₁·desbalance de carga + λ₂·exceso sobre la capacidad + λ₃·asignación fuera del equipo |
| Afinidad | Similitud de texto (TF-IDF o *embeddings* locales) entre la tarea nueva y las tareas que cada persona completó, más el cargo. Se calcula con el historial de la base de datos, sin API externa |
| Red Barabási, ruleta Best, recableado | Igual que en esta reproducción |
| Mediana y tasa de éxito | Confianza de cada asignación = fracción de 30 corridas independientes en que el optimizador elige a esa persona |

**Cómo se evalúa.** Se usa la misma evaluación *leave-one-out* que ya existe para el módulo: se oculta un proyecto histórico, se asignan sus tareas y se compara con quién las hizo realmente. Comparación contra: asignación voraz (la persona de mayor afinidad, sin restricciones), DE tradicional sin red y el modelo de lenguaje actual. La asignación voraz es la línea base obligatoria: sin restricciones ya es óptima, y el aporte del optimizador aparece cuando entran el balance de carga y la capacidad.

### ¿Cuál es la propuesta innovadora basada en IA?

> Reemplazar la asignación manual de personas a tareas por un optimizador de evolución diferencial guiado por una red compleja libre de escala (Barabási Best), validado aquí en funciones de prueba. El optimizador maximiza la afinidad entre cada tarea y cada persona, calculada con procesamiento de lenguaje natural sobre el historial real de la empresa, y respeta el balance de carga y la capacidad del equipo. Funciona localmente, sin depender de un servicio externo; da asignaciones explicables, y su confianza se mide por la estabilidad de la solución entre ejecuciones. La innovación consiste en llevar el mecanismo de conexión preferencial del modelo Barabási, probado por los autores en optimización continua, a un problema combinatorio real de gestión de proyectos, que es el trabajo futuro que el propio artículo plantea.
