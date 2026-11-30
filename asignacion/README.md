# Asignación de tareas con Barabási Best (Deck)

Optimizador evolutivo (evolución diferencial sobre red Barabási-Albert, variante Best de
Llanos-Mosquera et al., 2022) que decide qué persona hace cada subtarea propuesta por el
módulo de IA del Deck, con confianza medida por bootstrap.

    pip install numpy networkx scikit-learn matplotlib
    python evaluar.py --dataset dataset_deck.json --tableros 1 3 --corridas 10 --lam-conc 0

Resultados (46 proyectos, leave-one-out): acierto 0,819, precisión de pool 0,860
(LLM: 0,742 en los mismos 28 proyectos); confianza alta/media/baja = 92/86/74 % de acierto.
Detalle completo en el informe técnico.
