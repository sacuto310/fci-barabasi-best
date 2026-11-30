# Asignación de tareas con Barabási Best

Proyecto final de **Fundamentos de Computación Inteligente** · Santiago Gutiérrez Hincapié (1843859)
Modalidad: **Opción 1 – Innovación empresarial**

## Qué hace

El Deck es el tablero donde la empresa planea sus proyectos. Un asistente con GPT-4o propone las tareas de un proyecto nuevo y, antes, también elegía quién las hacía, con poca precisión y sin una confianza verificable.

Este proyecto cambia ese proceso: **GPT-4o sigue proponiendo qué hacer, y un algoritmo evolutivo decide quién lo hace**, con una confianza medida para cada decisión. El líder del proyecto revisa y aprueba.

| Paso | Técnica |
|---|---|
| Medir qué tanto se parece cada tarea a lo que cada persona ya hizo | PLN: TF-IDF + similitud coseno |
| Buscar la mejor asignación | Evolución diferencial sobre una red libre de escala (variante *Barabási Best*, Llanos-Mosquera et al., 2022) |
| Medir la confianza de cada asignación | Repetir la optimización con el historial remuestreado (bootstrap) |
| Proponer las tareas | IA generativa (GPT-4o) |

## Resultados (46 proyectos reales, evaluación leave-one-out)

| Métrica | GPT-4o (antes) | Barabási Best (ahora) |
|---|---|---|
| Precisión de pool, mismos 28 proyectos | 0,74 | **0,86** |
| Precisión de pool, equipo técnico | 0,47 | **0,83** |
| Acierto de la persona exacta | – | **82 %** |
| Acierto según la confianza (alta / media / baja) | – | **92 % / 86 % / 74 %** |

La red libre de escala acelera la mejora en las primeras generaciones, pero no mejora el resultado final frente a la evolución diferencial sin red.

## Estructura

```
asignacion/
  asignacion_barabasi.py   afinidad (TF-IDF), función objetivo, Barabási Best, líneas base y confianza
  evaluar.py               evaluación leave-one-out frente a voraz, heurística, DE sin red y GPT-4o
  demo.py                  ejemplo corto
  resultados_asignacion/   métricas por proyecto, calibración, convergencia y resumen
  figuras/                 gráficas de resultados
reproduccion-paper/
  de_barabasi.py           el algoritmo original sobre las funciones de prueba del artículo
```

## Cómo ejecutarlo

```
pip install -r requirements.txt
python reproduccion-paper/de_barabasi.py --reps 10
```

`demo.py` y `evaluar.py` necesitan `asignacion/dataset_deck.json`, el historial anonimizado del Deck. **No se publica** porque contiene títulos y descripciones de proyectos internos de la empresa. Con ese archivo en la carpeta `asignacion/`:

```
cd asignacion
python demo.py
python evaluar.py --dataset dataset_deck.json --tableros 1 3 --corridas 10
```

Los archivos `backtest-*.json` solo contienen la precisión de GPT-4o por proyecto, para la comparación.

## Informe técnico

[Informe técnico (PDF)](ENLACE_AL_PDF)
