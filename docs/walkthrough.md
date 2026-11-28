# Lab04 · Recorrido del código (walkthrough)

**Equipo 6** · Juan Manuel Espinosa (JME) y Gonzalo Cano (GC) · Microestructuras y Sistemas de Trading, ITESO

Este documento acompaña a `docs/reporte.pdf`. El reporte dice **qué** se encontró; aquí se explica **cómo** está hecho el
código: la estructura, el flujo de `main.py`, las decisiones de implementación y las elecciones que no son evidentes al
leerlo, siempre con la función que implementa cada cosa. Cada parte la escribió quien la programó.

## 1. Estructura del repositorio

```
main.py                  punto de entrada único: parámetros globales (SEED, rutas, FOLDS) y orden de las etapas
code/data.py             parte 01: carga y limpieza del CSV, features causales, folds y normalizador (JME)
code/env.py              parte 03: entorno Gymnasium semi-Markov y gestor de posiciones (JME)
code/reward.py           parte 04: funciones de contribución y su comparación (GC)
code/train.py            parte 05 y 07: DQN semi-Markov, líneas base, búsqueda, ablación y PPO (GC)
code/evaluate.py         parte 02 (EDA, GC), parte 06 (evaluación, JME) y parte 07 (sensibilidad, JME)
code/plots.py            figuras y PDF del EDA (GC), curvas de capital y drawdown (JME), GIF (GC)
tests/                   pytest: las 4 pruebas obligatorias de §3.11 y las de cada parte (117 en total)
notebooks/               un notebook por parte que lee los artefactos y explica los resultados
artifacts/               todo lo que escribe main.py (CSV, JSON, PNG, PDF, GIF); los modelos no se versionan
docs/                    reporte, walkthrough, presentación, powell.md, decisiones.md y guías de trabajo
```

**Regla de diseño:** `main.py` no tiene lógica de modelado; solo arma los folds, llama funciones de `code/` y escribe
artefactos. Toda función con aleatoriedad recibe su semilla como argumento, así que cualquier resultado se puede
reproducir desde un notebook sin correr el pipeline completo.

## 2. Flujo de `main.py`

> **Pendiente (JME).** Etapas, qué escribe cada una y cuánto tarda.

## 3. Parte 01 · Datos y features (`code/data.py`, JME)

> **Pendiente (JME).**

## 4. Parte 02 · EDA y análisis de features (`code/evaluate.py`, `code/plots.py`, GC)

> **Pendiente (GC).** `train_frames`, `regime_table`, `feature_analysis`, `offset_robustness` y `write_eda_pdf`.

## 5. Parte 03 · Entorno semi-Markov y gestor de posiciones (`code/env.py`, JME)

> **Pendiente (JME).**

## 6. Parte 04 · Contribución (`code/reward.py`, GC)

> **Pendiente (GC).** `REWARDS`, `net_log_return`, `reward_comparison` y `per_bar_contributions`.

## 7. Parte 05 · Entrenamiento (`code/train.py`, GC)

> **Pendiente (GC).** `SemiMarkovReplayBuffer`, `train_agent`, `as_policy`, búsqueda en paralelo, `select_config` y
> reuso con `LAB04_REUSE_MODELS`.

## 8. Parte 06 · Evaluación en prueba y análisis de operaciones (`code/evaluate.py`, JME)

> **Pendiente (JME).**

## 9. Parte 07 · Sensibilidad (`code/evaluate.py`, JME) y ablación, PPO y simulación (`code/train.py`, GC)

> **Pendiente (JME y GC).**

## 10. Parte 08 · De la formulación de Powell al código

> **Pendiente (JME).**

## 11. Pruebas (`tests/`)

> **Pendiente (JME y GC).**
