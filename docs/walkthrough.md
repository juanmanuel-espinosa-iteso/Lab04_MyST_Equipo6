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

`main()` fija `np.random.seed(SEED)` y corre las etapas en este orden; las semillas de SB3 (`train.SEEDS`), de las
líneas base y de la evaluación (`SEED + k`) se pasan explícitamente a cada función. Cada etapa es una función
`run_*_stage` que recibe lo que necesita de la anterior y escribe sus artefactos:

| Etapa | Función | Escribe en `artifacts/` |
|---|---|---|
| 01 Datos | `run_data_stage` | `data_report.json`, `folds.json`, `normalizer_fold_{k}.csv` |
| 02 EDA | `run_eda_stage` | `regimes.csv`, `feature_analysis_fold_{k}.csv`, `feature_robustness_fold_{k}.csv`, `btcusdt_eda.pdf` |
| 05 Entrenamiento | `run_training_stage` | `baselines.csv`, `validation_results_fold_{k}.csv`, `training_curves_fold_{k}.png`, `run_metadata.json` |
| 06 Evaluación | `run_evaluation_stage` | `metrics_summary.csv`, `equity_curves_test_fold_{k}.png`, `trade_log_fold_{k}.csv`, `max_drawdown_fold_{k}.png`, `trade_analysis.json` |
| Simulación | `run_simulation_stage` | `agent_simulation.gif` |
| 07 Sensibilidad | `run_sensitivity_stage` | `sensitivity.csv` |
| 07 Ablación | `run_ablation_stage` | `ablation.csv` |
| 07 Segundo algoritmo | `run_second_algorithm_stage` | `validation_results_ppo.csv`, `algorithm_comparison.csv` |

**Lo que pasa entre etapas.**
- `run_data_stage` devuelve el OHLCV limpio y las features **sin normalizar**. Cada etapa arma su fold con
  `data.build_fold_dataset`, que reajusta el normalizador con el train de ese fold. Es barato (segundos) y evita
  pasar estado entre etapas: un notebook puede reconstruir cualquier fold con las mismas dos líneas.
- `run_training_stage` devuelve `{fold: política}`, la política determinista del modelo elegido en validación. Esa
  misma política, congelada, es la única que toca la prueba en `run_evaluation_stage` y la que se perturba en
  `run_sensitivity_stage`. La ablación y PPO vuelven a leer la elección de `run_metadata.json` (`chosen_models`).
- La búsqueda se reparte en `PROCESSES` procesos (`LAB04_PROCESSES`; por defecto, núcleos − 1, máximo 10), cada uno
  con torch en un hilo. Con `LAB04_REUSE_MODELS=1`, `run_search` reusa los modelos de `artifacts/models/` solo si la
  firma de la búsqueda (corridas, rejillas, entorno, features y hash de los datos) es idéntica; un clon limpio
  siempre entrena.

**Tiempo.** ≈ 86 min en una Mac de 11 núcleos con 10 procesos: ≈ 41 min de DQN (192 corridas), ≈ 13 de ablación
(96) y ≈ 33 de PPO (96). Todo lo demás tarda unos minutos. Con `LAB04_REUSE_MODELS=1`, ≈ 3.5 min.

**Un detalle del arranque.** La carpeta obligatoria `code/` se llama igual que un módulo de la biblioteca estándar
(`code`). `main.py` pone la raíz del repo al inicio de `sys.path` y descarta un `code` ya importado que no sea el
del proyecto; `tests/conftest.py` hace lo mismo para pytest.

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
