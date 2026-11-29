# Lab04_MyST_Equipo6 — Agente de Reinforcement Learning para Trading

Microestructuras y Sistemas de Trading · ITESO

## Integrantes

- Gonzalo Cano
- Juan Manuel Espinosa

## Nivel de alcance

Lab04 completo: formulación de Powell semi-Markov, entorno Gymnasium con gestor de posiciones (horizonte, stop-loss,
take-profit), agente de Stable-Baselines3 entrenado por fold con varias semillas, walk-forward de 4 folds, benchmarks
(BTC buy-and-hold y S&P 500), análisis de operaciones, sensibilidad, ablación por familias de variables y segundo
algoritmo.

## Descripción

*(En construcción.)* Agente de RL que opera BTCUSDT con datos horarios de Binance (2017-08-17 a 2026-04-26), con
costos de 0.125 % por lado.

## Instalación

Requiere **Python 3.12**.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducción

```bash
python main.py
```

Corre el pipeline completo y escribe todos los artefactos en `artifacts/`. **Tiempo:** ≈ 86 min en una Mac de 11 núcleos (5 de rendimiento y 6 de eficiencia): ≈ 41 min de DQN (192 corridas),
≈ 13 de ablación (96) y ≈ 33 de PPO (96), en 10 procesos (`LAB04_PROCESSES` cambia el número). En una Mac M2 de 8
núcleos (7 procesos) tarda ≈ 155 min desde un clon limpio (≈ 69 de DQN; el resto, sobre todo ablación y PPO), y los
artefactos salen idénticos a los versionados salvo los tiempos de cómputo. Para volver a correr sin reentrenar, `LAB04_REUSE_MODELS=1 python main.py` (≈ 3.5 min) reusa los modelos de `artifacts/models/` solo si cada
búsqueda se hizo con los mismos parámetros (entorno, features, datos, rejilla y semillas); un clon limpio siempre entrena. Los datos de BTCUSDT están versionados en
`data/Binance_BTCUSDT_1h.csv`; el S&P 500 (solo benchmark) se toma de `data/sp500_daily.csv`.

**Semilla aleatoria:** `SEED = 42`, fijada en `main.py` y aplicada al inicio del pipeline; de ella salen las semillas
de las líneas base, la evaluación y la sensibilidad (`SEED + k` en el fold k). Las tres semillas del entrenamiento son
fijas y explícitas, `SEEDS = (0, 1, 2)` en `code/train.py`. Toda función con aleatoriedad recibe su semilla como
argumento.

## Pruebas

```bash
pytest
```

## Uso de asistencia de IA

- **JME:** Claude Code (Anthropic) como asistente de programación, revisión y redacción en sus partes (01, 03, 06, 07
  sensibilidad y 08): estructura del repositorio, guías de trabajo y resumen de las notas de clase; implementación de
  `code/data.py`, `code/env.py` y la evaluación y sensibilidad de `code/evaluate.py` con sus pruebas; revisión de los PR
  de GC; borradores de sus secciones del reporte, del walkthrough y de la gestión del proyecto. Las decisiones de
  diseño (convención de tiempo, épocas semi-Markov, barreras, escenarios de sensibilidad) se discutieron y fijaron
  antes de programar, y quedaron en `docs/decisiones.md`.
- **GC:** Claude Code (Anthropic) como asistente de programación, revisión y redacción en sus partes (02, 04, 05 y 07
  ablación, PPO y simulación visual): implementación del EDA en `code/evaluate.py` y `code/plots.py`, de
  `code/reward.py` y de `code/train.py` (buffer semi-Markov, búsqueda en paralelo, selección, reuso con firma,
  ablación y PPO), de sus etapas en `main.py` y de sus pruebas (`test_eda.py`, `test_reward.py`, `test_train.py`);
  notebooks 02, 04, 05 y 07b; revisión de los PR de JME (#1, #2, #5, #8 y #12); borradores de sus secciones del
  reporte, del walkthrough y del post-mortem. Las decisiones de diseño (estado con 22 features, contribución terminal,
  pasos como hiperparámetro, semilla mediana) se discutieron antes de implementarlas y quedaron, con su evidencia, en
  `docs/decisiones.md`; el criterio de selección (A) se fijó antes de ver los resultados de la búsqueda.
- **Cómo se verificó:** cada fórmula de contabilidad y métricas tiene una prueba contra un cálculo a mano
  (`tests/test_reference_trade.py`, `test_accounting.py`, `test_metrics.py`); la causalidad se prueba recalculando
  con datos truncados; cada cifra del reporte se comparó contra los CSV de `artifacts/` antes de publicarla; cada PR
  pasó por la revisión del otro integrante, que corrió `pytest` y verificó las cifras; y el pipeline se corrió desde un
  clon limpio con un entorno nuevo.
