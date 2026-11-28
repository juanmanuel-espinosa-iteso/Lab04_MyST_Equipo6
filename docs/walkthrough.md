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

**Convención de tiempo (la que sostiene todo lo demás).** La barra con marca t cubre [t, t + 1 h). El agente decide
con la barra t **ya cerrada** y la orden se llena en la **apertura de t + 1**. Por eso toda feature de la fila t usa
solo barras con marca ≤ t, y el entorno nunca usa el cierre de t como precio de entrada.

**`load_ohlcv(path)`: limpieza.** El CSV trae 75,588 filas en orden descendente. Hay tres problemas reales:
- **Unix mezclado.** Del 12 de febrero al 11 de marzo de 2025 (672 filas), la columna `Unix` viene en microsegundos
  y no en milisegundos, y 506 de esas filas repiten una barra que también viene en milisegundos. Se pasa todo a
  milisegundos (`where(Unix < 10**13, Unix // 1000)`) y se quitan los duplicados, pero **solo si su OHLCV es idéntico**;
  si no, `ValueError`. Quedan 75,082 barras únicas.
- **Barras fuera de hora.** 43 barras de febrero de 2018 empiezan a los :28 minutos (mantenimiento de Binance); se
  redondean hacia abajo a la hora (`floor("h")`).
- **Horas faltantes.** Faltan 1,114 horas del rango (687 en 2025, con un hueco de hasta 145 h). **No se rellenan**: el
  agente nunca decide en una barra inventada. La columna `gap_hours` dice cuántas horas faltan antes de cada barra.

`validate_ohlcv` revisa índice ordenado y único, sin NaN, precios positivos y low ≤ open, close ≤ high, y
`data_report.json` guarda todo lo anterior, incluida la explicación de por qué el enunciado dice 75,558 filas.

**`compute_features(ohlcv)`: 22 features en 6 familias** (`FEATURE_FAMILIES`): rendimientos (1, 4, 24, 168 h),
volatilidad (realizada de 24 y 168 h, Parkinson, razón), tendencia (distancia a EMA de 24, 168 y 720 h, caída desde el
máximo de 720 h), volumen (z-score y razón), calendario (hora y día en seno y coseno) y **creencia** (deriva μ̂ con
vida media de 168 h, su error estándar, el cociente t y la volatilidad EWMA de 24 h, `_belief_features`).

Dos elecciones que no son evidentes al leer el código:
1. **Dos relojes.** Rendimientos, EMAs, drawdown y calendario se calculan en una **malla horaria de reloj** con el
   cierre arrastrado hacia adelante (`_hourly_grid`, nunca back-fill), y luego se conservan solo las horas observadas.
   La volatilidad, Parkinson y el volumen (`_bar_features`) usan las últimas k **barras observadas**: una hora que
   falta no tiene máximo, mínimo ni volumen, y con ventanas de reloj esas features quedarían en NaN días enteros
   después del hueco de 145 h.
2. **Varianza por hora.** La volatilidad usa r²/Δh, el rendimiento al cuadrado entre barras observadas dividido entre
   las horas que abarca. Con la malla de reloj, cada hora faltante contaba como rendimiento 0 y la volatilidad de 24 h
   salía ≈ 20 % más baja después de huecos de 24 h o más. Lo mismo en las varianzas EWMA de la creencia, que usan
   `ewm(times=...)` con vida media en horas de reloj.

Las primeras `WARMUP_HOURS` = 720 h quedan en NaN (la ventana más larga) y `split_fold` las descarta, así que el train
empieza el 16 de septiembre de 2017.

**`forward_log_return(ohlcv, horizon)`** es el objetivo del análisis de features de la parte 02 y **no es causal** a
propósito: mide lo que pasa después de la decisión, con la misma convención de entrada y salida que el entorno
(entrar a la apertura de t + 1; si el horizonte vence dentro de un hueco, salir a la apertura posterior). Nunca entra
al estado.

**Folds y normalizador.** `FOLDS` en `main.py` es walk-forward de ventana expansiva: el train siempre empieza en 2017
y crece un año por fold (37,502 a 63,805 barras), validación y prueba son el año siguiente y el siguiente (el fold 4
prueba enero a abril de 2026). `build_fold_dataset` arma un `FoldData` con:
- `features`: z-score con media y desviación **del train del fold** (`Normalizer.fit`), congeladas y aplicadas a las
  tres particiones (`transform`), recortadas a ±5 y en float32;
- `raw_features`: las mismas features sin normalizar. El entorno las necesita donde importan las unidades: la
  volatilidad `belief_vol` fija el ancho de las barreras y la bitácora reporta el estado de cada operación en
  unidades legibles.

`normalizer_fold_{k}.csv` guarda los estadísticos y el % del train que toca el recorte. `test_causality.py` verifica
que recalcular con los datos hasta i da el mismo vector que con la serie completa y que el normalizador no ve
validación ni prueba.

**`load_sp500`** lee el snapshot versionado `data/sp500_daily.csv` y solo descarga de Yahoo si falta: el S&P 500 es
benchmark y nunca entra al estado.

## 4. Parte 02 · EDA y análisis de features (`code/evaluate.py`, `code/plots.py`, GC)

> **Pendiente (GC).** `train_frames`, `regime_table`, `feature_analysis`, `offset_robustness` y `write_eda_pdf`.

## 5. Parte 03 · Entorno semi-Markov y gestor de posiciones (`code/env.py`, JME)

**Una época de decisión = el cierre de una barra en la que el agente está plano.** `TradingEnv` tiene 3 acciones
(`WAIT, LONG, SHORT` = 0, 1, 2) y **no tiene acción de cerrar**: una vez abierta la posición, el gestor de posiciones la
cierra solo. Un `step` va de una época de decisión a la siguiente:
- **Esperar** (`_wait`): avanza una barra; τ = horas hasta la siguiente barra observada (más de 1 si hay hueco).
- **Abrir** (`_trade`): entra a la apertura de t + 1, fija las barreras con `barrier_levels` y deja que
  `resolve_exit` recorra la trayectoria; el siguiente estado es el cierre de la barra de salida.

`info["duration"]` devuelve τ en **horas de reloj** entre las dos épocas. Es lo que el buffer semi-Markov de la parte
05 usa para descontar con γ^τ: una operación de 24 h se descuenta como 24 horas, no como un paso.

**Barreras (`barrier_levels`).** Stop y take-profit a k·σ̂·√H del precio de entrada, con H = 24 h, k = 1 y σ̂ la
volatilidad horaria estimada al decidir (`belief_vol` **sin normalizar**, de `raw_features`). Las barreras se adaptan
al régimen: más anchas cuando el mercado está agitado.

**`resolve_exit`: el gestor, barra por barra.** En cada barra j que empieza antes de entrada + H:
1. si j > entrada y la **apertura** ya cruzó un nivel (gap, incluidas horas faltantes), se llena a la apertura, no
   al nivel (`_gap_exit`, `at_open=True`);
2. si el mínimo o el máximo toca un solo nivel, se llena al nivel;
3. si toca **los dos**, decide `intrabar`: `"stop_first"` por defecto (conservador) y la operación se marca
   `intrabar_ambiguous` para medirlo en la parte 07.

Si nada se toca, sale por horizonte al cierre de la última barra dentro de las H horas, o por `fin_datos` si la
partición se acaba. El caso no evidente: si el horizonte **vence dentro de un hueco** de datos, sale a la apertura de
la primera barra posterior y no al cierre previo al hueco, porque en ese cierre todavía no se sabe que van a faltar
barras; salir ahí sería usar información futura.

**Contabilidad (en `_trade`).** Todo el capital, sin apalancamiento: cantidad = capital / precio de entrada; bruto =
lado × cantidad × (salida − entrada); costos = 0.125 % × cantidad × (entrada + salida), es decir, sobre el nocional de
entrada **y** el de salida. El capital nuevo es capital + neto, y `TradeOutcome` lleva a la contribución el rendimiento
bruto, el de costos, el neto y el log neto, todos sobre el capital antes de la decisión.

**Observación (`_obs`).** Las 22 features normalizadas de la barra t − `obs_lag` más 3 variables de la **cuenta**:
caída del capital desde su máximo, último rendimiento neto (×10, recortado) y horas plano (hasta 168, escaladas a
[0, 1]). Van al final del vector, por eso la ablación de la parte 07 puede enmascararlas con `MaskAccount`. Hacen al
agente dependiente de la trayectoria: dos simulaciones con el mismo mercado pero distinto capital pueden decidir
distinto (es lo que mide `same_trades_share` en la parte 07).

**Entrenamiento contra evaluación (`mode`).**
- `"train"`: episodios de 720 barras con inicio aleatorio (`self.np_random`, sembrado por SB3). `terminated` **solo**
  si el capital cae por debajo del 50 % del inicial del episodio (ruina); el fin de la ventana es `truncated`, así que
  el buffer sigue haciendo bootstrap porque el mercado continúa.
- `"eval"`: un solo episodio que recorre la partición completa en orden, sin corte por ruina, con bitácora y curva de
  capital valuada a mercado en cada cierre (`_mark_path`), que es la que usan el drawdown y la volatilidad.

**Un detalle de SB3.** Al terminar un episodio, el `VecEnv` de SB3 llama `reset()` automáticamente y borraría la
bitácora. Por eso `step` copia la bitácora y la curva del episodio terminado a `finished_trades` y `finished_curve`, y
`trade_log()` y `equity_series()` devuelven esas (`test_trade_log_survives_vecenv_auto_reset`).

**Parámetros de la parte 07.** `obs_lag` retrasa la observación **y** la volatilidad de las barreras (la misma
información tardía, `test_obs_lag_also_delays_barrier_volatility`); `cost` e `intrabar` se pasan por `make_env(**params)`.

## 6. Parte 04 · Contribución (`code/reward.py`, GC)

> **Pendiente (GC).** `REWARDS`, `net_log_return`, `reward_comparison` y `per_bar_contributions`.

## 7. Parte 05 · Entrenamiento (`code/train.py`, GC)

> **Pendiente (GC).** `SemiMarkovReplayBuffer`, `train_agent`, `as_policy`, búsqueda en paralelo, `select_config` y
> reuso con `LAB04_REUSE_MODELS`.

## 8. Parte 06 · Evaluación en prueba y análisis de operaciones (`code/evaluate.py`, JME)

**Una sola corrida por fold.** `evaluate_test_fold` construye el entorno de prueba en `mode="eval"` con una
contribución nula (en la prueba solo importa la contabilidad) y corre cada política una vez con `run_policy`: el
agente congelado de la parte 05, las tres líneas base (`baseline_policies`: aleatorio con su propio generador, siempre
largo y siempre plano) y los dos benchmarks. Nada de lo que pasa aquí vuelve a la selección.

**Benchmarks con los mismos costos (`buy_and_hold`).** BTC se compra a la **apertura** de la primera barra de prueba (la
misma convención de llenado que el agente) y el S&P 500 al primer cierre diario; ambos pagan 0.125 % al entrar y al
salir y se valúan a mercado en cada cierre. `test_buy_and_hold_pays_costs_on_both_sides` lo calcula a mano.

**Un calendario para todos (`daily_equity`).** BTC opera 24/7 y el S&P 500 no. Todas las curvas se pasan a capital al
cierre de cada día calendario, con el último valor conocido en días sin datos (el S&P 500 repite el viernes). La curva
empieza en el **día 0** (el día anterior a la prueba) con el capital inicial, para que el rendimiento del primer día
entre a las métricas; ese fue un hallazgo de la revisión de GC en el PR #5 (`test_first_test_day_counts`).

**Métricas (`performance_metrics`).** Las 11 de §3.7 sobre el capital diario, con 365 días al año y tasa libre de riesgo
0: rendimiento total y anualizado, volatilidad, Sharpe, Sortino (semidesviación respecto a 0), MDD, Calmar, hit rate,
duración media y rotación (nocional de entrada más salida entre el capital medio, por año). `add_alpha` resta el
rendimiento anualizado de cada benchmark en el mismo fold y `aggregate_folds` agrega media y desviación entre folds:
eso es `metrics_summary.csv`. `test_metrics_by_hand` verifica cada fórmula con un capital de 4 días.

**Bitácora.** `run_evaluation_stage` une la bitácora del entorno con las features **sin normalizar** de la hora de
decisión (`state_*`), para que cada operación de `trade_log_fold_{k}.csv` diga en unidades legibles qué vio el
agente al decidir. `test_accounting.py` verifica la identidad contable: capital final = inicial + Σ P&L neto.

**Análisis de operaciones (§3.9, `trade_analysis`).**
- `worst_trades`: las 3 operaciones con mayor pérdida **relativa al capital** (neto / capital antes), no absoluta, para
  comparar entre folds con capitales distintos.
- `max_drawdown_window`: máximo previo, fondo y recuperación sobre la curva **horaria** valuada a mercado; el reporte
  da también el MDD diario, que es el de `metrics_summary`. `plots.plot_drawdown_period` dibuja ese periodo con 3 días
  de margen a cada lado y marca las operaciones.
- `return_correlation`: correlación y beta de los rendimientos diarios del agente contra los de BTC, para responder si
  el agente es un largo filtrado o apalancado de BTC.

`trade_analysis.json` se escribe con `write_json`, que convierte NaN e infinitos a `null` para que sea JSON válido
(otra observación de GC en el PR #5).

## 9. Parte 07 · Sensibilidad (`code/evaluate.py`, JME) y ablación, PPO y simulación (`code/train.py`, GC)

### 9.1 Sensibilidad a los supuestos del simulador (JME)

**Un supuesto a la vez.** `sensitivity_scenarios` define cada escenario como un diccionario de parámetros del entorno
que cambia **un solo** supuesto respecto a la base (stop primero, sin retraso, 0.125 % por lado):

| Escenario | Parámetro | Qué pregunta responde |
|---|---|---|
| `tp_first` | `intrabar="tp_first"` | ¿cuánto depende el resultado de resolver stop primero? (§3.3) |
| `retraso_1_barra` | `obs_lag=1` | ¿y si los datos llegan una hora tarde? (§3.10) |
| `latencia_2s` | `cost` + σ̂·√(2/3600) | ¿y si cada orden se llena 2 s tarde? (§3.10) |
| `costo_+5pb`, `+10pb`, `+25pb` | `cost` + X pb | slippage o impacto al operar tamaño (pregunta 6) |

**Latencia como costo (`latency_cost`).** No hay datos por debajo de la hora, así que 2 s de retraso se modelan como el
movimiento típico del precio en ese lapso, σ̂·√(2/3600), con σ̂ la mediana de `belief_vol` en el train del fold: 1.35 a
1.56 pb extra por lado según el fold. Es una cota del orden de magnitud, no un modelo de microestructura, y así lo dice
el docstring.

**`run_sensitivity`: misma política, otro simulador.** Corre la política congelada en la prueba de un fold bajo cada
escenario. Dos detalles:
- Recibe `make_policy`, una función que devuelve una política **nueva** por escenario. El agente no tiene estado, pero
  el aleatorio sí (su generador): si se reusara, cada escenario vería otra secuencia de acciones al azar y la diferencia
  no vendría del supuesto.
- **`same_trades_share`**: la proporción de operaciones de la base que el escenario repite con la misma hora de decisión
  y el mismo lado. Con 1, el cambio de resultado es efecto directo del supuesto (por ejemplo, el costo extra de cada
  operación). Por debajo de 1, el agente tomó otras decisiones, porque las variables de la cuenta cambian con el capital.
  Sin esta columna, un +26.6 pp por 1.5 pb de latencia (fold 2) parecería absurdo; con ella se ve que solo el 78 % de
  las operaciones se repite y el resto es otra trayectoria.

`run_sensitivity_stage` corre el agente y, como referencia, siempre largo y aleatorio (operan mucho más, así que el
efecto de cada supuesto se nota más), y `sensitivity.csv` guarda cada fold con media y desviación de cada Δ.
`test_sensitivity.py` revisa que cada escenario cambie un solo supuesto, la latencia a mano, que `tp_first` solo
mueva la operación ambigua, que el costo extra cobre en ambos lados sin cambiar la trayectoria y `same_trades_share`
a mano.

### 9.2 Ablación, segundo algoritmo y simulación visual (GC)

> **Pendiente (GC).** `ablate`, `MaskAccount`, `ablation_jobs` y el corte en el punto elegido (`_Checkpoints`);
> `PPO_GRID`, `make_ppo` y `chosen_summary`; `plots.busiest_window` y `write_agent_simulation_gif`.

## 10. Parte 08 · De la formulación de Powell al código

La formulación completa está en `docs/powell.md` (Apéndice A del reporte). Esta tabla dice dónde vive cada elemento:

| Elemento de Powell | En el código |
|---|---|
| Época de decisión t_n (cierre de barra, agente plano) | `TradingEnv.step`: cada llamada va de una época a la siguiente |
| R: recursos (capital, posición, plano) | `self.equity`, `self.peak`; la posición no está en el estado porque solo se decide plano |
| I: información observada | 18 features de mercado de `data.FEATURES` (familias rendimientos a calendario), normalizadas por fold |
| B: creencia (deriva, su error, cociente t, volatilidad) | familia `belief` de `data._belief_features`; `belief_vol` además fija las barreras |
| Cuenta en el estado (drawdown, último rendimiento, horas plano) | `TradingEnv._obs` (3 variables al final del vector) |
| Decisión x ∈ {esperar, largo, corto} | `spaces.Discrete(3)`; `WAIT, LONG, SHORT` |
| Información exógena W (trayectoria OHLC hasta la salida) | `self.open/high/low/close` que recorre `resolve_exit` |
| Transición S^M (gestor de posiciones) | `_wait` / `_trade` → `barrier_levels` + `resolve_exit` → `_obs` |
| Duración τ (semi-Markov) | `info["duration"]` en `step`; `SemiMarkovReplayBuffer.add` la guarda |
| Contribución C | `reward.REWARDS["net_log_return"]` sobre `TradeOutcome` (GC) |
| Descuento γ^τ y objetivo | `SemiMarkovReplayBuffer._get_samples` devuelve `discounts = γ^τ`; Σ C = ln(capital final) |
| Política X^π (VFA + PFA) | VFA: red Q de DQN, `train.as_policy` (argmax); PFA: `barrier_levels` con (H, k) fijos |
| Ruina como estado terminal | `terminated` en `step` (solo en `mode="train"`); el fin de ventana es `truncated` |

**Ejemplo numérico.** El §7 de `powell.md` sigue una transición completa (entrada en 100, stop en 98, take-profit en
102, salida por take-profit con capital final 1.017475). Es exactamente `test_take_profit_numbers_by_hand` en
`tests/test_reference_trade.py`: la formulación y el código se verifican con el mismo caso.

**Por qué el buffer no toca el `train` de SB3.** SB3 2.9 ya multiplica el bootstrap por `replay_data.discounts` en
`DQN.train`. Bastó con que `_get_samples` devolviera γ^τ por muestra en ese campo; el objetivo queda
C + (1 − terminado)·γ^τ·max Q̄(S′, ·) sin reescribir el algoritmo.

## 11. Pruebas (`tests/`)

`pytest -q` corre 117 pruebas en ≈ 30 s. Las de los folds reales leen `data/Binance_BTCUSDT_1h.csv`; las de contabilidad
usan trayectorias sintéticas calculadas a mano, para que un error del entorno no se esconda detrás de un error de los
datos.

**Las 4 obligatorias de §3.11 (JME).**

| Prueba | Archivo | Qué verifica |
|---|---|---|
| 1. `check_env` | `test_env_check.py` (3) | sin advertencias en entrenamiento y evaluación; la observación = features + cuenta |
| 2. Causalidad | `test_causality.py` (14) | recalcular con datos hasta i da el mismo vector; el hueco de febrero de 2018; el normalizador solo ve el train; el objetivo de la parte 02 sale igual que el entorno |
| 3. Operación de referencia | `test_reference_trade.py` (18) | largo y corto por stop, take-profit, horizonte, gap y fin de datos, a mano; entrada a la apertura siguiente; ambigüedad intrabarra; τ semi-Markov; bitácora que sobrevive al reset de SB3 |
| 4. Identidad contable | `test_accounting.py` (3) | capital final = inicial + Σ P&L neto con varias políticas; siempre plano no cambia el capital |

**Las de cada parte.**
- `test_metrics.py` (8, JME): fórmulas de §3.7 a mano, comprar y mantener con costos en ambos lados, calendario
  diario con día 0, alfa y agregados, ventana del drawdown y JSON sin NaN.
- `test_sensitivity.py` (5, JME): ver la sección 9.1.
- `test_eda.py` (14), `test_reward.py` (13) y `test_train.py` (39) son de GC.

> **Pendiente (GC).** Qué cubren `test_eda.py`, `test_reward.py` y `test_train.py` (en particular el buffer
> semi-Markov, `as_policy` contra `model.predict` y el reuso de modelos).
