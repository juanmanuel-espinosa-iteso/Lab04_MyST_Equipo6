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
(96) y ≈ 33 de PPO (96). Todo lo demás tarda unos minutos. En una Mac M2 de 8 núcleos (7 procesos), desde un clon
limpio, ≈ 155 min (69 de DQN) con los mismos artefactos. Con `LAB04_REUSE_MODELS=1`, ≈ 3.5 min.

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

**Solo el train.** Todas las funciones reciben datos ya recortados con `train_slice` o `train_frames`: el OHLCV del
train del fold y sus features sin las filas de calentamiento. El objetivo a 24 h también se calcula **sobre ese
recorte**, así que las últimas 24 h del train quedan en NaN en lugar de usar precios de validación
(`test_target_never_uses_prices_after_train`). `run_eda_stage` analiza los 4 folds, pero el estado se justifica con el
fold 1: el train de los demás ya contiene la validación y la prueba del fold 1, y solo sirven para revisar la
estabilidad.

**Rendimientos (`hourly_returns`).** Es el log del cierre entre barras contiguas, y se descartan los que cruzan un
hueco (`gap_hours > 0`), porque esos no duran una hora y meterían colas falsas en la curtosis.

**Regímenes (`turning_points`, `regime_table`).** Se recorre el cierre diario guardando el máximo y el mínimo vigentes.
Un máximo se confirma cuando el precio cae 45 % desde él (`REGIME_THRESHOLD`), y un mínimo cuando sube
1/(1 − 0.45) − 1 = 82 %. Es el mismo tamaño en logaritmos, así que el umbral es simétrico. `regime_table` calcula para
cada tramo entre giros su rendimiento, la tendencia y la volatilidad anualizadas y el drawdown máximo. El primer y el
último tramo se marcan `incompleto`, porque les falta un giro confirmado. Los giros se conocen **después** de ocurrir:
describen el train y nunca entran al estado.

**Distribución, autocorrelación y estacionariedad.**
- `distribution_stats` calcula los momentos y la prueba de Jarque-Bera.
- `ljung_box_table` aplica Ljung-Box a 24 y 168 rezagos sobre los rendimientos, sus absolutos y sus cuadrados. Con
  ≈ 37 mil horas la prueba rechaza casi cualquier correlación, así que la tabla también guarda `acf_1`, porque el
  tamaño dice más que el valor p.
- `stationarity_table` corre ADF con 24 rezagos fijos (`autolag=None`, más rápido y reproducible) y KPSS. Su
  `verdict` combina las dos: estacionaria, no estacionaria, mixta o no concluyente. El valor p de KPSS está acotado a
  [0.01, 0.10] por sus tablas, y la advertencia que lo avisa se silencia a propósito.

**Muestra sin traslape (`feature_target_sample`).** Las features en t se comparan con el rendimiento de una posición
que entra a la apertura de t + 1 y dura 24 h (`data.forward_log_return`, la misma convención que el entorno). La
muestra es una **malla de horas de reloj**: se toman las horas con (horas desde el inicio del train) mod 25 =
`offset`. Se eligió 25 por dos razones: dos objetivos de 24 h ya no se traslapan, y como 25 no comparte factores con
24, la muestra pasa por todas las horas del día (tomar una hora cada 24 h dejaría fija la hora y anularía las variables
de calendario). La malla se fija en el reloj y no se cuentan filas válidas, así que un hueco solo quita sus propios
puntos sin desplazar los demás (`test_sampling_grid_is_fixed_in_clock_hours`).

**Información mutua contra el azar (`mutual_information`).** La IM se estima con vecinos cercanos
(`mutual_info_regression`), y su nivel de azar se obtiene con 200 permutaciones del objetivo:
- `mi_p` es la proporción de permutaciones con una IM igual o mayor que la observada, feature por feature;
- `mi_null_max_95` es el percentil 95 del **máximo** de las 22 IM en cada permutación. Corrige por mirar 22 features a
  la vez, y es el umbral que usa el reporte.

Las permutaciones suponen muestras intercambiables. El agrupamiento de la volatilidad no lo cumple del todo, así que
`mi_p` sale optimista, y así lo dice el docstring. `feature_analysis` reúne en una tabla la IM, Pearson y Spearman con
el objetivo, Spearman con su valor absoluto (¿la feature informa la dirección o el tamaño?), ADF, KPSS y `acf_1`. También
guarda `mi_all_hours`, la IM con todas las horas (objetivos traslapados), que se reporta solo para mostrar cuánto se
infla: la IM máxima del fold 1 pasa de 0.056 a 0.183.

**Robustez a la fase de la malla (`offset_robustness`).** La conclusión no debe depender de qué hora arranca la malla,
así que el análisis se repite en los 25 desfases y se cuenta en cuántos sale significativa cada feature. El umbral de
azar es **común**: las 200 permutaciones se reparten entre los desfases (8 en cada uno), así que cuesta lo mismo que
una sola muestra y absorbe la variación entre desfases. Los 25 desfases se traslapan, así que los conteos miden qué tan
frágil es la conclusión, no son pruebas independientes.

**`plots.write_eda_pdf`.** Escribe las 7 páginas de `btcusdt_eda.pdf`: resumen, regímenes, distribución, autocorrelación,
estacionariedad, features y robustez, y guarda cada figura como PNG en `docs/figuras/`. La página de regímenes usa el
train del último fold, para mostrar el ciclo completo; las demás usan el del fold 1. `plots.py` no calcula nada; los
números vienen de `evaluate.py`. El PDF se escribe sin fecha de creación (`CreationDate: None`) para que dos corridas
den el mismo archivo.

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

**La contribución es un argumento del entorno.** `env.make_env(fold_data, split, reward_fn, ...)` recibe una
función pura `TradeOutcome -> float`. El entorno calcula la contabilidad de la operación (`TradeOutcome`, sección 5) y la
contribución solo la traduce a un número. `REWARDS` es el registro de las tres que se compararon, y `DEFAULT_REWARD`
= `"net_log_return"` es la que usan el entrenamiento y la firma de la búsqueda.

**`net_log_return`.** Devuelve `log1p(outcome.net_return)` si se operó y 0 al esperar. `net_return` ya trae descontado
el costo de entrada y el de salida sobre el capital antes de la decisión, y como cada operación usa todo el capital,
Σ C = ln(capital final). Por eso el entrenamiento no usa `VecNormalize`: normalizar la recompensa rompería esa
identidad (sección 7).

**Las alternativas.**
- `vol_scaled_return` divide el log neto entre σ̂·√H, la escala de las barreras. Con σ̂ = 0 usa `VOL_FLOOR` y queda
  finita, y con σ̂ NaN lanza `ValueError`, para que un NaN no se cuele en la recompensa (`test_vol_scaled_rejects_nan_vol`).
- `gross_log_return` es el log del rendimiento bruto, sin costos.

**Comparación con las mismas operaciones (`collect_outcomes`, `reward_comparison`).** Para comparar contribuciones sin
reentrenar, se corre un episodio de evaluación de la partición con una política fija (aleatorio con
`default_rng(seed)`, siempre largo o siempre corto) y una contribución que **solo guarda** el `TradeOutcome` y devuelve
0. Después se le aplica cada función de `REWARDS` a esas mismas operaciones. `reward_comparison` da, por política y
contribución, la media por decisión, la media por operación y el total. De ahí salen las cifras del reporte (§4),
como el +0.53 de siempre largo con log bruto contra −5.11 con log neto. `test_comparison_matches_env_with_the_real_reward`
comprueba que lo grabado es lo mismo que el entorno paga cuando corre con la contribución real.

**Terminal contra por paso (`per_bar_contributions`).** Es solo una herramienta de análisis, porque el entorno siempre
paga al cierre. Toma una operación y la paga **barra por barra**: el log del cambio del capital marcado a mercado en
cada cierre. El costo de entrada cae en la primera barra y el de salida en la última, así que la suma es exactamente la
contribución terminal (`test_per_bar_sums_to_terminal`); solo cambia **cuándo** se paga. Con ella se calcula la
dilución del crédito del reporte (−0.063 por operación contra −0.015 por barra para siempre largo).

## 7. Parte 05 · Entrenamiento (`code/train.py`, GC)

**`SemiMarkovReplayBuffer`: γ^τ sin reescribir DQN.** Hereda de `ReplayBuffer` de SB3 y agrega un arreglo
`durations`:
- `add` lee τ de `info["duration"]` en cada transición. Si falta, lanza `KeyError` en lugar de descontar como si fuera
  1 h (`test_missing_duration_is_an_error`).
- `_get_samples` devuelve la muestra de siempre, pero con `discounts = γ^τ`, que es el campo que `DQN.train` ya
  multiplica por el bootstrap (sección 10). El índice de entorno se sortea una vez y se usa en todos los campos, así que
  τ corresponde a su transición.
- El campo `dones` va multiplicado por (1 − `timeouts`): la ruina (`terminated`) corta el bootstrap, y el fin de la
  ventana de 720 barras (`truncated`) no, porque el mercado sigue (`test_terminated_does_not_bootstrap_but_truncated_does`).

`make_dqn` le pasa al buffer la **misma γ** que al modelo (`replay_buffer_kwargs=dict(gamma=...)`). La γ es **por
hora**: 0.99 da una vida media de ≈ 69 h. Los hiperparámetros fijos están en `DQN_FIXED`: buffer de 100k, 5k pasos
antes de aprender, lotes de 64, actualización cada 4 pasos, red objetivo cada 2k y ε final de 0.05.

**`train_agent`: una corrida.** Se fija torch en un hilo (los procesos corren en paralelo), se envuelve el entorno de
entrenamiento con `Monitor` para obtener la curva (recompensa por episodio = ln del capital del episodio) y se llama
`model.learn`. Los **puntos de control** los maneja el callback `_Checkpoints`: al llegar a 50k, 100k, …, 300k pasos
llama `on_checkpoint(model, pasos)`, y después del último detiene el entrenamiento. Los calendarios, como el de
exploración ε, siguen siendo los del total de pasos. Por eso un modelo detenido en 250k es idéntico al de 250k de una
corrida completa (`test_training_stops_at_the_last_checkpoint_with_the_same_schedule`), y eso permite que la ablación
reproduzca el modelo elegido (sección 9.2).

**`run_job`: qué se puntúa en cada punto de control.** Se guarda el modelo en
`artifacts/models/fold_{k}/cfg{id}_seed{s}_t{pasos}.zip` y se puntúa en **validación** con un recorrido completo
(`evaluate_policy`, `mode="eval"`). El train se puntúa solo en el último punto, porque es informativo (sobreajuste) y
recorrer el train completo, de 4 a 7 años, en cada punto de control sería caro. La prueba solo se puntúa en la ablación
(`score_test`). `score` devuelve `log_growth` = ln(capital final), que es el criterio, y el Sharpe diario, que es
informativo; el Sharpe mide el primer día desde el capital inicial, como en la parte 06.

**`as_policy`: la política determinista.** Pone el modelo en modo de evaluación y, por observación, toma
`q_net(obs).argmax()` bajo `no_grad`. En PPO toma la moda de la distribución. Decide lo mismo que
`model.predict(obs, deterministic=True)` (`test_fast_policy_matches_sb3_predict` y su versión para PPO), pero se salta
la preparación que SB3 hace en cada llamada, y en recorridos de un año entero eso lo hace varias veces más rápido. Es
la misma política que va a prueba y que perturba la sensibilidad. Con `mask_account=True` pone la cuenta en 0 antes de
decidir (ablación).

**Búsqueda en paralelo (`search_jobs`, `hyperparameter_search`).** `search_jobs` arma una corrida por configuración ×
semilla y fold: 16 × 3 × 4 = 192. `hyperparameter_search` las reparte en un `Pool` con contexto `spawn` y `chunksize=1`,
porque las corridas duran distinto y así ningún proceso se queda ocioso. Cada proceso arma los datos y los folds una
sola vez (`_CACHE`), y los resultados se ordenan por (fold, configuración, pasos, semilla), así que la tabla no depende
de cuál proceso termina primero. Todo queda en `validation_results_fold_{k}.csv`: 16 × 6 × 3 = 288 filas por fold.

**`select_config`: el criterio (A).**
1. Mediana entre semillas de `val_log_growth` para cada candidato (configuración, pasos).
2. Gana la mayor; los empates se resuelven con menos pasos y luego con el menor índice. Es una regla fija, no la que se
   vea mejor después.
3. De ese candidato, la **semilla mediana**: se ordenan sus 3 corridas por validación (y por semilla) y se toma la
   posición (n − 1)//2.

`run_training_stage` corre antes `check_env` con las advertencias convertidas en errores y las líneas base
(`run_baselines`, semilla `SEED + k`, en las tres particiones). Después carga el modelo elegido de cada fold y escribe
en `run_metadata.json` la elección, las versiones y el tiempo. Esa política, congelada, es la que devuelve a `main`.
`plots.plot_training_curves` dibuja la curva de las 3 semillas de la configuración elegida y el crecimiento log en
validación en cada punto de control.

**Reusar modelos (`LAB04_REUSE_MODELS=1`).** `save_search` guarda en `artifacts/models/search.pkl` (no se versiona)
los resultados, las curvas y una **firma** (`_signature`): la lista de corridas, las rejillas, `DQN_FIXED` y
`PPO_FIXED`, la recompensa, los parámetros del entorno (`ENV_PARAMETERS`: costo, H, k, intrabarra, episodio, ruina,
etc.), la lista de features y el SHA-256 del CSV. `load_search` solo devuelve la búsqueda si la firma es idéntica, y en
cualquier otro caso devuelve `None` y se vuelve a entrenar (`test_saved_search_is_reused_only_with_the_same_settings` y
`test_reuse_is_refused_if_the_environment_or_features_changed`). Así un cambio en el entorno no puede dejar evaluando
modelos viejos. La ablación y PPO guardan su propia búsqueda en `artifacts/models/ablation/` y `artifacts/models/ppo/`.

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

**Quitar una familia (`ablate`, `MaskAccount`).** `ABLATION_VARIANTS` tiene la base (`ninguna`), una variante por
familia de `data.FEATURE_FAMILIES` y la `cuenta`. Hay dos mecanismos:
- **Familia de mercado:** `ablate` devuelve un `FoldData` sin esas columnas en las tres particiones, así que la
  observación se achica y la red tiene menos entradas. `raw_features` no se toca, así que las barreras siguen usando σ̂
  y solo cambia lo que ve la red (`test_ablate_drops_one_family_from_the_observation`).
- **Cuenta:** el entorno agrega esas 3 variables al final del vector en `_obs`, así que se ponen en 0 en lugar de
  quitarlas, sin modificar el entorno. Al entrenar lo hace el wrapper `MaskAccount`, y al evaluar,
  `as_policy(mask_account=True)` (`test_account_ablation_zeroes_the_account_in_training_and_evaluation`).

**Reentrenar solo lo elegido (`ablation_jobs`).** Por fold se reentrena la configuración elegida, con sus 3 semillas,
por variante: 8 × 3 × 4 = 96 corridas. El total de pasos es 300k, como en la búsqueda, y hay un solo punto de control,
el elegido. Así `_Checkpoints` detiene el entrenamiento ahí con el mismo calendario de ε, y la base es **el mismo
modelo** que salió de la búsqueda. `run_ablation_stage` lo verifica: si la validación de la base no coincide con
`validation_results_fold_{k}.csv` (tolerancia 1e-5), lanza `RuntimeError`. Estas corridas sí se puntúan en prueba
(`score_test=True`), porque la ablación se reporta, pero no reelige nada.

**`ablation_table`.** Da por fold y variante la mediana entre semillas, **columna por columna**, del crecimiento log en
validación y en prueba, del Sharpe y de las operaciones, más Δ contra la base y la media de los folds. Por eso la fila
base no es el modelo de prueba de la parte 06, que es una sola semilla (reporte, §9).

**Segundo algoritmo: PPO.** `PPO_GRID` tiene 8 configuraciones (tasa {1e-4, 3e-4} × γ {0.99, 0.995} × entropía
{0, 0.01}) con la red fija en [64, 64], la que eligió DQN en los 4 folds, para que el cómputo quepa. `PPO_FIXED` tiene
`n_steps` 2048, lotes de 64, 10 épocas, λ de GAE 0.95 y recorte 0.2. Reusa toda la maquinaria de DQN:
- `search_jobs(..., algo="ppo")` corre la misma búsqueda con las mismas semillas y puntos de control, y `make_model`
  elige `make_ppo`;
- la selección es el mismo criterio (A) (`chosen_summary`, que llama `select_config` y agrega el mínimo, el máximo y
  cuántos candidatos tienen mediana > 0).

**Aproximación declarada:** el GAE de PPO no admite τ variable, así que descuenta con γ por decisión. `run_second_algorithm_stage`
escribe `validation_results_ppo.csv` y, por fold, toma el elegido de cada algoritmo (DQN se relee de su CSV y de sus
modelos), lo evalúa **una vez** en prueba y escribe `algorithm_comparison.csv`.

**Simulación visual (`plots.busiest_window`, `plots.write_agent_simulation_gif`).** La pidió el profesor.
- **Tramo con criterio fijo:** `busiest_window` recorre ventanas de 14 días (`SIMULATION_DAYS`) que empiezan a
  medianoche UTC y elige la que tiene más **entradas** del agente entre los 4 folds de prueba. Los empates van al fold y
  la fecha más tempranos. Salió el fold 3, del 23 de febrero al 9 de marzo de 2025, con 18 operaciones. Elegir el
  tramo a mano permitiría elegir aquel en el que el agente se ve mejor.
- **Animación:** `FuncAnimation` dibuja un cuadro cada 2 h (`step_hours`) a 8 cuadros por segundo con `PillowWriter`.
  Arriba muestra el precio hasta la hora actual, la posición sombreada (verde = largo, naranja = corto), las entradas
  (▲/▼), las salidas con su razón y, mientras la posición está abierta, el stop y el take-profit. Abajo muestra el
  capital del agente contra comprar y mantener BTC, los dos en 1 al inicio del tramo.
- **No vuelve a correr el modelo:** solo lee la bitácora y las curvas de capital que devolvió `run_evaluation_stage`,
  así que el GIF no puede contradecir a `trade_log_fold_3.csv`.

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

`pytest -q` corre 117 pruebas en ≈ 1 min (58 s en el clon limpio). Las de los folds reales leen `data/Binance_BTCUSDT_1h.csv`; las de contabilidad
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
- `test_eda.py` (14, GC):
  - **Giros y regímenes a mano** con series sintéticas (100 → 200 → 100 → 200; una caída de 30 % no parte el
    régimen). Los tramos de cada fold cubren su train sin traslape, y hay al menos 4 (pregunta 1).
  - **Rendimientos que cruzan huecos** excluidos. ADF y KPSS distinguen una caminata aleatoria de ruido blanco.
  - **Malla de muestreo:** sin traslape, recorre las 24 horas y está fija en el reloj con 3 desfases.
  - **Causalidad del análisis:** el objetivo termina dentro del train, y cambiar todos los precios posteriores al train
    no cambia el análisis.
  - **IM:** una señal plantada supera el umbral de azar y una de ruido no. `offset_robustness` coincide con contar a
    mano.
- `test_reward.py` (13, GC):
  - **Las tres contribuciones a mano:** largo 100 → 102 = ln(1.017475), corto, salida por stop con costo de salida,
    esperar = 0, escala σ̂·√H y bruta sin costos. Una σ̂ NaN es error.
  - **Dentro del entorno:** la contribución es el log del capital después de cerrar, y una salida por stop cobra los dos
    costos.
  - **Por barra:** pagar barra por barra suma lo mismo que la terminal.
  - **Datos reales:** en el fold 1 el aleatorio pierde con costos, y lo grabado por `collect_outcomes` coincide con lo
    que paga el entorno.
- `test_train.py` (39, GC):
  - **Buffer semi-Markov:** γ^τ por transición (1, 24 y 7 h), la ruina sin bootstrap y el fin de ventana con
    bootstrap, `KeyError` sin duración, y el DQN usa el buffer con su misma γ.
  - **Puntaje y líneas base:** `score` a mano, siempre plano no se mueve y el aleatorio pierde en las tres particiones.
  - **Rejilla y reproducibilidad:** 16 configuraciones completas; misma semilla, mismo puntaje en validación.
  - **`select_config`:** mediana y no la mejor semilla, los pasos como hiperparámetro y los empates por menos pasos y
    luego menor índice.
  - **Búsqueda:** solo toca train y validación; el train se puntúa solo en el último punto de control; detenerse en un
    punto de control da el mismo modelo que la corrida completa.
  - **`as_policy`** decide lo mismo que `model.predict(deterministic=True)` con DQN y con PPO.
  - **Reuso:** solo con la misma firma, y se rechaza si cambian el entorno o las features.
  - **Ablación y PPO:** una variante por familia más la cuenta; `ablate` por familia (parametrizada en las 6); la cuenta
    en 0 al entrenar y al evaluar; las corridas de la ablación; `ablation_table` y `chosen_summary` a mano; las rejillas
    y búsquedas de PPO.
  - **Figura:** `plot_training_curves` se escribe.

  El GIF no tiene prueba propia: solo dibuja la bitácora y las curvas que ya verifican `test_accounting.py` y
  `test_metrics.py`.
